"""Offline Mode 0 integration. Neither test path constructs an SDK connection."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import id1_task as bench
import mzi_six as six
import mzi_sim_replay as history
import test_full_bench_cycle as five
from arm.geometry import ArmError, marker_pose, transform, yaw_of, wrap_yaw
from arm.m02 import park_pose
from arm.pick_place import PickPlace
from arm.sim_joint import SimJointPlanner
from arm.xarm import XArm, sdk_pose, preview_mode
from test_mzi_fast_empty import empty_arm


def model_controller(arm, start, seed):
    """Use FK and local seeded IK. Commands reach their knots instantaneously."""
    m, sdk = SimJointPlanner(), arm.sdk
    align = start @ np.linalg.inv(m.fk(seed))
    sdk.q, sdk.pose = seed.copy(), sdk_pose(start)
    sdk.joint_speed_limit, sdk.joint_acc_limit = [.0001, 4.], [.01, 20.]
    if arm.config.motion.mzi_unified:
        sdk.joint_speed_limit = list(history.SPEED_LIMIT_1830)
    sdk.only_check_result = 0
    sdk.previews, sdk.live = [], []
    sdk.get_servo_angle = lambda **kw: (0, sdk.q.tolist())
    sdk.get_forward_kinematics = lambda q, **kw: (0, sdk_pose(align @ m.fk(q)))
    def inverse(pose, ref_angles, **kw):
        target = transform(Rotation.from_euler('xyz', pose[3:]).as_matrix(), np.array(pose[:3])/1000.)
        relative = np.linalg.solve(align, target)
        seed = np.array(ref_angles)
        old = m.fk(seed)
        ds = max(np.linalg.norm(old[:3, 3]-relative[:3, 3]),
                 .2*Rotation.from_matrix(old[:3,:3].T @ relative[:3,:3]).magnitude())
        return 0, m._solve(seed, relative, ds, 0).tolist()
    sdk.get_inverse_kinematics = inverse
    def move(**kw):
        assert len(kw['angle']) == 7 and kw['is_radian'] and not kw['wait']
        if 'only_check_type' in kw:
            sdk.previews.append((kw.pop('only_check_type'), kw))
        else:
            assert kw == sdk.previews[len(sdk.live)][1]
            sdk.live.append(kw)
            sdk.q = np.array(kw['angle'])
            sdk.pose = sdk.get_forward_kinematics(sdk.q)[1]
        return 0
    sdk.set_servo_angle = move
    sdk.set_position = lambda *a, **kw: pytest.fail('unexpected Cartesian command')
    return sdk


@pytest.fixture
def rig(monkeypatch):
    monkeypatch.setattr(XArm, 'connect', lambda *a, **kw: pytest.fail('real hardware'))
    arm = empty_arm(False)
    motion = arm.config.motion.model_copy(update={'mzi_sim_control': True})
    arm.config = arm.config.model_copy(update={'motion': motion})
    seed = np.array([-.910426, -.283763, -.854033, 1.491028, -.219314, 1.675452, -.146159])
    sdk = model_controller(arm, park_pose(), seed)
    goal = park_pose()
    goal[2, 3] -= .06
    return arm, sdk, goal


@pytest.mark.parametrize('wrist', [False, True])
def test_normal_dispatch_and_true_j7(rig, wrist):
    arm, sdk, goal = rig
    original = sdk.q.copy()
    if wrist:
        goal = park_pose()
        goal[:3,:3] = goal[:3,:3] @ Rotation.from_euler('z', .27).as_matrix()
        arm.rotate_j7([goal], lambda row: None, lambda: None)
        assert all(np.array_equal(p['angle'][:6], original[:6]) for p in sdk.live)
        assert abs(sdk.q[6]-original[6]-.27) < 1e-6
    else:
        arm.move_pose(goal, .005, acceleration=.03, monitor=lambda: None)
        assert all(p['radius'] == -1 for p in sdk.live)
    assert len(sdk.live) == len(sdk.previews) > 1
    assert [i for i, _ in sdk.previews] == [preview_mode(j, len(sdk.live)) for j in range(len(sdk.live))]
    assert all(0 < p['speed'] <= np.deg2rad(10) and 0 < p['mvacc'] <= .5 for p in sdk.live)
    np.testing.assert_allclose(arm.read_tcp_pose(), goal, atol=1.e-5)


@pytest.mark.parametrize('fault,code', [
    ('denied', 'SIM_CONTROLLER_REJECTED'), ('sdk', 'SDK_ERROR'), ('changed', 'SIM_CONTROLLER_RATE_CHANGED'),
    ('limit', 'TCP_LIMIT'), ('joint', 'JOINT_LIMIT'), ('warning', 'ROBOT_STATE_UNSAFE'),
    ('stale', 'ROBOT_REPORT_STALE'), ('no_monitor', 'INVALID_SIM_DISPATCH'), ('canceled', 'JOB_CANCELED'),
    ('min_rate', 'SIM_CONTROLLER_RATE_RANGE'), ('closed', 'GRIPPER_NOT_RELEASED'),
    ('old', 'SEEDED_IK_UNSUPPORTED'), ('drift', 'CONTROLLER_PREVIEW_POSITION_CHANGED')])
def test_no_write_after_veto(rig, fault, code):
    arm, sdk, goal = rig
    preview = sdk.set_servo_angle
    def respond(**kw):
        result = preview(**kw)
        if fault == 'sdk':
            sdk.only_check_result = 9
            return -7
        if fault == 'changed' and kw.get('only_check_type') == 2:
            sdk.joint_speed_limit[1] = 3.
        if fault == 'closed':
            sdk.grip = 47
        if fault == 'drift':
            sdk.pose[0] += 2.
        return result
    sdk.set_servo_angle = respond
    if fault == 'denied':
        sdk.only_check_result = 1
    if fault == 'min_rate':
        sdk.joint_speed_limit[0] = .3
    if fault == 'limit':
        sdk.is_tcp_limit = lambda *a, **kw: (0, True)
    if fault == 'joint':
        sdk.is_joint_limit = lambda *a, **kw: (0, True)
    if fault == 'warning':
        sdk.get_err_warn_code = lambda: (0, [0, 14] if sdk.previews else [0, 0])
    if fault == 'stale':
        arm.report_time = arm.clock() - 1.
    if fault == 'canceled':
        arm.chain_canceled = lambda: bool(sdk.previews)
    if fault == 'old':
        sdk.version_number = (2, 1, 0)
    with pytest.raises(ArmError, match=code) as exc:
        arm.move_pose(goal, .02, acceleration=.03, monitor=None if fault=='no_monitor' else lambda: None)
    if fault == 'sdk':
        assert exc.value.vendor_code == -7 and 'only_check_result=9' in str(exc.value)
    assert not sdk.live


@pytest.mark.parametrize('fault', ['drift', 'queue', 'lost_hold', 'canceled'])
def test_reject_after_first_ack(rig, fault):
    arm, sdk, goal = rig
    original = sdk.set_servo_angle
    def issue(**kw):
        result = original(**kw)
        if sdk.live and fault == 'drift':
            sdk.q[1] += .12
        return result
    sdk.set_servo_angle = issue
    if fault == 'queue':
        sdk.get_cmdnum = lambda: (0, True if sdk.live else 0)
    arm.chain_canceled = lambda: bool(sdk.live) and fault == 'canceled'
    def monitor():
        if sdk.live and fault == 'lost_hold':
            raise ArmError('GRIPPER_OPENING_CHANGED')
    with pytest.raises(ArmError, match='SIM_TRACKING_ERROR|INVALID_QUEUE_FEEDBACK|GRIPPER_OPENING_CHANGED|JOB_CANCELED'):
        arm.move_pose(goal, .02, acceleration=.03, monitor=monitor)
    assert len(sdk.live) == 1


@pytest.mark.parametrize('offset', [-.000002625, .000002625, -.00010])
@pytest.mark.parametrize('via', [None, (.29, .101)])
def test_measured_photo_departure(offset, via):
    problem = six.read(six.PROBLEM)
    scan, start, _, _ = history.inputs(problem, '1830')
    flow = history.flows_for(problem, {21:scan[21]}, unified=True)[21]
    start[2,3] = .4 + offset
    original = start.copy()
    goal = start.copy()
    goal[:3,3] = [.29, .055, .4]
    path = flow._path_to(start, goal, .4, rotate_during_translation=True,
                         via_xy=None if via is None else np.array(via))
    np.testing.assert_array_equal(path[0], original)
    np.testing.assert_array_equal(path[-1], goal)
    if abs(offset) < .00005:
        assert all(np.linalg.norm(a[:2,3] - b[:2,3]) > .001 for a,b in zip(path,path[1:]))
    else:
        np.testing.assert_array_equal(path[1][:2,3], original[:2,3])
        assert path[1][2,3] == .4
    # A requested vertical stroke, lower target or higher clearance is not folded.
    vertical = original.copy()
    vertical[2,3] = .4
    np.testing.assert_array_equal(flow._path_to(start, vertical, .4)[1], vertical)
    assert flow._path_to(start, goal, .41)[1][2,3] == .41
    goal[2,3] = .25
    assert flow._path_to(start, goal, .4)[-2][2,3] >= .4


def test_recorded_underspeed_is_rejected_before_dispatch(monkeypatch):
    import json
    from arm.sim_batch import plan_stroke, verify
    from arm.sim_dispatch import checked_rate, compile_stroke
    problem = six.read(six.PROBLEM)
    rows, start, seed, source = history.inputs(problem, '1830')
    flows = history.flows_for(problem, {21:rows[21]}, unified=True)
    with open(source['seed_log']) as stream:
        old_path = next(r['planned_tcp_m'] for r in map(json.loads,stream) if 'planned_tcp_m' in r)
    m = flows[21].config.motion
    p = SimJointPlanner(calibrated=False)  # Historical run used the original XML.
    monkeypatch.setattr("arm.sim_batch.SimJointPlanner", lambda: SimJointPlanner(calibrated=False))
    stroke = plan_stroke(p,seed,start,np.array(old_path[1]),m,.04,.03)
    point, = compile_stroke(p,stroke,m,fk=lambda q: stroke.alignment @ p.fk(q))
    assert point.speed == pytest.approx(.00027640946, abs=1e-8)
    with pytest.raises(ArmError, match='SIM_CONTROLLER_RATE_RANGE.*ID21 observation point=1'):
        verify([(21,'observation',stroke)], rows, problem, flows,
               rate_check=lambda pt: checked_rate('joint_speed_limit',pt.speed,history.SPEED_LIMIT_1830))


@pytest.mark.parametrize('scene', ['1413', '1606', '1310', '1601', '1648','unified', '1830', 'speed160'])
def test_sim_joint_full_cycle_offline(monkeypatch, scene, tmp_path):
    monkeypatch.setattr(XArm, 'connect', lambda *a, **kw: pytest.fail('real hardware'))
    problem = six.read(six.PROBLEM)
    speed_160 = scene == 'speed160'
    if speed_160:
        scene = '1830'
    unified = scene in ('unified', '1830')
    rows, start, seed, source = history.inputs(problem, '1648' if scene=='unified' else scene)
    flows = history.flows_for(problem, rows, cruise=scene=='1648', unified=unified, speed_160=speed_160)
    if unified:
        from arm.photo_pose import photo_pose, PHOTO_Q
        from arm.joint_trace import JointTrace
        from types import SimpleNamespace
        trace = JointTrace(tmp_path, 'fake')
        monkeypatch.setattr(bench, 'UNIFIED_TRACE', SimpleNamespace(get=lambda: trace))
        import arm.joint_trace as jt
        monkeypatch.setattr(jt,'CURRENT',bench.UNIFIED_TRACE)
        monkeypatch.setattr(trace,'guard',lambda: None)
        if scene == 'unified':
            start, seed = photo_pose(), PHOTO_Q.copy()
        else:
            assert start[2, 3] == pytest.approx(.399997375, abs=1e-10)
    pending = source['pending']
    def prepared(i):
        cfg = flows[i].config
        motion = cfg.motion.model_copy(update=dict(observation_reference_z_mm=rows[i]['base_z_mm'],
                                                   observation_rpy_deg=(180.,0.,0.)))
        return cfg.model_copy(update={'motion':motion})
    configs = [prepared(i) for i in pending]
    scan = {i: (*row['xy_mm'], row['base_z_mm'], row['yaw_deg']) for i, row in rows.items()}
    monkeypatch.setattr(five, 'SCAN', scan)
    planner, _ = five.connection(configs[0], sdk_pose(start), planning=True)
    fake = model_controller(planner, start, seed)
    token = bench.SESSION_SIM_CONTROL.set((six.PROBLEM, None, problem))
    try:
        report, selections = bench.plan_m02_orders(planner, start, configs, {i:rows[i] for i in pending}, planner.chain_canceled,
                                                   2., problem, rows, per_item=True, direct=True)
    finally:
        bench.SESSION_SIM_CONTROL.reset(token)
    assert report['clearance']['passed'] and not fake.live and not fake.previews
    if scene == '1830':
        assert report['sim_control']['minimum_command_rates'][0] >= history.SPEED_LIMIT_1830[0]
        assert report['sim_control']['peak_command_rates'][0] <= history.SPEED_LIMIT_1830[1]
        peak = np.degrees(report['sim_control']['peak_command_rates'][0])
        assert (10. < peak <= 45.) if speed_160 else peak <= 10.
    assert set(selections) == set(pending)
    if scene == '1413':
        assert list(selections) == [21, 2, 5]
    for i, (yaw, flipped, scale, style, short) in selections.items():
        cfg = prepared(i)
        arm, frames = five.connection(cfg, sdk_pose(start))
        fake = model_controller(arm, start, seed)
        x, y, z, a = scan[i]
        fake.marker_on_table = marker_pose(np.array([x, y, z]) / 1000., np.deg2rad(a))
        events = []
        arm.emit = events.append
        cycle = PickPlace(cfg, arm, frames, events.append, confirm_motion=lambda *_: True,
                          auto_once=True, short_legs=short, planned_observation_yaw=yaw,
                          planned_observation_style=style, planned_grasp_flip=flipped, staged_view=True)
        result = cycle.pick_place()
        assert result['motion_completed'] and result['grasp_verified']
        assert not arm.carrying and len(fake.previews) == len(fake.live) > 1
        if speed_160:
            assert all(0 < point['speed'] <= np.deg2rad(45.) and 0 < point['mvacc'] <= .5
                       for point in fake.live)
        actual = fake.marker_on_table
        assert abs(np.degrees(wrap_yaw(yaw_of(actual)-cfg.task.target_yaw_rad))) < 3.
        assert np.linalg.norm(actual[:2,3]-cfg.task.target_xy_m) < .004
        start, seed = arm.read_tcp_pose(), arm.read_joint_angles()
    assert cycle.park_after_release()['park_completed']
    np.testing.assert_allclose(arm.read_tcp_pose(), photo_pose() if unified else park_pose(), atol=.0002)
    if unified:
        assert trace.segment > 60 and len(list(tmp_path.glob('stroke-*.npz')))==trace.segment
        np.testing.assert_allclose(arm.read_joint_angles(), PHOTO_Q, atol=.035)
