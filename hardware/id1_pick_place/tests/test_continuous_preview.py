"""Regression for a remote TCP lookup vetoing a whole Michelson batch."""
from contextlib import nullcontext
import json
from unittest.mock import Mock

import numpy as np
import pytest

import id1_task
from arm.config import offline_config
from arm.geometry import ArmError
from arm.offline import replay
from arm.xarm import XArm


def test_subdivide_long_transit_preserves_line_turn_and_endpoint():
    from scipy.spatial.transform import Rotation
    from arm.pick_place import transit_waypoints
    from arm.geometry import transform

    start = np.eye(4)
    goal = transform(Rotation.from_euler('z', 150., degrees=True).as_matrix(), [.65, 0., 0.])
    path = transit_waypoints(start, [goal], True)
    assert path[-1] is goal and len(path) == 3
    for i, pose in enumerate(path, 1):
        np.testing.assert_allclose(pose[:3, 3], goal[:3, 3] * i / 3.)
        assert Rotation.from_matrix(pose[:3, :3]).magnitude() == pytest.approx(np.deg2rad(50 * i))
    assert transit_waypoints(start, [goal], False) == [goal]


@pytest.fixture
def chain():
    arm, _ = replay(offline_config())
    arm.supervised = True
    arm.chain_canceled = lambda: False
    sdk = arm.sdk
    sdk.version_number = (2, 8, 2)
    base = sdk.pose[2]
    # One synthetic joint encodes vertical displacement in metres.
    sdk.get_inverse_kinematics = Mock(side_effect=lambda pose, **kw: (0, [(pose[2]-base)/1000.] + [0.]*6))
    sdk.get_forward_kinematics = Mock(side_effect=lambda q, **kw: (0, [*sdk.pose[:2], base+1000*q[0], *sdk.pose[3:]]))
    sdk.is_tcp_limit = lambda pose, **kw: (0, bool(pose[2] > base+21.))
    sdk.set_position = Mock(return_value=0)
    steps = []
    for i in range(1, 4):
        goal = arm.read_tcp_pose()
        goal[2, 3] += .02*i
        steps.append((f'leg {i}', goal, .02, .03))
    return arm, steps


def test_virtual_tcp_warning_and_continuous_refs(chain):
    arm, steps = chain
    report = arm.preview_cartesian_chain(steps)
    calls = arm.sdk.get_inverse_kinematics.call_args_list
    assert len(calls) > len(steps)
    previous = 0.
    for call in calls:
        assert call.kwargs['ref_angles'] == pytest.approx([previous]+[0.]*6)
        previous = (call.args[0][2]-arm.sdk.pose[2])/1000.
    assert previous == pytest.approx(.06)
    assert report[0]['static_tcp_limits'] == 0 < report[-1]['static_tcp_limits']
    assert [s['only_check_type'] for s in report] == [1, 3, 2]
    assert [s['speed_mm_s'] for s in report] == [20.] * 3
    assert [c.kwargs['only_check_type'] for c in arm.sdk.set_position.call_args_list] == [1, 3, 2]
    assert not arm.activated and not arm.sdk.commands


@pytest.mark.parametrize('late_jump', [False, True])
def test_deferred_firmware_segments_still_get_sampled_ik_and_fk(chain, late_jump):
    arm, steps = chain
    arm.authorize = arm.gripper_authorize = None
    arm.diagnose_remote_tcp = False
    sdk = arm.sdk
    normal = sdk.get_inverse_kinematics.side_effect
    if late_jump:
        def solve(pose, **kw):
            if pose[2] > sdk.pose[2] + 50.:
                return 0, [1.] + [0.] * 6
            return normal(pose, **kw)
        sdk.get_inverse_kinematics.side_effect = solve
        with pytest.raises(ArmError, match='IK_BRANCH_CHANGE') as rejected:
            id1_task.preview_candidate(arm, steps, {}, entry_count=1)
        assert rejected.value.step_index == 2
        sdk.set_position.assert_not_called()
    else:
        report = id1_task.preview_candidate(arm, steps, {}, entry_count=1)
        assert [row.get('only_check_type') for row in report] == [1, None, None]
        assert sdk.get_forward_kinematics.call_args.args[0][0] == pytest.approx(.06)
        assert sdk.set_position.call_count == 1 and sdk.set_position.call_args.kwargs['only_check_type'] == 1
    assert not arm.activated and not sdk.commands


@pytest.mark.parametrize('fault, expected', [
    ('cancel', 'JOB_CANCELED'), ('drift', 'CONTROLLER_PREVIEW_POSITION_CHANGED'), ('255', 'SDK_ERROR'),
    ('gripped', 'INVALID_PREGRIP_STATE'), ('carrying', 'INVALID_PREGRIP_STATE'),
    ('partial', 'CONTROLLER_PREVIEW_INCOMPLETE'),
])
def test_slow_pregrip_requires_complete_chain_and_unchanged_seed_without_retry(chain, fault, expected):
    from arm.pick_place import PickPlace
    arm, steps = chain
    modes = []

    def check(*pose, **kwargs):
        modes.append(kwargs['only_check_type'])
        if len(modes) == 2:
            arm.pause(6.)
        if fault == '255' and len(modes) == 3:
            arm.sdk.only_check_result = 255
            return 1
        return 0

    def emit(row):
        if row.get('event') == 'controller_preview_slow':
            if fault == 'cancel':
                flow.canceled = lambda: True
            elif fault == 'drift':
                arm.sdk.j7 += .01
            elif fault == 'gripped':
                flow.object_gripped = True
            elif fault == 'carrying':
                arm.carrying = True

    arm.sdk.set_position.side_effect = check
    if fault == 'partial':
        preview = arm.preview_cartesian_chain
        arm.preview_cartesian_chain = lambda candidate: preview(candidate)[:-1]
    flow = PickPlace(arm.config, arm, None, emit)
    with pytest.raises(ArmError, match=expected) as exc:
        flow._preview_refined_chain(steps, origin=arm.read_tcp_pose(), before_grip=True)
    assert modes == [1, 3, 2]
    if fault == '255':
        assert exc.value.preview_failure['check_result'] == 255
    assert not arm.activated and not arm.sdk.commands


@pytest.mark.parametrize('cause', ['jump', 'fk', 'joints', 'cancel', 'load', 'bad_tcp', 'bad_joint', 'firmware', 'drift'])
def test_preview_fails_closed(chain, cause):
    arm, steps = chain
    sdk = arm.sdk
    if cause == 'jump':
        sdk.get_inverse_kinematics = lambda *a, **k: (0, [2*np.pi]+[0.]*6)
    elif cause == 'fk':
        sdk.get_forward_kinematics = lambda *a, **k: (0, sdk.pose)
    elif cause == 'joints':
        sdk.is_joint_limit = lambda *a, **k: (0, True)
    elif cause == 'cancel':
        arm.chain_canceled = lambda: True
    elif cause == 'load':
        sdk.tcp_load = [9., [0., 0., 0.]]
    elif cause == 'bad_tcp':
        sdk.is_tcp_limit = lambda *a, **k: (0, None)
    elif cause == 'bad_joint':
        sdk.is_joint_limit = lambda *a, **k: (0, None)
    elif cause == 'firmware':
        sdk.version_number = (2, 7, 102)
    elif cause == 'drift':
        def moved(*args, **kwargs):
            sdk.j7 += .01
            return 0, [*sdk.pose[:2], sdk.pose[2]+1000*args[0][0], *sdk.pose[3:]]
        sdk.get_forward_kinematics = moved
    codes = {'jump': 'IK_BRANCH_CHANGE', 'fk': 'IK_FK_MISMATCH', 'joints': 'JOINT_LIMIT',
             'cancel': 'JOB_CANCELED', 'load': 'TOOL_LOAD_MISMATCH', 'bad_tcp': 'INVALID_TCP_LIMIT_FEEDBACK',
             'bad_joint': 'INVALID_JOINT_LIMIT_FEEDBACK',
             'firmware': 'SEEDED_IK_UNSUPPORTED', 'drift': 'CONTROLLER_PREVIEW_POSITION_CHANGED'}
    with pytest.raises(ArmError, match=codes[cause]):
        arm.preview_cartesian_chain(steps)
    sdk.set_position.assert_not_called()


def test_live_segment_keeps_tcp_veto(chain):
    arm, steps = chain
    arm.initialized = True
    with pytest.raises(ArmError, match='TCP_LIMIT'):
        arm.move_pose(steps[-1][1], .01)
    arm.sdk.set_position.assert_not_called()


def test_loaded_leg_rechecks_hold_after_live_ik_before_motion(chain):
    arm, steps = chain
    arm.initialized = arm.carrying = True
    arm.sdk.tcp_load = [arm.config.robot.loaded.mass_kg, list(arm.config.robot.loaded.center_of_gravity_mm)]

    def lost_hold():
        assert arm.sdk.get_inverse_kinematics.called
        raise ArmError("GRIPPER_ACTIVE_HOLD_UNCONFIRMED")

    with pytest.raises(ArmError, match="GRIPPER_ACTIVE_HOLD_UNCONFIRMED"):
        arm.move_pose(steps[0][1], .01, monitor=lost_hold)
    arm.sdk.set_position.assert_not_called()


def test_status_distinguishes_ready_from_load_match(chain, tmp_path, monkeypatch):
    arm, _ = chain
    arm.sdk.tcp_load = [9., [0., 0., 0.]]
    monkeypatch.setattr(id1_task, 'controller_lock', lambda ip: nullcontext())
    monkeypatch.setattr(XArm, 'connect', lambda cfg: arm)
    arm.sdk.disconnect = Mock()
    assert not id1_task.check_controller(arm.config, tmp_path)
    status = json.loads((tmp_path/'controller_status.json').read_text())
    assert status['controller_ready'] and status['error_code'] == 'TOOL_LOAD_MISMATCH'
    assert not arm.sdk.commands


def test_controller_rejection_survives_valid_ik(chain):
    arm, steps = chain
    arm.sdk.only_check_result = 21
    arm.sdk.set_position.side_effect = [0, 1]
    with pytest.raises(ArmError, match='CONTROLLER_PREVIEW_REJECTED') as exc:
        arm.preview_cartesian_chain(steps)
    assert exc.value.step_index == 1
    assert [c.kwargs['only_check_type'] for c in arm.sdk.set_position.call_args_list] == [1, 3]
    assert not arm.activated and not arm.sdk.commands


def test_live_reseeds_from_actual_after_preview(chain):
    arm, steps = chain
    arm.preview_cartesian_chain(steps)
    arm.sdk.get_inverse_kinematics.reset_mock()
    arm.sdk.set_position.reset_mock()
    arm.sdk.j7 = .6
    arm.initialized = True
    # IK still returns the old branch. A measured restart must catch the jump.
    with pytest.raises(ArmError, match='IK_BRANCH_CHANGE'):
        arm.move_pose(steps[0][1], .01)
    assert arm.sdk.get_inverse_kinematics.call_args.kwargs['ref_angles'][-1] == .6
    arm.sdk.set_position.assert_not_called()


@pytest.mark.parametrize("second", [0, 22, 23, 25, 255])
def test_post_trial_retry_preserves_non_speed_failure(chain, second):
    from arm.pick_place import PickPlace

    arm, steps = chain
    events = []
    arm.emit = events.append
    flow = PickPlace(arm.config, arm, None, events.append, lambda: False)
    replies = iter([(1, 24), (0, 0), (1, second)])

    def check(*pose, **options):
        assert options['only_check_type'] in (1, 2, 3)
        code, arm.sdk.only_check_result = next(replies)
        return code

    arm.sdk.set_position.side_effect = check
    route = [('lift', steps[0][1], .03, .03), ('transfer', steps[1][1], .04, .03)]
    with pytest.raises(ArmError, match='SDK_ERROR') as failure:
        flow._preview_refined_chain(route)
    assert failure.value.vendor_code == 1
    assert not arm.activated and not arm.sdk.commands
    assert [call.kwargs['speed'] for call in arm.sdk.set_position.call_args_list] == pytest.approx([30., 20., 40.])
    rows = [event for event in events if event['event'] == 'controller_preview_failed']
    assert [event['check_result'] for event in rows] == [24, second]
    assert rows[-1]['segment'] == 'transfer' and rows[-1]['only_check_type'] == 2
    assert failure.value.preview_failure['check_result'] == second
    assert len(rows[0]['start_joints_deg']) == 7
    assert rows[0]['start_tcp_mm_rad'] == pytest.approx(arm.sdk.pose)
    assert 0. < rows[0]['ik_peak_step_deg'] <= np.rad2deg(arm.config.motion.path_step_m) + 1e-9
    assert 'start_joints_deg' not in rows[1]
    assert 'transfer' in str(failure.value)


@pytest.mark.parametrize('name', ['grasp_clearance', 'lift'])
@pytest.mark.parametrize('rejection', ['first', 'also_later', 'non_speed'])
def test_slow_retry_bounds_pick_legs_and_keeps_live_path(chain, name, rejection):
    from arm.pick_place import PickPlace, pick_waypoints
    from scipy.spatial.transform import Rotation

    arm, _ = chain
    cfg = arm.config
    profiles = cfg.motion.pregrasp_profiles
    profile = profiles.conservative.model_copy(update={'split_long_moves': True})
    cfg = cfg.model_copy(update={'motion': cfg.motion.model_copy(update={
        'pregrasp_profile': 'conservative',
        'pregrasp_profiles': profiles.model_copy(update={'conservative': profile})})})
    flow = PickPlace(cfg, arm, None, lambda event: None)
    start, goal = np.eye(4), np.eye(4)
    start[:3, 3] = [-.048109238, -.397318146, .400001434]
    goal[:3, 3] = [-.047962948, -.39742604, .192270593]
    start[:3, :3] = Rotation.from_euler('xyz', [-3.141577, -.000041, -1.599313]).as_matrix()
    goal[:3, :3] = Rotation.from_euler('xyz', [-np.pi, 0, -1.599313]).as_matrix()
    if name == 'lift':
        start, goal = goal, start
    original = pick_waypoints(start, goal, profile)
    attempts = []

    def preview(steps):
        attempts.append(steps)
        if len(attempts) == 1 or (len(attempts) == 2 and rejection != 'first'):
            if len(attempts) == 2 and rejection == 'non_speed':
                raise ArmError('SDK_ERROR', 'check_result=255')
            error = ArmError('CONTROLLER_PREVIEW_REJECTED')
            error.check_result, error.step_index = 24, 0 if len(attempts) == 1 else 2
            raise error
        prior = start
        for stage, point, speed, acceleration in steps:
            assert stage == name and acceleration == .03
            assert np.linalg.norm(point[:3, 3] - prior[:3, 3]) / speed <= 4.
            prior = point

    arm.preview_cartesian_chain = preview
    nominal = .02 * (2/3)
    route = [(name, p, nominal, .03) for p in original]
    if rejection == 'non_speed':
        with pytest.raises(ArmError, match='255'):
            flow._preview_refined_chain(route, origin=start)
        assert len(attempts) == 2 and not flow._checked_vertical
        return
    flow._preview_refined_chain(route, origin=start)
    assert len(attempts[0]) == 4
    assert [step[2] for step in attempts[1]] == pytest.approx([nominal*2/3]*2 + [nominal]*3)
    if rejection == 'also_later':
        assert len(attempts) == 3
        assert [step[2] for step in attempts[2]] == pytest.approx([nominal*2/3]*6)
    else:
        assert len(attempts) == 2
    live = flow._vertical_legs(name, start, goal, nominal)
    np.testing.assert_allclose([p for p,v in live], [step[1] for step in attempts[-1]])
    assert [v for p,v in live] == pytest.approx([step[2] for step in attempts[-1]])
    np.testing.assert_allclose(live[-1][0], goal)
    with pytest.raises(ArmError):
        flow._vertical_legs(name, start, start, nominal)



def test_preview_failure_and_status_timeout_are_both_reported(chain):
    arm, steps = chain
    arm.sdk.only_check_result = 24
    arm.sdk.set_position.return_value = 9
    arm.read_settled_pose = Mock(side_effect=[arm.read_settled_pose(), ArmError('SDK_ERROR', 'get_state returned 3')])
    with pytest.raises(ArmError) as exc:
        arm.preview_cartesian_chain(steps)
    assert exc.value.code == 'SDK_ERROR'
    assert 'get_state returned 3' in str(exc.value) and 'set_position returned 9' in str(exc.value)
    assert exc.value.preview_failure['vendor_code'] == 9


@pytest.mark.parametrize('stage,cap', [('grasp_clearance', 80/9), ('lift', 10.)])
@pytest.mark.parametrize('rejection', [None, 0, 1])
def test_measured_pick_entry_uses_known_rate_without_rechecking_full_chain(chain, stage, cap, rejection):
    from arm.pick_place import PickPlace, pick_waypoints

    arm, _ = chain
    cfg = arm.config
    profiles = cfg.motion.pregrasp_profiles
    profile = profiles.conservative.model_copy(update={
        'split_long_moves': True, 'grasp_entry_mm_s': 80/9, 'lift_entry_mm_s': 10.})
    cfg = cfg.model_copy(update={'motion': cfg.motion.model_copy(update={
        'pregrasp_profile': 'conservative',
        'pregrasp_profiles': profiles.model_copy(update={'conservative': profile})})})
    flow = PickPlace(cfg, arm, None, lambda event: None)
    start = arm.read_tcp_pose()
    goal = start.copy()
    goal[2, 3] += .208 if stage == 'lift' else -.208
    attempts = []

    def preview(steps):
        attempts.append(steps)
        if rejection is not None and len(attempts) == 1:
            error = ArmError('CONTROLLER_PREVIEW_REJECTED')
            error.check_result, error.step_index = 24, rejection
            raise error

    arm.preview_cartesian_chain = preview
    route = [(stage, p, .02, .03) for p in pick_waypoints(start, goal, profile)]
    flow._preview_refined_chain(route, origin=start)
    assert len(attempts) == (1 if rejection is None else 2)
    assert [s[2] * 1000 for s in attempts[0]] == pytest.approx([cap, 20., 20., 20.])
    if rejection is not None:
        if rejection == 0:
            assert attempts[1][-1][2] == .02
        assert attempts[1][0][2] <= attempts[0][0][2]
        assert attempts[1][rejection][2] < attempts[0][rejection][2]
    live = flow._vertical_legs(stage, start, goal, .02)
    previous = start
    for (point, speed), (_, checked, rate, _) in zip(live, attempts[-1], strict=True):
        np.testing.assert_allclose(point, checked)
        assert speed == rate
        assert np.linalg.norm(previous[:3, 3] - point[:3, 3]) <= 4 * speed + 1e-12
        previous = point
    np.testing.assert_allclose(previous, goal)


def test_observation_unreachable_goal_does_not_sample_all_detours(chain):
    from arm.pick_place import PickPlace

    arm, steps = chain
    flow = PickPlace(arm.config, arm, None, lambda event: None)
    start = arm.read_tcp_pose()
    flow._observation_paths = lambda *args: [[start, steps[0][1], steps[-1][1]]]
    with pytest.raises(ArmError, match='TCP_LIMIT'):
        flow._plan_observation(start, [0., 0.], {})
    arm.sdk.get_inverse_kinematics.assert_not_called()
    arm.sdk.set_position.assert_not_called()


def test_measured_batch_uses_firmware_virtual_state_and_live_tcp_veto(chain):
    arm, steps = chain
    arm.diagnose_remote_tcp = False
    tcp = arm.sdk.is_tcp_limit = Mock(side_effect=arm.sdk.is_tcp_limit)
    report = arm.preview_cartesian_chain(steps)
    assert max(call.args[0][2] for call in tcp.call_args_list) <= arm.sdk.pose[2]+21
    assert arm.sdk.get_forward_kinematics.call_count >= sum(row['samples'] for row in report)
    assert [call.kwargs['only_check_type'] for call in arm.sdk.set_position.call_args_list] == [1,3,2]
    arm.initialized = True
    with pytest.raises(ArmError,match='TCP_LIMIT'):
        arm.move_pose(steps[-1][1], .01)
    assert arm.sdk.set_position.call_count == 3


@pytest.mark.parametrize("fault", [None, "start", "preview", "later"])
def test_cross_table_observation_checks_future_from_virtual_posture(chain, fault):
    from arm.pick_place import PickPlace
    arm, steps = chain
    arm.diagnose_remote_tcp = False
    start = arm.read_tcp_pose()
    path = [start, *[s[1] for s in steps]]
    flow = PickPlace(arm.config, arm, None, lambda e: None, planned_observation_yaw=0.)
    flow._observation_paths = lambda *args: [path]
    if fault == 'start':
        arm.sdk.is_tcp_limit = lambda *a, **kw: (0, True)
    if fault == 'preview':
        arm.sdk.only_check_result = 255
        arm.sdk.set_position.return_value = 1
    if fault in ('start', 'preview'):
        with pytest.raises(ArmError, match='TCP_LIMIT' if fault == 'start' else '255'):
            flow._plan_observation(start, start[:2,3], {})
        assert arm.sdk.set_position.call_count == (0 if fault == 'start' else 1)
    else:
        checked = flow._plan_observation(start, start[:2,3], {})
        np.testing.assert_allclose(checked, path)
        assert [c.kwargs['only_check_type'] for c in arm.sdk.set_position.call_args_list] == [1,3,2]
        if fault == 'later':
            arm.initialized = True
            with pytest.raises(ArmError, match='TCP_LIMIT'):
                arm.move_pose(path[-1], .005)
            assert arm.sdk.set_position.call_count == 3
    assert not arm.activated and not arm.gripper_activated


@pytest.mark.parametrize('reject_count', [3, 4])
def test_repeated_entry_retry_is_bounded_and_keeps_other_legs(chain, reject_count):
    from arm.pick_place import PickPlace, pick_waypoints
    arm, _ = chain
    cfg = arm.config
    profiles = cfg.motion.pregrasp_profiles
    profile = profiles.conservative.model_copy(update={'split_long_moves': True})
    cfg = cfg.model_copy(update={'motion': cfg.motion.model_copy(update={
        'pregrasp_profile': 'conservative',
        'pregrasp_profiles': profiles.model_copy(update={'conservative': profile})})})
    flow = PickPlace(cfg, arm, None, lambda event: None)
    start = arm.read_tcp_pose()
    goal = start.copy()
    goal[2,3] += .208
    error = ArmError('CONTROLLER_PREVIEW_REJECTED')
    error.step_index, error.check_result = 0, 24
    arm.preview_cartesian_chain = Mock(side_effect=[error] * reject_count + [[]])
    route = [('lift', p, .02, .03) for p in pick_waypoints(start, goal, profile)]
    if reject_count == 4:
        with pytest.raises(ArmError, match='CONTROLLER_PREVIEW_REJECTED'):
            flow._preview_refined_chain(route, origin=start)
        assert not flow._checked_vertical
    else:
        flow._preview_refined_chain(route, origin=start)
        actual = flow._vertical_legs('lift', start, goal, .02)
        assert actual[-1][1] == .02
        assert actual[0][1] == pytest.approx(.02*(2/3)**3)
    assert arm.preview_cartesian_chain.call_count == 4


@pytest.mark.parametrize('reachable', [True, False])
def test_measured_pregrasp_reuses_continuous_ik_and_stops_on_actual_rejection(chain, reachable):
    """Reproduce the ID01 horizontal stroke after the wrist camera correction."""
    from arm.pregrasp import select_target
    from arm.geometry import marker_pose
    from types import SimpleNamespace
    arm, _ = chain
    arm.initialized = True
    arm.sdk.pose = [293.068268, -409.714172, 399.999878, -np.pi, 0., -1.40279]
    arm.sdk.is_tcp_limit = lambda *args, **kwargs: (0, False)
    start = arm.read_tcp_pose()
    ref = arm.read_joint_angles().copy()
    poses = {}

    def solve(pose, **kwargs):
        if 'ref_angles' not in kwargs and pose[0] < 336.65:
            return 0, ref.tolist()
        if 'ref_angles' not in kwargs or (not reachable and pose[0] >= 336.65):
            return 10, []
        np.testing.assert_allclose(kwargs['ref_angles'], ref)
        ref[0] += .01
        poses[ref[0]] = pose
        return 0, ref.tolist()

    arm.sdk.get_inverse_kinematics = Mock(side_effect=solve)
    arm.sdk.get_forward_kinematics = Mock(side_effect=lambda q, **kw: (0, poses[q[0]]))
    cfg = arm.config.model_copy(update={'grasp': arm.config.grasp.model_copy(
        update={'marker_to_pinch_mm': (0., 0., -40.)})})
    obs = SimpleNamespace(pose=marker_pose([.336652, -.479399, .208], 1.49556))
    if reachable:
        horizontal, _ = select_target(arm, cfg, obs, (start, 0.))
        np.testing.assert_allclose(horizontal[:2, 3], [.336652, -.479399])
        assert len(poses) > 1
        assert len(poses) == arm.sdk.get_forward_kinematics.call_count
    else:
        with pytest.raises(ArmError) as failure:
            select_target(arm, cfg, obs, (start, 0.))
        assert failure.value.vendor_code == 10
        assert failure.value.failed_pose_xyz_mm == pytest.approx([336.652, -479.399, 400.])
        assert len(poses) > 1
    arm.sdk.set_position.assert_not_called()


@pytest.mark.parametrize("fault", ["remote", "live", "first", "firmware"])
def test_c02_segmented_descent_checks_low_samples_from_clearance(fault):
    """ID04: the Z158.114 sample is on the final approach, not the first leg."""
    from types import SimpleNamespace
    from arm.geometry import marker_pose
    from arm.pick_place import PickPlace
    from arm.xarm import sdk_pose

    base = offline_config()
    profiles = base.motion.pregrasp_profiles
    profile = profiles.conservative.model_copy(update={
        "split_long_moves": True, "grasp_clearance_mm_s": 20., "lift_mm_s": 20.})
    cfg = base.model_copy(update={
        "placement": base.placement.model_copy(update={"z_offset_mm": 0.}),
        "motion": base.motion.model_copy(update={
            "pregrasp_profiles": profiles.model_copy(update={"conservative": profile}),
            "pregrasp_profile": "conservative", "pregrasp_clearance_mm": 40.,
            "clearance_transit_mm_s": 20., "combine_transfer_motion": True})})
    arm, _ = replay(cfg)
    arm.initialized = arm.supervised = True
    arm.chain_canceled = lambda: False
    arm.diagnose_remote_tcp = False
    sdk = arm.sdk
    sdk.version_number = (2, 8, 2)
    sdk.pose = [154.49942, 224.42601, 400.000153, 3.141484, -.000127, -.005054]
    target = arm.read_tcp_pose()
    target[:3, 3] = [.155174647, .224358066, .149224707]
    obs = SimpleNamespace(pose=marker_pose([.155174647, .224358066, .189224707], np.pi-.005054))
    poses, checks, previews = {}, [], []

    def solve(pose, **kwargs):
        assert "ref_angles" in kwargs
        key = len(poses)+1
        poses[key] = pose
        return 0, [key*1e-6]+[0.]*6

    def limit(pose, **kwargs):
        low = abs(pose[2]-158.114) < .001
        if low:
            checks.append(sdk.pose[2])
        return 0, bool((low and (sdk.pose[2] > 399. or fault == "live"))
                       or (fault == "first" and pose[2] < 395.))

    move = sdk.set_position

    def send(*pose, **kwargs):
        if kwargs.get("only_check_type"):
            previews.append(pose)
            if fault == "firmware" and pose[2] < 150.:
                sdk.only_check_result = 255
                return 1
            return 0
        assert previews and previews[-1][2] > 150.
        return move(*pose, **kwargs)

    sdk.is_tcp_limit, sdk.set_position = limit, send
    sdk.get_inverse_kinematics = solve
    sdk.get_forward_kinematics = lambda q, **kw: (0, poses[round(q[0]*1e6)])
    flow = PickPlace(cfg, arm, None, lambda e: None, planned_observation_yaw=0.,
                     confirm_motion=lambda *args: True)
    flow._pregrasp = lambda **kw: (obs, target)
    flow._grip = Mock(side_effect=RuntimeError("at close"))
    if fault == "remote":
        with pytest.raises(RuntimeError, match="at close"):
            flow._pick(preflight_placement=True)
        np.testing.assert_allclose(sdk.pose, sdk_pose(target))
        assert checks and max(checks) < 190.
    else:
        code = "SDK_ERROR" if fault == "firmware" else "TCP_LIMIT"
        with pytest.raises(ArmError) as rejected:
            flow._pick(preflight_placement=True)
        assert rejected.value.code == code
        flow._grip.assert_not_called()
        if fault == "live":
            assert sdk.pose[2] == pytest.approx(189.224707)
        else:
            assert not sdk.commands


def test_c02_dispatch_preserves_checked_detour_on_fresh_scan():
    from arm.pick_place import PickPlace
    base = offline_config()
    cfg = base.model_copy(update={
        'vision': base.vision.model_copy(update={'marker_id': 4}),
        'motion': base.motion.model_copy(update={'adaptive_observation': True,
            'combine_observation_motion': True, 'combine_transfer_motion': True}),
        'placement': base.placement.model_copy(update={'z_offset_mm': 0.})})
    arm, _ = replay(cfg)
    start = arm.read_tcp_pose()
    start[:3, 3] = [-.267095, -.197186, .400523]
    obs = {4: dict(xy_mm=[159.742, 216.894], base_z_mm=199., yaw_deg=179.53)}
    arm.check_path = Mock()

    def only_x_first(steps):
        travel = [p for label, p, *_ in steps if label == 'ID 04 observation']
        if not any(p[0, 3] > .04 and abs(p[1, 3]-start[1, 3]) < 1e-7 for p in travel):
            error = ArmError('CONTROLLER_PREVIEW_REJECTED', 'observation_move: JOINT_LIMIT')
            error.step_index = 0
            raise error
        return []

    arm.preview_cartesian_chain = only_x_first
    report, selections = id1_task.check_batch_routes(arm, start, [cfg], obs, lambda: False, park=True)
    expected = [start]+[row['tcp_m'] for row in report['parts'][0]['steps'] if row['stage']=='observation']
    yaw, flip, _, *styles = selections[4]
    options = {'planned_observation_style': styles[0]} if styles else {}
    flow = PickPlace(cfg, arm, None, lambda e: None, planned_observation_yaw=yaw,
                     planned_grasp_flip=flip, **options)
    actual = flow._plan_observation(start, [.159744, .216903], {})
    np.testing.assert_allclose(actual, expected, atol=2e-5)
    # A changed start can make the planned corner invalid. Never default to a diagonal.
    with pytest.raises(ArmError, match='OBSERVATION_ROUTE_CHANGED'):
        flow._plan_observation(actual[-1], [.159744, .216903], {})


@pytest.mark.parametrize('fault', [None,'joint','fk','jump','wrong_axis','raw_turn'])
def test_principal_ik_representation_from_c02_measurements(chain,fault):
    arm, steps = chain
    arm.diagnose_remote_tcp = False
    sdk = arm.sdk
    initial = np.deg2rad([-222.90,-31.4862,70.8986,93.7093,29.0628,102.771,182.0854])
    sdk.get_servo_angle = lambda **kw: (0, initial.tolist())
    previous = initial.copy()
    poses = {}

    def solve(pose, **kw):
        nonlocal previous
        np.testing.assert_allclose(kw['ref_angles'],previous,atol=1e-8)
        candidate = previous.copy()
        candidate[0] += .0007
        candidate[1] += .001
        candidate[-1] -= .0061
        poses[candidate[1]] = pose
        q = (candidate+np.pi)%(2*np.pi)-np.pi
        if fault == 'jump':
            q[6] -= .25
        if fault == 'wrong_axis':
            q[2] -= 2*np.pi
        if fault == 'raw_turn':
            q[0] += 2*np.pi
        # A discontinuous solution cannot become the midpoint's IK seed.
        if not fault:
            previous = candidate
        return 0,q.tolist()

    def fk(q,**kw):
        pose = list(poses[min(poses,key=lambda k:abs(k-q[1]))])
        if fault=='fk' and q[0] < -np.pi:
            pose[0]+=12
        return 0,pose

    sdk.get_inverse_kinematics = solve
    sdk.get_forward_kinematics = fk
    sdk.is_joint_limit = lambda q,**kw:(0,bool(fault=='joint' and q[0]<-np.pi and q[1]>initial[1]))
    if fault:
        with pytest.raises(ArmError,match={'joint':'JOINT_LIMIT','fk':'IK_FK_MISMATCH'}.get(fault,'IK_BRANCH_CHANGE')):
            arm.preview_cartesian_chain(steps)
        sdk.set_position.assert_not_called()
    else:
        report = arm.preview_cartesian_chain(steps)
        assert all(r['peak_joint_step_rad'] < .007 for r in report)
        assert report[0]['end_joints_deg'][0] < -180
        assert report[0]['end_joints_deg'][6] > 180
        assert [c.kwargs['only_check_type'] for c in sdk.set_position.call_args_list] == [1,3,2]
        assert not sdk.commands
