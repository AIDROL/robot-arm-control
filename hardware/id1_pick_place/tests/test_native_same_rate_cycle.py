"""Exercise type-1 rechecks with the 17:35 photo and simulated xArm, G2 and RGB-D."""
from copy import deepcopy
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import mzi_sim_replay as history
import mzi_six as six
import test_full_bench_cycle as bench
from arm.geometry import ArmError, wrap_yaw, yaw_of
from arm.photo_pose import require_photo
from arm.pick_place import PickPlace
from arm.xarm import sdk_pose
from arm.sim_joint import SimJointPlanner
from test_mzi_autoarm import controller, no_hardware, trace


def firmware_double(sdk,arm):
    """Independent explicit Euler integration, not the controller predictor.

    The older test double ends every MoveL at the PHOTO_Q-biased IK solution.
    Retain that double for legacy tests. Model the observed zero-centred drift
    on the 2.8.101 fixture only, including for the synthetic post-stop suffix.
    """
    # Firmware redundancy tracks nominal geometry. The reported TCP uses the
    # bench fit, independently enforcing the complete endpoint transform.
    model=SimJointPlanner(calibrated=False)
    bench_model=SimJointPlanner()
    issue=sdk.set_position
    def move(*args,**kw):
        if 'only_check_type' in kw:
            return issue(*args,**kw)
        start=arm.read_tcp_pose()
        q=sdk.q.copy()
        answer=issue(*args,**kw)
        goal=arm.read_tcp_pose()
        delta=goal[:3,3]-start[:3,3]
        length=np.linalg.norm(delta)
        turn=Rotation.from_matrix(goal[:3,:3]@start[:3,:3].T).as_rotvec()
        correction=model.fk(q)@np.linalg.inv(start)
        registration=bench_model.fk(q)@np.linalg.inv(start)
        acc=kw['mvacc']/1000.
        speed=min(kw['speed']/1000.,np.sqrt(length*acc))
        duration=length/speed+speed/acc
        steps=int(np.ceil(duration/.035))
        dt=duration/steps
        x=0.
        for i in range(steps):
            t=(i+.5)*dt
            x+=min(t*acc,speed,(duration-t)*acc)*dt
            f=1. if i==steps-1 else min(1.,x/length)
            pose=start.copy()
            pose[:3,3]+=f*delta
            pose[:3,:3]=Rotation.from_rotvec(turn*f).as_matrix()@start[:3,:3]
            jac=model._jacobian(model._forward(q)[0])
            bias=(np.eye(7)-np.linalg.pinv(jac)@jac)@(-.248*q)
            q=model._solve(q+dt*bias,correction@pose,0.,i)
        sdk.q=bench_model._solve(q,registration@goal,0.,steps)
        return answer
    sdk.set_position=move


@pytest.fixture
def id21(trace, monkeypatch):
    monkeypatch.setitem(history.PHOTO_RUNS, '1735', (
        '20261225T093336646271Z-mzi-autoarm',
        '20261225T093506617340Z-run/arm/20261225T093506Z-34e2e348ea'))
    problem = six.read(six.PROBLEM)
    scene, start, q, _ = history.inputs(problem, '1735')
    plan = json.loads((history.LOGS/'20261225T093423714487Z-batch-plan/plan.json').read_text())
    part, = plan['parts']
    assert part['marker_id'] == 21 and plan['clearance']['passed']
    cfg = history.flows_for(problem, scene, unified=True, native=True)[21].config
    row = scene[21]
    monkeypatch.setitem(bench.SCAN, 21, (*row['xy_mm'], row['base_z_mm'], row['yaw_deg']))
    motion = cfg.motion.model_copy(update=dict(observation_reference_z_mm=row['base_z_mm'],
                                                observation_rpy_deg=(180., 0., 0.)))
    assert motion.speed_mm_s == 40. and motion.max_joint_speed_rad_s == pytest.approx(np.deg2rad(10.))
    cfg = cfg.model_copy(update={'motion': motion})
    trace.native_scope, trace.marker = '21', 21
    arm, frames = bench.connection(cfg, sdk_pose(start))
    sdk = controller(arm, start, q)
    sdk.version_number = (2, 8, 101)
    firmware_double(sdk,arm)
    events = []
    arm.emit = events.append
    flow = PickPlace(cfg, arm, frames, events.append, confirm_motion=lambda *_: True,
                     auto_once=True, short_legs=True, staged_view=True,
                     planned_observation_yaw=np.deg2rad(part['observation_deg']),
                     planned_observation_style=part['observation_style'],
                     planned_grasp_flip=part['grasp_flipped'])
    return flow, sdk, events


def inject_vetoes(sdk, trace, *, stage=None, current_loss_at=None):
    """Pair checks by actual write count, including multiple consecutive park legs."""
    calls = []
    original_registers = sdk.set_rs485_data
    def no_current(*a, **kw):
        code, data = original_registers(*a, **kw)
        data[-1] = 0
        return code, data

    def wrap(method):
        original = getattr(sdk, method)
        def respond(*args, **kw):
            if 'only_check_type' in kw and (stage is None or stage == trace.phase):
                if not calls or calls[-1]['segment'] != len(sdk.moves):
                    calls.append(dict(segment=len(sdk.moves), stage=trace.phase, checks=[]))
                checks = calls[-1]['checks']
                checks.append(deepcopy((method, args, kw)))
                if len(checks) == current_loss_at:
                    sdk.set_rs485_data = no_current
                if len(checks) == 1 or (stage is not None and current_loss_at is None):
                    sdk.only_check_result = 24
                    return 1
                sdk.only_check_result = 0
            return original(*args, **kw)
        return respond
    sdk.set_position = wrap('set_position')
    sdk.set_servo_angle = wrap('set_servo_angle')
    return calls


def test_same_rate_every_stroke_once(id21, trace):
    flow, sdk, events = id21
    calls = inject_vetoes(sdk, trace)
    result = flow.pick_place()
    assert result['motion_completed'] and result['grasp_verified']
    assert flow.park_after_release()['park_completed']
    require_photo(flow.arm.read_tcp_pose(), flow.arm.read_joint_angles())
    assert not flow.arm.carrying and sdk.tcp_from_marker is None
    assert np.linalg.norm(sdk.marker_on_table[:2, 3] - flow.config.task.target_xy_m) < .004
    assert abs(np.degrees(wrap_yaw(yaw_of(sdk.marker_on_table) - flow.config.task.target_yaw_rad))) < 3.
    assert len(calls) == len(sdk.moves) == trace.segment == 14
    assert [c['stage'] for c in calls] == [m[1] for m in sdk.moves]
    assert {'observation_move', 'pregrasp_transfer', 'pregrasp_rotation', 'grasp_clearance',
            'grasp_approach', 'trial_lift_motion', 'lift', 'transfer', 'lower', 'release_height',
            'retreat', 'park'} <= {c['stage'] for c in calls}
    for call, (kind, phase, held, args, kw) in zip(calls, sdk.moves):
        method = 'set_position' if kind == 'MoveL' else 'set_servo_angle'
        assert call['checks'] == [(method, args, dict(kw, only_check_type=1))] * 2
        if held:
            assert kind == 'MoveL'
    assert sum(e['event'] == 'native_preview_same_rate_retry' for e in events) == len(calls)
    assert not any(e['event'] == 'native_preview_speed_retry' for e in events)
    grip = flow.config.gripper
    assert [c[1] for c in sdk.commands if c[0] == 'set_gripper_g2_position'] == [
        grip.open_mm, grip.close_mm, grip.open_mm]


@pytest.mark.parametrize('stage,loss_at', [
    ('trial_lift_motion', 1), ('release_height', 2), ('transfer', None), ('grasp_clearance', None)])
def test_unsafe_or_repeated_veto_stops_before_write(id21, trace, stage, loss_at):
    flow, sdk, _ = id21
    calls = inject_vetoes(sdk, trace, stage=stage, current_loss_at=loss_at)
    error = 'GRIPPER_ACTIVE_HOLD_UNCONFIRMED' if loss_at else 'only_check_result=24'
    with pytest.raises(ArmError, match=error):
        flow.pick_place()
    call, = calls
    assert call['segment'] == len(sdk.moves)
    assert len(call['checks']) == (loss_at or 2)
    assert call['checks'][0] == call['checks'][-1]
    assert call['checks'][0][2]['only_check_type'] == 1
    assert all(m[1] != stage for m in sdk.moves)
    grip = flow.config.gripper
    holding = stage != 'grasp_clearance'
    assert flow.arm.carrying == holding == (sdk.tcp_from_marker is not None)
    assert [c[1] for c in sdk.commands if c[0] == 'set_gripper_g2_position'] == [
        grip.open_mm, *([grip.close_mm] if holding else [])]


def test_lost_transfer_ack_after_recheck_never_reissues_or_opens(id21, trace):
    flow, sdk, _ = id21
    calls = inject_vetoes(sdk, trace)
    original = sdk.set_position
    def lose_ack(*args, **kw):
        code = original(*args, **kw)
        if trace.phase == 'transfer' and 'only_check_type' not in kw:
            # The fake controller has moved, but the client cannot know this.
            raise TimeoutError
        return code
    sdk.set_position = lose_ack
    with pytest.raises(ArmError, match='SDK_COMMUNICATION_ERROR'):
        flow.pick_place()
    assert [c['stage'] for c in calls].count('transfer') == 1
    assert len(calls[-1]['checks']) == 2
    assert [m[1] for m in sdk.moves].count('transfer') == 1
    assert sdk.moves[-1][1] == 'transfer' and flow.arm.carrying
    assert sdk.tcp_from_marker is not None
    grip = flow.config.gripper
    assert [c[1] for c in sdk.commands if c[0] == 'set_gripper_g2_position'] == [
        grip.open_mm, grip.close_mm]


def test_valid_hold_current_does_not_mask_slip_on_recheck(id21, trace):
    flow, sdk, _ = id21
    calls = inject_vetoes(sdk, trace, stage='lower')
    original = sdk.set_position
    def slip(*args, **kw):
        code = original(*args, **kw)
        if trace.phase == 'lower' and kw.get('only_check_type') == 1:
            # Opening still looks like a held object and both currents stay nonzero.
            sdk.grip += flow.config.gripper.tolerance_mm + 1.
        return code
    sdk.set_position = slip
    with pytest.raises(ArmError, match='GRIPPER_OPENING_CHANGED'):
        flow.pick_place()
    assert len(calls) == 1 and len(calls[0]['checks']) == 1
    assert sdk.moves[-1][1] == 'transfer'
    assert flow.arm.carrying and sdk.tcp_from_marker is not None
