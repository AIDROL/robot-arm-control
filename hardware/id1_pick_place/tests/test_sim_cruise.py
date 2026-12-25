"""Replay the measured ID21 high-plane start. All SDK calls are synthetic."""
import json

import numpy as np
import pytest

from arm.geometry import ArmError
from arm.xarm import XArm, preview_mode, sdk_pose
import mzi_sim_replay as history
import mzi_six as six
import test_full_bench_cycle as five
from test_sim_dispatch import model_controller


@pytest.fixture
def case(monkeypatch):
    monkeypatch.setattr(XArm, 'connect', lambda *a, **kw: pytest.fail('hardware connection'))
    path = history.LOGS/'20261222T084955035733Z-run/arm/20261222T084955Z-8732811a73/events.jsonl'
    rows = [json.loads(r) for r in path.read_text().splitlines()]
    end, fail = [r for r in rows if r['stage']=='observation_move' and r['event']=='ended']
    assert 'waypoint=0, only_check_result=24' in fail['error']
    start, q = np.array(end['actual_tcp_m']), np.array(end['actual_joints_rad'])
    scan = json.loads((history.LOGS/'20261222T084850332320Z-snapshot/overhead.json').read_text())
    cfg = history.flows_for(six.read(six.PROBLEM), {21:scan['21']})[21].config
    motion = cfg.motion.model_copy(update=dict(mzi_cruise=True,
        observation_reference_z_mm=scan['21']['base_z_mm'], observation_rpy_deg=(180.,0.,0.)))
    arm, _ = five.connection(cfg.model_copy(update={'motion':motion}), sdk_pose(start))
    sdk = model_controller(arm, start, q)
    arm.initialized = arm.gripper_initialized = sdk.gripper_enabled = True
    events = []
    arm.emit = events.append
    def run():
        return arm.move_pose(np.array(fail['target_tcp_m']),fail['speed_m_s'],
            acceleration=fail['acceleration_m_s2'],via=tuple(map(np.array,fail['through_tcp_m'])),
            expected_start=start,monitor=lambda: None)
    return arm, sdk, events, run


def test_id21_first_24_replans_before_any_write(case):
    arm, sdk, events, run = case
    original = sdk.set_servo_angle
    rejected = []
    def preview(**kw):
        if not rejected:
            assert kw['only_check_type']==1 and not sdk.live
            rejected.append(kw)
            sdk.only_check_result = 24
            return 1
        sdk.only_check_result = 0
        return original(**kw)
    sdk.set_servo_angle = preview
    run()
    assert len(sdk.previews) == len(sdk.live) > 2
    assert [i for i,_ in sdk.previews]==[preview_mode(i,len(sdk.live)) for i in range(len(sdk.live))]
    assert sdk.live[0]['angle']==rejected[0]['angle']
    # Rebuilding the original quintic entry from this log gives 0.015935 rad/s.
    assert rejected[0]['speed'] < .01593 and rejected[0]['radius'] == -1.
    assert sdk.live[0]['speed'] < rejected[0]['speed']
    assert sdk.live[0]['mvacc'] <= rejected[0]['mvacc']
    assert sdk.live[0]['radius']==-1.
    review, = [e for e in events if e['event']=='sim_joint_review']
    assert review['trajectory']['ramp_fraction'] > 0
    assert review['speed_scale'] == .5
    assert len([e for e in events if e['event']=='sim_preview_speed_retry'])==1


@pytest.mark.parametrize('scenario,expected', [
    ('twice','only_check_result=24'), ('warning','ROBOT_STATE_UNSAFE'),
    ('queue','ROBOT_NOT_IDLE'), ('cancel','JOB_CANCELED'),
    ('drift','CONTROLLER_PREVIEW_POSITION_CHANGED'), ('grip','GRIPPER_NOT_RELEASED'),
    ('late','waypoint=1'), ('other','only_check_result=21'), ('stale','only_check_result=24'),
    ('sdk','returned -7'), ('live','returned 1'), ('min_acc','SIM_CONTROLLER_RATE_RANGE'),
    ('holding','INVALID_SIM_DISPATCH'), ('legacy','only_check_result=24')])
def test_no_blind_retry(case, scenario, expected):
    arm, sdk, events, run = case
    original = sdk.set_servo_angle
    attempts = []
    if scenario == 'stale':
        sdk.only_check_result = 24
    if scenario == 'legacy':
        arm.config = arm.config.model_copy(update={'motion':arm.config.motion.model_copy(
            update={'mzi_cruise':False})})
    if scenario == 'min_acc':
        sdk.joint_acc_limit[0] = .02
    def reject(**kw):
        attempts.append(kw)
        if (scenario == 'late' and len(attempts)==1) or (scenario=='live' and 'only_check_type' in kw):
            return original(**kw)
        if scenario == 'warning':
            sdk.get_err_warn_code = lambda: (0,[0,14])
        if scenario == 'queue':
            sdk.get_cmdnum = lambda: (0,1)
        if scenario == 'cancel':
            arm.chain_canceled = lambda: True
        if scenario == 'drift':
            sdk.pose[0] += 2.
        if scenario == 'grip':
            sdk.grip = 47
        if scenario == 'holding':
            arm.carrying = True
        sdk.only_check_result = 21 if scenario == 'other' else 24
        return -7 if scenario == 'sdk' else 1
    sdk.set_servo_angle = reject
    with pytest.raises(ArmError, match=expected):
        run()
    assert not sdk.live
    assert len([kw for kw in attempts if 'only_check_type' not in kw]) == int(scenario=='live')
    assert sum(e['event']=='sim_preview_speed_retry' for e in events) == int(scenario=='twice')
    if scenario!='live':
        assert len(attempts) == (2 if scenario in ('twice','late') else 1)


def test_cruise_opt_in_scoped_to_sim_control(monkeypatch):
    import id1_task as bench
    calls = []
    def fake_direct(problem, **kw):
        calls.append((bench.SESSION_MZI_CRUISE.get(), kw))
        return 0
    monkeypatch.setattr(six,'direct',fake_direct)
    assert six.main(['direct','--cruise']) == 1
    assert not calls
    assert six.main(['direct','--sim-control','--cruise']) == 0
    assert calls == [(True, dict(sim_control=True, keep_placed=(), fast_z=False, fast_empty=False))]
    assert not bench.SESSION_MZI_CRUISE.get()
    assert six.main(['direct','--sim-control']) == 0
    assert not calls[-1][0]
