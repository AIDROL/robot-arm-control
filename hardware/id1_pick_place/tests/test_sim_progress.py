"""Recreate the 25 Dec ID21 empty approach with a time-aware, disconnected SDK."""
import json
from unittest.mock import Mock

import numpy as np
import pytest

from arm.config import Config
from arm.geometry import ArmError
from arm.xarm import XArm, sdk_pose
from mzi_sim_replay import LOGS
from test_full_bench_cycle import connection
from test_sim_dispatch import model_controller


@pytest.fixture
def timed_approach(monkeypatch):
    monkeypatch.setattr(XArm, 'connect', lambda *a, **kw: pytest.fail('hardware connection'))
    run = LOGS/'20261225T081337443782Z-run/arm/20261225T081337Z-892f6224f0'
    cfg = Config.model_validate_json((run/'config.json').read_text())
    cfg = cfg.model_copy(update={'motion':cfg.motion.model_copy(update={
        'observation_reference_z_mm':192.27,'observation_rpy_deg':(180.,0.,0.)})})
    rows = list(map(json.loads,(run/'events.jsonl').read_text().splitlines()))
    failure = rows[-1]
    assert failure['error_code'] == 'MOTION_NOT_SETTLED'
    start = np.array(rows[4]['planned_tcp_m'][0])
    q0 = np.array(rows[3]['measured_start_joints_rad'])
    arm, _ = connection(cfg, sdk_pose(start))
    # The recorded 59-command timeout used the original XML in both roles.
    from arm.sim_joint import SimJointPlanner
    monkeypatch.setattr("test_sim_dispatch.SimJointPlanner", lambda: SimJointPlanner(calibrated=False))
    monkeypatch.setattr("arm.sim_dispatch.SimJointPlanner", lambda: SimJointPlanner(calibrated=False))
    sdk = model_controller(arm, start, q0)
    arm.initialized = arm.gripper_initialized = sdk.gripper_enabled = True
    events = []
    arm.emit = events.append
    monkeypatch.setattr('arm.joint_trace.CURRENT',Mock(get=lambda:Mock()))
    original = sdk.set_servo_angle
    rejected = []
    pending = []
    sdk.max_pending = 0
    clock = arm.clock
    def move(**kw):
        if not rejected:
            assert kw['only_check_type'] == 1
            rejected.append(kw)
            sdk.only_check_result = 24
            return 1
        sdk.only_check_result = 0
        before = sdk.q.copy()
        result = original(**kw)
        if 'only_check_type' not in kw:
            # Model each firmware chord with an independent ramp, even when
            # radius=0. Keep the accepted targets separate from measured q.
            origin = pending[-1][3] if pending else before
            t = pending[-1][1] if pending else clock()
            delta = np.max(abs(sdk.q-origin))
            v, a = kw['speed'], kw['mvacc']
            duration = max(delta/v+v/a if delta>v*v/a else 2*np.sqrt(delta/a), .01)
            pending.append((t,t+duration,origin,sdk.q.copy()))
            sdk.max_pending = max(sdk.max_pending,len(pending))
            sdk.q, sdk.pose = before, sdk.get_forward_kinematics(before)[1]
        return result
    def queue():
        while pending and clock() >= pending[0][1]:
            sdk.q = pending.pop(0)[3]
        if pending:
            t, end, origin, goal = pending[0]
            sdk.q = origin + (goal-origin)*((clock()-t)/(end-t))
        sdk.pose = sdk.get_forward_kinematics(sdk.q)[1]
        # The controller accepted 21 writes before it reported queue=3.
        return 0, max(0,len(pending)-18) if len(sdk.live)<len(sdk.previews) else len(pending)
    sdk.set_servo_angle = move
    sdk.get_cmdnum = queue
    advance = arm.pause
    def tick(seconds):
        advance(max(seconds,.1))
        queue()
    arm.pause = tick
    def run(deadline=None):
        return arm.move_pose(np.array(failure['target_tcp_m']), failure['speed_m_s'],
            deadline=deadline,
            acceleration=failure['acceleration_m_s2'],via=tuple(map(np.array,failure['through_tcp_m'])),
            expected_start=start,monitor=lambda:None)
    return arm,sdk,events,run


def test_id21_slow_progress(timed_approach):
    arm,sdk,events,run = timed_approach
    run()
    assert len(sdk.live) == len(sdk.previews)
    assert len([e for e in events if e['event']=='sim_preview_speed_retry']) == 1
    assert sdk.max_pending <= 3
    review, = [e for e in events if e['event']=='sim_joint_review']
    assert review['command_time_s'] < 70.
    assert len(sdk.live) < 50
    assert max(p['speed'] for p in sdk.live) <= np.deg2rad(45)
    assert max(p['mvacc'] for p in sdk.live) <= .5
    assert review['max_chord_error_mm'] <= .60


@pytest.mark.parametrize('model_mismatch',[False,True])
def test_original_59_command_budget(timed_approach,monkeypatch,model_mismatch):
    # Recorded commands already include the retry scale. Recreate the first
    # rejection and retry with those exact values, even if compilation changes.
    from arm.sim_dispatch import Point
    arm,sdk,events,run = timed_approach
    path = LOGS/'20261225T081254882514Z-mzi-six-direct/stroke-0003.npz'
    with np.load(path) as old:
        target = old['reference_m'][-1]
        points = tuple(Point(tuple(q),2*v,2*a,r,0.) for q,v,a,r in zip(
            old['commands_rad'],old['speed'],old['acc'],old['radius']))
    monkeypatch.setattr('arm.sim_dispatch.compile_stroke',lambda *a,**kw:points)
    # The run was interrupted. There is no terminal measurement. Exercise
    # both a synthetic arrival and the uncorrected model FK (1.96 mm off).
    fk = sdk.get_forward_kinematics
    def feedback(q,**kw):
        if not model_mismatch and np.array_equal(q,points[-1].angles):
            return 0,sdk_pose(target)
        return fk(q,**kw)
    sdk.get_forward_kinematics = feedback
    if model_mismatch:
        with pytest.raises(ArmError,match='SIM_GOAL_NOT_SETTLED'):
            run()
    else:
        run()
    review, = [e for e in events if e['event']=='sim_joint_review']
    assert review['command_time_s'] == pytest.approx(100.64049, abs=.01)
    assert 100.64 < review['timeout_s'] < 150.
    assert len(sdk.live) == 59 and sdk.max_pending <= 3


def test_stuck_even_if_queue_reports_empty(timed_approach):
    arm,sdk,events,run = timed_approach
    frozen = sdk.q.copy()
    sdk.get_servo_angle = lambda **kw:(0,frozen.tolist())
    sdk.get_cmdnum = lambda:(0,0)
    start = arm.clock()
    with pytest.raises(ArmError,match='SIM_MOTION_STALLED'):
        run()
    assert arm.clock()-start < 6 and len(sdk.live)<=3


def test_external_deadline_not_extended(timed_approach):
    arm,sdk,events,run = timed_approach
    deadline = arm.clock()+1.
    with pytest.raises(ArmError,match='ALIGNMENT_TIMEOUT'):
        run(deadline)
    assert arm.clock() < deadline + .2


def test_measured_crossings_fit_independent_ramps():
    from arm.sim_dispatch import Point, command_durations
    folder = LOGS/'20261225T081254882514Z-mzi-six-direct'
    with np.load(folder/'stroke-0003.npz') as stroke:
        points = tuple(Point(tuple(q),v,a,r,0.) for q,v,a,r in zip(
            stroke['commands_rad'],stroke['speed'],stroke['acc'],stroke['radius']))
        predicted = np.cumsum(command_durations(stroke['q_rad'][0],points))
    events = [e for e in map(json.loads,(folder/'feedback.jsonl').read_text().splitlines())
              if e['segment']==3]
    origin = next(e['t'] for e in events if e['event']=='request')
    reports = [e for e in events if e['event']=='report']
    q = np.array([e['q'] for e in reports])
    t = np.array([e['t']-origin for e in reports])
    measured = np.array([t[np.linalg.norm(q-p.angles,axis=1).argmin()] for p in points[:35]])
    assert np.sqrt(np.mean((measured-predicted[:35])**2)) < .1
    assert predicted[34] < 61.06 < predicted[35]
