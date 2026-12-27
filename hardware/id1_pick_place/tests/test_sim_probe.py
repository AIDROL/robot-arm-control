"""No devices. Real job export, nominal joint planning, clearance and scene gates."""
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

import mzi_sim_probe as probe
from arm.geometry import ArmError
from arm.m02 import park_pose
from arm.xarm import XArm


# 16:06 photos, with the separate 14:19 park joint reading as a model seed.
SCAN = {1: (-298.262061, -369.419498, 192.278888, 1.768419),
        2: (142.8213, -508.433842, 193.31588, -176.565845),
        4: (-167.706854, -524.865256, 189.33, .262663),
        5: (253.668589, -118.833611, 190.014, 3.315817),
        21: (287.452413, -347.217569, 192.27, 178.93486),
        22: (-10.051758, -508.862215, 190.301047, 2.560014)}
SEED = np.array([-.910426, -.283763, -.854033, 1.491028, -.219314, 1.675452, -.146159])


@pytest.fixture
def rig(tmp_path, monkeypatch):
    problem = probe.mzi.read_problem(probe.six.PROBLEM)
    data = yaml.safe_load((probe.bench.LOCAL/'hardware-tcp172.yaml').read_text())
    data['safety'].update(arm_motion_enabled=True, paths_verified=True)
    rows = {i: dict(marker_id=i, xy_mm=[x, y], base_z_mm=z, yaw_deg=a,
                    frames=[dict(xy_mm=[x, y], yaw_deg=a, exposure_us=e)
                            for e in problem['overhead']['exposures_us']])
            for i, (x, y, z, a) in SCAN.items()}
    r = SimpleNamespace(problem=problem, first=rows, fresh=deepcopy(rows), arms=[], moves=[], answer='START',
                        state=2, width=75., canceled=False, started=False, stop=Mock(return_value=True),
                        after_start=lambda: None, motion_failure=None, protection='original', init=Mock())
    monkeypatch.setattr(probe.sys, 'stdin', SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(probe, 'controller_lock', lambda ip: nullcontext())
    monkeypatch.setattr(probe, 'cancellation_signal', lambda: nullcontext(lambda: r.canceled))
    monkeypatch.setattr(probe.six, 'hardware_profile', lambda: yaml.safe_dump(data))
    monkeypatch.setattr(probe.six, 'evidence', lambda p: dict(id05_xy_differences_mm=[.2, .3]))
    monkeypatch.setattr(probe.bench, 'log_directory', lambda name: tmp_path)
    capture = Mock(side_effect=[r.first, r.fresh])
    monkeypatch.setattr(probe.bench, 'isolated_snapshot', capture)
    r.capture = capture
    def reply(prompt):
        if 'VERIFIED' in prompt:
            return 'VERIFIED'
        assert 'START' in prompt and not r.moves and not r.init.called
        assert all(a.authorize is None and a.disconnect.called for a in r.arms)
        r.after_start()
        r.started = r.answer == 'START'
        return r.answer
    monkeypatch.setattr('builtins.input', reply)
    monkeypatch.setattr(probe.bench, 'controller_snapshot', lambda a: dict(
        state=r.state, report_state=r.state, queued_commands=0, mode=0, faults=[0, 0]))

    def connect(cfg, authorize=None):
        if authorize is not None:
            assert r.started and capture.call_count == 2
        a = XArm(SimpleNamespace(), cfg, authorize=authorize)
        a.pose, a.joints = park_pose(), SEED.copy()
        a.disconnect = Mock()
        a._idle = a._check_configured_setup = a.check_workspace = a._joint_limits = Mock()
        a.read_settled_pose = lambda: (a.pose.copy(), None)
        a.read_joint_angles = lambda: a.joints.copy()
        a._check_direct_protection = lambda: r.protection
        a.gripper_status = lambda: dict(state='stopped', fault=0, position_mm=r.width)
        def unchanged(pose, q):
            if not np.allclose(pose, a.pose) or not np.allclose(q, a.joints):
                raise ArmError('CONTROLLER_PREVIEW_POSITION_CHANGED')
        a._check_start = unchanged
        def preview(steps, entry_count):
            assert authorize is None and len(steps) == entry_count
            assert all(s == 'observation_move' for s, *_ in steps)
            return [{'static_tcp_queried': True} for _ in steps]
        a.plan_direct_batch = preview
        def initialize():
            a._permission()
            assert a.gripper_authorize is None and a.direct_planning
            r.init()
            a.activated = a.initialized = True
        a.initialize_motion = initialize
        def move(goal, speed, *, acceleration, via, expected_start, monitor):
            assert r.started and a.initialized and a.direct_planning and not a.gripper_initialized
            assert a.continuous_paths and a.supervised and not a.diagnose_remote_tcp
            assert a.config.motion.mzi_sim_control and a.config.motion.mzi_pickup_margin
            assert 0 < speed <= .040 and 0 < acceleration <= .030
            assert all(abs(p[2, 3] - .400) < 1.e-9 for p in [*via, goal])
            np.testing.assert_allclose(a.pose, expected_start)
            a._permission()
            monitor()
            a.emit({'event': 'command', 'method': 'set_servo_angle'})
            r.moves.append(goal)
            if r.motion_failure:
                r.motion_failure(a)
            monitor()
            a.pose = goal.copy()
        a.move_pose = move
        a.stop = r.stop
        r.arms.append(a)
        return a
    monkeypatch.setattr(XArm, 'connect', connect)
    return r


def test_only_one_supervised_high_view_no_gripper_permission(rig, tmp_path):
    assert probe.observe(rig.problem) == 0
    assert rig.capture.call_count == 2 and rig.moves and rig.init.call_count == 1
    assert all(a.disconnect.called and a.gripper_authorize is None for a in rig.arms)
    assert not rig.stop.called
    result = probe.six.read(tmp_path/'result.json')
    assert result['status'] == 'settled'
    np.testing.assert_allclose(result['actual_tcp_m'], rig.moves[-1])
    assert probe.bench.SESSION_SIM_CONTROL.get() is None and probe.bench.SESSION_HARDWARE.get() is None


@pytest.mark.parametrize('cruise', [False, True])
def test_entry_runs_real_mode_zero_dispatch_against_synthetic_fk(rig, monkeypatch, cruise):
    """Exercise move_pose, protected _write and dispatch, without an xArm SDK."""
    connect, planner = XArm.connect, probe.SimJointPlanner()
    commands, previewed = [], []

    def controller(cfg, authorize=None):
        # First read-only connection has the base profile, before job export.
        assert cfg.motion.mzi_cruise is (cruise and bool(rig.arms))
        if authorize is not None:
            assert cfg.motion.mzi_sim_control and cfg.motion.mzi_cruise is cruise
        a = connect(cfg, authorize=authorize)
        if authorize is None:
            return a
        correction = a.pose @ np.linalg.inv(planner.fk(a.joints))
        a._forward_pose = lambda q: correction @ planner.fk(q)
        a.sdk.joint_speed_limit = [0., 1.]
        a.sdk.version_number = (2, 8, 2)
        a.sdk.joint_acc_limit = [0., 10.]
        a.sdk.only_check_result = 0
        a.read_tcp_pose = lambda: a.pose.copy()
        a.state = lambda **kw: 2
        a._continuous_chain = Mock(return_value=[])

        def call(method, *args, **kwargs):
            if method == 'get_cmdnum':
                return 0
            if method in ('motion_enable', 'set_mode', 'set_state'):
                assert rig.started and (args == (0,) or kwargs == {'enable': True})
                return
            assert method == 'set_servo_angle' and len(kwargs['angle']) == 7
            if 'only_check_type' in kwargs:
                kwargs.pop('only_check_type')
                previewed.append(kwargs)
                return
            commands.append(kwargs)
            a.joints = np.array(kwargs['angle'])
            a.pose = a._forward_pose(a.joints)

        def settled(*args, **kwargs):
            kwargs['monitor']()
            kwargs['path_monitor'](a.pose)
            return a.pose.copy(), a.joints.copy()

        a._call, a.wait_until_motion_complete = call, settled
        del a.initialize_motion, a.move_pose
        return a

    monkeypatch.setattr(XArm, 'connect', controller)
    assert probe.six.main(['sim-observe'] + (['--cruise'] if cruise else [])) == 0
    assert len(commands) > 1 and commands == previewed
    assert all(c['is_radian'] and not c['wait'] for c in commands)
    assert not rig.stop.called


@pytest.mark.parametrize('issue', ['no_start', 'not_ready', 'closed', 'moved', 'missing', 'cancel', 'protection'])
def test_no_write_if_either_review_fails(rig, issue):
    if issue == 'no_start':
        rig.answer = ''
    elif issue == 'not_ready':
        rig.state = 4
    elif issue == 'closed':
        rig.width = 58.
    elif issue == 'moved':
        rig.fresh[1]['xy_mm'][0] += 4.1
    elif issue == 'missing':
        rig.fresh.pop(5)
    elif issue == 'cancel':
        rig.after_start = lambda: setattr(rig, 'canceled', True)
    elif issue == 'protection':
        rig.after_start = lambda: setattr(rig, 'protection', 'changed')
    with pytest.raises((ArmError, ValueError)):
        probe.observe(rig.problem)
    assert not rig.moves and not rig.init.called and not rig.stop.called
    assert all(a.authorize is None and a.disconnect.called for a in rig.arms)


@pytest.mark.parametrize('issue', ['closed', 'cancel', 'cartesian', 'gripper'])
def test_active_failure_latches_stop_and_never_retries(rig, issue):
    def fail(a):
        if issue == 'closed':
            rig.width = 50.
        elif issue == 'cancel':
            rig.canceled = True
        else:
            a.emit(dict(event='command', method='set_position' if issue == 'cartesian' else 'set_gripper_enable'))
    rig.motion_failure = fail
    with pytest.raises(ArmError, match='GRIPPER_NOT_RELEASED|JOB_CANCELED|INVALID_OBSERVATION_COMMAND'):
        probe.observe(rig.problem)
    assert len(rig.moves) == 1 and rig.stop.call_count == 1
    assert all(a.disconnect.called for a in rig.arms)
