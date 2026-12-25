"""Offline tests of the startup write boundary."""
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest
import mzi_photo
from arm.geometry import ArmError


def fixture(state, warning, error=0, queued=0):
    trace = Mock(segment=0, phase='entry', locked=True, ip='fixture')
    arm = Mock(report_time=1., report=dict(state=state,cmdnum=queued,error_code=error,warn_code=warning))
    arm.config.robot_ip = trace.ip
    arm.config.gripper = SimpleNamespace(open_mm=75.,tolerance_mm=2.)
    arm.clock.return_value = 1.1
    arm.sdk = SimpleNamespace(axis=7, mode=0, is_simulation_robot=False, motor_enable_states=[1]*7)
    arm.read_joint_angles.return_value = np.zeros(7)
    arm.read_tcp_pose.return_value = np.eye(4)
    writes = []
    def call(method, *args):
        if method == 'get_state':
            return arm.report['state']
        if method == 'get_err_warn_code':
            return [error,arm.report['warn_code']]
        if method == 'get_cmdnum':
            return queued
        writes.append((method,args))
        if method == 'clean_warn':
            arm.report['warn_code'] = 0
        elif method == 'set_state':
            arm.report['state'] = 2
        else:
            pytest.fail(method)
    arm._call.side_effect = call
    return arm,trace,writes


@pytest.mark.parametrize('state,warning,expected', [
    (2,0,[]), (2,14,[('clean_warn',())]), (5,0,[('set_state',(0,))]),
    (5,14,[('clean_warn',()),('set_state',(0,))])])
def test_startup(monkeypatch,state,warning,expected):
    arm,trace,writes = fixture(state,warning)
    monkeypatch.setattr(mzi_photo,'_empty',lambda a: None)
    mzi_photo.prepare_standby(arm,trace)
    assert writes == expected and arm.report['state']==2
    assert arm.report['warn_code']==0


@pytest.mark.parametrize('args',[(4,0),(4,14),(3,0),(2,14,1),(2,14,0,1),(2,6),(1,0)])
def test_latched_startup(args):
    arm,trace,writes = fixture(*args)
    with pytest.raises(ArmError):
        mzi_photo.prepare_standby(arm,trace)
    assert not writes


def test_id01_fixed_tool_and_loaded_line():
    from pathlib import Path
    from arm.autoarm import compile_native
    from arm.config import Config
    from arm.sim_batch import plan_stroke
    from arm.sim_joint import SimJointPlanner
    from arm.posture import condition
    logs = Path(__file__).resolve().parents[1]/'logs'
    cfg = next(logs.glob('20261225T104742*run/arm/*/config.json'), None)
    if cfg is None:
        pytest.skip("ID01 history unavailable")
    motion = Config.model_validate_json(cfg.read_text()).motion
    model = SimJointPlanner()
    with np.load(next(logs.glob('20261225T104408*mzi-autoarm/stroke-0014.npz'))) as data:
        source = plan_stroke(model,data['q_rad'][0],data['reference_m'][0],data['reference_m'][-1],
                             motion,float(data['speed']),float(data['acc']))
    cmd = compile_native(model,source,motion,'pregrasp_transfer',timed_model=True)
    assert cmd.kind == 'MoveJ'
    assert condition(model,cmd.line.q_end) < condition(model,source.q_end)
    assert cmd.line.q_end[0] < source.q_end[0] - np.deg2rad(10.)
    np.testing.assert_allclose(model.fk(cmd.line.q_end),model.fk(source.q_end),atol=1.e-8)
    assert compile_native(model,source,motion,'transfer',timed_model=True,carrying=True).kind=='MoveL'
    assert compile_native(model,source,motion,'pregrasp_transfer',timed_model=True,carrying=True).kind=='MoveL'


def test_opening_unverified():
    arm,trace,writes = fixture(5,14)
    arm.gripper_status.return_value = dict(fault=0,state='stopped',position_mm=50.)
    with pytest.raises(ArmError):
        mzi_photo.prepare_standby(arm,trace)
    assert not writes


def test_opening_78_residual_after_manual_release():
    arm,trace,writes = fixture(5,0)
    arm.carrying = arm.gripper_activated = arm._gripper_command_pending = arm._at_contact = False
    arm.config.gripper = SimpleNamespace(open_mm=75.,tolerance_mm=2.)
    arm.gripper_status.return_value = dict(fault=0,state='stopped',position_mm=78.)
    with pytest.raises(ArmError,match=r'78.00 mm.*75±2 mm'):
        mzi_photo.prepare_standby(arm,trace)
    assert not writes
    assert trace.push.call_args.args[0]=='startup_gripper_rejected'
    for mm in (73.,75.,77.):
        arm.gripper_status.return_value['position_mm'] = mm
        mzi_photo._empty(arm)
