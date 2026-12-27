"""Exercise the real adapter with an offline controller or an isolated SDK codec."""
import json
from unittest.mock import Mock
import numpy as np
import pytest
from arm.geometry import ArmError
from arm.offline import replay
from arm.config import offline_config
import mzi_ik as ik


@pytest.fixture
def rig(monkeypatch):
    arm, _ = replay(offline_config())
    arm.supervised = True
    arm.authorize = arm.gripper_authorize = None
    arm.diagnose_remote_tcp = False
    arm.chain_canceled = lambda: False
    sdk = arm.sdk
    sdk.version_number = (2,8,2)
    sdk.self_collision_params = [1,9,[0.]*6]
    sdk.collision_sensitivity = 3
    arm.report_time = arm.clock()
    q = arm.read_joint_angles()
    start = arm.read_tcp_pose()
    arm.read_settled_pose = lambda:(start,arm.clock())
    arm.read_gripper_position = lambda: arm.config.gripper.open_mm
    monkeypatch.setattr(ik.bench, 'controller_snapshot', lambda _: dict(state=2,report_state=2,mode=0,
                                                                       queued_commands=0,faults=[0,0]))
    sdk.params = [[0.]*7, [1.]*7]
    def write(ref, coeff):
        sdk.params = [ref[:], coeff[:]]
        return 0
    sdk.set_xarm7_ik_redundancy = Mock(side_effect=write)
    sdk.get_xarm7_ik_redundancy = lambda:(0,sdk.params)
    sdk.get_inverse_kinematics = lambda *a, **kw:(0, q if sdk.params[1][6] == 2 else q+np.eye(7)[6]*.4)
    sdk.get_forward_kinematics = lambda *a,**kw:(0, sdk.pose)
    yield arm, dict(reason='IK_BRANCH_CHANGE', tcp_m=start.tolist(),seed_rad=q.tolist(),previous_rad=q.tolist())
    assert not sdk.commands and not arm.activated and not arm.gripper_activated


def compare(rig,tmp_path,yes=True):
    return ik.compare(*rig, 7, tmp_path/'pending', confirm=lambda *args:yes)


def test_redundancy_trial_and_restore(rig,tmp_path):
    arm,_ = rig
    result = compare(rig,tmp_path)
    assert result['improved'] and result['restored'] and result['trial']['result']=='continuous'
    assert arm.sdk.params == [[0.]*7,[1.]*7]
    assert arm.sdk.set_xarm7_ik_redundancy.call_count==2
    assert not (tmp_path/'pending').exists()


@pytest.mark.parametrize('case',['cancel','old','bad','pending','authorized','unrepeatable','custom'])
def test_unsafe_or_unnecessary_write_rejected(rig,tmp_path,case):
    arm,row = rig
    if case=='old':arm.sdk.version_number=(2,7,106)
    if case=='bad':arm.sdk.params[1][0]=float('nan')
    if case=='pending':(tmp_path/'pending').touch()
    if case=='authorized':arm.authorize=lambda:None
    if case=='unrepeatable':row['reason']='NO_SOLUTION'
    if case=='custom':arm.sdk.params[0][0]=.33
    if case in ('custom','unrepeatable'):
        assert 'skipped' in compare(rig,tmp_path)
    else:
        with pytest.raises((ValueError,ArmError)):
            compare(rig,tmp_path,case!='cancel')
    arm.sdk.set_xarm7_ik_redundancy.assert_not_called()


def test_failed_restore_latches(rig,tmp_path):
    arm,_ = rig
    write=arm.sdk.set_xarm7_ik_redundancy.side_effect
    arm.sdk.set_xarm7_ik_redundancy.side_effect=lambda r,c:write(r,c) if c[6]==2 else 1
    with pytest.raises(RuntimeError,match='参数状态不确定'):
        compare(rig,tmp_path)
    assert json.loads((tmp_path/'pending').read_text())['original']['punish_coeff']==[1.]*7


def test_on_solve_exception_original_settings_are_restored(rig,tmp_path):
    arm,_=rig
    arm.sdk.get_inverse_kinematics=Mock(side_effect=[(0,[.4]*7),(1,[])])
    with pytest.raises(ArmError,match='SDK_ERROR'):
        compare(rig,tmp_path)
    assert arm.sdk.params == [[0.]*7,[1.]*7]
    assert not (tmp_path/'pending').exists()


def test_physical_turn_not_replayed_as_cartesian(tmp_path):
    p=tmp_path/'events.jsonl'
    p.write_text(json.dumps(dict(event='ik_sample_rejected',wrist_turn=True,reason='JOINT_LIMIT')))
    with pytest.raises(ValueError):
        ik.rejected_sample(p)
