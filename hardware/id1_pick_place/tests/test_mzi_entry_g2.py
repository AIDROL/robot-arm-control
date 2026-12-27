"""Offline reproduction of the 20:07 home approach and a residual 78 mm gap."""
from unittest.mock import Mock
import json
import yaml
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import mzi_photo as photo
from arm.geometry import ArmError, transform
from arm.photo_pose import require_photo
from arm.xarm import XArm, sdk_pose
from test_mzi_autoarm import six, history, controller, five, no_hardware, trace
from test_native_same_rate_cycle import firmware_double


def origin():
    return (transform(Rotation.from_euler("xyz",[-3.116037,-.011554,-1.251826]).as_matrix(),
                      [.245479,.053178,.458011]),
            np.array([.173107,-.621567,.022689,1.296615,.004404,1.890667,1.446228]))


@pytest.mark.parametrize('answer', ['PHOTO','cancel'])
def test_entry_with_empty_g2(trace,monkeypatch,tmp_path,answer):
    b = six.bench
    problem=six.read(six.PROBLEM)
    rows,_,_,_=history.inputs(problem,'1844')
    cfg=history.flows_for(problem,rows,unified=True,native=True,speed_100=True)[21].config
    start,seed=origin()
    trace.reader=Mock()
    devices=[]
    def connect(config,authorize=None,gripper_authorize=None):
        motion=config.motion.model_copy(update=dict(observation_reference_z_mm=rows[21]['base_z_mm'],
                                                     observation_rpy_deg=(180.,0.,0.)))
        arm,_=five.connection(config.model_copy(update={'motion':motion}),sdk_pose(start),planning=True)
        arm.config=config
        sdk=controller(arm,start,seed)
        sdk.version_number=(2,8,101)
        firmware_double(sdk,arm)
        sdk.grip = 75. if len(devices)>1 else 78.
        sdk.get_gripper_status=lambda:(0,8)
        arm.gripper_authorize=gripper_authorize
        arm.authorize=authorize
        arm.report=dict(state=2,cmdnum=0,error_code=0,warn_code=0)
        arm.sdk.get_state=lambda:(0,2)
        devices.append(arm)
        return arm
    monkeypatch.setattr(XArm,'connect',connect)
    monkeypatch.setattr('builtins.input',lambda prompt:answer)
    profile=yaml.safe_load((b.LOCAL/'hardware-tcp172.yaml').read_text())
    profile['safety'].update(arm_motion_enabled=True,paths_verified=True,gripper_motion_enabled=True)
    source=tmp_path/'source.json'
    source.write_text(json.dumps(dict(problem,registration_status='confirmed',camera_crosscheck_verified=True)))
    jobs=tmp_path/'jobs'
    b.plan_michelson('--write-tasks',str(jobs),'--smooth','--transit-only','--speed-scale','2',problem=source)
    job=b.Job.model_validate_json((jobs/'task-id21.json').read_text())
    trace.ip=cfg.robot_ip
    trace.locked=True
    sessions=[(b.SESSION_SIM_CONTROL,(source,source,problem)),(b.SESSION_MZI_CRUISE,True),
              (b.SESSION_HARDWARE,yaml.safe_dump(profile))]
    sessions.append((b.SESSION_MZI_SPEED_100,True))
    tokens=[(key,key.set(value)) for key,value in sessions]
    try:
        if answer!='PHOTO':
            with pytest.raises(ArmError, match='JOB_CANCELED'):
                photo.move_to_photo(trace,job)
            assert len(devices)==1 and not devices[0].sdk.moves
            assert devices[0].sdk.grip == 78.
            return
        photo.move_to_photo(trace,job)
    finally:
        for key,token in reversed(tokens):
            key.reset(token)
    assert len(devices)==3
    assert not devices[0].sdk.moves and not devices[1].sdk.moves
    assert devices[1].sdk.grip==75
    assert [row for row in devices[1].sdk.commands if row[0].startswith('set_gripper')]==[
        ('set_gripper_enable',True),('set_gripper_g2_position',75)]
    assert devices[1].authorize is None and devices[2].gripper_authorize is None
    assert [kind for kind,*_ in devices[2].sdk.moves]==['MoveL','MoveJ','MoveJ']
    require_photo(photo.photo_pose(),devices[2].sdk.q)


def test_bad_branch_or_low():
    tcp,q=origin()
    problem=six.read(six.PROBLEM)
    rows,_,_,_=history.inputs(problem,'1844')
    motion=history.flows_for(problem,rows,unified=True,native=True,speed_100=True)[21].config.motion
    for height,dx,shift in [(.46,.05,0.),(.458,.0,.7),(.299,0.,0.),(.51,0.,0.)]:
        pose=tcp.copy()
        pose[2,3]=height
        pose[0,3]+=dx
        with pytest.raises(ArmError):
            photo.entry_strokes(pose,q+shift,motion,native=True,native_scope='six',timed_model=True)


@pytest.mark.parametrize('pos,state,fault',[(50,'stopped',0),(78,'moving',0),(76,'holding',0),
                                            (78,'stopped',3),(85,'stopped',0)])
def test_unknown_load_no_trim(pos,state,fault):
    arm=Mock(carrying=False,gripper_activated=False,_gripper_command_pending=False,_at_contact=False)
    arm.config.gripper.open_mm=75
    arm.config.gripper.tolerance_mm=2
    arm.gripper_status.return_value=dict(position_mm=pos,state=state,fault=fault)
    with pytest.raises(ArmError):
        photo._opening(arm)
    arm.initialize_gripper.assert_not_called()
    arm.open_gripper.assert_not_called()
