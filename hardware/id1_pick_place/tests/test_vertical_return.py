"""Offline return only. No sockets, no G2 actions."""
import json
from pathlib import Path
import numpy as np
import pytest
from arm.geometry import ArmError
from arm.joint_trace import JointTrace, CURRENT
from arm.xarm import XArm, sdk_pose
from arm.config import Config
import mzi_vertical_return as v
import mzi_photo as photo
from test_full_bench_cycle import connection
from test_sim_dispatch import model_controller

@pytest.mark.parametrize('case',['ok','retry','twice','drift','closed','cancel','reject','highmode'])
def test_vertical_return(monkeypatch,tmp_path,case):
    root=Path(__file__).resolve().parents[1]
    cfg=Config.model_validate_json((root/'logs/20261225T100228438475Z-run/arm/20261225T100228Z-cc3d0677d9/config.json').read_text())
    cfg=cfg.model_copy(update={'motion':cfg.motion.model_copy(update={
        'observation_reference_z_mm':193.296,'observation_rpy_deg':(180.,0.,0.)})})
    if case=='highmode':
        cfg=cfg.model_copy(update={'motion':cfg.motion.high_speed_profile(native=True,speed_100=True)})
    trace=JointTrace(tmp_path,cfg.robot_ip)
    trace.guard=lambda:None
    trace.locked=True
    devices=[]
    def connect(config,authorize=None):
        arm,_=connection(config,sdk_pose(v.START),planning=True)
        sdk=model_controller(arm,v.START,v.Q)
        sdk.version_number=(2,8,101)
        sdk.get_xarm7_ik_redundancy=lambda:(0,[[0.]*7,[1.]*7])
        sdk.get_state=lambda:(0,2 if sdk.state==0 else sdk.state)
        arm.report=dict(state=2,cmdnum=0,error_code=0,warn_code=0)
        sdk.realtime_joint_speeds=[0.]*7
        arm.authorize=authorize
        if case=='closed':
            arm.gripper_status=lambda:dict(state='stopped',fault=0,position_mm=79.)
        if authorize and case=='drift':
            sdk.q[0]+=.002
        if authorize and case=='reject':
            sdk.only_check_result=24
        if authorize and case in ('retry','twice'):
            move=sdk.set_servo_angle
            checks=[]
            def veto(**kw):
                if kw.get('only_check_type')==1:
                    checks.append(kw)
                    assert len(checks)<=2 and checks[0]==kw and not sdk.live
                    if len(checks)==1 or case=='twice':
                        sdk.only_check_result=24
                        return 1
                    sdk.only_check_result=0
                return move(**kw)
            sdk.set_servo_angle=veto
        devices.append(arm)
        return arm
    monkeypatch.setattr(XArm,'connect',connect)
    monkeypatch.setattr('builtins.input',lambda prompt:'' if case=='cancel' else 'VERTICAL')
    token=CURRENT.set(trace)
    try:
        if case not in ('ok','retry'):
            with pytest.raises(ArmError,match={'closed':'GRIPPER_NOT_RELEASED','drift':'VERTICAL_RETURN_ORIGIN',
                     'highmode':'VERTICAL_RETURN_ORIGIN','reject':'SIM_CONTROLLER_REJECTED',
                     'twice':'SDK_ERROR','cancel':'JOB_CANCELED'}[case]):
                v.descend(trace,cfg,tmp_path)
            assert devices and all(not d.sdk.live for d in devices)
            return
        v.descend(trace,cfg,tmp_path)
        assert len(devices)==2 and not devices[0].sdk.live and len(devices[1].sdk.live)==8
        assert all(0<p['speed']<np.deg2rad(5.5) for p in devices[1].sdk.live)
        data=json.loads((tmp_path/'settled.json').read_text())
        z=v.START.copy()
        z[:3,3]=np.array(data['tcp'][:3])/1000.
        assert abs(z[2,3]-.4)<.0001
        q=np.array(data['q'])
        assert len(photo.entry_strokes(z,q,cfg.motion,native=True,native_scope='21',timed_model=True))==1
        with pytest.raises(ArmError,match='PHOTO_START_UNVERIFIED'):
            photo.entry_strokes(v.START,v.Q,cfg.motion,native=True,native_scope='21')
    finally:
        CURRENT.reset(token)
