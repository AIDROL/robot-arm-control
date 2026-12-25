"""Recorded ID21 clearance stop. No sockets or physical camera use."""
from dataclasses import replace
from unittest.mock import Mock
import json

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

import mzi_photo as photo
import mzi_sim_replay as history
import mzi_six as six
from arm.geometry import ArmError, transform
from arm.joint_trace import CURRENT, JointTrace
from arm.photo_pose import photo_pose, require_photo
from arm.xarm import XArm, sdk_pose
from test_full_bench_cycle import connection
from test_mzi_autoarm import controller


@pytest.fixture(autouse=True)
def no_hardware(monkeypatch):
    monkeypatch.setattr(XArm,'connect',lambda *a,**k:pytest.fail('No physical devices'))


@pytest.fixture(scope='module')
def recorded():
    folder=history.LOGS.parents[2]/'diagnostics/firmware-28101'
    row=json.loads((folder/'same-rate-173706719478.json').read_text())['end']
    model=json.loads((folder/'offline-return-1737.json').read_text())
    start=transform(Rotation.from_euler('xyz',row['pose'][3:]).as_matrix(),
                    np.array(row['pose'][:3])/1000.)
    problem=six.read(six.PROBLEM)
    scan,*_=history.inputs(problem,'1702')
    motion=history.flows_for(problem,scan,unified=True)[21].config.motion
    return start,np.array(row['q']),motion,model['candidate_geometry']


def test_clearance_entry_is_exactly_three_approved_goals(recorded):
    start,q,m,goals=recorded
    steps=photo.entry_strokes(start,q,m,native=True,native_scope='21')
    assert len(steps)==len(goals)==3
    for (stage,pose,speed,acc),goal in zip(steps,goals):
        assert stage=='park' and speed==.020 and acc==.030
        np.testing.assert_allclose(pose[:3,3]*1000.,goal['nominal_goal_xyz_mm'],atol=1.e-9)
        np.testing.assert_allclose(pose[:3,:3],Rotation.from_euler(
            'xyz',[np.pi,0.,goal['nominal_goal_yaw_rad']]).as_matrix(),atol=1.e-9)


def test_clearance_entry_does_not_extend_general_workspace(recorded):
    start,q,m,_=recorded
    def reject(p=start,seed=q,motion=m,native=True,scope='21'):
        with pytest.raises(ArmError,match='PHOTO_START_UNVERIFIED'):
            photo.entry_strokes(p,seed,motion,native=native,native_scope=scope)
    reject(native=False)
    reject(scope=None)
    reject(scope='six')
    reject(motion=m.high_speed_profile(native=True))
    for i in range(7):
        reject(seed=q+np.eye(7)[i]*.0011)
    for i in range(3):
        p=start.copy()
        p[i,3]+=.00011
        reject(p=p)
    p=start.copy()
    p[:3,:3]=Rotation.from_euler('z',.0011).as_matrix()@p[:3,:3]
    reject(p=p)
    p=photo_pose()
    p[1,3]=-.32
    reject(p=p)


@pytest.mark.parametrize('case',['ok','drift','closed','cancel','fallback','planning_fallback',
                                 'retry','half','drift_before_2','drift_before_3'])
def test_clearance_photo_gate_and_mock_dispatch(recorded,monkeypatch,tmp_path,case):
    start,q,_,_=recorded
    b=six.bench
    problem=six.read(six.PROBLEM)
    profile=yaml.safe_load((b.LOCAL/'hardware-tcp172.yaml').read_text())
    profile['safety'].update(arm_motion_enabled=True,paths_verified=True)
    source=tmp_path/'source.json'
    source.write_text(json.dumps(dict(problem,registration_status='confirmed',camera_crosscheck_verified=True)))
    jobs=tmp_path/'jobs'
    b.plan_michelson('--write-tasks',str(jobs),'--smooth','--transit-only','--speed-scale','2',problem=source)
    job=b.Job.model_validate_json((jobs/'task-id21.json').read_text())
    trace=JointTrace(tmp_path,six.mzi.config().robot_ip,native_scope='21')
    trace.reader=Mock()
    trace.guard=lambda:None
    devices=[]
    def connect(cfg,authorize=None):
        fixture=cfg.model_copy(update={'motion':cfg.motion.model_copy(update={
            'observation_reference_z_mm':193.296,'observation_rpy_deg':(180.,0.,0.)})})
        arm,_=connection(fixture,sdk_pose(start),planning=True)
        arm.config=cfg
        sdk=controller(arm,start,q.copy())
        arm.authorize=authorize
        if authorize is not None and case in ('retry','half'):
            checks=[]
            original=sdk.set_servo_angle
            def reject(**kw):
                if kw.get('only_check_type')==1:
                    checks.append(kw)
                    if len(checks)==2:
                        assert checks[0]==checks[1]
                    if len(checks)<(3 if case=='half' else 2):
                        sdk.only_check_result=24
                        return 1
                    if case=='half':
                        assert kw==dict(checks[0],speed=checks[0]['speed']/2,mvacc=checks[0]['mvacc']/2)
                    sdk.only_check_result=0
                    checks.clear()
                return original(**kw)
            sdk.set_servo_angle=reject
        if authorize is not None and case=='drift':
            sdk.q[0]+=.002
        if case=='closed':
            arm.gripper_status=lambda:dict(state='stopped',fault=0,position_mm=10.)
        devices.append(arm)
        return arm
    monkeypatch.setattr(XArm,'connect',connect)
    monkeypatch.setattr('builtins.input',lambda prompt:'' if case=='cancel' else 'PHOTO')
    if case.startswith('drift_before_'):
        original_stationary=photo.stationary
        def disturb(arm):
            pose,angles=original_stationary(arm)
            if len(arm.sdk.moves)==int(case[-1])-1:
                old=angles.copy()
                arm.sdk.q[0]+=.009
                return pose,old
            return pose,angles
        monkeypatch.setattr(photo,'stationary',disturb)
    if case in ('fallback','planning_fallback'):
        from arm import autoarm
        original=autoarm.compile_native
        def fallback(*args,**kwargs):
            cmd=original(*args,**kwargs)
            live=kwargs.get('feedback_fk') is not None
            return replace(cmd,kind='MoveL') if live==(case=='fallback') else cmd
        monkeypatch.setattr(autoarm,'compile_native',fallback)
    sessions=[(b.SESSION_SIM_CONTROL,(source,source,problem)),(b.SESSION_MZI_CRUISE,True),
              (b.SESSION_HARDWARE,yaml.safe_dump(profile)),(CURRENT,trace)]
    tokens=[(k,k.set(v)) for k,v in sessions]
    try:
        if case in ('ok','retry','half'):
            photo.move_to_photo(trace,job)
        elif case.startswith('drift_before_'):
            with pytest.raises(ArmError,match='CONTROLLER_PREVIEW_POSITION_CHANGED'):
                photo.move_to_photo(trace,job)
        else:
            expected={'drift':'PHOTO_START_UNVERIFIED','closed':'GRIPPER_NOT_RELEASED',
                      'fallback':'PHOTO_ROUTE_REJECTED','planning_fallback':'PHOTO_ROUTE_REJECTED',
                      'cancel':'JOB_CANCELED'}[case]
            with pytest.raises(ArmError,match=expected):
                photo.move_to_photo(trace,job)
    finally:
        for k,t in reversed(tokens):
            k.reset(t)
    assert not devices[0].sdk.moves
    assert all(not a.gripper_activated for a in devices)
    if case in ('ok','retry','half'):
        moves=devices[1].sdk.moves
        assert [(kind,phase,held) for kind,phase,held,*_ in moves]==[('MoveJ','entry',False)]*3
        assert all(kw['speed']<=np.deg2rad(10.) for *_,kw in moves)
        tcp=devices[1].sdk.pose
        require_photo(transform(Rotation.from_euler('xyz',tcp[3:]).as_matrix(),
                                np.array(tcp[:3])/1000.),devices[1].sdk.q)
        events=[json.loads(s)['event'] for s in (tmp_path/'entry/events.jsonl').read_text().splitlines()]
        assert events.count('native_preview_same_rate_retry')==(0 if case=='ok' else 3)
        assert events.count('native_preview_speed_retry')==(3 if case=='half' else 0)
    elif case.startswith('drift_before_'):
        assert len(devices[1].sdk.moves)==int(case[-1])-1
    else:
        assert all(not a.sdk.moves for a in devices)
