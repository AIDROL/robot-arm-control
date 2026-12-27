"""Disconnected controller, camera and timestamp tests for the unified batch."""
from contextlib import contextmanager, nullcontext
import json
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest
import yaml
import mzi_photo as photo
import mzi_sim_replay as history
import mzi_six as six
from arm.geometry import ArmError
from arm.photo_pose import photo_pose, require_photo, PHOTO_Q
from arm.joint_trace import CURRENT, JointTrace, session_lock
from arm.shared_servo import command_step
from arm.sim_joint import SimJointPlanner
from arm.xarm import XArm,sdk_pose
from test_mzi_keep_placed import batch
import test_full_bench_cycle as five
from test_sim_dispatch import model_controller
from mzi_compare import compare_feedback


def test_isaac_servo_shared(monkeypatch):
    monkeypatch.syspath_prepend(str(six.ROOT.parents[1]))
    from hardware.id1_pick_place.arm.shared_servo import command_step as isaac
    model = SimJointPlanner()
    point,_ = model._forward(PHOTO_Q)
    j = model._jacobian(point).copy()
    j[3:] *= 4.
    args = (j,np.array([.01,.02,.01]),np.zeros(3),PHOTO_Q,PHOTO_Q,model.home,model.model.jnt_range,.01)
    np.testing.assert_array_equal(isaac(*args),command_step(*args))
    dq = command_step(*args)-command_step(*args[:5],PHOTO_Q,*args[6:])
    assert np.linalg.norm(dq)>1.e-6
    np.testing.assert_allclose(j@dq,0,atol=1.e-10)


def test_speed_160_needs_unified_and_site_acceptance(batch,monkeypatch):
    monkeypatch.setattr(JointTrace, 'capture', lambda *a: pytest.fail('no device access'))
    assert six.main(['direct','--speed-160']) == 1
    assert six.main(['direct','--unified','--speed-160']) == 1  # ordinary VERIFIED
    assert six.main(['direct','--unified','--speed-160','--fast-z']) == 1
    assert six.main(['sim-replay','--speed-160']) == 1
    assert not batch.moves and not batch.scans.called
    assert not six.bench.SESSION_MZI_SPEED_160.get()


def test_high_speed_confined_to_transit():
    from arm.sim_batch import plan_stroke
    problem = six.read(six.PROBLEM)
    scan,start,q,_ = history.inputs(problem,'1830')
    m = history.flows_for(problem,{21:scan[21]},unified=True,speed_160=True)[21].config.motion
    goal = start.copy()
    goal[0,3] += .05
    assert m.empty_leg_speed('observation',start,goal) == .160
    goal[2,3] = .32
    assert m.empty_leg_speed('observation',start,goal) == .040
    with pytest.raises(ArmError,match='SPEED_LIMIT'):
        plan_stroke(SimJointPlanner(),q,start,goal,m,.160,.03)
    with pytest.raises(ArmError,match='SPEED_LIMIT'):
        XArm.check_direct_rates([('lift',goal,.160,.03)],m)
    goal[0,3] = start[0,3]
    line = plan_stroke(SimJointPlanner(),q,start,goal,m,.020,.03)
    assert line.metrics['joint_limit_rad_s'] == np.deg2rad(10)
    assert line.metrics['peak_joint_speed_rad_s'] <= np.deg2rad(10)
    assert m.pregrasp_profiles.conservative.approach_mm_s == 5.


@pytest.mark.parametrize('issue',['ok','fast','missing','drift','interrupted'])
def test_two_hik_captures_only(batch,monkeypatch,tmp_path,issue):
    events=[]
    rows,_,_,_=history.inputs(six.read(six.PROBLEM),'1648')
    for i,v in rows.items():
        v.update(initial_snapshot=str(tmp_path/'overhead.json'))
    if issue=='missing':
        rows.pop(1)
    @contextmanager
    def dummy(self,cfg):
        token=CURRENT.set(self)
        self.reader=Mock()
        try:
            yield self
        finally:
            CURRENT.reset(token)
    monkeypatch.setattr(JointTrace,'capture',dummy)
    monkeypatch.setattr(JointTrace,'guard',lambda self:None)
    monkeypatch.setattr(photo,'move_to_photo',lambda *args: events.append('entry'))
    def position(tr):
        if issue=='drift' and batch.start.called:
            raise ArmError('PHOTO_POSTURE_MISMATCH')
        return photo_pose(),PHOTO_Q
    monkeypatch.setattr(photo,'confirm_position',position)
    def scan(path,out):
        events.append(out.name)
        if out.name=='finish':
            assert len(batch.moves)==6
            return batch.final
        assert not batch.moves
        return rows
    batch.scans.side_effect=scan
    def plan(jobs,observations,**kw):
        assert six.bench.SESSION_MZI_SPEED_160.get() == (issue=='fast')
        return dict.fromkeys([21,1,4,22,5,2], (0.,False,1.,'current/direct/1',True))
    monkeypatch.setattr(six.bench,'preplan_batch',plan)
    if issue=='interrupted':
        old=six.bench.main
        def abort(args,**kw):
            if '--task' in args and args[0]=='run':
                return 1
            return old(args,**kw)
        monkeypatch.setattr(six.bench,'main',abort)
    if issue=='fast':
        monkeypatch.setattr('builtins.input',lambda q:'VERIFIED 160/45')
    code=six.main(['direct','--unified']+(['--speed-160'] if issue=='fast' else []))
    assert not six.bench.SESSION_MZI_SPEED_160.get()
    if issue == 'fast':
        issue = 'ok'
    assert CURRENT.get() is None
    assert code==(0 if issue=='ok' else 1)
    assert events==(['entry','initial','finish'] if issue=='ok' else ['entry','initial'])
    assert batch.moves==([21,1,4,22,5,2] if issue=='ok' else [])


@pytest.mark.parametrize('fast', [True,False])
def test_entry_gates_and_real_dispatch_with_fake_controller(monkeypatch,tmp_path,fast):
    import mzi_sim_probe as probe
    bench=six.bench
    problem=six.read(six.PROBLEM)
    rows,start,seed,_=history.inputs(problem,'1648')
    profile=yaml.safe_load((bench.LOCAL/'hardware-tcp172.yaml').read_text())
    profile['safety'].update(arm_motion_enabled=True,paths_verified=True)
    source=tmp_path/'source.json'
    source.write_text(json.dumps(dict(problem,registration_status='confirmed',camera_crosscheck_verified=True)))
    jobs=tmp_path/'jobs'
    bench.plan_michelson('--write-tasks',str(jobs),'--smooth','--transit-only','--speed-scale','2',problem=source)
    job=bench.Job.model_validate_json((jobs/'task-id21.json').read_text())
    trace=JointTrace(tmp_path,six.mzi.config().robot_ip)
    trace.reader=Mock()
    trace.guard=lambda:None
    devices=[]
    def connect(cfg,authorize=None):
        assert cfg.motion.mzi_unified and cfg.motion.mzi_cruise
        assert cfg.motion.mzi_speed_160 == fast
        assert cfg.motion.speed_mm_s == (160 if fast else 40)
        assert cfg.motion.max_joint_speed_rad_s == np.deg2rad(45 if fast else 10)
        # The synthetic RGB-D fixture needs a reference plane even though
        # this arm-only entry never creates a real camera.
        fixture=cfg.model_copy(update={'motion':cfg.motion.model_copy(update={
            'observation_reference_z_mm':rows[21]['base_z_mm'],'observation_rpy_deg':(180.,0.,0.)})})
        a,_=five.connection(fixture,sdk_pose(start),planning=True)
        a.config=cfg
        sdk=model_controller(a,start,seed)
        a.authorize=authorize
        a.report={'state':2}
        a.sdk.get_state=lambda:(0,2)
        devices.append(a)
        return a
    monkeypatch.setattr(XArm,'connect',connect)
    monkeypatch.setattr('builtins.input',lambda q:'PHOTO')
    sessions=[(bench.SESSION_SIM_CONTROL,(source,source,problem)),(bench.SESSION_MZI_CRUISE,True),
              (bench.SESSION_MZI_SPEED_160,fast),
              (bench.SESSION_HARDWARE,yaml.safe_dump(profile)),(CURRENT,trace)]
    tokens=[(key,key.set(value)) for key,value in sessions]
    try:
        photo.move_to_photo(trace,job)
    finally:
        for key,token in reversed(tokens):
            key.reset(token)
    assert len(devices)==2 and not devices[0].sdk.live and devices[1].sdk.live
    assert max(pt['speed'] for pt in devices[1].sdk.live) <= np.deg2rad(10)
    assert not devices[1].gripper_activated
    assert not devices[1].sdk.connected
    np.testing.assert_allclose(devices[1].sdk.pose[:3], [279.,101.,400.], atol=.5)
    require_photo(photo_pose(),devices[1].sdk.q)
    below=start.copy()
    below[2,3]=.23
    with pytest.raises(ArmError,match='PHOTO_START_UNVERIFIED'):
        photo.entry_strokes(below,seed,devices[1].config.motion)
    with pytest.raises(ArmError,match='PHOTO_POSTURE_MISMATCH'):
        photo.entry_strokes(photo_pose(),PHOTO_Q+.1,devices[1].config.motion)


def test_telemetry_persistence_and_time_comparison(tmp_path,monkeypatch):
    import arm.safety as safety
    times=iter(np.arange(0,20,.005))
    monkeypatch.setattr('arm.joint_trace.monotonic',lambda:float(next(times)))
    def fake(cfg,feedback):
        feedback(dict(joints=PHOTO_Q.tolist()))
        return Mock()
    monkeypatch.setattr(XArm,'connect',fake)
    monkeypatch.setattr(safety,'controller_lock',lambda ip:nullcontext())
    trace=JointTrace(tmp_path,'fake')
    with trace.capture(None):
        with session_lock('fake'):
            assert CURRENT.get() is trace
        with pytest.raises(ArmError):
            with session_lock('bad'):
                pass
        q=np.tile(PHOTO_Q,(11,1))
        np.savez(tmp_path/'stroke-0001.npz',t_s=np.arange(11)*.01,q_rad=q,commands_rad=q[:1])
        trace.segment=1
        trace.push('request',index=0)
        trace.push('ack',index=0)
        for _ in range(10):
            trace.feedback(dict(joints=PHOTO_Q.tolist()))
        trace.push('settled',actual_q=PHOTO_Q.tolist())
        trace.segment=2
        trace.push('request',index=0)
    compare_feedback(tmp_path)
    r=json.loads((tmp_path/'joint-comparison.json').read_text())
    assert r['samples']==11 and r['compared']==1
    assert r['strokes'][0]['measured_vs_reference']['peak_deg']==[0.]*7
    assert r['strokes'][1]['status']=='incomplete'
    assert (tmp_path/'joint-comparison.png').is_file()


def test_missing_report_blocks():
    trace=JointTrace(None,None)
    trace.feedback({'joints':[0.]*6})
    with pytest.raises(ArmError,match='JOINT_FEEDBACK_UNAVAILABLE'):
        trace.guard()
