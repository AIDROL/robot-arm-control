"""No sockets or physical devices. Exercise native firmware calls via the SDK double."""
from contextlib import contextmanager
from copy import deepcopy
from unittest.mock import Mock
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import mzi_autoarm as app
import mzi_photo as photo
import mzi_six as six
import mzi_sim_replay as history
from arm.geometry import ArmError, marker_pose, transform, wrap_yaw, yaw_of
from arm.joint_trace import CURRENT, JointTrace
from arm.photo_pose import PHOTO_Q, photo_pose, require_photo
from arm.pick_place import PickPlace
from arm.sim_joint import SimJointPlanner
from arm.xarm import XArm, sdk_pose
from test_mzi_keep_placed import batch
from test_sim_dispatch import model_controller
from test_mzi_fast_empty import empty_arm
from test_sim_progress import timed_approach
import test_full_bench_cycle as five


@pytest.fixture(autouse=True)
def no_hardware(monkeypatch):
    monkeypatch.setattr(XArm,'connect',lambda *a,**k:pytest.fail('No hardware allowed'))


def controller(arm,start,seed):
    sdk = model_controller(arm,start,seed)
    sdk.get_xarm7_ik_redundancy=lambda:(0,[[0.]*7,[1.]*7])
    # Emulate a settled rich report, including after set_state(0) initialisation.
    sdk.get_state=lambda:(0,2 if sdk.state==0 else sdk.state)
    arm.report=dict(state=2,cmdnum=0,error_code=0,warn_code=0)
    sdk.realtime_joint_speeds=[0.]*7
    sdk.tcp_speed_limit,sdk.tcp_acc_limit = [.1,1000.],[1.,50000.]
    model = SimJointPlanner()
    sdk.moves = []
    sdk.requests = []
    def issue(kind,*args,**kw):
        check = kw.pop('only_check_type',None)
        assert kw['radius']==-1. and kw['is_radian'] and not kw['wait']
        if check is not None:
            assert check==1
            sdk.requests.append((kind,args,kw))
            return 0
        assert sdk.requests[-1]==(kind,args,kw)
        sdk.moves.append((kind,CURRENT.get().phase,arm.carrying,args,kw))
        if kind=='MoveJ':
            assert not arm.carrying
            sdk.q = np.array(kw['angle'])
            sdk.pose = sdk.get_forward_kinematics(sdk.q)[1]
        else:
            assert kw['motion_type']==0
            goal = transform(Rotation.from_euler('xyz',args[3:]).as_matrix(),np.array(args[:3])/1000.)
            line = model.plan(sdk.q,goal,measured_start=arm.read_tcp_pose(),shared_home=PHOTO_Q)
            sdk.q = line.q_end
            sdk.pose = list(args)
        return 0
    sdk.set_servo_angle = lambda **kw:issue('MoveJ',**kw)
    sdk.set_position = lambda *a,**kw:issue('MoveL',*a,**kw)
    return sdk


@pytest.fixture
def trace(tmp_path):
    tr=JointTrace(tmp_path,'offline',native_scope='six')
    tr.guard=lambda:None
    token=CURRENT.set(tr)
    try:
        yield tr
    finally:
        CURRENT.reset(token)


def reject_first_preview(sdk,stages,*,count=1):
    """Inject consecutive vetoes before accepting a preview. Never retry a write."""
    vetoes = {}
    attempts = {}
    def wrap(original):
        def respond(*args,**kw):
            phase = CURRENT.get().phase
            if kw.get('only_check_type')==1:
                if phase in stages and attempts.get(phase,0)<count and (phase!='park' or 'angle' in kw):
                    assert vetoes.setdefault(phase,(args,kw))==(args,kw)
                    attempts[phase]=attempts.get(phase,0)+1
                    sdk.only_check_result = 24
                    return 1
                if sdk.only_check_result==24:
                    a,k = vetoes[phase]
                    assert args==a and kw==(k if count==1 else dict(k,speed=k['speed']/2,mvacc=k['mvacc']/2))
                sdk.only_check_result = 0
            return original(*args,**kw)
        return respond
    sdk.set_servo_angle = wrap(sdk.set_servo_angle)
    sdk.set_position = wrap(sdk.set_position)
    return vetoes


@pytest.mark.parametrize('scope,scene,fast',[('21','1612',True),('six','1637',True),('six','1612',False),
                                             ('remaining','1637',True),('21','1702',False),('six','1702',False)])
def test_full_native_cycle(monkeypatch,trace,scope,scene,fast):
    problem=six.read(six.PROBLEM)
    rows,start,seed,source=history.inputs(problem,scene)
    if scope=='remaining':
        g=problem['markers']['21']['target']
        rows[21].update(xy_mm=[g['x_mm'],g['y_mm']],yaw_deg=g['yaw_deg'])
    flows=history.flows_for(problem,rows,unified=True,speed_160=fast,native=True)
    pending=[21] if scope=='21' else app.pending_pickups(problem,rows)
    def config(i):
        cfg=flows[i].config
        return cfg.model_copy(update={'motion':cfg.motion.model_copy(update={
            'observation_reference_z_mm':rows[i]['base_z_mm'],'observation_rpy_deg':(180.,0.,0.)})})
    monkeypatch.setattr(five,'SCAN',{i:(*row['xy_mm'],row['base_z_mm'],row['yaw_deg']) for i,row in rows.items()})
    planner,_=five.connection(config(pending[0]),sdk_pose(start),planning=True)
    sdk=controller(planner,start,seed)
    token=six.bench.SESSION_SIM_CONTROL.set((six.PROBLEM,None,problem))
    try:
        report,options=six.bench.plan_m02_orders(planner,start,[config(i) for i in pending],
            {i:rows[i] for i in pending},planner.chain_canceled,2.,problem,rows,per_item=True,direct=True)
    finally:
        six.bench.SESSION_SIM_CONTROL.reset(token)
    assert not sdk.moves and not sdk.requests and set(options)==set(pending)
    assert report['clearance']['passed'] and report['sim_control']['native_count']<16*len(pending)
    moves=[]
    for i,(yaw,flipped,scale,style,short) in options.items():
        trace.marker=i
        cfg=config(i)
        arm,frames=five.connection(cfg,sdk_pose(start))
        sdk=controller(arm,start,seed)
        if i==21 and scene=='1702':
            selected={'observation_move','pregrasp_transfer','pregrasp_rotation'}
            if scope=='21':
                selected.add('park')
            vetoes=reject_first_preview(sdk,selected)
        x,y,z,angle=five.SCAN[i]
        sdk.marker_on_table=marker_pose(np.array([x,y,z])/1000.,np.deg2rad(angle))
        events=[]
        arm.emit=events.append
        flow=PickPlace(cfg,arm,frames,events.append,confirm_motion=lambda *_:True,auto_once=True,
                       short_legs=short,planned_observation_yaw=yaw,planned_observation_style=style,
                       planned_grasp_flip=flipped,staged_view=True)
        result=flow.pick_place()
        assert result['motion_completed'] and result['grasp_verified'] and not arm.carrying
        assert len(sdk.requests)==len(sdk.moves)
        actual=sdk.marker_on_table
        assert abs(np.degrees(wrap_yaw(yaw_of(actual)-cfg.task.target_yaw_rad)))<3.
        assert np.linalg.norm(actual[:2,3]-cfg.task.target_xy_m)<.004
        assert all(kind=='MoveL' for kind,stage,held,*_ in sdk.moves if held)
        for kind,stage,held,args,kw in sdk.moves:
            if kind=='MoveL' and stage=='release_height':
                assert kw['speed']<=5. and kw['mvacc']<=150.
            elif kind=='MoveL' and kw['mvacc']>30.00001:
                assert fast and not held and stage in ('observation_move','pregrasp_transfer','park')
                assert kw['mvacc']<=90. and abs(args[2]-400.)<=1.
        assert any(stage=='transfer' and held for _,stage,held,*_ in sdk.moves)
        stages=[e['stage'] for e in events if e['event']=='ended']
        assert stages.index('trial_lift')<stages.index('transfer')<stages.index('release')
        if i==list(options)[-1]:
            assert flow.park_after_release()['park_completed']
        if i==21 and scene=='1702':
            assert set(vetoes)==selected
        moves.extend(sdk.moves)
        start,seed=arm.read_tcp_pose(),arm.read_joint_angles()
    require_photo(start,seed)
    assert trace.segment==len(moves)<16*len(pending)
    if scope=='remaining':
        assert 21 not in options and options[1][3]=='current/y-first/1'
    else:
        assert [m[0] for m in moves[:1]]==['MoveJ']
    print(scope,scene,'mock native commands',len(moves))


@pytest.mark.parametrize('scope',['21','six'])
def test_entry_and_only_two_photos(batch,monkeypatch,scope,tmp_path):
    photos=[]
    problem=six.read(six.PROBLEM)
    rows,*_=history.inputs(problem,'1612')
    for row in rows.values():
        row['initial_snapshot']=str(tmp_path/'overhead.json')
    @contextmanager
    def capture(self,cfg):
        assert self.native_scope==scope and self.native
        self.reader=Mock()
        token=CURRENT.set(self)
        try:
            yield self
        finally:
            CURRENT.reset(token)
    monkeypatch.setattr(JointTrace,'capture',capture)
    monkeypatch.setattr(JointTrace,'guard',lambda self:None)
    monkeypatch.setattr(photo,'move_to_photo',lambda *args:None)
    monkeypatch.setattr(photo,'confirm_position',lambda *_:(photo_pose(),PHOTO_Q))
    def scan(path,out):
        photos.append(out.name)
        if out.name=='initial':
            return rows
        final=deepcopy(rows)
        for i in batch.moves:
            final[i]=batch.final[i]
        return final
    batch.scans.side_effect=scan
    def plan(jobs,observations,**kw):
        assert set(kw['m02_scene'][1])=={1,2,4,5,21,22}
        order=[21] if scope=='21' else [21,1,4,22,5,2]
        assert set(observations)=={j.marker_id for j in jobs}==set(order)
        return dict.fromkeys(order,(0.,False,1.,'current/direct/1',True))
    monkeypatch.setattr(six.bench,'preplan_batch',plan)
    assert app.main(['run',scope])==0
    assert batch.moves==([21] if scope=='21' else [21,1,4,22,5,2])
    assert photos==['initial','finish'] and CURRENT.get() is None


@pytest.mark.parametrize('scene',['1637','1702','1727'])
def test_stopped_entry_rebuilt_from_feedback(trace,monkeypatch,tmp_path,scene):
    import yaml
    b = six.bench
    problem=six.read(six.PROBLEM)
    jogged=scene=='1727'
    rows,_,_,_=history.inputs(problem,'1702' if jogged else scene)
    if jogged:
        log=history.LOGS.parents[2]/'diagnostics/firmware-28101/static-172734499894.json'
        row=json.loads(log.read_text())['end']
        row['tcp']=row['pose']
        assert row['state']==2
    else:
        log=history.LOGS/history.PHOTO_RUNS[scene][0]/'feedback.jsonl'
        row=[r for r in map(json.loads,log.read_text().splitlines()) if r['event']=='report'][-1]
        assert row['state']==4
    seed=np.array(row['q'])
    start=transform(Rotation.from_euler('xyz',row['tcp'][3:]).as_matrix(),np.array(row['tcp'][:3])/1000.)
    cfg=history.flows_for(problem,rows,unified=True)[21].config
    for moved in [False,True]:
        with pytest.raises(ArmError,match='PHOTO_START_UNVERIFIED'):
            photo.entry_strokes(start,seed+.01*moved,cfg.motion,native=moved)
    steps=photo.entry_strokes(start,seed,cfg.motion,native=True)
    assert len(steps)==2+int(jogged) and all(v<=.020 for _,_,v,_ in steps)
    if jogged:
        np.testing.assert_array_equal(steps[0][1][:2,3],start[:2,3])
        assert steps[0][1][2,3]==.400
        np.testing.assert_allclose(steps[1][1][:3,3],[.332,.078,.400])
    trace.reader=Mock()
    devices=[]
    def connect(config,authorize=None):
        motion=config.motion.model_copy(update=dict(observation_reference_z_mm=rows[21]['base_z_mm'],
                                                     observation_rpy_deg=(180.,0.,0.)))
        arm,_=five.connection(config.model_copy(update={'motion':motion}),sdk_pose(start),planning=True)
        arm.config=config
        sdk=controller(arm,start,seed)
        if scene=='1702':
            sdk.vetoes=reject_first_preview(sdk,{'entry'})
        arm.authorize=authorize
        arm.report=dict(state=2,cmdnum=0,error_code=0,warn_code=0)
        arm.sdk.get_state=lambda:(0,2)
        devices.append(arm)
        return arm
    monkeypatch.setattr(XArm,'connect',connect)
    monkeypatch.setattr('builtins.input',lambda prompt:'PHOTO')
    profile=yaml.safe_load((b.LOCAL/'hardware-tcp172.yaml').read_text())
    profile['safety'].update(arm_motion_enabled=True,paths_verified=True)
    source=tmp_path/'source.json'
    source.write_text(json.dumps(dict(problem,registration_status='confirmed',camera_crosscheck_verified=True)))
    jobs=tmp_path/'jobs'
    b.plan_michelson('--write-tasks',str(jobs),'--smooth','--transit-only','--speed-scale','2',problem=source)
    job=b.Job.model_validate_json((jobs/'task-id21.json').read_text())
    trace.ip=cfg.robot_ip
    sessions=[(b.SESSION_SIM_CONTROL,(source,source,problem)),(b.SESSION_MZI_CRUISE,True),
              (b.SESSION_HARDWARE,yaml.safe_dump(profile))]
    tokens=[(key,key.set(value)) for key,value in sessions]
    try:
        photo.move_to_photo(trace,job)
    finally:
        for key,token in reversed(tokens):
            key.reset(token)
    assert not devices[0].sdk.moves
    assert [kind for kind,*_ in devices[1].sdk.moves]==(['MoveL'] if jogged else [])+['MoveJ','MoveJ']
    if scene=='1702':
        assert set(devices[1].sdk.vetoes)=={'entry'}
    assert not devices[1].gripper_activated
    require_photo(photo_pose(),devices[1].sdk.q)


@pytest.mark.parametrize('fault',['reject','warning','cancel','lost','stuck','rate','drift','wrong_path'])
def test_no_retry_or_write_on_veto(trace,fault):
    arm=empty_arm(False)
    cfg=arm.config
    arm.config=cfg.model_copy(update={'motion':cfg.motion.model_copy(update=dict(
        mzi_sim_control=True,mzi_cruise=True,mzi_unified=True))})
    start=photo_pose()
    goal=start.copy()
    goal[2,3]-=.06
    sdk=controller(arm,start,PHOTO_Q)
    orig=sdk.set_position
    def move(*a,**kw):
        code=orig(*a,**kw)
        if 'only_check_type' in kw:
            if fault=='reject':
                sdk.only_check_result=24
                return 1
            if fault=='rate':
                sdk.tcp_acc_limit=[1.,25000.]
            if fault=='drift':
                sdk.q[3]+=.01
        elif fault=='stuck':
            sdk.pose=sdk_pose(start)
            sdk.q=PHOTO_Q.copy()
        elif fault=='wrong_path':
            sdk.pose[0]+=20
        return code
    sdk.set_position=move
    sdk.get_err_warn_code=lambda:(0,[0,14] if sdk.requests and fault=='warning' else [0,0])
    arm.chain_canceled=lambda:bool(sdk.requests) and fault=='cancel'
    def watch():
        if sdk.moves and fault=='lost':
            raise ArmError('GRIPPER_OPENING_CHANGED')
    errors={'warning':'ROBOT_STATE_UNSAFE','cancel':'JOB_CANCELED','lost':'GRIPPER_OPENING_CHANGED',
            'reject':'only_check_result=24','rate':'NATIVE_RATE_CHANGED','stuck':'NATIVE_MOTION_STALLED',
            'drift':'CONTROLLER_PREVIEW_POSITION_CHANGED','wrong_path':'UNEXPECTED_PATH_DEVIATION'}
    with pytest.raises(ArmError,match=errors[fault]):
        arm.move_pose(goal,.02,acceleration=.03,monitor=watch)
    assert len(sdk.moves)==int(fault in ('lost','stuck','wrong_path'))


def test_id21_real_failed_command_with_time_and_code24(timed_approach,monkeypatch,tmp_path):
    import arm.joint_trace as jt
    tr=JointTrace(tmp_path,'offline',native_scope='21')
    tr.guard=lambda:None
    tr.phase='observation_move'
    monkeypatch.setattr(jt,'CURRENT',Mock(get=lambda:tr))
    arm,sdk,events,run=timed_approach
    arm.report=dict(state=2,cmdnum=0,error_code=0,warn_code=0)
    sdk.realtime_joint_speeds=[0.]*7
    run()
    assert len(sdk.live)==1 and sdk.max_pending==1 and tr.segment==1
    assert sum(e['event']=='native_preview_same_rate_retry' for e in events)==1
    assert not any(e['event']=='native_preview_speed_retry' for e in events)
    assert sdk.live[0]['radius']==-1. and arm.clock()<25.
    print('ID21 time-aware controller double, seconds',arm.clock())


@pytest.mark.parametrize("calibrated", [False, True])
def test_photo_target_uses_refined_controller_fk(calibrated):
    from arm.autoarm import compile_native
    from arm.sim_batch import plan_stroke
    p=six.read(six.PROBLEM)
    scan,tcp,q,_=history.inputs(p,'1637')
    m=history.flows_for(p,scan,unified=True)[21].config.motion
    log=history.LOGS/history.PHOTO_RUNS['1637'][0]/'feedback.jsonl'
    row=[r for r in map(json.loads,log.read_text().splitlines()) if r['event']=='report'][-1]
    seed=np.array(row['q'])
    start=transform(Rotation.from_euler('xyz',row['tcp'][3:]).as_matrix(),np.array(row['tcp'][:3])/1000.)
    model=SimJointPlanner(calibrated=calibrated)
    line=plan_stroke(model,seed,start,photo_pose(),m,.020,.03)
    correction=tcp@np.linalg.inv(model.fk(q))
    cmd=compile_native(model,line,m,'entry',feedback_fk=lambda j:correction@model.fk(j))
    require_photo(correction@model.fk(cmd.line.q_end),cmd.line.q_end)
    gap = np.linalg.norm(cmd.line.tcp_m[-1,:3,3]-photo_pose()[:3,3])
    if calibrated:
        assert gap < .0005
    else:
        assert gap > .0005


@pytest.fixture
def measured_pregrasp(trace):
    """17:02 ID21. Recreate the actual request, not a firmware speed model."""
    from arm.config import Config
    folder = history.LOGS/history.PHOTO_RUNS['1702'][1]
    rows = list(map(json.loads,(folder/'events.jsonl').read_text().splitlines()))
    settled = next(r for r in rows if r['stage']=='observation_move' and r['event']=='ended')
    rejected = next(r for r in rows if r.get('stage_name')=='pregrasp_transfer'
                    and r['event']=='native_preview_rejected')
    cfg = Config.model_validate_json((folder/'config.json').read_text())
    cfg = cfg.model_copy(update={'motion':cfg.motion.model_copy(update={
        'observation_reference_z_mm':192.27,'observation_rpy_deg':(180.,0.,0.)})})
    start = np.array(settled['actual_tcp_m'])
    q = np.array(settled['actual_joints_rad'])
    arm,_ = five.connection(cfg,sdk_pose(start))
    sdk = controller(arm,start,q)
    arm.initialized = arm.gripper_initialized = sdk.gripper_enabled = True
    trace.phase, trace.marker = 'pregrasp_transfer',21
    end = rows[-1]
    assert end['error_code']=='SDK_ERROR' and rejected['check_result']==24
    target = np.array(end['target_tcp_m'])
    def run():
        return arm.move_pose(target,end['speed_m_s'],acceleration=end['acceleration_m_s2'],
                             monitor=lambda:None)
    return arm,sdk,rejected,target,run


def test_retimed_verified_branch(measured_pregrasp,trace):
    """Even at the same goal, a slower MoveL can end at a different elbow."""
    from test_native_same_rate_cycle import firmware_double
    arm,sdk,_,_,run=measured_pregrasp
    sdk.version_number=(2,8,101)
    firmware_double(sdk,arm)
    events=[]
    arm.emit=events.append
    reject_first_preview(sdk,{'pregrasp_transfer'},count=2)
    run()
    assert len(sdk.moves)==1
    branch,=[r for r in events if r['event']=='native_linear_branch']
    issue,=[r for r in events if r['event']=='native_motion']
    initial=next(r for r in events if r['event']=='native_preview_rejected')
    assert branch['attempt']==issue['attempt']==3
    assert branch['speed_m_s']==.02 and branch['acceleration_m_s2']==.015
    with np.load(trace.folder/'stroke-0001.npz') as data:
        end=data['verified_q_rad'][-1]
        np.testing.assert_array_equal(end,branch['sdk_end_rad'])
        np.testing.assert_array_equal(end,arm.last_cartesian_prediction)
        assert np.max(abs(end-initial['command']['end_q_rad']))>np.deg2rad(.05)
        assert np.max(abs(end-arm.read_joint_angles()))<np.deg2rad(.08)
        assert branch['model_gap_deg']==pytest.approx(np.degrees(abs(end-data['q_rad'][-1]).max()))


def test_recorded_pregrasp_24(measured_pregrasp,trace):
    arm,sdk,rejected,target,run = measured_pregrasp
    original = sdk.set_position
    attempts = []
    def respond(*args,**kw):
        if 'only_check_type' in kw:
            assert not sdk.moves
            assert kw['only_check_type']==1
            np.testing.assert_allclose(args,rejected['command']['args'],atol=1e-8,rtol=0)
            attempts.append(kw.copy())
            if len(attempts)<=2:
                assert kw==dict(rejected['command']['kwargs'],only_check_type=1)
                sdk.only_check_result=rejected['check_result']
                return 1
            assert kw==dict(attempts[0],speed=20.,mvacc=15.)
            sdk.only_check_result=0
        return original(*args,**kw)
    sdk.set_position=respond
    run()
    assert len(attempts)==3 and len(sdk.moves)==1
    assert sdk.moves[0][0]=='MoveL'
    assert trace.segment==1
    with np.load(trace.folder/'stroke-0001.npz') as data:
        assert data['speed']==.02 and data['acc']==.015
        np.testing.assert_allclose(np.diff(data['t_s']),.01,atol=1.e-9)
        np.testing.assert_allclose(data['target'],target,atol=1.e-9)
        assert data['t_s'][-1] >= 4.975
        assert np.max(np.linalg.norm(np.diff(data['reference_m'][:,:3,3],axis=0),axis=1))<=.02001*.01
    np.testing.assert_allclose(arm.read_tcp_pose(),target,atol=1.e-7)


@pytest.mark.parametrize('second_ok',[False,True])
def test_field_clearance_24_rechecks_before_descent(trace,second_ok):
    """17:36 ID21. Two identical previews and zero or one physical request."""
    from arm.config import Config
    folder = history.LOGS/'20261225T093506617340Z-run/arm/20261225T093506Z-34e2e348ea'
    rows = list(map(json.loads,(folder/'events.jsonl').read_text().splitlines()))
    failed = next(r for r in rows if r.get('stage_name')=='grasp_clearance'
                  and r['event']=='native_preview_rejected')
    end = rows[-1]
    assert end['stage']=='grasp_clearance' and end['vendor_code']==1
    assert failed['check_result']==24 and failed['only_check_type']==1
    start = np.array(next(r['actual_tcp_m'] for r in rows if r['stage']=='pregrasp_rotation'
                          and r['event']=='ended'))
    q = np.array(failed['start_q_rad'])
    cfg = Config.model_validate_json((folder/'config.json').read_text())
    # The SDK double needs an observation definition to construct the fake camera.
    cfg = cfg.model_copy(update={'motion':cfg.motion.model_copy(update={
        'observation_reference_z_mm':193.29624,'observation_rpy_deg':(180.,0.,0.)})})
    arm,_ = five.connection(cfg,sdk_pose(start))
    sdk = controller(arm,start,q)
    arm.initialized = arm.gripper_initialized = sdk.gripper_enabled = True
    trace.phase,trace.marker = 'grasp_clearance',21
    calls = []
    original=sdk.set_position
    def veto(*args,**kw):
        if 'only_check_type' not in kw:
            assert second_ok and len(calls)==2
            return original(*args,**kw)
        calls.append(kw)
        assert kw==dict(failed['command']['kwargs'],only_check_type=1)
        np.testing.assert_allclose(args,failed['command']['args'],rtol=0.,atol=1.e-8)
        if second_ok and len(calls)==2:
            sdk.only_check_result=0
            return original(*args,**kw)
        sdk.only_check_result=24
        return 1
    sdk.set_position=veto
    def run():
        arm.move_pose(np.array(end['target_tcp_m']),end['speed_m_s'],monitor=lambda:None,
                      acceleration=end['acceleration_m_s2'],expected_start=start,
                      via=list(map(np.array,end['through_tcp_m'])))
    if second_ok:
        run()
    else:
        with pytest.raises(ArmError,match='only_check_result=24'):
            run()
        np.testing.assert_allclose(arm.read_tcp_pose(),start,rtol=0.,atol=1.e-7)
    assert len(calls)==2 and calls[0]==calls[1] and calls[0]['speed']==20. and calls[0]['mvacc']==30.
    assert len(sdk.moves)==trace.segment==int(second_ok)


def test_fast_native_only_empty_high_legs(measured_pregrasp):
    from arm.autoarm import compile_native
    from arm.sim_batch import plan_stroke
    arm,sdk,_,target,_=measured_pregrasp
    cfg=arm.config
    start=arm.read_tcp_pose()
    m=cfg.motion.high_speed_profile(native=True)
    line=PickPlace(cfg.model_copy(update={'motion':m}),arm,None,lambda *_:None)
    def rate(stage,path):
        return line._empty_travel_steps(stage,path)[0][2:]
    assert rate('pregrasp_transfer',[start,target])==(.16,.09)
    assert rate('observation_move',[start,target])==(.16,.09)
    low=start.copy()
    low[2,3]-=.02
    assert rate('park',[low,start,target])==(.04,.03)
    assert rate('transfer',[start,target])[-1]==.03
    assert m.pregrasp_profiles.conservative.transfer_acceleration_mm_s2==30.
    assert not cfg.motion.high_speed_profile().native_fast_empty
    model=SimJointPlanner()
    source=plan_stroke(model,sdk.q,start,target,m,.16,.09)
    cmd=compile_native(model,source,m,'pregrasp_transfer')
    assert cmd.kind=='MoveL' and .07<cmd.speed<.09 and .07<cmd.acceleration<=.09
    assert cmd.duration<2. and cmd.line.t_s[-1]>=cmd.duration
    np.testing.assert_allclose(cmd.line.reference_m[-1],target,atol=1e-12)
    assert cmd.line.metrics['speed_m_s']==cmd.speed
    assert cmd.line.metrics['acceleration_m_s2']==cmd.acceleration
    with pytest.raises(ArmError,match='ACCELERATION_LIMIT'):
        compile_native(model,source,m,'transfer',carrying=True)


@pytest.mark.parametrize('fault,message,attempts',[
    ('repeat','only_check_result=24',3),('stale','only_check_result=24',1),
    ('other','only_check_result=23',1),('unknown','NATIVE_PREVIEW_REJECTED',2),
    ('cancel','JOB_CANCELED',1),('warning','ROBOT_STATE_UNSAFE',1),
    ('changed','NATIVE_RATE_CHANGED',1),('minimum','SIM_CONTROLLER_RATE_RANGE',2),
    ('motion','NATIVE_RECHECK_NOT_STATIONARY',1),('skew','NATIVE_RECHECK_NOT_STATIONARY',1),
    ('queued','ROBOT_NOT_IDLE',1),('stale_after','NATIVE_PREVIEW_REJECTED',2),
    ('grip','GRIPPER_NOT_RELEASED',1),('contact','START_POSE_CHANGED',1),
    ('drift','START_POSE_CHANGED',1),('late_drift','START_POSE_CHANGED',2),
    ('pending','START_POSE_CHANGED',2),('loaded','START_POSE_CHANGED',2),
    ('first_loaded','START_POSE_CHANGED',1),('first_pending','START_POSE_CHANGED',1),
    ('lost_ack','SDK_COMMUNICATION_ERROR',2),('write_24','SDK_ERROR',2),
])
def test_recorded_no_blind_retry(measured_pregrasp,fault,message,attempts):
    arm,sdk,_,_,run=measured_pregrasp
    checks,writes=[],[]
    if fault=='stale':
        sdk.only_check_result=24
    if fault=='minimum':
        sdk.tcp_speed_limit=[25.,1000.]
    def respond(*args,**kw):
        if 'only_check_type' not in kw:
            writes.append((args,kw))
            if fault=='lost_ack':
                raise TimeoutError
            sdk.only_check_result=24
            return 1
        assert kw['only_check_type']==1
        checks.append(kw)
        if len(checks)==1:
            if fault.startswith('first_'):
                arm.carrying=fault=='first_loaded'
                arm._gripper_command_pending=fault=='first_pending'
                return 0
            sdk.only_check_result=23 if fault=='other' else 24
            if fault=='changed':
                sdk.tcp_acc_limit=[1.,25000.]
            if fault=='grip':
                arm.gripper_status=lambda:dict(fault=0,state='stopped',position_mm=20.)
            if fault=='drift':
                sdk.q[0]+=.002
            if fault=='warning':
                sdk.get_err_warn_code=lambda:(0,[0,14])
            if fault=='cancel':
                arm.chain_canceled=lambda:True
            if fault=='contact':
                arm._at_contact=True
            if fault=='motion':
                sdk.realtime_joint_speeds[6]=.1
            if fault=='skew':
                arm.report['state']=1
            if fault=='queued':
                sdk.get_cmdnum=lambda:(0,1)
            return 1
        if fault in ('repeat','minimum'):
            return 1
        if fault=='stale_after':
            return 0
        if fault=='late_drift':
            sdk.q[0]+=.002
        if fault=='pending':
            arm._gripper_command_pending=True
        if fault=='loaded':
            arm.carrying=True
        sdk.only_check_result=None if fault=='unknown' else 0
        return 0
    sdk.set_position=respond
    with pytest.raises(ArmError,match=message):
        run()
    assert len(checks)==attempts
    assert len(writes)==int(fault in ('lost_ack','write_24'))


@pytest.mark.parametrize('epsilon',[1.e-15,1.e-5])
def test_retimed_endpoint_requires_same_sdk_target(measured_pregrasp,monkeypatch,epsilon):
    import arm.sim_batch as sim
    _,sdk,_,_,run=measured_pregrasp
    plan=sim.plan_stroke
    def rounded(*args,**kwargs):
        line=plan(*args,**kwargs)
        line.reference_m[-1,0,3]+=epsilon
        return line
    monkeypatch.setattr(sim,'plan_stroke',rounded)
    reject_first_preview(sdk,{'pregrasp_transfer'},count=2)
    if epsilon<1.e-12:
        run()
        assert len(sdk.moves)==1
    else:
        with pytest.raises(ArmError,match='NATIVE_RETIME_MISMATCH'):
            run()
        assert not sdk.moves and not sdk.requests
