"""Independent 100/50 profile. Historical photos and simulated devices only."""
import json
from contextlib import contextmanager

import numpy as np
import pytest

import mzi_autoarm as app
import mzi_six as six
import mzi_sim_replay as history
from arm.autoarm import compile_native
from arm.config import Motion
from arm.geometry import ArmError, marker_pose, wrap_yaw, yaw_of
from arm.joint_trace import CURRENT, JointTrace
from arm.photo_pose import require_photo
from arm.pick_place import PickPlace
from arm.sim_batch import plan_stroke
from arm.sim_joint import SimJointPlanner
from arm.xarm import XArm, sdk_pose
from test_mzi_autoarm import batch, controller, five, no_hardware, trace
from test_native_same_rate_cycle import firmware_double


@pytest.mark.parametrize('action', ['run','replay'])
def test_mutually_exclusive_profiles(action):
    with pytest.raises(SystemExit) as exc:
        app.main([action,'21','--speed-100','--speed-160'])
    assert exc.value.code == 2
    with pytest.raises(ValueError,match='100/50'):
        six.direct({},unified=True,sim_control=True,speed_100=True)


@pytest.mark.parametrize('scope', ['21','six'])
def test_profile_confirmation_and_preparation(batch,monkeypatch,tmp_path,scope):
    b=six.bench
    assert app.main(['run',scope,'--speed-100'])==1  # bare VERIFIED is insufficient
    assert not batch.moves and not batch.scans.called
    monkeypatch.setattr('builtins.input',lambda prompt:'VERIFIED 100/50')
    @contextmanager
    def capture(self,cfg):
        assert self.native_scope==scope and b.SESSION_MZI_SPEED_100.get()
        assert not b.SESSION_MZI_SPEED_160.get()
        token=CURRENT.set(self)
        try:
            yield self
        finally:
            CURRENT.reset(token)
    monkeypatch.setattr(JointTrace,'capture',capture)
    def prepare(args):
        source=b.SESSION_SIM_CONTROL.get()[0]
        tasks=tmp_path/'jobs'
        b.plan_michelson('--write-tasks',str(tasks),'--smooth','--transit-only','--speed-scale','2',problem=source)
        job=b.Job.model_validate_json((tasks/'task-id21.json').read_text())
        cfg,_,_=b.prepare(job,b.XY(x_mm=280.,y_mm=-345.),tmp_path)
        assert cfg.motion.mzi_speed_100 and cfg.motion.speed_mm_s==100.
        assert not cfg.motion.native_fast_empty and cfg.motion.max_joint_speed_rad_s==np.deg2rad(50.)
        return 0
    monkeypatch.setattr(b,'main',prepare)
    assert app.main(['run',scope,'--speed-100'])==0
    review=json.loads((tmp_path/'site-review.json').read_text())
    assert review['speed_100'] and not review['speed_160'] and not review['native_fast_empty']
    assert not b.SESSION_MZI_SPEED_100.get() and not b.SESSION_MZI_SPEED_160.get()
    assert not batch.moves and not batch.scans.called


def test_restrict_high_at_low_z_and_no_boost():
    problem=six.read(six.PROBLEM)
    scan,start,q,_=history.inputs(problem,'1801')
    default=history.flows_for(problem,{21:scan[21]},unified=True,native=True)[21].config.motion
    with pytest.raises(ValueError):
        default.high_speed_profile(speed_100=True)
    m=default.high_speed_profile(native=True,speed_100=True)
    for change in (dict(native_fast_empty=True),dict(mzi_speed_160=True),dict(joint_acceleration_rad_s2=.6),
                   dict(max_joint_speed_rad_s=np.deg2rad(51.)),dict(speed_mm_s=101.)):
        with pytest.raises(ValueError):
            Motion.model_validate(dict(m.model_dump(),**change))
    goal=start.copy()
    goal[2,3]=.32
    model=SimJointPlanner()
    assert m.empty_leg_speed('park',start,goal)==.04
    assert plan_stroke(model,q,start,goal,m,.02,.03).metrics['joint_limit_rad_s']==np.deg2rad(10.)
    with pytest.raises(ArmError,match='SPEED_LIMIT'):
        plan_stroke(model,q,start,goal,m,.1,.03)
    with pytest.raises(ArmError,match='SPEED_LIMIT'):
        XArm.check_direct_rates([('lift',goal,.1,.03)],m)
    goal=start.copy()
    goal[0,3]+=.025
    assert m.empty_leg_speed('pregrasp_transfer',start,goal)==.1
    with pytest.raises(ArmError,match='ACCELERATION_LIMIT'):
        XArm.check_direct_rates([('pregrasp_transfer',goal,.1,.09)],m)
    with pytest.raises(ArmError,match='ACCELERATION_LIMIT'):
        compile_native(model,plan_stroke(model,q,start,goal,m,.1,.09),m,'transfer',carrying=True)


@pytest.mark.parametrize('scope', ['21','six','remaining','measured_finish','measured_initial','1844'])
def test_planned_and_simulated_batch_28101(monkeypatch,trace,tmp_path,scope):
    # Replay both CLI scopes through the same IK, guard and firmware checks as dispatch.
    problem=six.read(six.PROBLEM)
    scene={'measured_finish':'1839','measured_initial':'1836','1844':'1844'}.get(scope,'1801')
    scan,start,q,_=history.inputs(problem,scene)
    trace.native_scope='21' if scope=='21' else 'six'
    monkeypatch.setattr(app.bench,'log_directory',lambda _:tmp_path)
    plan,_=app.replay(problem,scene,scope=='21',False,speed_100=True,after21=scope=='remaining',plots=False)
    if scope=='remaining':
        g=problem['markers']['21']['target']
        scan[21].update(xy_mm=[g['x_mm'],g['y_mm']],yaw_deg=g['yaw_deg'])
    assert plan['profile']=='100/50' and plan['clearance']['passed'] and not plan['hardware_authorized']
    assert set(plan['order'])==({'21':{21},'remaining':set(scan)-{21},'six':set(scan),
                                 'measured_finish':set(scan)-{21},'measured_initial':set(scan),'1844':set(scan)}[scope])
    assert plan['empty_transit_acceleration_limit_mm_s2']==30
    flows=history.flows_for(problem,scan,unified=True,native=True,speed_100=True)
    monkeypatch.setattr(five,'SCAN',{i:(*r['xy_mm'],r['base_z_mm'],r['yaw_deg']) for i,r in scan.items()})
    moves=[]
    for part in plan['parts']:
        i=part['marker_id']
        trace.marker=i
        cfg=flows[i].config
        cfg=cfg.model_copy(update={'motion':cfg.motion.model_copy(update={
            'observation_reference_z_mm':scan[i]['base_z_mm'],'observation_rpy_deg':(180.,0.,0.)})})
        arm,frames=five.connection(cfg,sdk_pose(start))
        sdk=controller(arm,start,q)
        sdk.version_number=(2,8,101)
        firmware_double(sdk,arm)
        x,y,z,yaw=five.SCAN[i]
        sdk.marker_on_table=marker_pose(np.array([x,y,z])/1000.,np.deg2rad(yaw))
        flow=PickPlace(cfg,arm,frames,lambda _:None,confirm_motion=lambda *_:True,auto_once=True,
                       short_legs=True,staged_view=True,planned_observation_yaw=np.deg2rad(part['observation_deg']),
                       planned_observation_style=part['observation_style'],planned_grasp_flip=part['grasp_flipped'])
        result=flow.pick_place()
        assert result['motion_completed'] and result['grasp_verified'] and not arm.carrying
        assert abs(np.degrees(wrap_yaw(yaw_of(sdk.marker_on_table)-cfg.task.target_yaw_rad)))<3.
        assert np.linalg.norm(sdk.marker_on_table[:2,3]-cfg.task.target_xy_m)<.004
        if i==plan['order'][-1]:
            assert flow.park_after_release()['park_completed']
        assert len(sdk.requests)==len(sdk.moves)
        assert any(stage=='transfer' and held for _,stage,held,*_ in sdk.moves)
        for kind,stage,held,args,kw in sdk.moves:
            if kind=='MoveJ':
                assert not held and kw['speed']<=np.deg2rad(50.) and kw['mvacc']<=.5
            else:
                cap={'release_height':5.,'trial_lift':5.,'grasp_approach':5.,
                     'lower':20.,'grasp_clearance':20.,'lift':20.,'retreat':40.}.get(stage,100.)
                assert kw['speed']<=cap
                if stage!='release_height':
                    assert kw['mvacc']<=30.
                if kw['speed']>40.:
                    assert abs(args[2]-400.)<=1.
        moves.extend(sdk.moves)
        start,q=arm.read_tcp_pose(),arm.read_joint_angles()
    require_photo(start,q)
    assert any(stage=='transfer' and k['speed']>40. for _,stage,_,_,k in moves)
    if scope == '1844':
        assert any(row['marker']==1 and row['stage']=='pregrasp_transfer' and
                   row['kind']=='MoveJ' and row['posture_j1_delta_deg'] < -10.
                   for row in plan['commands'])
        assert any(kind=='MoveJ' and stage=='pregrasp_transfer' and not held
                   for kind,stage,held,*rest in moves)
    assert len(moves)==trace.segment
