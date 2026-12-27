"""Offline coverage of the independent six-item CLI profile and measured scene."""
from contextlib import contextmanager
import json

import numpy as np
import pytest

import mzi_autoarm as app
import mzi_sim_replay as sim
import mzi_six as six
from arm.joint_trace import CURRENT, JointTrace
from arm.geometry import ArmError, marker_pose, wrap_yaw, yaw_of
from arm.photo_pose import require_photo
from arm.pick_place import PickPlace
from arm.xarm import sdk_pose
from test_mzi_autoarm import batch, controller, five, no_hardware, trace
from test_native_same_rate_cycle import firmware_double


@pytest.mark.parametrize("action", ["run","replay"])
def test_six_profile_exclusions(action):
    for args in (["21","--speed-300"], ["six","--speed-adaptive","--speed-300"], ["21","--speed-200"], ["six","--speed-100","--speed-200"],
                 ["six","--speed-160","--speed-200"], ["21","--speed-adaptive"],
                 ["six","--speed-100","--speed-adaptive"], ["six","--speed-160","--speed-adaptive"],
                 ["six","--speed-200","--speed-adaptive"]):
        with pytest.raises(SystemExit) as error:
            app.main([action,*args])
        assert error.value.code == 2
    with pytest.raises(ValueError,match="200/80"):
        six.direct({},unified=True,sim_control=True,native_scope='21',speed_200=True)
    with pytest.raises(ValueError,match="200/80"):
        sim.flows_for({}, {}, unified=True,speed_200=True)


def test_2018_photo_inputs():
    scan,_,_,source=sim.inputs(six.read(six.PROBLEM),'2018')
    assert set(scan)==set(source['pending'])=={1,2,4,5,21,22}
    assert '20261225T1218' in source['snapshot']
    assert '20261225T121858' in source['seed_log']


@pytest.mark.parametrize("adaptive,rapid", [(False,False),(True,False),(True,True)])
def test_confirm_and_reset(batch,monkeypatch,tmp_path,adaptive,rapid):
    flag = '--speed-adaptive' if adaptive else '--speed-200'
    wrong = 'VERIFIED 200/80' if adaptive else 'VERIFIED 100/50'
    token = 'VERIFIED 200/80/100/10' if adaptive else 'VERIFIED 200/80'
    if rapid:
        flag,wrong,token = '--speed-300','VERIFIED 200/80/100/10','VERIFIED 300/100/200/40/20'
    bench=six.bench
    monkeypatch.setattr('builtins.input',lambda _: wrong)
    assert app.main(['run','six',flag]) == 1
    assert not batch.moves and not batch.scans.called
    monkeypatch.setattr('builtins.input',lambda _: token)

    @contextmanager
    def capture(self,cfg):
        assert self.native_scope == 'six'
        assert bench.SESSION_MZI_SPEED_200.get() is not adaptive
        assert bench.SESSION_MZI_SPEED_ADAPTIVE.get() is (adaptive and not rapid)
        assert bench.SESSION_MZI_SPEED_300.get() is rapid
        assert not bench.SESSION_MZI_SPEED_100.get() and not bench.SESSION_MZI_SPEED_160.get()
        tok=CURRENT.set(self)
        try:
            yield self
        finally:
            CURRENT.reset(tok)
    monkeypatch.setattr(JointTrace,'capture',capture)
    def prepare(args):
        source=bench.SESSION_SIM_CONTROL.get()[0]
        tasks=tmp_path/'jobs'
        bench.plan_michelson('--write-tasks',str(tasks),'--smooth','--transit-only','--speed-scale','2',problem=source)
        job=bench.Job.model_validate_json((tasks/'task-id21.json').read_text())
        cfg,_,_=bench.prepare(job,bench.XY(x_mm=280.,y_mm=-345.),tmp_path)
        motion=cfg.motion
        assert motion.mzi_speed_adaptive is adaptive
        assert motion.mzi_speed_300 is rapid
        assert motion.mzi_speed_200 and motion.speed_mm_s==(300. if rapid else 200.)
        assert not motion.mzi_speed_100 and not motion.mzi_speed_160
        assert motion.max_joint_speed_rad_s==np.deg2rad(100. if rapid else 80.)
        assert motion.joint_acceleration_rad_s2==.5
        return 0
    monkeypatch.setattr(bench,'main',prepare)
    assert app.main(['run','six',flag])==0
    review=json.loads((tmp_path/'site-review.json').read_text())
    assert review['speed_200'] is not adaptive and review['speed_adaptive'] is (adaptive and not rapid)
    assert review['speed_300'] is rapid
    assert not bench.SESSION_MZI_SPEED_300.get()
    assert not review['speed_100'] and not review['speed_160']
    assert not bench.SESSION_MZI_SPEED_ADAPTIVE.get()
    assert not bench.SESSION_MZI_SPEED_200.get()
    assert not batch.moves and not batch.scans.called


@pytest.mark.parametrize("adaptive,rapid,scene", [
    (False,False,'2018'), (True,False,'2018'), (True,True,'2018'), (True,True,'2109')])
def test_sdk_cycle_2018(monkeypatch,trace,tmp_path,adaptive,rapid,scene):
    profile = dict(speed_300=True) if rapid else dict(speed_adaptive=True) if adaptive else dict(speed_200=True)
    vertical_limit = 200. if rapid else 100. if adaptive else 20.
    approach_limit = 40. if rapid else 10. if adaptive else 5.
    problem=six.read(six.PROBLEM)
    scan,start,q,_=sim.inputs(problem,scene)
    monkeypatch.setattr(app.bench,'log_directory',lambda _:tmp_path)
    plan,_=app.replay(problem,scene,False,False,plots=False,**profile)
    assert plan['profile']==('300/100/200/40/20' if rapid else '200/80/100/10' if adaptive else '200/80')
    assert plan['clearance']['passed'] and not plan['hardware_authorized']
    assert len(plan['order'])==6 and set(plan['order'])==set(scan)
    screen = next(r for r in plan['commands'] if r['marker']==5 and r['stage']=='transfer')
    assert screen['kind']=='MoveL'
    if scene=='2018':
        assert screen['ideal_s'] < 20. < screen['slower_candidate_s']
        assert screen['kwargs']['speed'] <= 100. and screen['kwargs']['mvacc'] <= 30.
    assert plan['empty_transit_acceleration_limit_mm_s2']==150
    assert plan['loaded_transit_acceleration_limit_mm_s2']==60
    flows=sim.flows_for(problem,scan,unified=True,native=True,**profile)
    monkeypatch.setattr(five,'SCAN',{i:(*r['xy_mm'],r['base_z_mm'],r['yaw_deg']) for i,r in scan.items()})
    moves=[]
    vertical = {'grasp_clearance','lift','lower'}
    if adaptive:
        assert plan['vertical_limit_mm_s']==vertical_limit and plan['grasp_approach_limit_mm_s']==approach_limit
        checked = [r for r in plan['commands'] if r['stage'] in vertical]
        assert len(checked)==18
        for row in checked:
            assert row['ideal_s']==pytest.approx(min(row['vertical_options_s']))
            assert row['kwargs']['speed'] <= vertical_limit and row['kwargs']['mvacc'] <= 30.
        assert any(row['ideal_s'] < row['vertical_options_s'][0] for row in checked)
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
                assert not held and kw['speed']<=np.deg2rad(100. if rapid else 80.) and kw['mvacc']<=.5
            else:
                if stage in vertical:
                    assert held == (stage != 'grasp_clearance')
                    assert kw['speed'] <= vertical_limit and kw['mvacc'] <= 30.
                elif stage == 'grasp_approach':
                    assert not held and 0 < kw['speed'] <= approach_limit
                    assert kw['speed'] == pytest.approx(np.sqrt(40.*20.) if rapid else approach_limit)
                    assert kw['mvacc'] <= 20.
                elif stage in ('release_height', 'trial_lift_motion'):
                    assert kw['speed'] <= (20. if rapid else 5.)
                elif stage == 'retreat':
                    assert kw['speed'] <= 40.
                elif kw['speed']>40.:
                    assert abs(args[2]-400.)<=1.
                    assert kw['mvacc']<=(60. if held else 150.)
        moves.extend(sdk.moves)
        start,q=arm.read_tcp_pose(),arm.read_joint_angles()
    require_photo(start,q)
    assert len(moves)==trace.segment
    if rapid and scene=='2109':
        returns = [r for r in plan['commands'] if 'empty_return_options_s' in r]
        assert len(returns)>=3
        assert all(r['ideal_s']==pytest.approx(min(r['empty_return_options_s'])) for r in returns)
        assert any(r['ideal_s']+1 < r['empty_return_options_s'][0] for r in returns)
        assert all(kw['mvacc'] <= 150. for kind,stage,held,args,kw in moves
                   if stage=='observation_move' and kind=='MoveL' and not held)
    if rapid:
        for stage in ('trial_lift_motion', 'release_height'):
            rates = [kw['speed'] for _,label,_,_,kw in moves if label==stage]
            assert len(rates)==6 and max(rates)<=20. and min(rates)>5.
    if adaptive:
        z_rates = [kw['speed'] for _,stage,_,_,kw in moves if stage in vertical]
        assert len(z_rates) == 18 and min(z_rates) < 40. < max(z_rates)
        assert len(moves) == len(plan['commands']) == (75 if scene=='2109' else 74)
        assert sum(stage == 'grasp_approach' for _,stage,*_ in moves) == 6
    assert any(held and stage=='transfer' and kw['speed']>100. for _,stage,held,_,kw in moves)


def test_200_empty_entry_uses_low_strokes_and_same_bench(monkeypatch):
    from test_mzi_entry_g2 import origin
    from mzi_photo import entry_strokes
    from arm.native_linear import require_default_ik, FIRMWARE
    from types import SimpleNamespace
    problem=six.read(six.PROBLEM)
    scan,_,_,_=sim.inputs(problem,'2018')
    cfg=sim.flows_for(problem,scan,unified=True,native=True,speed_200=True)[21].config
    sdk=SimpleNamespace(version_number=FIRMWARE)
    arm=SimpleNamespace(sdk=sdk,_call=lambda *_:[[0.]*7,[1.]*7])
    require_default_ik(arm)
    sdk.version_number=(2,8,100)
    with pytest.raises(ArmError):
        require_default_ik(arm)
    start,seed=origin()
    steps=entry_strokes(start,seed,cfg.motion,native=True,native_scope='six',timed_model=True)
    assert len(steps)==3
    assert all(v<=.020 and a<=.030 for _,_,v,a in steps)
    assert steps[0][1][2,3]==.4
    np.testing.assert_allclose(steps[0][1][:2,3],start[:2,3],atol=1.e-8)


def test_adaptive_rejects_wrong_geometry_and_payload():
    from arm.autoarm import compile_native
    from arm.sim_batch import plan_stroke
    from arm.sim_joint import SimJointPlanner
    from arm.xarm import XArm

    problem = six.read(six.PROBLEM)
    scan, start, q, _ = sim.inputs(problem, '2018')
    motion = sim.flows_for(problem, scan, unified=True, native=True, speed_adaptive=True)[21].config.motion
    planner = SimJointPlanner()
    goal = start.copy()
    goal[2, 3] -= .150
    for phase, rate, acc in [('lift', .100, .030), ('lower', .101, .030), ('lower', .100, .031)]:
        with pytest.raises(ArmError, match='INVALID_ADAPTIVE_VERTICAL'):
            plan_stroke(planner, q, start, goal, motion, rate, acc, stage=phase)
    diagonal = goal.copy()
    diagonal[0, 3] += .002
    with pytest.raises(ArmError, match='INVALID_ADAPTIVE_VERTICAL'):
        plan_stroke(planner, q, start, diagonal, motion, .100, .030, stage='lower')
    for phase, rate in [('retreat', .050), ('grasp_approach', .011),
                        ('trial_lift', .006), ('release_height', .006)]:
        with pytest.raises(ArmError, match='SPEED_LIMIT'):
            XArm.check_direct_rates([(phase, goal, rate, .020)], motion)
    line = plan_stroke(planner, q, start, goal, motion, .100, .030, stage='lower')
    assert line.metrics['joint_limit_rad_s'] == pytest.approx(np.deg2rad(10.))
    with pytest.raises(ArmError, match='INVALID_ADAPTIVE_VERTICAL'):
        compile_native(planner, line, motion, 'lower', timed_model=True,
                       carrying=False, feedback_fk=planner.fk)
    with pytest.raises(ArmError, match='NATIVE_LINEAR_PROFILE'):
        compile_native(planner, line, motion, 'lower', timed_model=False, carrying=True)
    with pytest.raises(ArmError, match='INVALID_ADAPTIVE_APPROACH'):
        compile_native(planner, line, motion, 'grasp_approach', timed_model=True)
