"""Offline regressions for the fixed laser, screen and four pickups."""
import json
from pathlib import Path
import numpy as np
import pytest
pytest.importorskip("mujoco")
from library_plan import ROOT, IDS, MOVING, orders, radii, analyze, fixed_obstacle_problem, proposed
from arm.problem import scene_inventory

@pytest.fixture()
def scene():
    prob=json.loads((ROOT.parents[1]/'configs/probe/mzi.json').read_text())
    goal={i:np.array([prob['markers'][str(i)]['target'][k] for k in ('x_mm','y_mm','yaw_deg')],float) for i in IDS}
    src=dict(zip(IDS,map(lambda v:np.array(v,float),[(-331.79,-310.57,3.56),(409.63,-486.70,-178.06),
                 (399.99,-3.18,-2.4),(234.05,-223.99,1.99),(402.83,-190.23,-2.35),(242.82,-21.57,3.59)])))
    return prob,src,goal

def test_screen_fixed_in_every_order(scene):
    p,s,g=scene
    candidates=orders(s,g,radii(p),p)
    assert candidates
    for c in candidates:
        assert set(c['order'])==set(MOVING)
        assert c['order'].index(5)<c['order'].index(4)
    s[2]=g[5]
    assert not orders(s,g,radii(p),p)

def test_draft_retains_obstacle_and_no_signoff(scene):
    p,s,g=scene
    job=fixed_obstacle_problem(p,s,[5,21,22,4])
    assert set(scene_inventory(job))==set(IDS)
    assert '2' not in job['markers'] and '2' in p['markers']
    assert [r['marker_id'] for r in job['fixed_markers']]==[1,2]
    assert job['fixed_markers'][0]['xy_mm']==s[1][:2].tolist()
    assert job['fixed_markers'][1]['xy_mm']==s[2][:2].tolist()
    assert job['fixed_markers'][1]['base_size_mm'] is None
    single=fixed_obstacle_problem(p,s,[5])
    assert set(single['markers'])=={'5'} and len(single['fixed_markers'])==5
    with pytest.raises(ValueError):
        fixed_obstacle_problem(p,s,[1,5])
    assert job['camera_crosscheck_verified'] is False and job['registration_status']=='unconfirmed'
    with pytest.raises(ValueError):
        fixed_obstacle_problem(p,s,[5,1,2,22,4])

def test_two_scenes_check_ik_without_controller(scene,monkeypatch):
    from arm.xarm import XArm
    monkeypatch.setattr(XArm,'connect',lambda *a,**kw: pytest.fail('controller access'))
    p,s,g=scene
    now=analyze(p,s,g)
    later=analyze(p,proposed(s,p),g)
    assert s[21][1]==-190.23
    assert 2 not in later['standalone_ik']
    assert 1 not in later['standalone_ik']
    assert later['source_xy_yaw'][1]==s[1].tolist()
    assert now['candidate']['min_gap_mm']>=5
    s[1]=g[5].copy()
    assert not orders(s,g,radii(p),p)
    assert all(it['found'] for it in now['candidate']['ik'])
    assert later['source_xy_yaw'][2]==s[2].tolist()



def test_read_only_start_gate():
    from preflight_05 import stationary
    frame=dict(queue=0,state=5,joints=[0.]*7,tcp=np.eye(4).tolist())
    log=dict(setup=dict(tcp_offset_mm_rad=[0,0,172,0,0,0],world_offset_mm_rad=[0]*6),
             samples=[frame.copy() for _ in range(5)])
    assert stationary(log)[1].shape==(7,)
    log['samples'][2]['queue']=1
    with pytest.raises(ValueError):
        stationary(log)
    log['samples'][2]['queue']=0
    log['samples'][2]['joints']=[.1]*7
    with pytest.raises(ValueError):
        stationary(log)
