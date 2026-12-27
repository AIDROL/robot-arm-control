"""Read saved pose and images only. Geometry checks never authorize motion."""
from pathlib import Path
import sys, json, argparse
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation as R
from library_plan import ROOT, inputs, radii, gap, settings, fixed_obstacle_problem
from library_ik import IK, height
from arm.geometry import nominal_observation_pose, transform, grasp_pose, release_pose
from arm.m02 import GAP_MM
sys.path.insert(0,str(ROOT.parents[1]))
from simulation.mujoco.g2_gripper import configure_g2, jaw_angle

def stationary(log):
    rows=log['samples']
    cfg=log['setup']
    if not np.allclose(cfg['tcp_offset_mm_rad'],[0,0,172,0,0,0],atol=.001,rtol=0) or not np.allclose(cfg['world_offset_mm_rad'],0,atol=.001):
        raise ValueError('TCP or world offset mismatch')
    if len(rows)<3 or any(r['queue'] or r['state']==1 for r in rows):
        raise ValueError('No stationary pose')
    joints=np.asarray([r['joints'] for r in rows])
    poses=np.asarray([r['tcp'] for r in rows])
    if not np.isfinite(joints).all() or not np.isfinite(poses).all() or np.max(np.ptp(joints,axis=0))>.003 or np.ptp(poses[:,:3,3],axis=0).max()>.0005:
        raise ValueError('Pose changed')
    return poses[-1],joints[-1]

def interpolate(a,b):
    rv=R.from_matrix(b[:3,:3]@a[:3,:3].T).as_rotvec()
    n=max(1,int(np.ceil(max(np.linalg.norm(b[:3,3]-a[:3,3])/.004,np.linalg.norm(rv)/np.deg2rad(1)))))
    for t in np.linspace(0,1,n+1)[1:]:
        yield transform(R.from_rotvec(t*rv).as_matrix()@a[:3,:3],(1-t)*a[:3,3]+t*b[:3,3]),t

def scene(problem,src,rad):
    spec=mj.MjSpec.from_file(str(ROOT.parents[1]/'assets/xarm7_menagerie/xarm7.xml'))
    configure_g2(spec)
    spec.body('link_base').pos=[0,0,0]
    table=-problem['overhead']['base_mounting_height_mm']/1000
    spec.worldbody.add_geom(name='table',type=mj.mjtGeom.mjGEOM_PLANE,size=[1,1,.01],pos=[0,0,table])
    for i,s in src.items():
        if i==5: continue
        half=problem['markers'][str(i)]['height_above_table_mm']/2000
        spec.worldbody.add_geom(name=f'fixed{i}',type=mj.mjtGeom.mjGEOM_CYLINDER,size=[rad[i]/1000,half,0],
                                pos=[s[0]/1000,s[1]/1000,table+half])
    return spec.compile()

def check(folder,top_z):
    problem,src,goal=inputs(folder)
    hw,eye=settings()
    data=json.loads((folder/'stationary-start.json').read_text())
    start,q=stationary(data)
    item=problem['markers']['5']
    spec=item['grasp']
    rad=radii(problem)
    g=goal[5]
    s=src[5]
    gaps={i:float(gap(s[:2],g[:2],v[:2])-rad[5]-rad[i]) for i,v in src.items() if i!=5}
    solver=IK(.172)
    xyz,rot=solver.fk(q)
    fk_delta=float(np.linalg.norm(xyz-start[:3,3])*1000)
    fk_angle=float(np.rad2deg(R.from_matrix(rot@start[:3,:3].T).magnitude()))
    model=scene(problem,src,rad)
    sim=mj.MjData(model)
    marker=transform(R.from_euler('z',s[2],degrees=True).as_matrix(),np.r_[s[:2],top_z]/1000)
    dist=hw['vision']['observation_distance_mm']/1000
    xy=s[:2]/1000
    off=xy-nominal_observation_pose(start,eye,xy,dist)[:2,3]
    heading=np.arctan2(xy[1],xy[0])-np.arctan2(off[1],off[0])
    view=nominal_observation_pose(start,eye,xy,dist,yaw=heading)
    pick=grasp_pose(marker,np.array(spec['marker_to_pinch_mm'])/1000,hw['gripper']['tcp_to_pinch_mm']/1000,
                    hw['grasp']['closing_axis_tcp'],np.deg2rad(item['grasp_yaw_adjustment_deg']))
    place=release_pose(pick,np.linalg.inv(pick)@marker,g[:2]/1000,np.deg2rad(g[2]),hw['placement']['z_offset_mm']/1000)
    transfer=hw['motion']['transfer_tcp_z_mm']/1000
    high=max(start[2,3],transfer)
    pre=hw['motion']['pregrasp_clearance_mm']/1000
    lift=hw['trial_lift']['height_mm']/1000
    op,cl=spec['open_mm'],spec['close_mm']
    steps=[('start',start,op),('above_view',height(view,high),op),('view',view,op),
           ('align',height(pick,transfer),op),('pregrasp',height(pick,pick[2,3]+pre),op),('grasp',pick,op),
           ('close',pick,cl),('trial',height(pick,pick[2,3]+lift),cl),
           ('lift',height(pick,transfer),cl),('transfer',height(place,transfer),cl),
           ('pre_release',height(place,place[2,3]+pre),cl),('release',place,cl),('open',place,op),
           ('retreat',height(place,place[2,3]+hw['motion']['retreat_clearance_mm']/1000),op)]
    margin=180.
    maxstep=0.
    contacts=set()
    near=(1.,'','')
    n=0
    env=[model.geom(f'fixed{i}').id for i in gaps]
    gripper=[j for j in range(model.ngeom) if model.geom_bodyid[j]>=model.body('xarm_gripper_base_link').id and model.geom_contype[j]]
    for (_,a,begin),(label,b,end) in zip(steps,steps[1:]):
        for pose,t in interpolate(a,b):
            new=solver.solve(pose,q)
            if new is None:raise ValueError(f'No IK at {label} {t:.3f}')
            maxstep=max(maxstep,float(np.rad2deg(np.max(abs(new-q)))))
            q=new
            n+=1
            margin=min(margin,float(np.rad2deg(np.minimum(q-solver.low,solver.high-q).min())))
            sim.qpos[:7]=q
            sim.qpos[7:]=jaw_angle((1-t)*begin+t*end)
            mj.mj_forward(model,sim)
            for c in sim.contact:
                def name(k):return model.geom(k).name or model.body(model.geom_bodyid[k]).name
                contacts.add((label,name(c.geom1),name(c.geom2)))
            for j in gripper:
                for k in env:
                    d=mj.mj_geomDistance(model,sim,j,k,near[0],None)
                    if d<near[0]:near=(d,label,model.geom(k).name)
    return dict(only_id=5,hardware_authorized=False,controller_state=data['samples'][-1]['state'],
                top_z_mm=top_z,source_xy_yaw=s.tolist(),goal_xy_yaw=g.tolist(),fk_start_delta_mm=fk_delta,
                fk_start_angle_deg=fk_angle,samples=n,min_joint_margin_deg=margin,max_sample_step_deg=maxstep,
                contacts=sorted(contacts),minimum_gripper_to_static_mm=near[0]*1000,closest_phase=near[1],closest_part=near[2],
                obstacle_projected_gaps_mm=gaps,model_checks_passed=bool(not contacts and min(gaps.values())>=GAP_MM and margin>np.rad2deg(.1) and maxstep<np.rad2deg(.2)),
                tcp_centers_mm={k:(pose[:3,3]*1000).tolist() for k,pose,_ in steps},
                scope='Nominal model, G2 and arm vs table and fixed cylinders. No wrist housing, support frame, wiring, blade contact with ID05 or controller validation. No motion commands.')

def main():
    parser=argparse.ArgumentParser(description='Offline only. Requires a recorded, stationary start.')
    parser.add_argument('folder',type=Path)
    args=parser.parse_args()
    problem,src,goal=inputs(args.folder)
    z=problem['markers']['5']['height_above_table_mm']-problem['overhead']['base_mounting_height_mm']
    results=[check(args.folder,z)]
    historical=ROOT/'logs/20261222T040507904947Z-static-pair/crosscheck.json'
    if historical.is_file():
        prior=json.loads(historical.read_text())
        if prior['tag']==5:
            results.append(check(args.folder,prior['d435_xyz_mm'][2]))
    report=dict(scenarios=['configured','previous_D435_height_only'][:len(results)],checks=results,
                draft=fixed_obstacle_problem(problem,src,[5]),hardware_authorized=False)
    (args.folder/'preflight-05.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    for row in results:print({k:v for k,v in row.items() if k not in ('tcp_centers_mm','scope')})
    return 0 if all(r['model_checks_passed'] for r in results) else 1

if __name__=='__main__':
    raise SystemExit(main())
