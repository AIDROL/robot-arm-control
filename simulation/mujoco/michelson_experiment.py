"""One persistent scene: stage modules -> visual assembly -> FAT -> interference."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from . import line_assembly as scene
from . import fat_mechanics as mechanics
from .fixed_mirror import BODY_HEIGHT, MIRRORS, OPTICAL_CENTER, add_fixed_mirror, uses_fixed_fat
from .housing_profile import STL
from .selected_housing import add_mount_targets
from .vision_pick_place import reserve_output_directory,run as place,require_pose
from .scene_recording import StateRecorder
from .timing import positive_speed
from . import lab_workbench

CONFIG=Path(__file__).resolve().parents[2]/'configs/optical_setups/michelson_full.json'
BASE_ATTRACTION_FORCE_N = 11.0


def load_layout(path=CONFIG):
    config=json.loads(Path(path).read_text())
    if config['schema_version']!='michelson-full-assembly-v1':raise ValueError('Unknown Michelson assembly schema')
    if tuple(c['id'] for c in config['components'])!=tuple(n for n,_ in scene.COMPONENTS):raise ValueError('Inventory order mismatch')
    bench_geometry = config.get('bench_capture', config).get('part_geometry', {})
    targets={}
    for item in config['components']:
        R=Rotation.from_euler('z',item['yaw_rad']).as_matrix()
        is_fixed_mirror = uses_fixed_fat(config) and item['id'] in MIRRORS
        offset = OPTICAL_CENTER if is_fixed_mirror else (0., .004, -.014)
        if config.get('standard_optics_hardware') and item['role'] == 'splitter':
            from .standard_optics import splitter_geometry
            _, offset = splitter_geometry(item.get('splitter_optics_yaw_deg', 0.))
        T=np.eye(4);T[:3,:3]=R;T[:3,3]=np.array(item['optical_center_world_m'])-R@np.array(offset)
        height = T[2,3]-scene.TABLE_Z
        if item['id'] in bench_geometry:
            marker = bench_geometry[item['id']]
            if not np.isclose(height + marker['marker_in_body_m'][2], marker['height_above_table_m'], atol=1e-6):
                raise ValueError('Bench label height and model support height must agree')
        elif is_fixed_mirror and not np.isclose(height, BODY_HEIGHT, atol=1e-6):
            raise ValueError('Fixed FAT optical height must match its CAD support rod')
        if not uses_fixed_fat(config) and abs(height-STL.body_height)>1e-6:
            raise ValueError('Post height mismatch')
        if config.get('workbench_profile') == lab_workbench.PROFILE:
            if (np.any(T[:2, 3] - .027 < lab_workbench.TABLE_MIN)
                    or np.any(T[:2, 3] + .027 > lab_workbench.TABLE_MAX)):
                raise ValueError(f"Target outside lab bench: {item['id']}")
        elif np.any(abs(T[:2,3]-[0,.13])>[.53,.47]):raise ValueError('Target outside supported table')
        targets[item['id']]=T
    return config,targets


def make_scene(config,targets):
    fixed = uses_fixed_fat(config)
    capture = config.get('bench_capture')
    marker_ids = config.get('marker_ids') if capture is None else capture['marker_ids']
    bench_geometry = (capture or config).get('part_geometry', {})
    carrier_ids = {**config.get('carrier_step_ids', {}), **config.get('carrier_proxy_ids', {})}
    fixed_components = tuple(config.get('fixed_components', ()))
    components = tuple(item['id'] for item in config['components']
                       if marker_ids is None or item['id'] in marker_ids)

    def configure(spec):
        if config.get('workbench_profile') == lab_workbench.PROFILE:
            lab_workbench.apply_layout(spec, scene.TABLE_Z)
        if capture is not None and 'base_mounting_height_m' in capture:
            spec.body('link_base').pos[2] = scene.TABLE_Z + capture['base_mounting_height_m']
        tool = (capture or config).get('simulation_tool')
        if tool is not None:
            from .g2_gripper import configure_g2
            configure_g2(spec)
            tcp_z = float(tool['tcp_offset_mm']) / 1000.
            pinch = np.array([0., 0., tcp_z])
            spec.site('pinch_center').pos = pinch
            hand_eye = np.asarray(tool['T_tcp_from_camera'], dtype=float)
            camera = spec.camera('wrist_rgbd')
            camera.pos = pinch + hand_eye[:3, 3]
            camera.alt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT
            usd_axes = hand_eye[:3, :3] @ np.diag([1., -1., -1.])
            camera.quat = Rotation.from_matrix(usd_axes).as_quat()[[3, 0, 1, 2]]
        if not fixed:
            mechanics.modify(spec)
            for label in ('lower','upper'):
                mesh=spec.mesh(label+'_hex');vertices=np.array(mesh.uservert).reshape(-1,3)
                vertices[:,1]*=config['driver_half_length_m']/.016;mesh.uservert=vertices.ravel()
                spec.joint(label+'_motor_joint').range=[-20,20]
                spec.actuator(label+'_motor').ctrlrange=[-20,20]
                spec.joint(label+'_knob_joint').frictionloss=config['knob_frictionloss_Nm']
            if config.get('fat_mechanical_profile') == 'cad_v1_matching_fixture':
                from .fat_cad_mechanics import configure
                configure(spec)
            spec.body('fat').pos=[*config['fat_staging_xy_m'],.805]
        for index,item in enumerate(config['components']):
            name=item['id']
            if name not in components:
                continue
            body=spec.body(name)
            staging = config.get('staging_poses', {}).get(name)
            staging_z = targets[name][2,3] if fixed else .874
            body.pos=[(-.3+.15*index),.50,staging_z] if staging is None else staging['position_m']
            body.quat=[1,0,0,0] if staging is None else staging['quaternion_wxyz']
            if name in fixed_components:
                target = targets[name]
                body.pos = target[:3, 3]
                body.quat = Rotation.from_matrix(target[:3, :3]).as_quat()[[3, 0, 1, 2]]
            marker = bench_geometry.get(name)
            if marker is not None:
                from .global_camera import TOP_EDGE
                top = spec.site(f'{name}_top_marker')
                old_origin = np.asarray(top.pos).copy()
                origin = np.asarray(marker['marker_in_body_m'])
                yaw = marker['marker_yaw_in_body_deg']
                graphic = Rotation.from_euler('z', yaw - 90., degrees=True)
                scale = (marker['marker_size_mm'] / 1000. / TOP_EDGE if marker.get('marker_size_mm') else 1.)
                for tile in tuple(body.geoms):
                    if tile.name.startswith(f'{name}_top_aruco_'):
                        if name in carrier_ids:
                            spec.delete(tile)
                            continue
                        delta = (np.asarray(tile.pos) - old_origin) * [scale, scale, 1.]
                        tile.pos = origin + graphic.apply(delta)
                        tile.quat = graphic.as_quat()[[3,0,1,2]]
                        tile.size[:2] *= scale
                top.pos = origin
                top.quat = Rotation.from_euler('z', yaw, degrees=True).as_quat()[[3,0,1,2]]
            standard = fixed and config.get('standard_optics_hardware') and name not in MIRRORS
            if fixed and name in MIRRORS:
                support_height = staging_z - scene.TABLE_Z if marker is not None else BODY_HEIGHT
                add_fixed_mirror(spec, body, name, config.get('fixed_fat_alignment'), body_height=support_height,
                                 replace_carrier=name in carrier_ids)
            elif standard:
                from .standard_optics import add_standard_module
                add_standard_module(spec, body, name, item['role'], staging_z-scene.TABLE_Z,
                                    splitter_optics_yaw_deg=item.get('splitter_optics_yaw_deg', 0.))
            elif name != 'mirror':
                add_mount_targets(spec,body,name)
            if name in carrier_ids:
                marker_id = carrier_ids[name]
                legacy = spec.geom(f'{name}_visual')
                if legacy is not None:
                    spec.delete(legacy)
                mesh_name = f'{name}_ID{marker_id:02d}_carrier'
                asset = Path(__file__).resolve().parents[2] / 'assets/fixed_carriers' / f'ID{marker_id:02d}.npz'
                with np.load(asset, allow_pickle=False) as mesh:
                    for suffix, key, color in (
                        ('', '', [.025, .026, .03, 1.]),
                        ('_white_rim', 'rim_', [.95, .95, .95, 1.]),
                        ('_white_relief', 'relief_', [.95, .95, .95, 1.]),
                    ):
                        label = mesh_name + suffix
                        spec.add_mesh(name=label, uservert=mesh[key+'points'].ravel(),
                                      userface=mesh[key+'faces'].ravel())
                        body.add_geom(name=label, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=label,
                                      rgba=color, contype=0, conaffinity=0, mass=0.)
                body.add_geom(name=mesh_name+'_black_marker_plate', type=mujoco.mjtGeom.mjGEOM_BOX,
                              pos=[0., 0., .05225], size=[.030, .030, .00025],
                              rgba=[.025, .026, .03, 1.], contype=0, conaffinity=0, mass=0.)
            if fixed and name not in MIRRORS and not standard:
                extension = staging_z - scene.TABLE_Z - STL.body_height
                base = spec.geom(f'{name}_magnetic_base')
                post = spec.geom(f'{name}_support_post')
                base.pos[2] -= extension
                post.pos[2] -= extension / 2
                post.size[1] += extension / 2
                post.mass *= post.size[1] / .024
                spec.site(f'{name}_support_bottom').pos[2] -= extension
            if item['role'] in ('laser', 'detector'):
                from simulation.optical_device_visuals import add_mjcf_device
                add_mjcf_device(body, name, item['role'], config['detector_window_m'])
                # Hide obsolete generic mirror-mount visuals; retain every
                # collision shape and its original physical parameters.
                frame = spec.body(name+'_internal_frame')
                if frame is not None:
                    for proxy in frame.geoms:
                        proxy.rgba[3] = 0.
            elif name != 'mirror' and not standard and not (fixed and name in MIRRORS):
                colors={'laser':[.3,.05,.05,1.],'splitter':[.3,.8,1.,.35],
                    'reference_mirror':[.8,.85,.9,1.],'detector':[.03,.03,.03,1.]}
                body.add_geom(name=name+'_optical_face',type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    pos=[0,.004,-.014],quat=[2**-.5,2**-.5,0,0],size=[.011,.0005],
                    rgba=colors[item['role']],contype=0,conaffinity=0,mass=0)
            # Kinematic holding represents a switchable magnetic base, engaged only
            # after contact-supported placement, at the attained pose (never a target snap).
            if name not in fixed_components:
                spec.add_equality(name=name+'_base_latch',type=mujoco.mjtEq.mjEQ_WELD,
                    name1='world',name2=name,objtype=mujoco.mjtObj.mjOBJ_BODY,active=False,
                    data=[0,0,0,0,0,0,1,0,0,0,1],solref=[.002,1],solimp=[.999,.9999,.0001,.5,2])
            marker=spec.geom('target_'+name);marker.pos[:2]=targets[name][:2,3]
            marker.quat=Rotation.from_matrix(targets[name][:3,:3]).as_quat()[[3,0,1,2]]
        if not fixed:
            bias=Rotation.from_euler('xz',[.00035,-.0003])
            spec.site('mirror_optical_axis').quat=(bias*Rotation.from_euler('x',-np.pi/2)).as_quat()[[3,0,1,2]]
            spec.geom('mirror_disc').quat=(bias*Rotation.from_euler('x',np.pi/2)).as_quat()[[3,0,1,2]]
    return scene.make_scene(randomize=False,include_fat=not fixed,vision=True,mount_proxies=False,fat_key_proxies=False,
                            target_xs=tuple(targets[name][0,3] for name in components),spec_modifier=configure,
                            component_names=components,component_marker_ids=marker_ids,
                            fixed_components=tuple(name for name in fixed_components if name in components))


def latch_base(model,data,name):
    equality=model.equality(name+'_base_latch').id
    if data.eq_active[equality]:return
    pads={model.geom(f'{s}_finger_pad_{i}').id for s in ('left','right') for i in (1,2)}
    geoms=set(scene.component_collision_geoms(model,name));table=model.geom('workbench').id
    force=np.zeros(6);table_force=0.;pad_force=0.
    for i,c in enumerate(data.contact[:data.ncon]):
        a,b=int(c.geom1),int(c.geom2)
        if geoms.intersection((a,b)):
            mujoco.mj_contactForce(model,data,i,force)
            if table in (a,b):table_force+=max(0.,float(force[0]))
            if pads.intersection((a,b)):pad_force+=max(0.,float(force[0]))
    if table_force<.02 or pad_force>.05:raise RuntimeError('BASE_LATCH_REQUIRES_RELEASED_TABLE_SUPPORT:'+name)
    before=data.qpos.copy()
    model.eq_data[equality,3:6]=data.body(name).xpos
    model.eq_data[equality,6:10]=data.body(name).xquat
    data.eq_active[equality]=1
    mujoco.mj_forward(model,data)
    if not np.array_equal(before,data.qpos):raise RuntimeError('Latch unexpectedly changed generalized positions')


def run(output,view=False,assembly_only=False,resume=None,speed=1.):
    speed=positive_speed(speed)
    output=reserve_output_directory(Path(output));config,targets=load_layout()
    m=make_scene(config,targets);d=mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m,d,m.key('home').id);mujoco.mj_forward(m,d)
    result={'success':False,'scope':'one persistent dynamic scene, empty experiment area with staged modules','placements':[],
            'started_from_empty_area':resume is None,
            'requested_view_speed':speed,
            'base_holding':f'{BASE_ATTRACTION_FORCE_N:g} N contact-enabled attraction proxy during release, then ideal rigid latch at achieved pose; no magnetic field simulation',
            'config':config,'events':[]};viewer=None;monitor=None
    recorder=StateRecorder()
    magnetic=set()
    def enable_magnet(model,data,name):
        magnetic.add(name)
        event('MAGNET_FORCE_ENABLED',component=name,downward_force_N=BASE_ATTRACTION_FORCE_N)
    def fix_base(model,data,name):
        latch_base(model,data,name)
        magnetic.discard(name);data.xfrc_applied[model.body(name).id]=0
    def observe_step(model,data,phase):
        for name in magnetic:
            body=model.body(name).id;force=np.array([0.,0.,-BASE_ATTRACTION_FORCE_N])
            point=data.geom(name+'_magnetic_base').xpos
            data.xfrc_applied[body,:3]=force
            data.xfrc_applied[body,3:]=np.cross(point-data.xipos[body],force)
        recorder.capture(model,data,phase)
    def event(label,**extra):
        row={'time_s':float(d.time),'stage':label,**extra};result['events'].append(row)
        with (output/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print('MICHELSON',row,flush=True)
    try:
        if resume is not None:
            previous=mujoco.MjModel.from_binary_path(str(Path(resume)/'assembly-model.mjb'))
            if (previous.nq,previous.nv,previous.nu)!=(m.nq,m.nv,m.nu):raise ValueError('Checkpoint topology mismatch')
            if [previous.joint(i).name for i in range(previous.njnt)]!=[m.joint(i).name for i in range(m.njnt)]:raise ValueError('Checkpoint joint order mismatch')
            for name,_ in scene.COMPONENTS:
                equality=m.equality(name+'_base_latch').id
                m.eq_data[equality]=previous.eq_data[previous.equality(name+'_base_latch').id]
            result['resume_scope']='saved generalized state and attained base poses; current explicit model configuration'
            saved=np.load(Path(resume)/'assembly-state.npz')
            mujoco.mj_setState(m,d,saved['state'],mujoco.mjtState.mjSTATE_INTEGRATION);mujoco.mj_forward(m,d)
            result['placements']=[x for x in json.loads((Path(resume)/'result.json').read_text())['placements'] if x['success']]
            event('RESUMED_ASSEMBLY',path=str(resume))
        if view:
            from mujoco import viewer as mjviewer
            from .camera_monitor import CameraMonitor
            viewer=mjviewer.launch_passive(m,d,show_right_ui=False)
            viewer.cam.lookat[:]=[0,.38,.88];viewer.cam.distance=1.25;viewer.cam.azimuth=135;viewer.cam.elevation=-30
            monitor=CameraMonitor(m,fps=1/max(1.,speed),open_browser=False);monitor.update(m,d,'EMPTY EXPERIMENT AREA',force=True);monitor.start_player(output)
        event('EMPTY_EXPERIMENT_AREA' if resume is None else 'ASSEMBLED_STATE')
        recorder.capture(m,d,'EMPTY EXPERIMENT AREA' if resume is None else 'RESUMED STATE')
        if len(result['placements'])<len(config['components']):
            for item in config['components']:
                if item['id'] in {x['id'] for x in result['placements'] if x['success']}:continue
                name=item['id'];event('PLACE_STARTED',component=name,role=item['role'])
                report=place(7,name,output/name,model=m,data=d,shared_viewer=viewer,shared_monitor=monitor,
                    target_pose=targets[name],placement_strategy='contact_supported',precision=True,require_precision_goal=False,
                    precision_position_tolerance=.0005,pickup_yaw_prior=0.,release_hook=fix_base,grip_command=120.,
                    state_observer=observe_step,support_hook=enable_magnet,speed=speed)
                result['placements'].append({'id':name,'role':item['role'],'success':report['success'],
                    'result_file':str(Path(report['output_directory'])/'result.json')})
                if not report['success']:raise RuntimeError('PLACEMENT_FAILED:'+name+':'+str(report['failure_code'])+':'+str(report.get('controller_failure')))
                fix_base(m,d,name);event('PLACED_AND_BASE_LATCHED',component=name)
                state=np.empty(mujoco.mj_stateSize(m,mujoco.mjtState.mjSTATE_INTEGRATION))
                mujoco.mj_getState(m,d,state,mujoco.mjtState.mjSTATE_INTEGRATION)
                np.savez_compressed(output/'assembly-state.npz',state=state)
                mujoco.mj_saveModel(m,str(output/'assembly-model.mjb'),None)
                (output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        event('ASSEMBLY_COMPLETE')
        if not assembly_only:
            from .global_camera import capture_observations,select_objects
            folder=output/'post-assembly-vision';folder.mkdir()
            cameras=capture_observations(m,d,folder);objects=select_objects(cameras)
            fixture=require_pose(objects['mirror'],float(d.time))
            (folder/'objects.json').write_text(json.dumps(objects,indent=2))
            event('FAT_STARTED')
            result['fat']=mechanics.run(output/'fat',view=view,michelson=True,model=m,data=d,
                fixture_pose=fixture,staging_xy=config['fat_staging_xy_m'],shared_viewer=viewer,shared_monitor=monitor,
                optical_config=config,assembly_optics=True,state_observer=observe_step,speed=speed)
            if not result['fat']['success']:raise RuntimeError('FAT_OR_OPTICS_FAILED')
        result['success']=True;event('COMPLETE')
    except Exception as error:
        result['failure']=str(error);event('FAILED',reason=str(error))
        mujoco.mj_saveModel(m,str(output/'failed-model.mjb'),None)
        state=np.empty(mujoco.mj_stateSize(m,mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(m,d,state,mujoco.mjtState.mjSTATE_INTEGRATION)
        np.savez_compressed(output/'failed-state.npz',state=state)
    finally:
        result['time_s']=float(d.time)
        recorder.capture(m,d,'COMPLETE' if result['success'] else 'FAILED',force=True)
        recorder.save(output,m,config)
        (output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        if viewer is not None:
            viewer.set_texts((None,None,'COMPLETE' if result['success'] else 'FAILED',result.get('failure','Close scene window to exit')))
            end=time.monotonic()+30
            while viewer.is_running() and time.monotonic()<end:viewer.sync();time.sleep(.03)
            viewer.close()
        if monitor is not None:monitor.close()
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--view',action='store_true');parser.add_argument('--assembly-only',action='store_true');parser.add_argument('--resume',type=Path)
    parser.add_argument('--speed',type=positive_speed,default=1.,help='Live-view speed, e.g. 0.5, 1, 2 or 4; physics timestep is unchanged')
    args=parser.parse_args()
    if args.view and sys.platform=='darwin' and not os.environ.get('MJPYTHON_BIN'):
        os.execv(sys.executable,[sys.executable,str(Path(sys.executable).with_name('mjpython')),'-m','simulation.michelson_experiment',*sys.argv[1:]])
    result=run(args.output,args.view,args.assembly_only,args.resume,args.speed)
    raise SystemExit(0 if result['success'] else 1)
