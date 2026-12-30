"""Offline WDIT2012 snapshot, MZI targets and Michelson staging. No hardware I/O."""
import argparse
import json
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from hardware.id1_pick_place.arm import bench_geometry as bench
from hardware.id1_pick_place.arm import mzi_optics
from hardware.id1_pick_place.arm.bench_layout import MZI_LEGS
from hardware.id1_pick_place.arm.problem import scene_inventory
from simulation.optical_device_visuals import add_mjcf_device
from . import lab_workbench as lab
from .fixed_mirror import add_fixed_mirror
from .g2_gripper import jaw_angle
from .fixed_carrier import TOP, add_fixed_carrier
from .housing_profile import STL
from .selected_housing import add_housing, add_post_base
from .standard_optics import add_standard_module
from . import hik_camera, wrist_assembly

ROOT = Path(__file__).resolve().parents[2]
MZI = ROOT / 'configs/probe/mzi-left-screen.json'
MICHELSON = ROOT / 'configs/optical_setups/michelson_lab_fixed_fat.json'
# Base mm, tag heading in degrees. Do not feed these to a hardware controller.
# IMG_6379 is one instant. Several mounts changed position in 6380 and 6381.
PHOTO = {2: (339, -83, 99), 4: (-416, -518, -179), 5: (-164, -371, 105),
         21: (-344, -259, 22), 22: (-349, 319, -45), 24: (23, -546, 0),
         3: (-304, 909, -15)}


def _arm():
    spec = mj.MjSpec.from_file(str(ROOT / 'assets/xarm7_menagerie/scene.xml'))
    for geom in list(spec.worldbody.geoms):
        if not geom.name and geom.type == mj.mjtGeom.mjGEOM_CYLINDER:
            spec.delete(geom)
    lab.apply_layout(spec)
    tool = json.loads(MICHELSON.read_text())['simulation_tool']
    wrist_assembly.configure_tool(spec, tool, mounted=True)
    return spec


def _module(spec, marker_id, pose, part, *, optics=None):
    x, y, yaw = pose
    name = f'ID{marker_id:02d}'
    height = part.get('height_above_table_mm', 200.) / 1000.
    # The tag's +Y points at edge (0, 1). Base itself is rotated +90°.
    body_height = height - TOP
    body = spec.worldbody.add_body(name=name, pos=[*lab.world_xy(x, y), lab.TABLE_Z + body_height],
                                   quat=Rotation.from_euler('z', yaw, degrees=True).as_quat()[[3, 0, 1, 2]])
    body.add_freejoint(name=name + '_free')
    add_housing(spec, body, name=name, centered=True, marker_id=marker_id, color=lab.BLACK)
    add_post_base(body, name, STL)
    for geom in list(body.geoms):
        if '_aruco_' in geom.name:
            spec.delete(geom)
        elif '_contact_' in geom.name:
            geom.rgba[3] = 0.
    site = spec.site(name + '_top_marker')
    site.pos[2] = TOP
    edge = part.get('marker_size_mm', 60.) / 1000.
    spec.add_numeric(name=f'bench_marker_{marker_id}', data=[edge, lab.TABLE_Z + height])
    role = part['role']
    if 'mirror' in role:
        front = optics['center_offset_mm'][1] if optics else 12.
        add_fixed_mirror(spec, body, name, body_height=body_height, replace_carrier=True,
                         front_y=front / 1000.)
    else:
        diagonal = optics['splitting_plane_normal'] if optics and role == 'splitter' else [-2**-.5, 2**-.5, 0.]
        add_standard_module(spec, body, name, role, body_height, splitter_normal=diagonal,
                            external_screen=True)
        if role in ('detector', 'laser'):
            add_mjcf_device(body, name, role, .02)
        if role == 'detector':
            # Provisional square card visible on the outside of the ID02 carrier.
            body.add_geom(name='screen_card', type=mj.mjtGeom.mjGEOM_BOX,
                          pos=[0., .035, -.004], size=[.045, .002, .045], mass=.01,
                          rgba=[.89, .89, .88, 1.])
    add_fixed_carrier(spec, body, name, marker_id, edge)


def _photo_extras(spec):
    """Loose hardware seen in 6379. Not registered as permanent gantry parts."""
    for name, x, y, z in [('stage', 280, -202, .135), ('post', 406, -212, .150)]:
        xy = lab.world_xy(x, y)
        if name == 'stage':
            spec.worldbody.add_geom(name='stage_base', type=mj.mjtGeom.mjGEOM_BOX,
                                    pos=[*xy, lab.TABLE_Z + .012], size=[.045, .033, .012], rgba=lab.BLACK)
            spec.worldbody.add_geom(name='micrometer', type=mj.mjtGeom.mjGEOM_CYLINDER,
                                    pos=[*lab.world_xy(x+53, y), lab.TABLE_Z + .017],
                                    quat=[.7071, .7071, 0., 0.], size=[.008, .023], rgba=lab.SILVER)
        spec.worldbody.add_geom(name=name+'_stem', type=mj.mjtGeom.mjGEOM_CYLINDER,
                                pos=[*xy, lab.TABLE_Z + z/2], size=[.009, z/2], rgba=lab.SILVER)
        spec.worldbody.add_geom(name=name+'_holder', type=mj.mjtGeom.mjGEOM_CYLINDER,
                                pos=[*xy, lab.TABLE_Z + z], quat=[.7071, .7071, 0., 0.],
                                size=[.018, .006], rgba=lab.BLACK)


def make_scene(mode='photo', problem_path=MZI, *, crob=mzi_optics.CROB, screen='near', usb=False):
    """Compile movable photo proxies or the separate checked design layout."""
    if mode == 'michelson':
        from .michelson_experiment import load_layout, make_scene as assemble
        return assemble(*load_layout(MICHELSON))
    problem = json.loads(Path(problem_path).read_text())
    protocol = mzi_optics.load_protocol(crob)
    if mode == 'mzi':
        problem, plan = mzi_optics.plan(problem, protocol, screen=screen, usb=usb)
    inventory = scene_inventory(problem)
    if mode == 'photo':
        poses = PHOTO
        inventory[3] = dict(role='splitter', marker_size_mm=50.)
        inventory[24] = dict(role='adjustable_mirror')
    elif mode == 'mzi':
        poses = {i: tuple(v['target'][k] for k in ('x_mm', 'y_mm', 'yaw_deg'))
                 for i, v in inventory.items()}
    else:
        raise ValueError('Unknown WDIT2012 scene')
    spec = _arm()
    for marker_id, pose in poses.items():
        _module(spec, marker_id, pose, inventory[marker_id],
                optics=protocol['parts'].get(marker_id, {}).get('optical'))
    if mode == 'photo':
        _photo_extras(spec)
    else:
        # The planner has checked that both principal rays hit every centre.
        for a, b in MZI_LEGS:
            ends = []
            for i in (a, b):
                x, y, z = plan['poses'][i]['optical_center_mm']
                ends.append([*lab.world_xy(x, y), lab.TABLE_Z + z / 1000.])
            spec.worldbody.add_geom(name=f'layout_{a}_{b}', type=mj.mjtGeom.mjGEOM_CAPSULE,
                                    fromto=np.ravel(ends), size=[.0007],
                                    contype=0, conaffinity=0, rgba=[1., .12, .045, .85])
    model = spec.compile()
    home = model.key('home')
    for i in range(model.njnt):
        joint = model.joint(i)
        if joint.name.startswith(('left_', 'right_')):
            home.qpos[joint.qposadr[0]] = jaw_angle(75.)
    if mode == 'mzi':
        data = mj.MjData(model)
        mj.mj_resetDataKeyframe(model, data, home.id)
        mj.mj_forward(model, data)
        verify_rays(model, data, plan)
    return model


def optical_axes(data):
    """Extract actual 3D site positions and normals in CROB axes, including tilt."""
    centers, axes = {}, {}
    for i in mzi_optics.MZI_IDS:
        site = data.site(f'ID{i:02d}_optical_axis')
        xyz = np.array(lab.base_xyz_mm(site.xpos))
        xyz[2] -= bench.TABLE_Z_MM
        centers[i] = xyz
        x, y, z = site.xmat.reshape(3, 3)[:, 2]
        axes[i] = np.array([y, -x, z])
    return centers, axes


def verify_rays(model, data, plan):
    """Check the compiled sites and cast through actual carrier/mount meshes."""
    points = {}
    centers, axes = optical_axes(data)
    for i, record in plan['poses'].items():
        site = data.site(f'ID{i:02d}_optical_axis')
        points[i] = site.xpos
        if not np.allclose(centers[i], record['optical_center_mm'], atol=1e-5, rtol=0.):
            raise ValueError(f'ID{i:02d} CAD optical centre differs from the plan')
        if not np.allclose(axes[i], record['axis'], atol=1e-6, rtol=0.):
            raise ValueError(f'ID{i:02d} CAD optical normal differs from the plan')
    return mesh_clearance(model, data, [(a, b, points[a], points[b]) for a, b in MZI_LEGS])


def mesh_clearance(model, data, segments, *, ideal_mirrors=False):
    """Trace finite segments in world metres. Keep the housings even for ideal tip/tilt."""
    saved = model.geom_group.copy()
    checks = []
    try:
        # Group mask only for these queries. Include opaque visual meshes
        # even when they have no collision geometry. Ignore transparent glass.
        for index in range(model.ngeom):
            g = model.geom(index)
            model.geom_group[index] = int(g.name.startswith('layout_') or g.name.endswith('_glass')
                                          or (ideal_mirrors and g.name.endswith('_reflective_surface'))
                                          or g.rgba[3] == 0.)
        mask = np.array([1, 0, 0, 0, 0, 0], np.uint8)
        for a, b, start, end in segments:
            vec = end - start
            length = np.linalg.norm(vec)
            direction = vec / length
            geom = np.zeros(1, np.int32)
            t = mj.mj_ray(model, data, start + direction*1e-6, direction, mask, True, -1, geom)
            name = model.geom(geom[0]).name if t >= 0 else None
            if 0. <= t < length - 2e-6:
                raise ValueError(f'ID{a:02d} → ID{b:02d} obstructed by {name}')
            if (b == 2 or (b in (21, 22) and not ideal_mirrors)) and (abs(t-length) > 2e-6 or
                    name != ('screen_card' if b == 2 else f'ID{b:02d}_reflective_surface')):
                raise ValueError(f'ID{b:02d} missed the physical front surface')
            checks.append(dict(leg=[a, b], length_mm=length*1000, first_opaque_surface=name))
    finally:
        model.geom_group[:] = saved
    return checks


def overview(model):
    cam = mj.MjvCamera()
    mj.mjv_defaultFreeCamera(model, cam)
    cam.lookat[:] = [-.27, 0., .87]
    cam.distance, cam.azimuth, cam.elevation = 3.40, 149., -23.
    return cam


def wrist_mount_view(model, data, *, rear=False):
    """Inspect the lens face or the plate from the flange side."""
    flange = data.body('link7')
    axes = flange.xmat.reshape(3, 3)
    cam = mj.MjvCamera()
    mj.mjv_defaultFreeCamera(model, cam)
    if rear:
        cam.lookat[:] = flange.xpos + axes @ [.055, 0., .022]
        direction = axes @ [1., .93, -.42]
        cam.distance = .20
    else:
        cam.lookat[:] = flange.xpos + axes @ [.037, 0., .070]
        direction = axes @ [1., .58, .96]
        cam.distance = .342
    cam.azimuth = np.degrees(np.arctan2(-direction[1], -direction[0]))
    cam.elevation = -np.degrees(np.arcsin(direction[2] / np.linalg.norm(direction)))
    return cam


def view(model, data):
    """Inspect the home snapshot without stepping the robot or the loose parts."""
    import time
    from mujoco import viewer
    cam = overview(model)
    with viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as window:
        with window.lock():
            window.cam.lookat[:] = cam.lookat
            window.cam.distance = cam.distance
            window.cam.azimuth = cam.azimuth
            window.cam.elevation = cam.elevation
        while window.is_running():
            window.sync()
            time.sleep(.025)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('photo', 'mzi', 'michelson'), default='photo')
    parser.add_argument('--crob', type=Path, default=mzi_optics.CROB)
    parser.add_argument('--screen', choices=('near', 'far'), default='near')
    parser.add_argument('--usb', action='store_true', help='Keep Near inside the old USB workspace')
    parser.add_argument('--output', type=Path, help='New directory for the binary scene and survey')
    parser.add_argument('--view', action='store_true', help='Inspect the scene interactively (macOS uses mjpython)')
    parser.add_argument('--render', action='store_true', help='Save overview, wrist mount, Hik and D435 views using OpenGL')
    args = parser.parse_args()
    if args.output is None and (args.render or not args.view):
        parser.error('Supply --output for export, or use --view alone for interactive inspection')
    if args.mode != 'mzi' and (args.usb or args.screen != 'near'):
        parser.error('--screen and --usb require --mode mzi')
    model = make_scene(args.mode, crob=args.crob, screen=args.screen, usb=args.usb)
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, model.key('home').id)
    mj.mj_forward(model, data)
    violation = lab.GantryGuard(model).violation(data)
    if violation:
        raise ValueError(f'Initial gantry clearance: {violation}')
    if args.output is not None:
        export(model, data, args)
    if args.view:
        view(model, data)


def export(model, data, args):
    report = dict(mode=args.mode, registration=bench.REGISTRATION, frame='xarm_base_mm',
                  wrist=wrist_assembly.survey(data), platform=lab.platform_profile(),
                  top_center_world_m=[*lab.TABLE_CENTER, lab.TABLE_Z],
                  tabletop_z_mm=bench.TABLE_Z_MM, table_size_mm=bench.TABLE_SIZE_MM,
                  table_height_mm=bench.TABLE_HEIGHT_MM, arm_hole=bench.ARM_HOLE,
                  gantry=dict(post_xy_mm=bench.POST_XY_MM, camera_xy_mm=bench.CAMERA_XY_MM,
                              bar_underside_above_table_mm=bench.BAR_UNDERSIDE_MM,
                              lens_bottom_above_table_mm=bench.LENS_BOTTOM_MM,
                              camera_fov_y_deg=lab.CAMERA_FOV_Y, intrinsics=hik_camera.profile()),
                  fixtures=[vars(f) for f in bench.STATIC_OBSTACLES],
                  marker_xyz_mm={model.site(i).name: np.round(lab.base_xyz_mm(data.site_xpos[i]), 3).tolist()
                                 for i in range(model.nsite) if model.site(i).name.endswith('_top_marker')})
    args.output.mkdir(parents=True, exist_ok=False)
    if args.mode == 'mzi':
        protocol = mzi_optics.load_protocol(getattr(args, 'crob', mzi_optics.CROB))
        _, plan = mzi_optics.plan(json.loads(MZI.read_text()), protocol,
                                  screen=getattr(args, 'screen', 'near'), usb=getattr(args, 'usb', False))
        plan['mesh_rays'] = verify_rays(model, data, plan)
        report['optical_plan'] = 'mzi_plan.json'
        (args.output / 'mzi_plan.json').write_text(json.dumps(plan, indent=2, allow_nan=False) + '\n')
    mj.mj_saveModel(model, str(args.output / 'scene.mjb'), None)
    (args.output / 'survey.json').write_text(json.dumps(report, indent=2) + '\n')
    if args.render:
        with mj.Renderer(model, height=1200, width=1600, max_geom=3000) as renderer:
            for name, cam in [('overview', overview(model)),
                              ('wrist_mount', wrist_mount_view(model, data)),
                              ('wrist_plate', wrist_mount_view(model, data, rear=True))]:
                renderer.update_scene(data, camera=cam)
                if name.startswith('wrist_'):
                    # Fill light for the inspection views only.
                    light = renderer.scene.lights[0]
                    light.ambient[:] = .47
                    light.diffuse[:] = .56
                    light.specular[:] = .38
                if not cv2.imwrite(str(args.output / f'{name}.png'), renderer.render()[:, :, ::-1]):
                    raise OSError('Could not save render')
        with mj.Renderer(model, height=hik_camera.HEIGHT, width=hik_camera.WIDTH, max_geom=3000) as renderer:
            raw = hik_camera.render(renderer, data)
            if not cv2.imwrite(str(args.output / 'hik.png'), raw[:, :, ::-1]):
                raise OSError('Could not save raw Hik render')
            rectified = cv2.undistort(raw, hik_camera.K, hik_camera.D)
            if not cv2.imwrite(str(args.output / 'hik_rectified.png'), rectified[:, :, ::-1]):
                raise OSError('Could not save rectified Hik render')
        with mj.Renderer(model, height=720, width=1280, max_geom=3000) as renderer:
            renderer.update_scene(data, camera='wrist_rgbd')
            if not cv2.imwrite(str(args.output / 'wrist_rgb.png'), renderer.render()[:, :, ::-1]):
                raise OSError('Could not save wrist render')
    print(args.output)


if __name__ == '__main__':
    main()
