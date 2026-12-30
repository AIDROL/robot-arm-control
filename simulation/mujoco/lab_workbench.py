"""WDIT2012 in the existing xArm world (Base X = world Y, Base Y = -world X)."""
import json
from pathlib import Path

import mujoco
import numpy as np

from . import hik_camera
from hardware.id1_pick_place.arm import bench_geometry as bench
from hardware.id1_pick_place.arm.bench_layout import (
    MICHELSON_LEGS, require_beam_clear, require_footprint_clear,
)

PROFILE = bench.PROFILE
TABLE_Z = bench.TABLE_HEIGHT_MM / 1000.
HOLE_COUNTS = bench.HOLE_COUNTS
HOLE_PITCH = bench.PITCH_MM / 1000.
ARM_HOLE = bench.ARM_HOLE
POST_HOLES = bench.POST_HOLES
CAMERA_HEIGHT = bench.LENS_BOTTOM_MM / 1000.
CAMERA_FOV_Y = hik_camera.FOV_Y


def world_xy(x_mm, y_mm):
    return np.stack(np.broadcast_arrays(-np.asarray(y_mm), x_mm), axis=-1) / 1000.


def base_xyz_mm(point, table_z=TABLE_Z):
    x, y, z = point
    return (y * 1000., -x * 1000., (z - table_z) * 1000. + bench.TABLE_Z_MM)


def hole_xy(column, row):
    """One-based, across then along as seen from the near end of IMG_6379."""
    return world_xy(*bench.hole_xy_mm(column, row))


TABLE_MIN = world_xy(bench.TABLE_MIN_MM[0], bench.TABLE_MAX_MM[1])
TABLE_MAX = world_xy(bench.TABLE_MAX_MM[0], bench.TABLE_MIN_MM[1])
TABLE_CENTER = (TABLE_MIN + TABLE_MAX) / 2
TABLE_HALF_SIZE = (TABLE_MAX - TABLE_MIN) / 2


def check_michelson(config, targets):
    centers = {}
    for item in config['components']:
        name = item['id']
        centers[item['role']] = base_xyz_mm(item['optical_center_world_m'])
        # Enclose the 72 x 64 mm carrier and wider mirror drives/screen.
        radius = 75. if item['role'] == 'detector' else 68. if 'mirror' in item['role'] else 57.
        points = [targets[name][:3, 3]]
        if name in config.get('staging_poses', {}):
            points.append(config['staging_poses'][name]['position_m'])
        for point in points:
            x, y, z = base_xyz_mm(point)
            try:
                require_footprint_clear((x, y), radius, z + 54.)
            except ValueError as exc:
                raise ValueError(f'{name}: {exc}') from exc
    for a, b in MICHELSON_LEGS:
        require_beam_clear(centers[a], centers[b])


def check_beam_paths(paths):
    """Check the actual ray intersections as well as the planned centres."""
    for path in paths:
        if path is not None:
            points = path['points_m']
            for a, b in zip(points, points[1:]):
                require_beam_clear(base_xyz_mm(a), base_xyz_mm(b))


BLACK = [.055, .060, .071, 1.]
SILVER = [.68, .69, .70, 1.]


AFT_ASSETS = Path(__file__).resolve().parents[2] / 'assets/aft2012'
AFT_COLORS = dict(skin=SILVER, core=[.095, .105, .115, 1.], bores=[.09, .09, .10, 1.],
                  legs=[.12, .13, .14, 1.], feet=[.32, .34, .36, 1.],
                  pads=[.22, .23, .24, 1.], rails=[.10, .11, .12, 1.], casters=BLACK)


def platform_profile():
    """Fail on incompatible CAD rather than rescale a surveyed hole grid."""
    profile = json.loads((AFT_ASSETS / 'model.json').read_text())
    if (profile['length_unit'] != 'm'
            or tuple(profile['deck_size_mm']) != (bench.TABLE_SIZE_MM[1], bench.TABLE_SIZE_MM[0],
                                                  bench.TABLE_SIZE_MM[2])
            or tuple(profile['grid_xy']) != HOLE_COUNTS[::-1]
            or tuple(profile['edge_xy_mm']) != bench.EDGE_MM[::-1]
            or profile['pitch_mm'] != bench.PITCH_MM
            or profile['height_mm'] != bench.TABLE_HEIGHT_MM):
        raise ValueError('AFT2012 mesh and planning geometry disagree')
    return profile


def add_platform(spec, table_z):
    """Register the CAD top centre. Keep all detail off the collision path."""
    platform_profile()
    origin = np.array([*TABLE_CENTER, table_z])
    world = spec.worldbody
    with np.load(AFT_ASSETS / 'meshes.npz', allow_pickle=False) as parts:
        for part, rgba in AFT_COLORS.items():
            name = 'aft2012_' + part
            # Material groups are open submeshes of the closed STEP shells.
            spec.add_mesh(name=name, uservert=parts[part+'_vertices'].ravel(),
                          userface=parts[part+'_faces'].ravel(),
                          inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
            world.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name,
                           pos=origin, rgba=rgba, contype=0, conaffinity=0, mass=0.)

    def contact(name, center, half):
        shape = mujoco.mjtGeom.mjGEOM_BOX if len(half) == 3 else mujoco.mjtGeom.mjGEOM_CYLINDER
        world.add_geom(name='aft_contact_'+name, type=shape, size=half, pos=origin+center,
                       rgba=[0., 0., 0., 0.], contype=1, conaffinity=1)

    # Stationary lower frame. The small flanges and corner cutouts are
    # enveloped by the boxes. Retracted casters clear the floor by 11 mm.
    for sx in (-1, 1):
        for sy in (-1, 1):
            key = f'{sx}_{sy}'
            x, y = sx*.8, sy*.4
            contact('pad_'+key, [x, y, -.2325], [.1025, .0325])
            contact('leg_'+key, [sx*.79, sy*.39, -.4925], [.12, .12, .2275])
            contact('foot_'+key, [x, y, -.760], [.060, .040])
            contact('caster_'+key, [sx*.5825, sy*.3955, -.7345], [.0325, .0515, .0545])
        for layer, z in enumerate((-.345, -.645)):
            contact(f'long_{sx}_{layer}', [0., sx*.4, z], [.70, .035, .065])
            contact(f'short_{sx}_{layer}', [sx*.8, 0., z], [.035, .30, .065])


def add_gantry(spec, table_z):
    world = spec.worldbody
    for part in (*bench.FIXTURES, bench.BASE_PLATE):
        lo, hi = np.array(part.lo_mm), np.array(part.hi_mm)
        x, y, z = (lo + hi) / 2
        half = (hi - lo)[[1, 0, 2]] / 2000.
        pos = [*world_xy(x, y), table_z + (z - bench.TABLE_Z_MM) / 1000.]
        color = SILVER if part == bench.BASE_PLATE else BLACK
        if part == bench.BASE_LEADS:
            color = [0., 0., 0., 0.]  # occupancy box around visible cable runs
        shape = mujoco.mjtGeom.mjGEOM_BOX
        if part.name == "gantry_camera_lens":
            shape, half = mujoco.mjtGeom.mjGEOM_CYLINDER, [half[0], half[2]]
        yaw = 0.
        if part.name == 'gantry_crossbar':
            yaw = bench.BAR_YAW_RAD
            half[:2] = [bench.POST_WIDTH_MM / 2000., bench.BAR_LENGTH_MM / 2000.]
        quat = [np.cos(yaw/2), 0., 0., np.sin(yaw/2)]
        world.add_geom(name=part.name, type=shape, pos=pos, size=half, quat=quat, rgba=color,
                       contype=1, conaffinity=1)
        if part.name.endswith(('_post', '_crossbar')):
            # T-slot channels on the two broad faces of the black extrusions.
            for sign in (-1, 1):
                world.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                               pos=pos + sign * half[0] * np.array([np.cos(yaw), np.sin(yaw), 0.]),
                               quat=quat,
                               size=[.0003, min(.003, half[1]), half[2]] if part.name.endswith('_post')
                               else [.0003, half[1], .003], rgba=[.015, .017, .020, 1.],
                               contype=0, conaffinity=0, mass=0.)
    left = bench.POST_XY_MM[0][0]
    for cable in (
        [(left, 65, 20), (-420, 45, 10), (-310, 22, 9), (-200, 13, 10), (-55, 0, 40)],
        [(left, 55, 15), (-420, 30, 8), (-310, 4, 7), (-200, -13, 8), (-55, -30, 21)],
    ):
        points = [[*world_xy(x, y), table_z + h / 1000.] for x, y, h in cable]
        for a, b in zip(points, points[1:]):
            world.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[.006],
                           fromto=a + b, rgba=BLACK, contype=0, conaffinity=0, mass=0.)
    for x, y in bench.POST_XY_MM:
        for dy in (-37.5, 37.5):
            world.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[.006, .003],
                           pos=[*world_xy(x, y + dy), table_z + .009], rgba=SILVER,
                           contype=0, conaffinity=0, mass=0.)
    cx, cy = world_xy(*bench.CAMERA_XY_MM)
    for dz in (.008, .060):
        world.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                       pos=[cx, cy, table_z + CAMERA_HEIGHT + dz], size=[.0171, .0015],
                       rgba=[.28, .29, .3, 1.], contype=0, conaffinity=0, mass=0.)
    # Camera -Z looks down. The camera origin is on the measured front face.
    hik_camera.add_camera(spec, pos=[cx, cy, table_z + CAMERA_HEIGHT],
                          xyaxes=[0, 1, 0, -1, 0, 0])


def apply_layout(spec, table_z=TABLE_Z):
    """Replace an existing demonstration table, or build on a bare arm spec."""
    world = spec.worldbody
    # Keep the Menagerie scene's checker floor and gradient sky at either table datum.
    spec.geom('floor').pos[2] = table_z - TABLE_Z
    spec.visual.headlight.diffuse = [.43, .43, .44]
    spec.visual.headlight.ambient = [.38, .38, .38]
    for light in world.lights:
        light.diffuse = [.42, .42, .42]
        light.pos = [-.35, -.35, table_z + 2.4]
        light.dir = [.14, .14, -1.]
    spec.body('link_base').pos = [0., 0., table_z - bench.TABLE_Z_MM / 1000.]
    spec.body('link_base').quat = [np.sqrt(.5), 0., 0., np.sqrt(.5)]
    old = spec.geom('workbench')
    if old is not None:
        for geom in list(world.geoms):
            if not geom.name and np.allclose(abs(geom.pos[:2] - old.pos[:2]), old.size[:2] - .06):
                spec.delete(geom)
        spec.delete(spec.geom('optical_table_pattern'))
    else:
        old = world.add_geom(name='workbench', type=mujoco.mjtGeom.mjGEOM_BOX)
    thickness = bench.TABLE_SIZE_MM[2] / 1000.
    old.pos = [*TABLE_CENTER, table_z - thickness / 2]
    old.size = [*TABLE_HALF_SIZE, thickness / 2]
    # Preserve the named continuous support used by contact and grasp checks.
    old.rgba = [0., 0., 0., 0.]
    old.solref = [.005, 1.]
    add_platform(spec, table_z)
    for name in ('global_a', 'global_b'):
        cam = spec.camera(name)
        if cam is not None:
            spec.delete(cam)
    add_gantry(spec, table_z)


class GantryGuard:
    """Check current MuJoCo collision shapes, including the load and moving links."""

    def __init__(self, model):
        self.model = model
        self.enabled = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'gantry_crossbar') >= 0
        if not self.enabled:
            return
        self.fixed = np.array([model.geom(f.name).id for f in bench.FIXTURES])
        self.moving = np.flatnonzero((model.body_weldid[model.geom_bodyid] != 0) &
                                     ((model.geom_contype != 0) | (model.geom_conaffinity != 0)))
        self.padding = np.array([f.margin_mm + 5. for f in bench.FIXTURES]) / 1000.
        self.origin, self.extent = np.split(model.geom_aabb[self.moving], 2, axis=1)
        # The bar can be slightly skewed relative to the hole grid.
        self.limits = np.array([(np.array(f.hi_mm) - f.lo_mm)[[1, 0, 2]] / 2000.
                                for f in bench.FIXTURES]) + self.padding[:, None]

    def violation(self, data):
        if not self.enabled:
            return None
        axes = data.geom_xmat[self.moving].reshape(-1, 3, 3)
        pos = data.geom_xpos[self.moving] + (axes @ self.origin[..., None])[..., 0]
        extent = (abs(axes) @ self.extent[..., None])[..., 0]
        delta = abs(pos[:, None] - data.geom_xpos[self.fixed])
        candidates = (delta <= extent[:, None] + self.limits).all(axis=2)
        for i, j in zip(*np.nonzero(candidates)):
            moving, fixed = self.moving[i], self.fixed[j]
            limit = self.padding[j]
            gap = mujoco.mj_geomDistance(self.model, data, moving, fixed, limit, None)
            if gap < limit:
                body = self.model.body(self.model.geom_bodyid[moving]).name
                detail = self.model.geom(moving).name
                return (f'{body}/{self.model.geom(fixed).name} gap={gap*1000:.1f} mm, '
                        f'required={limit*1000:.1f} mm' + (f' ({detail})' if detail else ''))
        return None


def post_waypoint(start, end):
    """Return an inside corner for a blocked horizontal transit, in world metres.

    Only the tabletop transfer corridor is routed here. The IK and live contact
    guards must still check the arm, carried geometry and overhead fixtures.
    """
    from hardware.id1_pick_place.arm.bench_layout import intersects_fixture

    def blocked(a, b):
        pa = (*base_xyz_mm(a)[:2], 200.)
        pb = (*base_xyz_mm(b)[:2], 200.)
        return next((f.name for f in bench.FIXTURES if f.name.endswith('_post')
                     and intersects_fixture(pa, pb, f, (105., 105., 0.))), None)

    obstacle = blocked(start, end)
    if not obstacle:
        return None
    z = max(start[2], end[2])
    for x, y in ((end[0], start[1]), (start[0], end[1])):
        corner = np.array([x, y, z])
        if not blocked(start, corner) and not blocked(corner, end):
            return corner
    raise ValueError(f'No clear tabletop route around {obstacle}')
