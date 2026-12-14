"""Lab geometry in the existing arm-centred Michelson world frame."""

import mujoco
import numpy as np


PROFILE = "lab_46x34"
HOLE_COUNTS = (46, 34)
HOLE_PITCH = .025
EDGE_MARGIN = .030
ARM_HOLE = (22, 10)
POST_HOLES = ((2, 18.5), (46, 18.5))
# The gantry dimensions and camera aim are provisional until measured.
EXTRUSION_HALF_WIDTH = .020
CAMERA_HEIGHT = 1.140  # Above the tabletop, matching the previous Isaac camera.
CAMERA_FOV_Y = 36.


def hole_xy(column, row):
    """Convert one-based hole indices (including fractional indices) to metres."""
    return (np.stack(np.broadcast_arrays(column, row), axis=-1) - ARM_HOLE) * HOLE_PITCH


TABLE_MIN = hole_xy(1, 1) - EDGE_MARGIN
TABLE_MAX = hole_xy(*HOLE_COUNTS) + EDGE_MARGIN
TABLE_CENTER = (TABLE_MIN + TABLE_MAX) / 2
TABLE_HALF_SIZE = (TABLE_MAX - TABLE_MIN) / 2


def add_hole_pattern(spec, table_z):
    """A single visual mesh shared by the MuJoCo and Isaac scene builders."""
    nx, ny = HOLE_COUNTS
    centers = hole_xy(*np.meshgrid(np.arange(1, nx + 1), np.arange(1, ny + 1)))
    centers = centers.reshape(-1, 2)
    sides = 12
    angles = np.arange(sides) * 2 * np.pi / sides
    ring = np.column_stack((.003 * np.cos(angles), .003 * np.sin(angles), np.zeros(sides)))
    # Each visible flat disk has a tip beneath the tabletop to close its mesh.
    vertices = np.tile(np.vstack((ring, [0, 0, -.002])), (len(centers), 1, 1))
    vertices[:, :, :2] += centers[:, None, :]
    cap = [(0, i, i + 1) for i in range(1, sides - 1)]
    underside = [(sides, (i + 1) % sides, i) for i in range(sides)]
    offsets = np.arange(len(centers))[:, None, None] * (sides + 1)
    faces = np.array(cap + underside) + offsets
    mesh = spec.add_mesh(name="lab_holes", uservert=vertices.ravel(), userface=faces.ravel())
    spec.worldbody.add_geom(
        name="optical_table_pattern", type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=mesh.name, pos=[0, 0, table_z + .0002], rgba=[.065, .070, .078, 1],
        contype=0, conaffinity=0, mass=0,
    )


def add_gantry(spec, table_z):
    world = spec.worldbody
    left, right = (hole_xy(*hole) for hole in POST_HOLES)
    center = (left + right) / 2
    half = EXTRUSION_HALF_WIDTH
    color = [.64, .67, .71, 1]
    camera_z = table_z + CAMERA_HEIGHT
    beam_bottom = camera_z + .036
    post_height = beam_bottom - table_z
    for name, xy in zip(("left", "right"), (left, right)):
        world.add_geom(
            name=f"gantry_{name}_post", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[*xy, table_z + post_height / 2], size=[half, half, post_height / 2], rgba=color,
        )
    world.add_geom(
        name="gantry_crossbar", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[*center, beam_bottom + half], size=[(right[0] - left[0]) / 2 + half, half, half], rgba=color,
    )
    world.add_geom(
        name="gantry_camera_housing", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[*center, camera_z + .020], size=[.030, .024, .016], rgba=[.09, .10, .12, 1],
    )
    # Aim slightly toward the experiment so both staging and optical mounts are in view.
    tilt = np.arctan2(.36 - center[1], CAMERA_HEIGHT)
    world.add_camera(name="global_a", pos=[*center, camera_z], fovy=CAMERA_FOV_Y,
                     xyaxes=[1, 0, 0, 0, np.cos(tilt), np.sin(tilt)])


def apply_layout(spec, table_z):
    bench = spec.geom("workbench")
    old_center = bench.pos[:2].copy()
    old_legs = bench.size[:2].copy() - .06
    for geom in spec.worldbody.geoms:
        if not geom.name and np.allclose(abs(geom.pos[:2] - old_center), old_legs):
            geom.pos[:2] = TABLE_CENTER + np.sign(geom.pos[:2] - old_center) * (TABLE_HALF_SIZE - .06)
    bench.pos[:2] = TABLE_CENTER
    bench.size[:2] = TABLE_HALF_SIZE
    spec.delete(spec.geom("optical_table_pattern"))
    spec.delete(spec.camera("global_a"))
    add_hole_pattern(spec, table_z)
    add_gantry(spec, table_z)
