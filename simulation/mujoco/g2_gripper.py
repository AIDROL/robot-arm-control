"""Use the UFACTORY G2 meshes, pivots and parallel jaw linkage in the bench."""
from math import acos, atan2, hypot
from pathlib import Path

import mujoco
import numpy as np


ASSETS = Path(__file__).resolve().parents[2] / 'assets/xarm_gripper_g2'
JOINT_RANGE = (.057210812728026743, .86509464599328212)


def jaw_angle(opening_mm):
    y = opening_mm / 2000. - .035 + .026
    angle = acos(np.clip(y / hypot(.035465, .042039), -1., 1.)) - atan2(.042039, .035465)
    return float(np.clip(angle, *JOINT_RANGE))


def configure_g2(spec):
    gripper = spec.body('xarm_gripper_base_link')
    gripper.pos = [0., 0., 0.]
    gripper.quat = [1., 0., 0., 0.]
    for side in ('left', 'right'):
        spec.body(f'{side}_outer_knuckle').pos[2] = .0606
        spec.body(f'{side}_inner_knuckle').pos[2] = .075602
    for visual in sorted((ASSETS / 'visual').glob('*.stl')):
        link = visual.stem
        base = link == 'base_link'
        body = gripper if base else spec.body(link)
        for geom in tuple(body.geoms):
            spec.delete(geom)
        mesh = f'g2_{link}_visual'
        spec.add_mesh(name=mesh, file=str(visual))
        body.add_geom(name=mesh, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh,
                      density=0., contype=0, conaffinity=0, rgba=[.8, .8, .8, 1.] if base else [.18, .18, .18, 1.])
        prefix = link if base else f'g2_{link}'
        for hull in sorted((ASSETS / 'collision').glob(f'{prefix}_col_*.stl')):
            mesh = hull.stem
            is_pad = link.endswith('_finger') and mesh.endswith('_00')
            spec.add_mesh(name=mesh, file=str(hull))
            body.add_geom(name=f'{link}_pad_1' if is_pad else mesh, type=mujoco.mjtGeom.mjGEOM_MESH,
                          meshname=mesh, density=0., group=3, contype=1, conaffinity=1,
                          rgba=[0., 0., 0., 0.], friction=[2. if is_pad else 1., .01, .0001])
    for equality in tuple(spec.equalities):
        if equality.type == mujoco.mjtEq.mjEQ_CONNECT and equality.name1 in ('left_finger', 'right_finger'):
            spec.delete(equality)
    for side in ('left', 'right'):
        driver = f'{side}_driver_joint'
        spec.joint(driver).range = JOINT_RANGE
        for part in ('finger', 'inner_knuckle'):
            follower = f'{side}_{part}_joint'
            spec.joint(follower).range = JOINT_RANGE
            spec.add_equality(name=f'g2_{follower}', type=mujoco.mjtEq.mjEQ_JOINT,
                              objtype=mujoco.mjtObj.mjOBJ_JOINT, name1=follower, name2=driver,
                              data=[0., 1., 0., 0., 0., 0., 0., 0., 0., 0., 0.])
