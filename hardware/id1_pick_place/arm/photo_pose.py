"""Rear clear-view pose based on the paired 13:28 scene and xArm readback.
The base remains in frame. Six-tag visibility must be verified on each capture.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from .geometry import transform, rotation_error, ArmError

PHOTO_Q = np.array([.317650, -.547227, .016619, 1.163763, .007260, 1.711444, -.148299])


def photo_pose():
    return transform(Rotation.from_euler('xyz', [180., 0., 27.62], degrees=True).as_matrix(),
                     [.279, .101, .400])


def is_photo(pose):
    goal = photo_pose()
    return np.linalg.norm(pose[:3, 3]-goal[:3, 3]) <= .0005 and rotation_error(pose,goal) <= .005


def require_photo(pose, q):
    if not is_photo(pose) or not np.max(abs(q-PHOTO_Q)) <= .035:
        raise ArmError('PHOTO_POSTURE_MISMATCH', '拍照位或七轴构型偏离，禁止采图或继续')
