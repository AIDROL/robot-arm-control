import numpy as np
from types import SimpleNamespace
from scipy.spatial.transform import Rotation
from arm.alignment import rgb_correction, level_marker_pose


def frame():
    return SimpleNamespace(k=np.array([[600., 0, 320], [0, 600., 240], [0, 0, 1]]), distortion=(), distortion_model='none')


def test_rgb_correction_reduces_error_for_downward_camera():
    camera = np.eye(4)
    camera[:3, :3] = Rotation.from_euler('x', np.pi).as_matrix()
    delta = rgb_correction(frame(), [380, 240], camera, .35)
    assert delta[0] > 0
    assert abs(delta[1]) < 1e-8


def test_level_pose_preserves_directed_yaw():
    camera = np.eye(4)
    camera[:3, :3] = Rotation.from_euler('x', np.pi).as_matrix()
    camera[2, 3] = .35
    corners = np.array([[300, 220], [340, 220], [340, 260], [300, 260]])
    pose = level_marker_pose(frame(), corners, [320, 240], .35, camera)
    assert np.allclose(pose[:3, 3], [0, 0, 0], atol=1e-8)
    assert np.allclose(pose[:3, 0], [0, 1, 0], atol=1e-8)
