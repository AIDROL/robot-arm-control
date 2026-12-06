from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation


DEPTH = SimpleNamespace(minimum_m=0.1, maximum_m=1.0, minimum_pixels=40, valid_fraction=0.6)
OPTIONS = SimpleNamespace(depth=DEPTH, plane_tolerance_m=0.002, plane_inlier_fraction=0.8,
                          coarse_limit_m=0.020, max_tilt_rad=np.radians(12))
K = np.array([[620.0, 0, 320], [0, 620.0, 240], [0, 0, 1]])


def frame_with_markers(base_from_camera, markers, dictionary="DICT_4X4_50"):
    width, height = 640, 480
    gray = np.full((height, width), 255, np.uint8)
    depth = np.full_like(gray, np.nan, dtype=float)
    aruco_dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    half_size = 0.02
    # Ordered as decoded by OpenCV, starting at the physical top left.
    local = half_size * np.array([[1, 1, 0, 0], [1, -1, 0, 0],
                                  [-1, -1, 0, 0], [-1, 1, 0, 0]])
    local[:, 3] = 1
    square = np.array([[0, 0], [95, 0], [95, 95], [0, 95]], np.float32)
    rows, columns = np.indices(gray.shape)
    pixel_rays = np.stack(((columns - K[0, 2]) / K[0, 0],
                           (rows - K[1, 2]) / K[1, 1], np.ones_like(rows)), axis=-1)
    for marker_id, base_from_marker in markers:
        camera_from_marker = np.linalg.solve(base_from_camera, base_from_marker)
        points = (camera_from_marker @ local.T).T[:, :3]
        pixels = ((points / points[:, 2:3]) @ K.T)[:, :2].astype(np.float32)
        marker = cv2.aruco.generateImageMarker(aruco_dictionary, marker_id, 96)
        warped = cv2.warpPerspective(marker, cv2.getPerspectiveTransform(square, pixels),
                                     (width, height), borderValue=255,
                                     flags=cv2.INTER_NEAREST)
        gray = np.minimum(gray, warped)
        mask = np.zeros_like(gray)
        cv2.fillConvexPoly(mask, np.rint(pixels).astype(np.int32), 1)
        normal = camera_from_marker[:3, 2]
        depth[mask != 0] = (normal @ points[0]) / (pixel_rays[mask != 0] @ normal)
    rgb = np.repeat(gray[:, :, None], 3, axis=2)
    return SimpleNamespace(rgb=rgb, depth_m=depth, k=K, distortion=(), distortion_model="none")


def camera_pose(tilt_deg=0.0):
    from arm.geometry import transform

    down = np.diag([1, -1, -1])
    tilt = Rotation.from_euler("x", tilt_deg, degrees=True).as_matrix()
    return transform(down @ tilt, [0, 0, 0.5])


@pytest.mark.parametrize("yaw_deg", [-179.8, 179.8, 0, 125])
def test_recovers_directed_yaw_and_xyz_from_tilted_camera(yaw_deg):
    from arm.geometry import marker_pose
    from arm.perception import MarkerTracker

    camera = camera_pose(16)
    marker = marker_pose([0.03, 0.08, 0.1], np.radians(yaw_deg))
    frame = frame_with_markers(camera, [(15, marker)])
    tracker = MarkerTracker("DICT_4X4_50")
    observed = tracker.estimate(frame, camera, [0.035, 0.078], OPTIONS)
    assert observed.marker_id == tracker.marker_id == 15
    np.testing.assert_allclose(observed.pose[:3, 3], marker[:3, 3], atol=0.001)
    np.testing.assert_allclose(observed.pose[:3, 0], marker[:3, 0], atol=0.025)
    assert observed.corners_base_m.shape == (4, 3)
    assert observed.corners_px.shape == (4, 2)
    assert observed.center_px.shape == (2,)
    assert -np.pi <= observed.yaw_rad < np.pi
    assert tracker.depth(frame, DEPTH) > 0.1


def test_coarse_gate_compares_only_xy_and_does_not_lock_rejected_target():
    from arm.geometry import ArmError, marker_pose
    from arm.perception import MarkerTracker

    camera = camera_pose()
    marker = marker_pose([0, 0, 0.13], 1.4)
    frame = frame_with_markers(camera, [(15, marker)])
    tracker = MarkerTracker("DICT_4X4_50")
    with pytest.raises(ArmError, match="FINE_COARSE_CONFLICT"):
        tracker.estimate(frame, camera, [0.05, 0], OPTIONS)
    assert tracker.marker_id is None
    assert tracker.estimate(frame, camera, [0.01, 0], OPTIONS).pose[2, 3] == pytest.approx(0.13)


def test_auto_selection_rejects_ambiguity_and_identity_change():
    from arm.geometry import ArmError, marker_pose
    from arm.perception import MarkerTracker

    camera = camera_pose()
    first = marker_pose([-0.06, 0, 0.1], 0)
    second = marker_pose([0.06, 0, 0.1], 0)
    tracker = MarkerTracker("DICT_4X4_50")
    for markers, code in [([], "MARKER_NOT_DETECTED"),
                          ([(15, first), (20, second)], "MARKER_AMBIGUOUS")]:
        with pytest.raises(ArmError, match=code):
            tracker.estimate(frame_with_markers(camera, markers), camera, None, OPTIONS)
        assert tracker.marker_id is None
    tracker.estimate(frame_with_markers(camera, [(15, first)]), camera, None, OPTIONS)
    with pytest.raises(ArmError, match="MARKER_ID_MISMATCH"):
        tracker.depth(frame_with_markers(camera, [(20, second)]), DEPTH)
    assert tracker.marker_id == 15
    restored = MarkerTracker("DICT_4X4_50", locked_id=15)
    with pytest.raises(ArmError, match="MARKER_AMBIGUOUS"):
        restored.depth(frame_with_markers(camera, [(15, first), (20, second)]), DEPTH)


def test_specified_selection_uses_configured_dictionary_and_can_see_other_ids():
    from arm.geometry import marker_pose
    from arm.perception import MarkerTracker

    camera = camera_pose()
    first = marker_pose([-0.06, 0, 0.1], 0)
    second = marker_pose([0.06, 0, 0.1], 0)
    dictionary = "DICT_5X5_50"
    frame = frame_with_markers(camera, [(15, first), (20, second)], dictionary)
    tracker = MarkerTracker(dictionary, "specified_id", 20)
    estimates = tracker.estimate(frame, camera, None, OPTIONS)
    np.testing.assert_allclose(estimates.pose[:3, 3], second[:3, 3], atol=0.001)
    assert estimates.marker_id == 20


def test_invalid_depth_and_tilt_are_rejected_before_identity_lock():
    from arm.geometry import ArmError, marker_pose, transform
    from arm.perception import MarkerTracker

    camera = camera_pose()
    tracker = MarkerTracker("DICT_4X4_50")
    marker = marker_pose([0, 0, 0.1], 0)
    frame = frame_with_markers(camera, [(15, marker)])
    frame.depth_m[:] = np.nan
    with pytest.raises(ArmError, match="INVALID_DEPTH"):
        tracker.estimate(frame, camera, None, OPTIONS)
    tilt = Rotation.from_euler("x", 25, degrees=True).as_matrix()
    tilted_marker = transform(tilt, marker[:3, 3])
    frame = frame_with_markers(camera, [(15, tilted_marker)])
    with pytest.raises(ArmError, match="MARKER_TILTED"):
        tracker.estimate(frame, camera, None, OPTIONS)
    assert tracker.marker_id is None


def test_estimate_fails_closed_if_marker_tilt_limit_is_unconfigured():
    from arm.geometry import ArmError, marker_pose
    from arm.perception import MarkerTracker

    camera = camera_pose()
    marker = marker_pose([0, 0, 0.1], 0)
    frame = frame_with_markers(camera, [(15, marker)])
    opts = SimpleNamespace(**{**vars(OPTIONS), "max_tilt_rad": None})
    tracker = MarkerTracker("DICT_4X4_50")
    with pytest.raises(ArmError, match="MARKER_TILT_LIMIT_UNCONFIGURED"):
        tracker.estimate(frame, camera, None, opts)
    assert tracker.marker_id is None
