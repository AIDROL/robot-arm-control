import numpy as np
import pytest
from scipy.spatial.transform import Rotation


def test_supervised_cartesian_timeout_allows_slow_in_place_yaw():
    from arm.geometry import supervised_cartesian_timeout

    # The real observation move had 3 degrees left after the old 45 s timeout.
    angle = np.deg2rad(27.3565)
    slow_timeout = supervised_cartesian_timeout(0., .003, angle)
    assert slow_timeout >= 60.
    assert supervised_cartesian_timeout(0., .015, angle) < slow_timeout
    assert supervised_cartesian_timeout(.09, .003, 0.) == 75.


@pytest.mark.parametrize("change", ["shape", "nan", "shear", "reflection", "last_row"])
def test_checked_transform_rejects_invalid_matrices(change):
    from arm.geometry import ArmError, checked_transform

    matrix = np.eye(4)
    if change == "shape":
        matrix = matrix[:3]
    elif change == "nan":
        matrix[0, 3] = np.nan
    elif change == "shear":
        matrix[0, 1] = 0.1
    elif change == "reflection":
        matrix[0, 0] = -1
    else:
        matrix[3, 3] = 1.000001
    with pytest.raises(ArmError, match="INVALID_TRANSFORM"):
        checked_transform(matrix)


def test_grasp_uses_both_offsets_and_the_measured_closing_axis():
    from arm.geometry import grasp_pose, marker_pose

    marker = marker_pose([0.3, 0.2, 0.1], np.pi / 2)
    grasp = grasp_pose(marker, [0, 0, -0.02], 0.1735, [0, 1, 0])
    np.testing.assert_allclose(grasp[:3, 3], [0.3, 0.2, 0.2535], atol=1e-10)
    np.testing.assert_allclose(grasp[:3, 1], [-1, 0, 0], atol=1e-10)
    np.testing.assert_allclose(grasp[:3, 2], [0, 0, -1], atol=1e-10)


@pytest.mark.parametrize("flipped", [False, True])
@pytest.mark.parametrize("target_yaw", [np.radians(-179), None])
def test_release_targets_object_yaw_and_xy_with_measured_pick_z(flipped, target_yaw):
    from arm.geometry import grasp_pose, marker_pose, release_pose, yaw_of

    start_yaw = np.radians(179)
    object_pose = marker_pose([0.3, 0.2, 0.1], start_yaw)
    actual = grasp_pose(object_pose, [0.003, 0.01, -0.02], 0.1735, [1, 0, 0],
                        yaw_adjustment_rad=0.12, flipped=flipped)
    actual[2, 3] += 0.0015
    actual[:3, :3] = Rotation.from_rotvec([0.001, -0.002, 0]).as_matrix() @ actual[:3, :3]
    relative = np.linalg.solve(actual, object_pose)
    release = release_pose(actual, relative, [0.4, 0.1], target_yaw, -0.002)
    placed = release @ relative
    expected_yaw = start_yaw if target_yaw is None else target_yaw
    assert yaw_of(placed) == pytest.approx(expected_yaw)
    np.testing.assert_allclose(placed[:2, 3], [0.4, 0.1], atol=1e-10)
    assert release[2, 3] == pytest.approx(0.253)
    np.testing.assert_allclose(release[:3, 2], [0, 0, -1], atol=1e-10)


def test_observation_steers_tilted_offset_optical_axis_to_source_xy():
    from arm.geometry import observation_pose, transform

    tcp_from_camera = transform(Rotation.from_euler("y", 20, degrees=True).as_matrix(),
                                [0.042, -0.025, 0.024])
    source = [0.32, 0.16]
    base_from_tcp = observation_pose(source, tcp_from_camera, np.diag([1, -1, -1]), 0.5, 0.1)
    base_from_camera = base_from_tcp @ tcp_from_camera
    camera_origin = base_from_camera[:3, 3]
    camera_direction = base_from_camera[:3, 2]
    ray_scale = (0.1 - camera_origin[2]) / camera_direction[2]
    np.testing.assert_allclose((camera_origin + ray_scale * camera_direction)[:2], source)
    assert ray_scale > 0
    assert base_from_tcp[2, 3] == 0.5


@pytest.mark.parametrize(("after", "error"), [
    (0.281, None),
    (0.309, "TRIAL_LIFT_FAILED"),
    (0.292, "TRIAL_LIFT_UNVERIFIED"),
])
def test_trial_depth_uses_projected_measured_displacement(after, error):
    from types import SimpleNamespace

    from arm.geometry import ArmError, trial_depth

    opts = SimpleNamespace(minimum_projection_m=0.015, held_tolerance_m=0.004,
                           stationary_tolerance_m=0.005)
    args = (0.28, after, [0, 0, 0.04], [0.6, 0, -0.8], opts)
    if error:
        with pytest.raises(ArmError, match=error):
            trial_depth(*args)
    else:
        assert trial_depth(*args) == pytest.approx((0.001, 0.032))
