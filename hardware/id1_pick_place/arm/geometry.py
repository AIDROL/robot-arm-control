"""Units are metres and radians. Transforms map child coordinates into parent."""
import numpy as np
from scipy.spatial.transform import Rotation

OBSERVATION_TCP_Z_M = .4


class ArmError(RuntimeError):
    def __init__(self, code, detail=None):
        self.code = code
        super().__init__(code if detail is None else f"{code}: {detail}")


def transform(rotation=None, translation=None):
    result = np.eye(4)
    if rotation is not None:
        result[:3, :3] = rotation
    if translation is not None:
        result[:3, 3] = translation
    return result


def checked_transform(value):
    try:
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as error:
        raise ArmError("INVALID_TRANSFORM") from error
    if (result.shape != (4, 4) or not np.isfinite(result).all()
            or not np.allclose(result[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
            or not np.allclose(result[:3, :3].T @ result[:3, :3], np.eye(3), atol=1e-8, rtol=0)
            or not np.isclose(np.linalg.det(result[:3, :3]), 1, atol=1e-8, rtol=0)):
        raise ArmError("INVALID_TRANSFORM")
    return result


def rotation_error(first, second):
    return Rotation.from_matrix(first[:3, :3].T @ second[:3, :3]).magnitude()


def cartesian_turn_waypoints(start, goal, *, preferred_yaw=None):
    """Make the direction of a near-half-turn explicit to the robot controller."""
    start_rotation = start[:3, :3]
    delta = Rotation.from_matrix(start_rotation.T @ goal[:3, :3])
    if (preferred_yaw is not None and abs(preferred_yaw) >= np.deg2rad(175.)
            and delta.magnitude() >= np.deg2rad(175.)):
        world_yaw = wrap_yaw(yaw_of(goal) - yaw_of(start))
        if preferred_yaw * world_yaw < 0:
            world_yaw -= np.copysign(2. * np.pi, world_yaw)
        half_turn = Rotation.from_euler('z', .5 * world_yaw).as_matrix()
        return [transform(half_turn @ start_rotation, .5 * (start[:3, 3] + goal[:3, 3])), goal]
    if delta.magnitude() < np.deg2rad(179.):
        return [goal]
    midpoint = transform(start_rotation @ Rotation.from_rotvec(.5 * delta.as_rotvec()).as_matrix(),
                         .5 * (start[:3, 3] + goal[:3, 3]))
    return [midpoint, goal]


def cartesian_timeout(distance_m, speed_m_s, minimum_s=20.):
    return max(minimum_s, 2. * distance_m / speed_m_s + 10.)


def supervised_cartesian_timeout(distance_m, speed_m_s, rotation_rad, minimum_s=30.):
    translation_timeout_s = cartesian_timeout(distance_m, speed_m_s) + 5.
    if rotation_rad <= np.deg2rad(.5):
        return max(minimum_s, 30., translation_timeout_s)

    # UFACTORY maps set_position speed 0–1000 to 0–180 deg/s for
    # in-place TCP rotation. Use that rate to budget the rotation as well.
    sdk_speed = speed_m_s * 1000.
    angular_speed_rad_s = np.pi * sdk_speed / 1000.
    rotation_timeout_s = 2. * rotation_rad / angular_speed_rad_s + 15.
    return max(minimum_s, 45., translation_timeout_s, rotation_timeout_s)


def translated(pose, displacement):
    result = pose.copy()
    result[:3, 3] += displacement
    return result


def correction(error, limit):
    delta = np.r_[error[:2], 0.]
    return delta * min(1., limit / max(np.linalg.norm(delta), 1e-12))


def trial_depth(before, after, displacement, axis, opts):
    observed = after - before
    expected = -float(np.dot(axis, displacement))
    if (not np.isfinite([observed, expected]).all() or expected < opts.minimum_projection_m
            or expected <= opts.held_tolerance_m + opts.stationary_tolerance_m):
        raise ArmError("TRIAL_LIFT_UNVERIFIED", "depth hypotheses cannot be distinguished")
    if abs(observed) <= opts.held_tolerance_m:
        return observed, expected
    if abs(observed - expected) <= opts.stationary_tolerance_m:
        raise ArmError("TRIAL_LIFT_FAILED", "marker remained on the bench")
    raise ArmError("TRIAL_LIFT_UNVERIFIED", "depth change falls outside both decision intervals")


def marker_pose(xyz, yaw):
    """Build a level marker pose with its decoded forward direction on +X."""
    return transform(Rotation.from_euler("z", yaw).as_matrix(), xyz)


def wrap_yaw(yaw):
    return float((yaw + np.pi) % (2 * np.pi) - np.pi)


def yaw_of(pose):
    forward = pose[:2, 0]
    if not np.isfinite(forward).all() or np.linalg.norm(forward) < 1e-8:
        raise ArmError("INVALID_YAW_DIRECTION")
    return wrap_yaw(np.arctan2(forward[1], forward[0]))


def nominal_observation_pose(start, hand_eye, source_xy, distance, *, yaw=0.):
    start = checked_transform(start)
    hand_eye = checked_transform(hand_eye)
    source = np.asarray(source_xy, dtype=float)
    if source.shape != (2,) or not np.isfinite(source).all() or not np.isfinite(distance) or distance <= 0:
        raise ArmError('INVALID_SOURCE_XY')
    rotation = Rotation.from_euler('xyz', [-np.pi, 0., yaw]).as_matrix()
    if (rotation @ hand_eye[:3,2])[2] >= -.1:
        raise ArmError('INVALID_VIEW_DIRECTION')
    offset = rotation @ (hand_eye[:3,3] + hand_eye[:3,2] * distance)
    target = start.copy()
    target[:3,:3] = rotation
    target[:2,3] = source - offset[:2]
    target[2,3] = OBSERVATION_TCP_Z_M
    return target


def observation_pose(source_xy, tcp_from_camera, rotation, tcp_z, reference_z):
    """Aim the optical axis at the coarse XY on a horizontal reference plane."""
    tcp_from_camera = checked_transform(tcp_from_camera)
    base_from_tcp = checked_transform(transform(rotation, [0, 0, tcp_z]))
    base_from_camera = base_from_tcp @ tcp_from_camera
    camera_origin = base_from_camera[:3, 3]
    optical_axis = base_from_camera[:3, 2]
    if optical_axis[2] >= -0.1:
        raise ArmError("INVALID_VIEW_DIRECTION", "the optical axis must point toward the table")
    distance = (reference_z - camera_origin[2]) / optical_axis[2]
    if not np.isfinite(distance) or distance <= 0:
        raise ArmError("INVALID_VIEW_DIRECTION", "the reference plane must be in front of the camera")
    source = np.asarray(source_xy, dtype=float)
    if source.shape != (2,) or not np.isfinite(source).all():
        raise ArmError("INVALID_SOURCE_XY")
    base_from_tcp[:2, 3] = source - (camera_origin + distance * optical_axis)[:2]
    return base_from_tcp


def _horizontal_unit(vector, error_code):
    horizontal = np.array([vector[0], vector[1], 0.0])
    length = np.linalg.norm(horizontal)
    if not np.isfinite(length) or length < 1e-8:
        raise ArmError(error_code)
    return horizontal / length


def grasp_pose(marker, marker_to_pinch_m, tcp_to_pinch_m, closing_axis_tcp,
               yaw_adjustment_rad=0, flipped=False):
    """Place the pinch center at its marker-relative offset, with vertical tool +Z."""
    marker = checked_transform(marker)
    closing_axis = np.asarray(closing_axis_tcp, dtype=float)
    if closing_axis.shape != (3,) or not np.isfinite(closing_axis).all() or abs(closing_axis[2]) > 1e-8:
        raise ArmError("INVALID_CLOSING_AXIS", "expected a vector in the TCP XY plane")
    closing_axis = _horizontal_unit(closing_axis, "INVALID_CLOSING_AXIS")
    tcp_z = np.array([0.0, 0.0, 1.0])
    base_down = -tcp_z
    marker_left = _horizontal_unit(marker[:3, 1], "INVALID_MARKER_ORIENTATION")
    adjustment = yaw_adjustment_rad + (np.pi if flipped else 0)
    base_closing = Rotation.from_euler("z", adjustment).apply(marker_left)

    tcp_basis = np.column_stack((closing_axis, np.cross(tcp_z, closing_axis), tcp_z))
    base_basis = np.column_stack((base_closing, np.cross(base_down, base_closing), base_down))
    rotation = base_basis @ tcp_basis.T
    pinch = marker[:3, 3] + marker[:3, :3] @ np.asarray(marker_to_pinch_m)
    return checked_transform(transform(rotation, pinch - rotation[:, 2] * tcp_to_pinch_m))


def release_pose(actual_pick_tcp, tcp_from_marker, target_xy, target_yaw, offset_m):
    """Solve a vertical release TCP pose for the desired marker XY and directed yaw."""
    actual_pick_tcp = checked_transform(actual_pick_tcp)
    tcp_from_marker = checked_transform(tcp_from_marker)
    if target_yaw is None:
        target_yaw = yaw_of(actual_pick_tcp @ tcp_from_marker)

    # Preserve the held transform and restore verticality if readback has slight tilt.
    x = _horizontal_unit(actual_pick_tcp[:3, 0], "INVALID_TCP_ORIENTATION")
    down = np.array([0.0, 0.0, -1.0])
    vertical = np.column_stack((x, np.cross(down, x), down))
    current_yaw = yaw_of(transform(vertical) @ tcp_from_marker)
    rotation = Rotation.from_euler("z", wrap_yaw(target_yaw - current_yaw)).as_matrix() @ vertical
    target = np.asarray(target_xy, dtype=float)
    if target.shape != (2,) or not np.isfinite(target).all():
        raise ArmError("INVALID_TARGET_XY")
    tcp_xy = target - (rotation @ tcp_from_marker[:3, 3])[:2]
    return checked_transform(transform(rotation, np.r_[tcp_xy, actual_pick_tcp[2, 3] + offset_m]))
