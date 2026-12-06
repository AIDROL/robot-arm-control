"""RGB image-based alignment and horizontal-marker geometry in SI units."""
import numpy as np

from .geometry import ArmError, checked_transform, transform
from .perception import rays
from .visual_debug import project_pixel


def rgb_correction(frame, center_px, base_from_camera, nominal_depth_m):
    camera = checked_transform(base_from_camera)
    if not np.isfinite(nominal_depth_m) or nominal_depth_m <= 0:
        raise ArmError("INVALID_OBSERVATION_DISTANCE")
    center = np.asarray(center_px, dtype=float)
    point = rays(frame, [center])[0] * nominal_depth_m
    jacobian = np.empty((2, 2))
    for axis in range(2):
        shift = camera[:3, :3].T[:, axis] * 1e-4
        positive = project_pixel(frame, point - shift)
        negative = project_pixel(frame, point + shift)
        if positive is None or negative is None:
            raise ArmError("INVALID_VIEW_DIRECTION")
        jacobian[:, axis] = (positive - negative) / 2e-4
    if not np.isfinite(jacobian).all() or np.linalg.cond(jacobian) > 100:
        raise ArmError("ALIGNMENT_JACOBIAN_SINGULAR")
    return -np.linalg.solve(jacobian, center - frame.k[:2, 2])


def level_marker_pose(frame, corners, center, depth_m, base_from_camera):
    camera = checked_transform(base_from_camera)
    if not np.isfinite(depth_m) or depth_m <= 0:
        raise ArmError("INVALID_DEPTH")
    origin = camera[:3, 3]
    xyz = origin + camera[:3, :3] @ (rays(frame, [center])[0] * depth_m)
    directions = rays(frame, corners) @ camera[:3, :3].T
    if np.any(np.abs(directions[:, 2]) < 1e-6):
        raise ArmError("INVALID_VIEW_DIRECTION")
    distances = (xyz[2] - origin[2]) / directions[:, 2]
    if np.any(distances <= 0):
        raise ArmError("INVALID_VIEW_DIRECTION")
    points = origin + directions * distances[:, None]
    forward = (points[0] + points[1]) / 2 - points.mean(axis=0)
    norm = np.linalg.norm(forward)
    if norm < 1e-8:
        raise ArmError("INVALID_MARKER_CORNERS")
    forward /= norm
    normal = np.array([0., 0., 1.])
    return transform(np.column_stack((forward, np.cross(normal, forward), normal)), xyz)
