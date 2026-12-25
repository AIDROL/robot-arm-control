"""Map equal-rate straight Cartesian legs to native continuous xArm requests.

All positions in metres. A zero interpolation radius is only used at internal
points on the same line. A negative radius ends each stroke at a full stop.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import ArmError, checked_transform, rotation_error


LINE_STAGES = frozenset({'observation', 'observation_move', 'grasp_clearance',
                         'lift', 'transfer', 'lower', 'park'})


def straight_stroke(start, points, *, measured=False):
    """Require increasing progress along one line and one shortest rotation."""
    delta = points[-1][:3, 3] - start[:3, 3]
    length = np.linalg.norm(delta)
    turn = Rotation.from_matrix(start[:3, :3].T @ points[-1][:3, :3]).as_rotvec()
    if length < .001 or np.linalg.norm(turn) >= np.deg2rad(179.):
        return False
    # Only allow readback tolerance when rechecking a previously approved line.
    position_tol, angle_tol = (.0005, .005) if measured else (1e-7, 1e-6)
    previous = 0.
    for point in points[:-1]:
        offset = point[:3, 3] - start[:3, 3]
        fraction = float(offset @ delta / (length * length))
        if not previous < fraction < 1. or np.linalg.norm(offset - fraction * delta) > position_tol:
            return False
        expected = start.copy()
        expected[:3, :3] = start[:3, :3] @ Rotation.from_rotvec(fraction * turn).as_matrix()
        if rotation_error(expected, point) > angle_tol:
            return False
        previous = fraction
    return True


def path_radii(start, steps, *, stop_at=None):
    """Return intermediate indices only. Never blend corners or turns in place."""
    radii = {}
    first = 0
    for i, (name, point, speed, acc) in enumerate(steps[:-1]):
        following, goal, rate, acceleration = steps[i + 1]
        if (i != stop_at and name.rsplit(' ', 1)[-1] in LINE_STAGES and name == following
                and speed == rate and acc == acceleration
                and straight_stroke(start, [s[1] for s in steps[first:i + 2]])):
            radii[i] = 0.
        else:
            first, start = i + 1, point
    return radii


@dataclass(frozen=True)
class CheckedPoint:
    start: np.ndarray
    pose: np.ndarray
    speed: float
    acceleration: float
    through: bool


def checked_stages(steps, checks, *, before_grip):
    """Freeze the successful attempt, never the nominal path or failed retries."""
    if not checks or len(checks) != len(steps):
        raise ArmError('CONTROLLER_PREVIEW_INCOMPLETE')
    stages = {}
    for index, ((stage, point, speed, acc), row) in enumerate(zip(steps, checks)):
        if (row.get('stage') != stage or row.get('step_index') != index
                or row.get('radius_mm') not in (-1., 0.)):
            raise ArmError('CONTROLLER_PREVIEW_INCOMPLETE')
        if stage not in LINE_STAGES or (before_grip and stage != 'grasp_clearance'):
            continue
        start = checked_transform(row.get('leg_start_tcp_m')).copy()
        start.setflags(write=False)
        frozen = point.copy()
        frozen.setflags(write=False)
        stages.setdefault(stage, []).append(CheckedPoint(start, frozen, speed, acc, row['radius_mm'] == 0.))
    if any(points[-1].through for points in stages.values()):
        raise ArmError('CONTROLLER_PREVIEW_INCOMPLETE')
    return stages


def strokes(points, legs, acceleration):
    """Check the entire stage before returning even the first dispatch."""
    if not points or len(legs) != len(points):
        raise ArmError('CONTROLLER_PREVIEW_PATH_CHANGED')
    result, via = [], []
    for checked, (goal, rate) in zip(points, legs):
        expected_acc = acceleration(rate) if callable(acceleration) else acceleration
        if (not np.array_equal(checked.pose, goal) or rate != checked.speed
                or expected_acc != checked.acceleration or (via and via[-1].speed != rate)):
            raise ArmError('CONTROLLER_PREVIEW_PATH_CHANGED')
        if checked.through:
            via.append(checked)
        else:
            start = via[0].start if via else checked.start
            result.append((checked.pose, rate, tuple(p.pose for p in via), start))
            via = []
    if via:
        raise ArmError('CONTROLLER_PREVIEW_INCOMPLETE')
    return result
