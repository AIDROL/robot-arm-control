"""Candidate geometry for supervised, level transfers. Distances are metres."""
import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import ArmError, rotation_error

JOINT_SPAN_DEG = 135.
MAX_OUTWARD_M = .040
SPLITTER_REVERSE_MIN_RAD = np.deg2rad(165.)


def kinematic_rejection(error):
    """Classify only virtual, seeded IK failures, including a rejected batch prefix."""
    if error.code != 'CONTROLLER_PREVIEW_REJECTED' or hasattr(error, 'check_result'):
        return None
    if hasattr(error, 'cached_kinematic_cause'):
        return error.cached_kinematic_cause
    cause = error.__cause__
    if getattr(cause, 'code', None) in {'JOINT_LIMIT', 'IK_BRANCH_CHANGE'}:
        return cause.code
    if (getattr(cause, 'vendor_method', None) == 'get_inverse_kinematics'
            and getattr(cause, 'vendor_code', None) == 10):
        return 'IK_UNREACHABLE'
    return None


def can_reroute(error, steps):
    """Indices belong to the bounded candidate, including its vertical subdivisions."""
    index = getattr(error, 'step_index', None)
    if type(index) is not int or not 0 <= index < len(steps) or steps[index][0] != 'transfer':
        return False
    if error.code == 'TCP_LIMIT' and getattr(error, 'failed_sample', 0) > 0:
        # The measured start has no index. All routes share the final TCP.
        final = index + 1 == len(steps) or steps[index + 1][0] != 'transfer'
        return not (final and getattr(error, 'at_goal', False))
    return (kinematic_rejection(error) is not None or
            (error.code == 'CONTROLLER_PREVIEW_REJECTED' and getattr(error, 'check_result', None) == 21))


def needs_screen(start, goal):
    # Two normal short legs fit within 2 x (220 mm, 55 degrees). These
    # thresholds select extra queries, never relax a controller limit.
    return bool(np.linalg.norm(goal[:2, 3] - start[:2, 3]) > .440
                or rotation_error(start, goal) > np.deg2rad(110.))


def transfer_corners(start, goal, *, splitter=False):
    """Keep pickup, release, height and grip fixed. Only the splitter may reverse a near half turn."""
    first, last = start[:2, 3], goal[:2, 3]
    delta = last - first
    length = np.linalg.norm(delta)
    if length < .002 or abs(goal[2, 3] - start[2, 3]) > 1e-9:
        return
    rotation = start[:3, :3]
    rv = Rotation.from_matrix(rotation.T @ goal[:3, :3]).as_rotvec()
    midpoint = (first + last) / 2.

    def via(xy, progress, turn=rv):
        pose = start.copy()
        pose[:2, 3] = xy
        pose[:3, :3] = rotation @ Rotation.from_rotvec(progress * turn).as_matrix()
        return pose

    if np.linalg.norm(rv) > np.deg2rad(1.):
        yield 'early', via(midpoint, .60)
        yield 'late', via(midpoint, .40)

    # Outward normal increases (or preserves) base distance at every
    # corresponding point along the chord. Stay inside the endpoints' XY
    # box and maximum reach. This is not a swept-volume collision test.
    normal = np.array([-delta[1], delta[0]]) / length
    if midpoint @ normal < 0.:
        normal = -normal
    offset = min(MAX_OUTWARD_M, .08 * length)
    corner = midpoint + offset * normal
    bend = (offset >= .005 and np.all(np.abs(corner - midpoint) <= np.abs(delta) / 2.)
            and np.linalg.norm(corner) <= max(np.linalg.norm(first), np.linalg.norm(last)))
    if bend:
        yield 'outward', via(corner, .50)

    # A splitter can cross the same veto region on the straight and outer tracks.
    # The intermediate track lies inside their convex hull. Keep both turns
    # below 180 degrees so the chosen rotation is explicit on each stroke.
    angle = np.linalg.norm(rv)
    if not splitter or angle <= np.deg2rad(110.):
        return
    inner = (midpoint + corner) / 2. if bend else midpoint
    yield 'offset_late', via(inner, .20)
    yield 'offset_early', via(corner if bend else midpoint, .80)

    # Restrict the longer arc to a vertical tool and a near-vertical yaw axis.
    # A real XY corner prevents blending across the change of rotation branch.
    if (not bend or angle < SPLITTER_REVERSE_MIN_RAD
            or max(np.linalg.norm(p[:3, 2] - [0., 0., -1.]) for p in (start, goal)) > .001
            or np.linalg.norm(rv[:2]) > .001 * angle):
        return
    opposite = rv * (1. - 2. * np.pi / angle)
    yield 'offset_reverse', via(inner, .50, opposite)
    yield 'outward_reverse', via(corner, .50, opposite)


def transfer_metrics(lift, target, travel):
    """Validate the actual waypoints and measure the full arc, including a possible longer turn."""
    if not travel or not np.array_equal(travel[-1], target):
        raise ArmError('INVALID_TRANSFER_PATH')
    delta = target[:2, 3] - lift[:2, 3]
    length2 = float(delta @ delta)
    offset = length = angle = 0.
    previous = lift
    for p in travel:
        xy = p[:2, 3] - lift[:2, 3]
        fraction = np.clip(xy @ delta / length2, 0., 1.) if length2 else 0.
        distance = np.linalg.norm(xy - fraction * delta)
        if not (distance <= MAX_OUTWARD_M + 1e-9 and abs(p[2, 3] - lift[2, 3]) <= 1e-9):
            raise ArmError('INVALID_TRANSFER_PATH', '搬运点超出 40 mm 绕行范围或改变了高度')
        offset = max(offset, float(distance))
        length += np.linalg.norm(p[:2, 3] - previous[:2, 3])
        angle += rotation_error(previous, p)
        previous = p
    return dict(distance_mm=round(float(length * 1000.), 2), offset_mm=round(offset * 1000., 2),
                turn_deg=round(float(np.rad2deg(angle)), 2))


def transfer_stop(steps, rows):
    """Return a balanced physical stop for a long, high-turn straight stroke.

    Use the sampled IK branch from the measured seed, including the predicted
    joints at lift height. A change in turn timing or XY already creates a
    stop at its corner and must not gain another one.
    """
    indices = [i for i, step in enumerate(steps) if step[0] == 'transfer']
    if len(indices) < 2 or indices[0] == 0:
        return None
    before, end = indices[0] - 1, indices[-1]
    start, goal = steps[before][1], steps[end][1]
    turn = rotation_error(start, goal)
    if (rows[end]['joint_span_deg'] < JOINT_SPAN_DEG and
            not (np.linalg.norm(goal[:2, 3] - start[:2, 3]) > .440 and turn >= np.deg2rad(150.))):
        return None
    # Only split the original evenly interpolated route. For a half-turn we
    # must set the stop *before* merging, otherwise 4 legs merge as 3 + 1.
    for n, i in enumerate(indices[:-1], 1):
        fraction = n / len(indices)
        expected = (1. - fraction) * start[:3, 3] + fraction * goal[:3, 3]
        if (np.linalg.norm(steps[i][1][:3, 3] - expected) > 1e-7
                or abs(rotation_error(start, steps[i][1]) - turn * fraction) > 1e-6):
            return None
    return indices[len(indices) // 2 - 1]
