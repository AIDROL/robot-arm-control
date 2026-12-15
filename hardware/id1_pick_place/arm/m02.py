"""Geometry for the six-marker C02/M02 bench. Units are mm except TCP transforms."""
from itertools import combinations, permutations
from math import dist, hypot, isfinite, sqrt

from scipy.spatial.transform import Rotation

from .geometry import transform

# Approximate disks about the top tags: 80x80, 100x91, offset screen,
# and an assumed 100x100 spare. This is a tabletop occupancy filter only.
RADII_MM = {1: 57, 4: 57, 21: 68, 22: 68, 2: 75, 5: 71}
GAP_MM = 5


def pickup_reach_warnings(observations):
    # Nominal xarm7_nohand.xml dimensions. For vertical TCP at Z=400,
    # shoulder-to-wrist reach bounds the XY radius. This is an advisory
    # estimate only. The controller decides reachability using calibrated IK.
    links = hypot(293., 52.5) + hypot(342.5, 77.5)
    dz = 400. + 172. + 97. - 267.
    radius = 76. + sqrt(links**2 - dz**2)
    notes = []
    for marker_id, row in observations.items():
        r = hypot(*row['xy_mm'])
        # Previous D435 refinements differed from Hik by up to ~14 mm.
        if radius - r < 15.:
            notes.append(f'ID{marker_id:02d} 取料半径 {r:.1f} mm，接近或超过 Z400 竖直姿态理论上界 '
                         f'{radius:.1f} mm。精定位后可能无解，建议启动前向基座方向调整并重新拍照。')
    return notes


def park_pose():
    # Based on the visible-table start of 20261213T130716765640Z, rounded
    # to the 400 mm transit plane. Coordinates are in the robot base frame.
    return transform(Rotation.from_euler('xyz', [180., 0., -92.91], degrees=True).as_matrix(),
                     [-.159, -.386, .400])


def _points(problem, observations):
    ids = problem['assembly_order']
    expected = {1, 4, 21, 22}
    if 'fixed_screen' not in problem:
        expected.add(2)
    elif problem['fixed_screen']['marker_id'] != 2:
        raise ValueError('固定光屏必须是 ID02')
    if (len(ids) != len(expected) or set(ids) != expected or any(type(i) is not int for i in ids)
            or set(problem['markers']) != {str(i) for i in expected}
            or problem['spare_marker']['marker_id'] != 5 or set(observations) != set(RADII_MM)):
        raise ValueError('需要六标和备用 ID05。固定光屏时搬运四件，可移动光屏时搬运五件')
    source = {k: row['xy_mm'] for k, row in observations.items()}
    target = {}
    for k in ids:
        goal = problem['markers'][str(k)]['target']
        target[k] = (goal['x_mm'], goal['y_mm'])
    if any(len(xy) != 2 or not all(map(isfinite, xy)) for xy in (*source.values(), *target.values())):
        raise ValueError('平面坐标无效')
    for i, j in combinations(source, 2):
        if dist(source[i], source[j]) < RADII_MM[i] + RADII_MM[j] + GAP_MM:
            raise ValueError(f'初始 ID{i:02d} 和 ID{j:02d} 底座估算间距不足')
    return source, target


def _blocked(source, target, order):
    occupied = source.copy()
    for i in order:
        for j, xy in occupied.items():
            if j != i and dist(target[i], xy) < RADII_MM[i] + RADII_MM[j] + GAP_MM:
                return f'ID{i:02d} 目标区被 ID{j:02d} 占用'
        occupied[i] = target[i]


def _pending_ids(problem, pending):
    ids = problem['assembly_order']
    if pending is None:
        return ids
    if (any(type(i) is not int for i in pending) or len(set(pending)) != len(pending)
            or not set(pending) <= set(ids)):
        raise ValueError('待搬运清单无效')
    return [i for i in ids if i in pending]


def pending_pickups(problem, observations, *, pending=None):
    """Skip only tags inside both final-scene tolerances. Keep their measured footprints."""
    source, target = _points(problem, observations)
    settings = problem['workflow']
    xy_limit, yaw_limit = settings['scene_match_xy_mm'], settings['scene_match_yaw_deg']
    if not all(isfinite(limit) and limit > 0 for limit in (xy_limit, yaw_limit)):
        raise ValueError('场景复拍阈值必须是正数')
    result = []
    for i in _pending_ids(problem, pending):
        yaw = observations[i]['yaw_deg']
        goal = problem['markers'][str(i)]['target']['yaw_deg']
        if not isfinite(yaw) or not isfinite(goal):
            raise ValueError(f'ID{i:02d} 偏航角无效')
        yaw_error = abs((goal - yaw + 180.) % 360. - 180.)
        if dist(source[i], target[i]) > xy_limit or yaw_error > yaw_limit:
            result.append(i)
    return result


def validate_order(problem, observations, order, *, pending=None):
    source, target = _points(problem, observations)
    if sorted(order) != sorted(_pending_ids(problem, pending)):
        raise ValueError('预检顺序与待搬运清单不符')
    reason = _blocked(source, target, order)
    if reason:
        raise ValueError(reason)


def ranked_orders(problem, observations, start, *, pending=None):
    source, target = _points(problem, observations)
    ids = _pending_ids(problem, pending)
    if not ids:
        return [(0., ())]
    park = park_pose()[:2, 3] * 1000.
    candidates = []
    for order in permutations(ids):
        reason = _blocked(source, target, order)
        if reason:
            continue
        # Loaded XY spans are order-independent. Use empty travel as a
        # ranking heuristic; only the subsequent controller check selects a plan.
        travel = dist(start[:2, 3] * 1000., source[order[0]]) + dist(target[order[-1]], park)
        travel += sum(dist(target[a], source[b]) for a, b in zip(order, order[1:]))
        candidates.append((travel, order))
    if not candidates:
        raise ValueError(f'无可用顺序，最后一次冲突为 {reason}，请检查目标区和相互占位')
    return sorted(candidates, key=lambda item: item[0])
