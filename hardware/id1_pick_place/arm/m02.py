"""Geometry for the six-marker M02 bench. Units here are mm except TCP transforms."""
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
    if (len(ids) != 4 or set(ids) != {21, 1, 22, 4} or problem['fixed_screen']['marker_id'] != 2
            or problem['spare_marker']['marker_id'] != 5 or set(observations) != set(RADII_MM)):
        raise ValueError('M02 需要四件取放任务、固定 ID02 和备用 ID05')
    source = {k: row['xy_mm'] for k, row in observations.items()}
    target = {}
    for k in ids:
        goal = problem['markers'][str(k)]['target']
        target[k] = (goal['x_mm'], goal['y_mm'])
    if any(len(xy) != 2 or not all(map(isfinite, xy)) for xy in (*source.values(), *target.values())):
        raise ValueError('M02 平面坐标无效')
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
    if not pending or len(set(pending)) != len(pending) or not set(pending) <= set(ids):
        raise ValueError('M02 待搬运清单无效')
    return [i for i in ids if i in pending]


def _cable_conflict(problem, order):
    # On this bench the cable from the placed source has repeatedly
    # crossed the landing area of the second mirror.
    return (problem.get('workflow', {}).get('source_cable_crosses_id22', False)
            and 22 in order and (1 not in order or order.index(1) < order.index(22)))


def validate_order(problem, observations, order, *, pending=None):
    source, target = _points(problem, observations)
    if sorted(order) != sorted(_pending_ids(problem, pending)):
        raise ValueError('预检顺序与待搬运清单不符')
    if _cable_conflict(problem, order):
        raise ValueError('ID01 线缆会经过 ID22 落点，须先放 ID22')
    reason = _blocked(source, target, order)
    if reason:
        raise ValueError(reason)


def ranked_orders(problem, observations, start, *, pending=None):
    source, target = _points(problem, observations)
    park = park_pose()[:2, 3] * 1000.
    candidates = []
    cable_blocked = False
    for order in permutations(_pending_ids(problem, pending)):
        reason = _blocked(source, target, order)
        if reason:
            continue
        if _cable_conflict(problem, order):
            cable_blocked = True
            continue
        # Loaded XY spans are order-independent. Use empty travel as a
        # ranking heuristic; only the subsequent controller check selects a plan.
        travel = dist(start[:2, 3] * 1000., source[order[0]]) + dist(target[order[-1]], park)
        travel += sum(dist(target[a], source[b]) for a, b in zip(order, order[1:]))
        candidates.append((travel, order))
    if not candidates:
        if cable_blocked:
            raise ValueError('ID01 线缆会经过 ID22 落点。请在安全停机后调整初始摆放，'
                             '让 ID22 能先于 ID01 放置，再重新拍照。')
        raise ValueError(f'M02 无可用顺序，最后一次冲突为 {reason}，请检查目标区和相互占位')
    def rank(item):
        travel, order = item
        # The source cable can sweep over the ID22 destination after release.
        # Keep orders clearing an occupied goal available as fallbacks.
        cable = (problem.get('workflow', {}).get('prefer_22_before_01', False)
                 and 1 in order and 22 in order and order.index(1) < order.index(22))
        return cable, travel
    return sorted(candidates, key=rank)
