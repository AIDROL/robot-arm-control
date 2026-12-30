"""Geometry for the C02/M02 bench. Units are mm except TCP transforms."""
from itertools import combinations, permutations
from math import atan2, dist, hypot, isfinite, sqrt

from scipy.spatial.transform import Rotation

from . import bench_geometry
from .bench_layout import MZI_IDS, require_mzi_layout
from .geometry import ArmError, OBSERVATION_TCP_Z_M, transform
from .problem import HARDWARE_PROBLEM, base_radius, follows_constraints, order_constraints, scene_inventory

# Approximate disks about the top tags: 80x80, 100x91, offset screen,
# and the legacy allowance for the spare. This is a tabletop occupancy filter only.
RADII_MM = {1: 57, 4: 57, 21: 68, 22: 68, 2: 75, 5: 71}
GAP_MM = 5
# Ranking preference only. This isn't a bound on the controller or on J1.
EMPTY_SWEEP_WEIGHT_MM_PER_RAD = 100.


def base_sweep_rad(start_xy, end_xy):
    """Unsigned angle between two XY bearings at the base, independent of tool yaw."""
    x, y = start_xy
    u, v = end_xy
    return atan2(abs(x * v - y * u), x * u + y * v)


def max_empty_sweep_rad(problem, observations, start, order, *, photo_return=False):
    """Estimate unloaded transitions using tag centres, including the final park."""
    previous = start[:2, 3] * 1000.
    peak = 0.
    for marker_id in order:
        peak = max(peak, base_sweep_rad(previous, observations[marker_id]['xy_mm']))
        target = problem['markers'][str(marker_id)]['target']
        previous = target['x_mm'], target['y_mm']
    if photo_return:
        for point in photo_route(previous):
            peak = max(peak,base_sweep_rad(previous,point))
            previous = point
        return peak
    return max(peak, base_sweep_rad(previous, park_pose()[:2, 3] * 1000.))


def vertical_reach_bound_mm():
    # Nominal xarm7_nohand.xml dimensions. For vertical TCP at Z=400,
    # shoulder-to-wrist reach bounds the XY radius. USB MZI reserves a
    # refinement margin inside this estimate. Controller IK is still required.
    links = hypot(293., 52.5) + hypot(342.5, 77.5)
    dz = 400. + 172. + 97. - 267.
    return 76. + sqrt(links**2 - dz**2)


def mzi_view_rejection(config, path):
    """Veto only impossible USB Z400 view waypoints, never certify a path."""
    motion = config.motion
    if not (getattr(motion, 'mzi_sim_control', False) or motion.mzi_pickup_margin
            or motion.mzi_remote_review):
        return None
    marker = config.vision.marker_id
    if (marker not in (1, 2, 4, 5, 21, 22) or motion.transfer_tcp_z_mm != 400.
            or config.robot.tcp_offset_mm_deg != (0., 0., 172., 0., 0., 0.)):
        return None

    # The measured origin isn't a new command. Include a stationary goal
    # if _path_to coalesced it with the start. Inspect detours as well as
    # the view itself; the calibrated camera offset can put either outside.
    bound = vertical_reach_bound_mm()
    for pose in path[1:] or path:
        if (abs(pose[2, 3] - OBSERVATION_TCP_Z_M) > 1e-9
                or abs(pose[2, 2] + 1.) > 1e-9 or hypot(*pose[:2, 2]) > 1e-9):
            continue
        radius = 1000. * hypot(*pose[:2, 3])
        if not isfinite(radius) or radius > bound:
            return ArmError('OBSERVATION_REACH_LIMIT',
                            f'ID{marker:02d} Z400 竖直观察路径半径 {radius:.2f} mm，'
                            f'TCP172 理论上界 {bound:.2f} mm')
    return None


# Existing camera-refinement reserve, not a controller limit.
PICKUP_RESERVE_MM = 15.


def pickup_reach_warnings(observations):
    radius = vertical_reach_bound_mm()
    notes = []
    for marker_id, row in observations.items():
        r = hypot(*row['xy_mm'])
        # Previous D435 refinements differed from Hik by up to ~14 mm.
        if radius - r < PICKUP_RESERVE_MM:
            notes.append(f'ID{marker_id:02d} 取料半径 {r:.1f} mm，接近或超过 Z400 竖直姿态理论上界 '
                         f'{radius:.1f} mm。精定位后可能无解，建议启动前向基座方向调整并重新拍照。')
    return notes


def require_mzi_pickup_margin(observations, source):
    """Reject the Z400 / TCP172 extension band before a USB batch or a wrist transfer."""
    bound = vertical_reach_bound_mm()
    for marker_id, row in observations.items():
        radius = hypot(*row['xy_mm'])
        if not isfinite(radius):
            raise ArmError('INVALID_PICKUP_POSITION', f'{source} ID{marker_id:02d}')
        if bound - radius < PICKUP_RESERVE_MM:
            raise ArmError('PICKUP_REACH_MARGIN',
                           f'{source} ID{marker_id:02d} 取料半径 {radius:.1f} mm，'
                           f'Z400 模型剩余 {bound-radius:.1f} mm，低于 {PICKUP_RESERVE_MM:g} mm 预留量。'
                           '请在现场安全隔离后将取料点向基座内移，并重新核对六标和净空。')


def park_pose():
    # Based on the visible-table start of 20261213T130716765640Z, rounded
    # to the 400 mm transit plane. Coordinates are in the robot base frame.
    return transform(Rotation.from_euler('xyz', [180., 0., -92.91], degrees=True).as_matrix(),
                     [-.159, -.386, .400])


def _occupancy_radius(marker_id, spec, *, legacy):
    if legacy and marker_id in RADII_MM:
        if marker_id == 5 and spec.get("base_size_mm") == [80, 80] and spec.get("role") == "splitter":
            return RADII_MM[4]
        if "base_size_mm" not in spec:
            return RADII_MM[marker_id]
        return max(RADII_MM[marker_id], base_radius(marker_id, spec))
    return base_radius(marker_id, spec)


def _points(problem, observations):
    ids = problem['assembly_order']
    inventory = scene_inventory(problem)
    if set(observations) != set(inventory):
        raise ValueError(f'请核对任务和全部在场标记 {sorted(inventory)}')
    legacy = problem.get("schema_version") != HARDWARE_PROBLEM
    if legacy and 5 in ids:
        splitter = inventory[5]
        if splitter.get("role") != "splitter" or splitter.get("base_size_mm") != [80, 80]:
            raise ValueError("缺少 ID05 分光立方体底座确认")
    radii = {i: _occupancy_radius(i, spec, legacy=legacy)
             for i, spec in inventory.items()}
    source = {k: row['xy_mm'] for k, row in observations.items()}
    target = {}
    for k in ids:
        goal = problem['markers'][str(k)]['target']
        target[k] = (goal['x_mm'], goal['y_mm'])
    if any(len(xy) != 2 or not all(map(isfinite, xy)) for xy in (*source.values(), *target.values())):
        raise ValueError('平面坐标无效')
    for i, j in combinations(source, 2):
        if dist(source[i], source[j]) < radii[i] + radii[j] + GAP_MM:
            raise ValueError(f'初始 ID{i:02d} 和 ID{j:02d} 底座估算间距不足')
    if (not legacy and problem.get('workbench_profile') == bench_geometry.PROFILE
            and MZI_IDS.issubset(inventory)):
        require_mzi_layout(problem, {**source, **target}, radii, sources=source, gap_mm=GAP_MM)
    return source, target, radii


def _blocked(source, target, order, radii):
    occupied = source.copy()
    for i in order:
        for j, xy in occupied.items():
            if j != i and dist(target[i], xy) < radii[i] + radii[j] + GAP_MM:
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
    source, target, _ = _points(problem, observations)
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
    source, target, radii = _points(problem, observations)
    if sorted(order) != sorted(_pending_ids(problem, pending)):
        raise ValueError('预检顺序与待搬运清单不符')
    if not follows_constraints(order, order_constraints(problem)):
        raise ValueError('预检顺序违反配置中的先后约束')
    reason = _blocked(source, target, order, radii)
    if reason:
        raise ValueError(reason)


def photo_route(last):
    from .photo_pose import photo_pose
    return ([(279.,-260.)] if last[1]<-200. else []) + [photo_pose()[:2,3]*1000.]


def ranked_orders(problem, observations, start, *, pending=None, photo_return=False):
    source, target, radii = _points(problem, observations)
    ids = _pending_ids(problem, pending)
    constraints = order_constraints(problem)
    if not ids:
        return [(0., ())]
    park = park_pose()[:2, 3] * 1000.
    candidates = []
    last_conflict = None
    for order in permutations(ids):
        if not follows_constraints(order, constraints):
            continue
        reason = _blocked(source, target, order, radii)
        if reason:
            last_conflict = reason
            continue
        # Loaded XY spans are order-independent. Use empty travel as a
        # ranking heuristic; only the subsequent controller check selects a plan.
        last = target[order[-1]]
        tail = [last, *(photo_route(last) if photo_return else [park])]
        travel = dist(start[:2, 3] * 1000., source[order[0]]) + sum(dist(a,b) for a,b in zip(tail,tail[1:]))
        travel += sum(dist(target[a], source[b]) for a, b in zip(order, order[1:]))
        candidates.append((travel, order))
    if not candidates:
        raise ValueError(f'无可用顺序，最后一次冲突为 {last_conflict}，请检查目标区和相互占位')
    return sorted(candidates, key=lambda item: item[0])
