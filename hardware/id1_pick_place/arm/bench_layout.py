"""Geometric checks in xArm Base millimetres. No camera or controller access.

The MZI files specify tag poses, not calibrated optical axes. Test intended
beam segments for obstruction, independently of alignment and interference.
"""
from itertools import combinations
from math import dist, hypot, isfinite

from . import bench_geometry as bench
from .problem import scene_inventory


MZI_LEGS = ((1, 4), (4, 21), (21, 5), (4, 22), (22, 5), (5, 2))
MZI_IDS = frozenset(i for leg in MZI_LEGS for i in leg)
# Return beams retrace the two mirror legs.
MICHELSON_LEGS = (('laser', 'splitter'), ('splitter', 'reference_mirror'),
                   ('splitter', 'adjustable_mirror'), ('splitter', 'detector'))


class LayoutBlocked(ValueError):
    """A geometrically impossible layout or direct lift-and-transfer candidate."""


def intersects_fixture(start, end, fixture, padding):
    """Clip a finite segment to a padded box, including tangency and endpoints."""
    enter, leave = 0., 1.
    for a, b, lo, hi, pad in zip(start, end, fixture.lo_mm, fixture.hi_mm, padding, strict=True):
        lo -= pad + fixture.margin_mm
        hi += pad + fixture.margin_mm
        if a == b:
            if not lo <= a <= hi:
                return False
            continue
        t1, t2 = (lo - a) / (b - a), (hi - a) / (b - a)
        enter, leave = max(enter, min(t1, t2)), min(leave, max(t1, t2))
        if leave < enter:
            return False
    return True


def require_beam_clear(start_mm, end_mm, *, clearance_mm=5.):
    """Reject a 3D beam segment crossing the gantry, including bracket and lens."""
    if (len(start_mm) != 3 or len(end_mm) != 3 or clearance_mm < 0.
            or not all(map(isfinite, (*start_mm, *end_mm, clearance_mm)))):
        raise ValueError('光路坐标或净空无效')
    for fixture in bench.STATIC_OBSTACLES:
        if intersects_fixture(start_mm, end_mm, fixture, (clearance_mm,) * 3):
            raise LayoutBlocked(f'光路受阻 {fixture.name}')


def require_footprint_clear(xy_mm, radius_mm, top_z_mm, *, clearance_mm=5.):
    """Check the whole upright footprint against the plate boundary and fixtures."""
    if (len(xy_mm) != 2 or radius_mm <= 0. or clearance_mm < 0.
            or top_z_mm <= bench.TABLE_Z_MM
            or not all(map(isfinite, (*xy_mm, radius_mm, top_z_mm, clearance_mm)))):
        raise ValueError('器件占位或净空无效')
    for p, lo, hi in zip(xy_mm, bench.TABLE_MIN_MM, bench.TABLE_MAX_MM, strict=True):
        if min(p - lo, hi - p) < radius_mm + clearance_mm:
            raise LayoutBlocked('器件底座超出台面或边缘净空不足')
    for fixture in bench.STATIC_OBSTACLES:
        margin = clearance_mm + fixture.margin_mm
        if top_z_mm < fixture.lo_mm[2] - margin or bench.TABLE_Z_MM > fixture.hi_mm[2] + margin:
            continue
        distance = hypot(*(max(lo - margin - p, p - hi - margin, 0.) for p, lo, hi in
                           zip(xy_mm, fixture.lo_mm[:2], fixture.hi_mm[:2], strict=True)))
        if distance <= radius_mm:
            raise LayoutBlocked(f'器件与 {fixture.name} 净空不足')


def _require_corridor(start, end, bottom_z, top_z, radius, label, gap):
    # Use the circumscribed square for a conservative upright sweep.
    z = (bottom_z + top_z) / 2.
    pad = (radius + gap, radius + gap, top_z - z + gap)
    for fixture in bench.STATIC_OBSTACLES:
        if intersects_fixture((*start, z), (*end, z), fixture, pad):
            raise LayoutBlocked(f'{label} 受阻 {fixture.name}')


def _disk_hits_leg(start, end, center, radius):
    dx, dy = end[0] - start[0], end[1] - start[1]
    x, y = center[0] - start[0], center[1] - start[1]
    length_sq = dx * dx + dy * dy
    if length_sq == 0.:
        raise LayoutBlocked('光路两端重合')
    t = min(1., max(0., (x * dx + y * dy) / length_sq))
    return hypot(x - t * dx, y - t * dy) <= radius


def require_mzi_layout(problem, targets, radii, *, sources=None, direct_moves=(), gap_mm=5.,
                       optical_centers=None):
    """Screen the six ID-based target footprints and both interferometer arms.

    For the nominal IK previews only, also check the carried footprint along
    their straight transfer at TCP Z400. Joint-space planners use their actual
    sampled route instead. Fixed source and screen use their measured XY.
    """
    if problem.get('workbench_profile', bench.PROFILE) != bench.PROFILE:
        raise ValueError('MZI 工作台配置不匹配')
    if problem['overhead']['base_mounting_height_mm'] != -bench.TABLE_Z_MM:
        raise ValueError('基座安装高度与工作台配置不一致')
    inventory = scene_inventory(problem)
    if not MZI_IDS.issubset(targets):
        raise ValueError('MZI 缺少完整六件目标')
    tops = {}
    for marker, xy in targets.items():
        part = inventory[marker]
        tops[marker] = (bench.TABLE_Z_MM + part['height_above_table_mm']
                        if 'target' in part else part['base_z_mm'])
        try:
            require_footprint_clear(xy, radii[marker], tops[marker], clearance_mm=gap_mm)
            if sources is not None:
                require_footprint_clear(sources[marker], radii[marker], tops[marker], clearance_mm=gap_mm)
        except LayoutBlocked as exc:
            raise LayoutBlocked(f'ID{marker:02d} {exc}') from exc

    for a, b in combinations(targets, 2):
        if dist(targets[a], targets[b]) < radii[a] + radii[b] + gap_mm:
            raise LayoutBlocked(f'ID{a:02d} 与 ID{b:02d} 目标间距不足')

    # Preserve the conservative envelope for legacy USB files. A traced
    # design supplies actual ray endpoints in Base mm, including Z.
    if optical_centers is not None and not MZI_IDS.issubset(optical_centers):
        raise ValueError('MZI 缺少光学中心')
    rays = targets if optical_centers is None else optical_centers
    for a, b in MZI_LEGS:
        label = f'光路 ID{a:02d}→ID{b:02d}'
        if optical_centers is None:
            _require_corridor(targets[a], targets[b], bench.TABLE_Z_MM, max(tops.values()), 0., label, gap_mm)
        else:
            require_beam_clear(rays[a], rays[b], clearance_mm=gap_mm)
        # Treat unrelated optics as opaque over their entire footprint. Only
        # the two intended endpoints have a presumed transmitting/reflecting aperture.
        for other, xy in targets.items():
            if other not in (a, b) and _disk_hits_leg(rays[a], rays[b], xy, radii[other] + gap_mm):
                raise LayoutBlocked(f'{label} 受阻 ID{other:02d}')
    for marker in direct_moves:
        offset = problem['markers'][str(marker)]['grasp']['marker_to_pinch_mm']
        if len(offset) != 3 or not all(map(isfinite, offset)):
            raise ValueError(f'ID{marker:02d} 夹持偏移无效')
        # The pinch offset turns with the part. Pad for rotation on the chord.
        top = 400. - offset[2]
        bottom = top - (tops[marker] - bench.TABLE_Z_MM)
        if bottom < bench.TABLE_Z_MM + gap_mm:
            raise LayoutBlocked(f'搬运 ID{marker:02d} 离台净空不足')
        radius = radii[marker] + 2 * hypot(*offset[:2])
        for xy in (sources[marker], targets[marker]):
            _require_corridor(xy, xy, bench.TABLE_Z_MM, top, radius, f'升降 ID{marker:02d}', gap_mm)
        _require_corridor(sources[marker], targets[marker], bottom, top, radius,
                          f'搬运 ID{marker:02d}', gap_mm)
