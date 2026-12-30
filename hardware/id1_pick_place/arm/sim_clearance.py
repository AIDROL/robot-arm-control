"""Offline tabletop envelope screening in Base mm. No hardware interfaces.

Upright parts are disks extruded from the table to the measured top marker.
TCP and held-part centres follow piecewise linear sample chords. When joint
samples are provided, also check world-aligned boxes around the moving links.
This is a coarse geometric filter, not a simulation of contact or grasp physics.
"""
from itertools import combinations
from math import dist, isfinite

import numpy as np
from scipy.spatial.transform import Rotation

from . import bench_geometry as bench
from .m02 import GAP_MM
from .problem import base_radius, scene_inventory


_LOADED = {'trial_lift', 'lift', 'transfer', 'rotate_at_transfer_height', 'lower', 'release_height'}
_EMPTY = {'observation', 'pregrasp_transfer', 'pregrasp_rotation', 'grasp_clearance',
          'grasp_approach', 'retreat', 'park'}
_FK_EPS_MM = .1  # Same numerical endpoint tolerance as SimJointPlanner.plan.
_FACE_I, _FACE_J = np.triu_indices(6, k=1)
_TOOL_RADIUS_MM = 100.
_FINGERTIP_MM = 20.
_FLANGE_MM = 172.


def _separation(horizontal, vertical):
    """Signed clearance of disjoint or overlapping extruded envelopes."""
    return np.where((horizontal > 0.) & (vertical > 0.), np.hypot(horizontal, vertical),
                    np.maximum(horizontal, vertical))


def _sweep(xy, bottom, radius, center, top, other_radius):
    # For each chord, combine the closest horizontal projection with the
    # lowest height along the chord. Conservative for simultaneous XYZ moves.
    start = xy[:-1] - center
    delta = np.diff(xy, axis=0)
    squared = (delta * delta).sum(axis=1)
    t = np.divide(-(start * delta).sum(axis=1), squared,
                  out=np.zeros_like(squared), where=squared > 0.).clip(0., 1.)
    closest = start + t[:, None] * delta
    horizontal = np.linalg.norm(closest, axis=1) - radius - other_radius
    vertical = np.minimum(bottom[:-1], bottom[1:]) - top
    return _separation(horizontal, vertical)


def _link_boxes(planner, q, tcp, *, first=3):
    """Replay the validated serial chain with the segment's Base registration."""
    if q.shape != (len(tcp), 7) or not np.isfinite(q).all():
        raise ValueError('invalid joint samples')
    align = tcp[0] @ np.linalg.inv(planner._fk_rows(q[:1])[0])
    pos = np.broadcast_to(align[:3, 3], (len(q), 3)).copy()
    rot = np.broadcast_to(align[:3, :3], (len(q), 3, 3))
    hinge = np.broadcast_to(np.eye(3), rot.shape).copy()
    model = planner.model
    for i, (offset, rest, c, s) in enumerate(zip(planner._offsets, planner._rest,
                                                 np.cos(q.T), np.sin(q.T)), 1):
        pos += rot @ offset
        hinge[:, 0, 0] = hinge[:, 1, 1] = c
        hinge[:, 1, 0], hinge[:, 0, 1] = s, -s
        rot = rot @ rest @ hinge
        if i < first:
            continue
        name = f'link{i}'
        body = model.body(name)
        for g in range(int(body.geomadr[0]), int(body.geomadr[0] + body.geomnum[0])):
            local = Rotation.from_quat(model.geom_quat[g][[1, 2, 3, 0]]).as_matrix()
            axes = rot @ local
            origin, extent = np.split(model.geom_aabb[g], 2)
            center = pos + rot @ model.geom_pos[g] + axes @ origin
            yield name, center * 1000., (np.abs(axes) @ extent) * 1000.


def _chord_minimum(gaps):
    """Minimum signed face separation for linearly interpolated AABBs.

    The largest of the six face gaps gives a conservative separation in mm.
    Along a chord its minimum occurs at an endpoint or where two faces tie.
    Solve only chords whose face-wise lower bound improves on the samples.
    """
    best = gaps.max(axis=1).min()
    possible = np.minimum(gaps[:-1], gaps[1:]).max(axis=1) < best
    if not possible.any():
        return best
    start = gaps[:-1][possible]
    delta = gaps[1:][possible] - start
    den = delta[:, _FACE_I] - delta[:, _FACE_J]
    t = np.divide(start[:, _FACE_J] - start[:, _FACE_I], den,
                  out=np.zeros_like(den), where=den != 0.).clip(0., 1.)
    return min(best, (start[:, None] + t[:, :, None] * delta[:, None]).max(axis=2).min())


def _fixture_gap(center, half, table_z_mm=bench.TABLE_Z_MM, *, include_base=False):
    """Nearest padded bench fixture along a sequence of Base-mm boxes."""
    low, high = center - half, center + half
    shift = np.array([0., 0., table_z_mm - bench.TABLE_Z_MM])
    fixtures = bench.STATIC_OBSTACLES if include_base else bench.FIXTURES
    margins = np.array([f.margin_mm for f in fixtures])[:, None]
    lo = np.array([f.lo_mm for f in fixtures]) + shift - margins
    hi = np.array([f.hi_mm for f in fixtures]) + shift + margins
    bounds = np.maximum(low.min(axis=0) - hi, lo - high.max(axis=0)).max(axis=1)
    best, name = np.inf, None
    for i in np.argsort(bounds):
        if bounds[i] >= best:
            break
        gap = _chord_minimum(np.column_stack((low - hi[i], lo[i] - high)))
        if gap < best:
            best, name = gap, fixtures[i].name
    return float(best), name


def tool_fixture_gap(tcp, *, table_z_mm=bench.TABLE_Z_MM, radius_mm=_TOOL_RADIUS_MM):
    """Provisional tool cylinder from flange through fingertips, including D435.

    TCP is 172 mm from the flange. Reserve another 20 mm beyond the pinch
    plane and a yaw-independent 100 mm radius for the offset wrist camera.
    """
    axis = tcp[:, :3, 2]
    center = tcp[:, :3, 3] * 1000. - (_FLANGE_MM - _FINGERTIP_MM) / 2. * axis
    half = ((_FLANGE_MM + _FINGERTIP_MM) / 2. * np.abs(axis)
            + max(_TOOL_RADIUS_MM, radius_mm) * np.sqrt(np.maximum(0., 1. - axis**2)))
    return _fixture_gap(center, half, table_z_mm)


def arm_fixture_gap(planner, q, tcp):
    """Minimum tool and link clearance for a nominal, empty-arm trajectory."""
    candidates = [(*tool_fixture_gap(tcp), 'tool')]
    for name, center, half in _link_boxes(planner, q, tcp, first=1):
        candidates.append((*_fixture_gap(center, half), name))
    return min(candidates)


def _minimum(values):
    return min((x for x in values if x is not None), default=None)


def screen_clearance(segments, observations, problem, *, table_z_mm=bench.TABLE_Z_MM, gap_mm=GAP_MM, planner=None):
    """Check (marker_id, stage, tcp_m[, q_rad]) segments in execution order.

    Observations include every stationary item. A cycle can move a subset of
    that inventory. Grasp/release contact is intentional only for the active
    part, and never permits another part to disappear from the scene.
    """
    inventory = scene_inventory(problem)
    obs = {int(k): v for k, v in observations.items()}
    if (set(inventory) != set(obs) or not isfinite(table_z_mm) or not isfinite(gap_mm)
            or gap_mm < 0.):
        raise ValueError('invalid clearance scene')
    centers = {i: np.asarray(row['xy_mm'], dtype=float) for i, row in obs.items()}
    tops = {i: float(row['base_z_mm']) for i, row in obs.items()}
    radii = {i: base_radius(i, spec) for i, spec in inventory.items()}
    for i in obs:
        if (centers[i].shape != (2,) or not np.isfinite(centers[i]).all()
                or not isfinite(tops[i]) or tops[i] <= table_z_mm):
            raise ValueError(f'invalid obstacle {i}')
    rows, violations, static = [], [], []
    fixture_gaps = []

    def edge_gap(xy, radius):
        return float(np.minimum(xy - bench.TABLE_MIN_MM, bench.TABLE_MAX_MM - xy).min() - radius)

    for i, xy in centers.items():
        height = tops[i] - table_z_mm
        center = np.array([[*xy, table_z_mm + height / 2.]])
        gap, fixture = _fixture_gap(center, [radii[i], radii[i], height / 2.], table_z_mm, include_base=True)
        fixture_gaps.append((gap, fixture, 'stationary'))
        for value, name in ((gap, fixture), (edge_gap(xy, radii[i]), 'table_edge')):
            static.append(value)
            if value < gap_mm:
                violations.append(dict(stage='initial', marker_id=i, obstacle_id=name,
                                       body='stationary', clearance_mm=value, required_mm=gap_mm))
    for a, b in combinations(centers, 2):
        distance = dist(centers[a], centers[b]) - radii[a] - radii[b]
        static.append(distance)
        if distance < gap_mm:
            violations.append(dict(stage='initial', marker_id=a, obstacle_id=b,
                                   body='stationary', clearance_mm=distance))
    previous = grip = None
    previous_links = {}
    held = None
    arm_count = 0
    for index, segment in enumerate(segments):
        marker, stage, raw, *joints = segment
        if (stage not in _LOADED | _EMPTY or len(joints) > 1
                or (marker not in inventory and not (stage == 'park' and marker is None))):
            raise ValueError(f'invalid clearance segment {index}')
        tcp = np.asarray(raw, dtype=float)
        if (tcp.ndim != 3 or tcp.shape[1:] != (4, 4) or not len(tcp)
                or not np.isfinite(tcp).all() or not np.allclose(tcp[:, 3], [0., 0., 0., 1.])
                or not np.allclose(tcp[:, :3, :3].transpose(0, 2, 1) @ tcp[:, :3, :3], np.eye(3), atol=1.e-6)
                or not np.allclose(np.linalg.det(tcp[:, :3, :3]), 1.)):
            raise ValueError(f'invalid clearance trajectory {index}')
        # Explicitly include the seam, also supporting one endpoint per step.
        path = np.concatenate(((previous if previous is not None else tcp[0])[None], tcp))
        xyz = path[:, :3, 3] * 1000.
        row = dict(segment=index, marker_id=marker, stage=stage, samples=len(tcp),
                   carrying=stage in _LOADED, min_clearance_mm=None, min_table_clearance_mm=None)
        rows.append(row)

        def record(body, clearance, obstacle=None, *, threshold=gap_mm):
            value = float(np.min(clearance))
            if isinstance(obstacle, str) and obstacle != 'table_edge':
                fixture_gaps.append((value, obstacle, body))
            field = 'min_table_clearance_mm' if obstacle is None else 'min_clearance_mm'
            if row[field] is None or value < row[field]:
                row[field] = value
                if obstacle is not None:
                    row.update(nearest_body=body, nearest_obstacle_id=obstacle)
            if value < threshold - 1.e-7:
                violations.append(dict(segment=index, marker_id=marker, stage=stage, body=body,
                                       obstacle_id=obstacle, clearance_mm=value, required_mm=threshold))

        spec = inventory.get(marker, {})
        if stage == 'grasp_approach':
            grip = marker, tcp[-1]
        if stage == 'trial_lift' and held is None:
            if grip is None or grip[0] != marker:
                raise ValueError('missing grasp before trial lift')
            grasp = grip[1]
            held = marker
            # Preserve the measured marker-to-tool offset even when the grip
            # is off-centre. A change in tool yaw rotates that offset.
            source = np.r_[centers.pop(marker), tops[marker]]
            offset = grasp[:3, :3].T @ (source - grasp[:3, 3] * 1000.)
            pinch = spec.get('grasp', {}).get('marker_to_pinch_mm')
            if pinch is not None:
                # USB MZI uses TCP-to-pinch zero. Reject a plan that would
                # model a distant or missed part as if it had been caught.
                yaw = float(obs[marker].get('yaw_deg', 0.))
                expected = source + Rotation.from_euler('z', yaw, degrees=True).apply(pinch)
                error = dist(grasp[:3, 3] * 1000., expected)
                if not isfinite(error) or error > _FK_EPS_MM + 1.e-6:
                    violations.append(dict(segment=index, marker_id=marker, stage=stage, body='grasp',
                                           error='pickup mismatch', error_mm=error))
            height = tops[marker] - table_z_mm
        if (stage in _LOADED and held != marker) or (stage in _EMPTY and held is not None):
            raise ValueError('inconsistent carried part')

        # The true gripper envelope is unmeasured. Use the larger of half
        # the commanded opening and the active part's disk as a TCP proxy.
        opening = float(spec.get('grasp', {}).get('open_mm', 0.))
        if not isfinite(opening) or opening < 0.:
            raise ValueError('invalid gripper opening')
        radius = max(radii.get(marker, max(radii.values())), opening / 2.)
        record('tcp_proxy', xyz[:, 2] - table_z_mm)
        record('tool', *tool_fixture_gap(path, table_z_mm=table_z_mm, radius_mm=radius))
        for other, center in centers.items():
            if other == marker and stage in {'grasp_clearance', 'grasp_approach', 'retreat'}:
                continue
            record('tcp_proxy', _sweep(xyz[:, :2], xyz[:, 2], radius, center,
                                       tops[other], radii[other]), other)

        if held is not None:
            # These footprints assume the part stays upright. A tipped load
            # requires a different envelope instead of silently using a disk.
            if np.any(path[:, 2, 2] > -np.cos(np.deg2rad(.05))):
                violations.append(dict(segment=index, marker_id=marker, stage=stage, body='carried',
                                       error='nonvertical loaded trajectory'))
            top = xyz + path[:, :3, :3] @ offset
            bottom = top[:, 2] - height
            carrying_across = stage in {'transfer', 'rotate_at_transfer_height'}
            middle = top.copy()
            middle[:, 2] -= height / 2.
            record('carried', *_fixture_gap(middle, [radii[marker], radii[marker], height / 2.],
                                            table_z_mm, include_base=True))
            record('carried', bottom - table_z_mm,
                   threshold=gap_mm if carrying_across else -_FK_EPS_MM)
            if carrying_across:
                row['transfer_table_clearance_mm'] = float(bottom.min() - table_z_mm)
            for other, center in centers.items():
                record('carried', _sweep(top[:, :2], bottom, radii[marker], center,
                                         tops[other], radii[other]), other)
            if stage == 'release_height':
                record('carried', edge_gap(top[-1, :2], radii[marker]), 'table_edge')
                target = spec['target']
                goal = [target['x_mm'], target['y_mm']]
                if not np.isfinite(goal).all():
                    raise ValueError('invalid release target')
                if dist(top[-1, :2], goal) > _FK_EPS_MM + 1.e-6 or bottom[-1] > table_z_mm + _FK_EPS_MM:
                    violations.append(dict(segment=index, marker_id=marker, stage=stage, body='release',
                                           error='target mismatch', xy_error_mm=dist(top[-1, :2], goal),
                                           table_gap_mm=float(bottom[-1] - table_z_mm)))
                centers[marker] = top[-1, :2].copy()
                grip = held = None

        current_links = {}
        if joints:
            if planner is None:
                from .sim_joint import SimJointPlanner
                planner = SimJointPlanner()
            for name, center, half in _link_boxes(planner, np.asarray(joints[0], dtype=float), tcp, first=1):
                current_links[name] = center[-1], half[-1]
                if name in previous_links:
                    last_center, last_half = previous_links[name]
                    center = np.vstack((last_center, center))
                    half = np.vstack((last_half, half))
                record(name, *_fixture_gap(center, half, table_z_mm))
                if name in ('link1', 'link2'):
                    continue  # Retain the original tabletop checks for links 3–7.
                low = center[:, 2] - half[:, 2]
                record(name, low - table_z_mm)
                for other, xy in centers.items():
                    dxy = np.maximum(np.abs(center[:, :2] - xy) - half[:, :2], 0.)
                    horizontal = np.linalg.norm(dxy, axis=1) - radii[other]
                    record(name, _separation(horizontal, low - tops[other]), other)
            arm_count += 1
        previous_links = current_links
        previous = tcp[-1]
    if not rows or held is not None or grip is not None:
        raise ValueError('empty or incomplete clearance replay')
    minimum, fixture, body = min(fixture_gaps)
    return dict(passed=not violations, violations=violations, segments=rows, table_z_mm=table_z_mm,
                gap_mm=gap_mm, endpoint_tolerance_mm=_FK_EPS_MM, link_box_segments=arm_count,
                min_clearance_mm=_minimum([*static, *(r['min_clearance_mm'] for r in rows)]),
                min_table_clearance_mm=_minimum(r['min_table_clearance_mm'] for r in rows),
                min_transfer_table_clearance_mm=_minimum(r.get('transfer_table_clearance_mm') for r in rows),
                workbench_profile=bench.PROFILE, registration=bench.REGISTRATION,
                min_fixture_clearance_mm=minimum, nearest_fixture=fixture, nearest_fixture_body=body,
                fixtures=[f.name for f in bench.STATIC_OBSTACLES],
                limitations=['Upright marker-centred loads and a provisional G2/D435 tool envelope.',
                             'Gantry checks use padded boxes and linear sample chords. Link checks require joints.',
                             'No self-collision, cable, slip or contact dynamics checks.'])
