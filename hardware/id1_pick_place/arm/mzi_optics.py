"""Offline six-carrier MZI design. XY and heading are in Base, Z above table (mm).

A ROE element is a geometry template, never a correspondence by ArUco suffix.
The objective is coincidence of principal rays, not phase or fringe visibility.
"""
from copy import deepcopy
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from . import bench_geometry as bench
from .bench_layout import LayoutBlocked, MZI_IDS, MZI_LEGS, intersects_fixture, require_mzi_layout
from .problem import base_radius, scene_inventory

CROB = Path(__file__).resolve().parents[3] / 'configs/optical_setups/roe/crob_0_init.json'
TEMPLATES = {1: 'O03-FN-06', 2: 'S01-MN-07', 4: 'O02-MN-04', 5: 'O02-MN-05',
             21: 'O01-MA-02', 22: 'O01-MA-03'}
# Vertical distances down from the actual raised tag tops to the CAD optical sites.
DROP_MM = {1: 68., 2: 58., 4: 82.8, 5: 82.8, 21: 78.1004, 22: 78.1004}


def load_protocol(path=CROB):
    path = Path(path)
    raw = path.read_bytes()
    crob = json.loads(raw)
    ref = crob['refs']['roe_ref']
    if Path(ref).name != ref:
        raise ValueError('Expected an adjacent ROE file')
    source = path.with_name(ref).read_bytes()
    roe = json.loads(source)
    if (crob['schema_version'] != 'crob-mvp-1.3' or crob['stage'] != 'CROB_0'
            or roe['schema_version'] != 'roe-mvp-1.7'
            or crob['world_frame_convention'] != dict(origin='arm_center_top_view', axes='right_handed',
                yaw_zero_maps_local_y_to='+Y', yaw_positive_direction='ccw_about_+Z')
            or roe['local_frame_convention'] != dict(origin='base_bottom_center', axes='right_handed',
                nominal_front_normal=[0, 1, 0], vertical_up=[0, 0, 1])):
        raise ValueError('Incompatible CROB/ROE coordinate frame or version')
    ring = crob['bench']['arm_reachable_zone']
    if ring['shape'] != 'annulus' or ring['applies_to'] != 'element_center_crob_pos_mm':
        raise ValueError('Unsupported CROB reach constraint')
    index = {e['id']: e for e in roe['elements']}
    parts = {i: deepcopy(index[key]) for i, key in TEMPLATES.items()}
    # ID01 is a movable short barrel, not the long fixed HeNe. The exposed
    # white card on ID02 intercepts the ray before its internal sensor.
    parts[1]['optical']['center_offset_mm'][:2] = [0., 4.]
    parts[1]['collision_volume']['primitives'] = [
        dict(shape='box', size_mm=[80., 80., 203.], center_mm=[0., 0., 101.5])]
    parts[2]['optical']['center_offset_mm'][:2] = [0., 37.]
    parts[2]['optical']['effective_area_mm'] = [90., 90.]
    for i, spec in parts.items():
        o = spec['optical']
        if i in (4, 5) and (o['center_offset_mm'][:2] != [0, 0] or not np.allclose(
                o['splitting_plane_normal'], [-2**-.5, 2**-.5, 0])):
            raise ValueError('ROE cube does not fit this MBS carrier')
        if i in (21, 22) and (o['center_offset_mm'][0] or not 9.3637085 < o['center_offset_mm'][1] <= 15.864):
            raise ValueError('ROE mirror does not fit this AMM seat')
        if o.get('surface_normal', o.get('emission_normal')) != [0, 1, 0]:
            raise ValueError('Expected local front +Y')
    return dict(bench=crob['bench'], parts=parts, sources={
        path.name: sha256(raw).hexdigest(), ref: sha256(source).hexdigest()})


def rotation(heading_deg):
    """Tag heading measures local +Y from Base +X. CROB yaw measures it from +Y."""
    a = np.deg2rad(heading_deg - 90.)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def offset(part, heading_deg):
    return rotation(heading_deg) @ part['optical']['center_offset_mm']


def centers_for(parts, poses, heights=None):
    result = {}
    for i, (x, y, heading) in poses.items():
        point = [x, y, 0.] + offset(parts[i], heading)
        if heights is not None:
            point[2] = heights[i] - DROP_MM[i]
        result[i] = point
    return result


def nominal_axes(parts, poses):
    normals = {}
    for i, part in parts.items():
        o = part['optical']
        local = o.get('splitting_plane_normal', o.get('surface_normal', o.get('emission_normal')))
        normals[i] = rotation(poses[i][2]) @ local / np.linalg.norm(local)
    return normals


def trace(parts, poses, centers):
    """Intersect finite optical planes in sequence. Never aim a ray at the next centre."""
    return trace_axes(parts, centers, nominal_axes(parts, poses))


def trace_axes(parts, centers, axes):
    """As trace(), but retain pitch and roll from measured or simulated 3D sites."""
    if any(np.shape(v) != (3,) or not np.isfinite(v).all()
           for i in MZI_IDS for v in (centers[i], axes[i])) or any(
            abs(np.linalg.norm(axes[i])-1) > 1.e-5 for i in MZI_IDS):
        raise ValueError('Invalid optical centre or normal')
    normals = {i: v / np.linalg.norm(v) for i, v in axes.items()}
    optics = {i: p['optical'] for i, p in parts.items()}
    laser = optics[1]

    def arm(sequence):
        origin = np.asarray(centers[1])
        direction = normals[1]
        length, hits = 0., []
        for i, reflect in sequence:
            n, center = normals[i], np.asarray(centers[i])
            cosine = float(direction @ n)
            result = dict(hits=hits, valid=False, failed_id=i)
            if abs(cosine) < 1e-9:
                return dict(result, reason='parallel')
            t = float((center - origin) @ n) / cosine
            if t <= 0:
                return dict(result, reason='behind')
            if i in (2, 21, 22) and cosine >= 0:
                return dict(result, reason='back_face')
            incidence = float(np.degrees(np.arccos(min(1., abs(cosine)))))
            if incidence > optics[i].get('max_incidence_angle_deg', 90.):
                return dict(result, reason='incidence_limit')
            origin = origin + t * direction
            length += t
            miss = float(np.linalg.norm(origin - center))
            # Conservative divergence half-angle and oblique projected footprint.
            radius = laser['beam_diameter_mm']/2 + max(
                0., length - laser['beam_diameter_ref_distance_mm']) * laser['max_divergence_mrad']/1000
            aperture = (min(optics[i]['effective_area_mm']) if i == 2 else optics[i]['clear_aperture_mm'])/2
            margin = aperture - miss - radius/abs(cosine)
            hits.append(dict(id=i, xyz_mm=origin.tolist(), miss_mm=miss, incidence_deg=incidence,
                             aperture_margin_mm=margin, reflected=reflect))
            if margin < 0:
                return dict(result, reason='aperture')
            if reflect:
                direction = direction - 2*cosine*n
        return dict(valid=True, hits=hits, length_mm=length, direction=direction.tolist())

    a = arm([(4, False), (21, True), (5, True), (2, False)])
    b = arm([(4, True), (22, True), (5, False), (2, False)])
    report = dict(valid=False, transmitted_first=a, reflected_first=b)
    if a['valid'] and b['valid']:
        delta = float(np.linalg.norm(np.subtract(a['hits'][-1]['xyz_mm'], b['hits'][-1]['xyz_mm'])))
        slope = float(np.linalg.norm(np.subtract(a['direction'], b['direction'])))
        report.update(screen_separation_mm=delta, direction_difference=slope,
                      angular_separation_mrad=float(2000.*np.arcsin(min(1., slope/2))),
                      path_difference_mm=abs(a['length_mm']-b['length_mm']),
                      valid=delta < 1.e-5 and slope < 1.e-8)
    return report


def _box_verts(pose, primitive):
    if primitive['shape'] != 'box':
        raise ValueError('Unsupported ROE collision primitive')
    x, y, heading = pose
    half = np.asarray(primitive['size_mm'][:2])/2
    local = primitive['center_mm'][:2] + half * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    return local @ rotation(heading)[:2, :2].T + [x, y]


def _overlap(a, b, margin):
    # Separating axes for two oriented rectangles, including clearance.
    for vertices in (a, b):
        for edge in np.diff(vertices[:3], axis=0):
            n = edge/np.linalg.norm(edge)
            x, y = a @ n, b @ n
            if x.max()+margin < y.min() or y.max()+margin < x.min():
                return False
    return True


def check_protocol(protocol, poses, centers=None):
    """Check ROE boxes and CROB occupancy. Supply centres only for optical layouts."""
    frame, boxes = protocol['bench'], {}
    ring = frame['arm_reachable_zone']
    bounds = np.array(frame['xy_bounds_mm']).reshape(2, 2)
    for i, pose in poses.items():
        radius = np.linalg.norm(np.subtract(pose[:2], ring['center_mm']))
        if not ring['inner_radius_mm'] <= radius <= ring['outer_radius_mm']:
            raise LayoutBlocked(f'ID{i:02d} outside CROB annulus ({radius:.1f} mm)')
        volume = protocol['parts'][i]['collision_volume']
        gap = volume['clearance_margin_mm']
        if not volume['primitives']:
            raise ValueError(f'Missing collision volume for ID{i:02d}')
        boxes[i] = [(_box_verts(pose, p), gap) for p in volume['primitives']]
        for vertices, _ in boxes[i]:
            if not ((bounds[0]+gap <= vertices).all() and (vertices <= bounds[1]-gap).all()):
                raise LayoutBlocked(f'ID{i:02d} outside CROB bounds')
    for i, j in combinations(poses, 2):
        if any(_overlap(a, b, max(u, v)) for a, u in boxes[i] for b, v in boxes[j]):
            raise LayoutBlocked(f'ROE clearance ID{i:02d} / ID{j:02d}')
    for z in frame['forbidden_zones']:
        x0, y0, x1, y1 = z['xy_bounds_mm']
        obstacle = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        if not z['allow_placement']:
            for i in boxes:
                if any(_overlap(a, obstacle, u) for a, u in boxes[i]):
                    raise LayoutBlocked(f"ID{i:02d} blocked by {z['zone_id']}")
        if centers is not None and not z['allow_beam_pass']:
            zone = bench.Fixture(z['zone_id'], (x0, y0, 0.), (x1, y1, z['z_max_mm']), 0.)
            for i, j in MZI_LEGS:
                if intersects_fixture(centers[i], centers[j], zone, (5.,)*3):
                    raise LayoutBlocked(f'Beam blocked by {zone.name}')


def plan(problem, protocol=None, *, shift_mm=None, screen='near', usb=False):
    """Solve mounting poses from the old rectangular *optical* nodes.

    Return an in-memory design and a separate report. Never overwrite measured
    marker heights, camera registration, or controller configuration on disk.
    """
    if protocol is None:
        protocol = load_protocol()
    parts = protocol['parts']
    design = deepcopy(problem)
    inventory = scene_inventory(design)
    if set(inventory) != MZI_IDS or design['marker_dictionary'] != 'DICT_4X4_50':
        raise ValueError('Expected the six lab MZI markers')
    if inventory[2].get('base_size_mm') is None:
        inventory[2].setdefault('base_radius_mm', 75.)
    old = {i: [p['target'][k] for k in ('x_mm', 'y_mm', 'yaw_deg')] for i, p in inventory.items()}
    if screen not in ('near', 'far') or inventory[2]['target'] != design['screen_positions']['near']:
        raise ValueError('Invalid screen reference')
    old[2] = [design['screen_positions'][screen][k] for k in ('x_mm', 'y_mm', 'yaw_deg')]
    original_heights = {i: p['height_above_table_mm'] for i, p in inventory.items()}
    if shift_mm is None:
        # Keep the full assembly in the Hik view, with space for Far.
        # USB sorting instead stays inside the older narrow Y workspace.
        sign = 1 if old[1][0] < old[4][0] else -1
        shift_mm = (60.*sign, 0.) if usb else (25.*sign, 110.)
    if np.shape(shift_mm) != (2,) or not np.isfinite([*shift_mm, *original_heights.values()]).all():
        raise ValueError('Invalid shift or heights')

    def target(i, x, y, heading):
        goal = [x, y] + np.asarray(shift_mm)
        xy = goal - offset(parts[i], heading)[:2]
        return dict(x_mm=float(xy[0]), y_mm=float(xy[1]), yaw_deg=heading)

    poses, records, radii = {}, {}, {}
    for i, row in inventory.items():
        radii[i] = base_radius(i, row)
        row['target'] = target(i, *old[i])
        x, y, heading = poses[i] = list(row['target'].values())
        height = parts[i]['optical']['center_offset_mm'][2] + DROP_MM[i]
        row.update(height_above_table_mm=height, height_source='offline ROE design only')
        records[i] = dict(template=TEMPLATES[i], target=row['target'], crob_yaw_deg=(heading-90.) % 360,
                          local_offset_mm=parts[i]['optical']['center_offset_mm'],
                          tag_height_mm=height, support_delta_mm=height-original_heights[i],
                          radius_mm=float(np.hypot(x, y)))
    design['screen_positions'] = {s: target(2, t['x_mm'], t['y_mm'], t['yaw_deg'])
                                  for s, t in design['screen_positions'].items()}
    design['registration_status'] = 'unconfirmed'
    design['camera_crosscheck_verified'] = False
    centers = centers_for(parts, poses)
    trace_result = trace(parts, poses, centers)
    if not trace_result['valid'] or any(h['miss_mm'] > 1e-5 for name in (
            'transmitted_first', 'reflected_first') for h in trace_result[name]['hits']):
        raise LayoutBlocked('MZI principal rays do not traverse the designed optical centres')
    check_protocol(protocol, poses, centers)
    normals = nominal_axes(parts, poses)
    for i, point in centers.items():
        records[i]['optical_center_mm'] = point.tolist()
        records[i]['axis'] = normals[i].tolist()
    base_points = {i: point + [0., 0., bench.TABLE_Z_MM] for i, point in centers.items()}
    require_mzi_layout(design, {i: v[:2] for i, v in poses.items()}, radii, optical_centers=base_points)
    outside_usb = [i for i, pose in poses.items() if any(
        not problem['workspace_mm'][k][0]+radii[i] <= value <= problem['workspace_mm'][k][1]-radii[i]
        for k, value in zip(('x', 'y'), pose[:2]))]
    if usb and outside_usb:
        raise LayoutBlocked(f'Outside USB workspace: {outside_usb}')
    report = dict(hardware_authorized=False, frame='Base XY, Z above table, mm', screen=screen,
                  protocol_sha256=protocol['sources'], shift_mm=shift_mm, poses=records,
                  outside_usb_workspace=outside_usb, trace=trace_result,
                  original_tags_with_corrected_mounts=trace(parts, old, centers_for(parts, old, original_heights)),
                  height_only_correction=trace(parts, old, centers_for(parts, old)))
    return design, report
