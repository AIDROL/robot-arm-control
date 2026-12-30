"""Offline xArm7 + G2 pick/short-transfer/place screening in Base millimetres.

Move one upright module at a time with bench and wrist camera present. The
MZI mode includes five stationary neighbours. Success assumes rigid transport
after bilateral pad contact. Dynamics, cabling and control errors need separate
checks. Failure of the sampled paths is not proof of unreachability.
"""
import argparse
import json
import math
from itertools import groupby
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from hardware.id1_pick_place.arm.bench_layout import LayoutBlocked, require_footprint_clear
from hardware.id1_pick_place.arm.bench_geometry import TABLE_Z_MM
from hardware.id1_pick_place.arm.mzi_optics import check_protocol, load_protocol
from hardware.id1_pick_place.arm.problem import base_radius, scene_inventory
from . import bench_scene as scene
from . import lab_workbench as lab
from .g2_gripper import jaw_angle

LIFT_MM = 40.
SHIFT_MM = 25.
APPROACH_MM = 80.
CART_STEP_MM = 5.
PROTOCOL_STEP_MM = 2.5
JOINT_STEP_RAD = .025


def _inventory():
    return scene_inventory(json.loads(scene.MZI.read_text()))


def make_model(marker_id=4, *, height_mm=None):
    """Compile the bench and one module. Its initial XY is replaced per probe."""
    part = _inventory()[marker_id]
    if height_mm is not None:
        if not math.isfinite(height_mm) or height_mm <= 0.:
            raise ValueError('Expected a positive finite marker height')
        part['height_above_table_mm'] = float(height_mm)
    spec = scene._arm()
    scene._module(spec, marker_id, (0., -360., 0.), part)
    model = spec.compile()
    for i in range(model.njnt):
        joint = model.joint(i)
        if joint.name.startswith(('left_', 'right_')):
            model.key('home').qpos[joint.qposadr[0]] = jaw_angle(part['grasp']['open_mm'])
    return model


class _Blocked(Exception):
    pass


def _solve(model, data, site, seed, goal, orientation):
    """Damped Jacobian IK. Use warm starts and reject discontinuous branches."""
    q = seed.copy()
    jac = np.empty((6, model.nv))
    limits = model.jnt_range[:7]
    for _ in range(60):
        data.qpos[:7] = q
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        position = goal - data.site_xpos[site]
        rotation = Rotation.from_matrix(orientation @ data.site_xmat[site].reshape(3, 3).T).as_rotvec()
        if np.linalg.norm(position) < 1.e-5 and np.linalg.norm(rotation) < 5.e-5:
            return q
        mj.mj_jacSite(model, data, jac[:3], jac[3:], site)
        j = jac[:, :7]
        j[3:] *= .2
        error = np.concatenate((position, .2 * rotation))
        dq = j.T @ np.linalg.solve(j @ j.T + 1.e-5 * np.eye(6), error)
        q = np.clip(q + dq / max(1., np.abs(dq).max() / .2),
                    limits[:, 0] + 1.e-5, limits[:, 1] - 1.e-5)
    raise _Blocked(f'IK residual {np.linalg.norm(position)*1000:.2f} mm, '
                   f'{math.degrees(np.linalg.norm(rotation)):.3f} deg')


def _attempt(model, row, part, flip):
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, model.key('home').id)
    guard = lab.GantryGuard(model)
    site = model.site('pinch_center').id
    name = f"ID{row['marker_id']:02d}"
    body = model.body(name).id
    obj = data.joint(name + '_free').qpos
    src, dst = map(np.asarray, (row['xy_mm'], row['target_xy_mm']))
    yaw = row['yaw_deg']
    obj[:2] = lab.world_xy(*src)
    obj[3:] = Rotation.from_euler('z', yaw, degrees=True).as_quat()[[3, 0, 1, 2]]
    rest = obj[2]
    angle = np.arctan2(src[1], src[0])
    # In the lab model the Base X axis is world Y. Tag heading is its +Y
    # edge; align G2 ±Y with the housing's ±X, tool Z down.
    turn = yaw + (180. if flip else 0.)
    orientation = Rotation.from_euler('z', turn+90., degrees=True).as_matrix() @ np.diag([1., -1., -1.])
    grasp = part['grasp']
    dz = grasp['marker_to_pinch_mm'][2]
    grip_z = lab.TABLE_Z + (row['height_mm'] + dz) / 1000.
    opened = grasp['open_mm']
    # The G2 reaches this model's 66 mm carrier before its force-close
    # setpoint. Bias inward by 0.05 mm to resolve both contacts numerically.
    closed = 65.95
    pads = {model.geom(side + '_finger_pad_1').id for side in ('left', 'right')}
    table = model.geom('workbench').id
    jaw_ids = [int(model.joint(i).qposadr[0]) for i in range(model.njnt)
               if model.joint(i).name.startswith(('left_', 'right_'))]
    home = data.qpos[:7].copy()
    q = home
    path = row['path']

    def label(g):
        return model.geom(g).name or model.body(model.geom_bodyid[g]).name

    def sample(stage, arm, opening=opened, *, held=False):
        nonlocal q
        row['stage'] = stage
        q = arm
        data.qpos[:7] = arm
        data.qpos[jaw_ids] = jaw_angle(opening)
        if held:
            mj.mj_kinematics(model, data)
            tcp = data.site_xpos[site]
            obj[:2] = tcp[:2]
            obj[2] = max(rest, rest + tcp[2] - grip_z)
        mj.mj_fwdPosition(model, data)
        violation = guard.violation(data)
        if violation:
            raise _Blocked(violation)
        touching = set()
        for contact in data.contact:
            a, b = contact.geom
            if model.geom_bodyid[a] == body:
                a, b = b, a
            if table in (a, b) and contact.dist > -.0001:
                other = model.geom_bodyid[b if a == table else a]
                if model.body(other).name.startswith('ID'):
                    continue
            if model.geom_bodyid[b] == body:
                if a in pads and (held or stage in ('close', 'release')) and contact.dist > -.0001:
                    touching.add(a)
                    continue
            raise _Blocked(f'contact {label(a)} / {label(b)}')
        if held and touching != pads:
            raise _Blocked('missing bilateral pad contact')
        path.append(dict(stage=stage, q_rad=arm.tolist(), opening_mm=opening,
                         tcp_base_mm=list(lab.base_xyz_mm(data.site_xpos[site]))))

    def joint_line(stage, goal):
        n = math.ceil(np.max(abs(goal-q)) / JOINT_STEP_RAD)
        for arm in np.linspace(q, goal, n+1)[1:]:
            sample(stage, arm)

    def point(xy, lift):
        return np.array([*lab.world_xy(*xy), grip_z + lift/1000.])

    def cart_line(stage, goal, *, held=False):
        row['stage'] = stage
        start = data.site_xpos[site].copy()
        n = max(1, math.ceil(np.linalg.norm(goal-start) * 1000. / CART_STEP_MM))
        for xyz in np.linspace(start, goal, n+1)[1:]:
            arm = _solve(model, data, site, q, xyz, orientation)
            if np.max(abs(arm-q)) > .1:
                raise _Blocked('joint jump on Cartesian segment')
            sample(stage, arm, closed if held else opened, held=held)

    sample('home', home)
    seed = home.copy()
    seed[0] = angle
    seed[6] = math.remainder(angle - math.radians(turn), 2*math.pi)
    row['stage'] = 'approach'
    joint_line('approach', _solve(model, data, site, seed, point(src, APPROACH_MM), orientation))
    cart_line('descend', point(src, 0.))
    for width in np.linspace(opened, closed, 6)[1:]:
        sample('close', q, width, held=width == closed)
    cart_line('test_lift', point(src, LIFT_MM), held=True)
    cart_line('transfer', point(dst, LIFT_MM), held=True)
    cart_line('place', point(dst, 0.), held=True)
    obj[:3] = [*lab.world_xy(*dst), rest]
    for width in np.linspace(closed, opened, 6)[1:]:
        sample('release', q, width)
    cart_line('retreat', point(dst, APPROACH_MM))
    joint_line('return_home', home)


def plan_cycle(model, xy_mm, yaw_deg=0., marker_id=4, *, target_xy_mm=None, height_mm=None):
    """Check a pick and place between two Base XY positions at fixed tag yaw."""
    src = np.asarray(xy_mm, dtype=float)
    if src.shape != (2,) or not np.all(np.isfinite(src)):
        raise ValueError('Expected finite Base XY position')
    radius = np.linalg.norm(src)
    if target_xy_mm is None:
        target_xy_mm = src + (SHIFT_MM if radius < 350. else -SHIFT_MM) * src / max(radius, 1.)
    dst = np.asarray(target_xy_mm, dtype=float)
    if dst.shape != (2,) or not np.all(np.isfinite([*dst, yaw_deg])):
        raise ValueError('Expected finite Base XY positions and tag yaw')
    inventory = _inventory()
    part = inventory[marker_id]
    height = float((model.numeric(f'bench_marker_{marker_id}').data[1] - lab.TABLE_Z)*1000.)
    if height_mm is not None and not math.isclose(height, height_mm, abs_tol=1e-6):
        raise ValueError('Recompile model at requested height')
    row = dict(xy_mm=src.tolist(), target_xy_mm=dst.tolist(), yaw_deg=float(yaw_deg),
               marker_id=marker_id, height_mm=height, success=False, reason=None, stage='footprint', path=[])
    try:
        footprint = base_radius(marker_id, part)
        for xy in (src, dst):
            require_footprint_clear(xy, footprint, TABLE_Z_MM + height)
        delta = dst - src
        # Minimum distance to the entire transfer chord, including both ends.
        for i in range(model.njnt):
            joint = model.joint(i)
            if not joint.name.startswith('ID') or not joint.name.endswith('_free'):
                continue
            other = int(joint.name[2:-5])
            if other == marker_id:
                continue
            adr = joint.qposadr[0]
            center = np.array(lab.base_xyz_mm(model.key('home').qpos[adr:adr+3])[:2])
            t = np.clip((center - src) @ delta / max(1.e-9, delta @ delta), 0., 1.)
            gap = np.linalg.norm(src + t*delta - center) - footprint - base_radius(other, inventory[other])
            if gap < 5.:
                raise LayoutBlocked(f'ID{other:02d} footprint gap {gap:.2f} mm < 5 mm')
        for xy in np.linspace(src, dst, 1 + math.ceil(np.linalg.norm(delta)/CART_STEP_MM)):
            require_footprint_clear(xy, footprint, TABLE_Z_MM + height + LIFT_MM)
    except LayoutBlocked as exc:
        row['reason'] = str(exc)
        return row
    for flip in (False, True):
        row.update(path=[], flip=flip)
        try:
            _attempt(model, row, part, flip)
        except _Blocked as exc:
            row.update(reason=str(exc), path=[])
        else:
            row.update(success=True, reason=None, stage='complete')
            break
    return row


def _pair(model, xy, yaw, marker_id, *, target=None, save_paths=False):
    """Both a pick at the sample and a place back at that same sample."""
    pick = plan_cycle(model, xy, yaw, marker_id, target_xy_mm=target)
    place = plan_cycle(model, pick['target_xy_mm'], yaw, marker_id, target_xy_mm=xy)
    for cycle in (pick, place):
        cycle['samples'] = len(cycle['path'])
        if not save_paths:
            del cycle['path']
    return dict(success=pick['success'] and place['success'], pick=pick, place=place)


def _home_poses(model):
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, model.key('home').id)
    mj.mj_fwdPosition(model, data)
    poses = {}
    for i in range(model.njnt):
        joint = model.joint(i)
        if not joint.name.startswith('ID') or not joint.name.endswith('_free'):
            continue
        name = joint.name[:-5]
        x, y, _ = lab.base_xyz_mm(data.site(name + '_top_marker').xpos)
        rotation = data.body(name).xmat.reshape(3, 3)
        yaw = math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))
        poses[int(name[2:])] = (float(x), float(y), yaw)
    return poses


def _check_shift(protocol, poses, marker, start, target, yaw):
    # During transfer the rays need not align. Enforce the complete ROE
    # horizontal envelopes and CROB zones, even at lift height.
    steps = max(1, math.ceil(math.dist(start, target)/PROTOCOL_STEP_MM))
    for tx, ty in np.linspace(start, target, steps+1):
        check_protocol(protocol, {**poses, marker: (tx, ty, yaw)})


def protocol_error(model, plan):
    """Compare an isolated or six-carrier straight transfer to ROE/CROB."""
    poses = _home_poses(model)
    marker = plan['marker_id']
    if marker not in poses:
        raise ValueError(f'ID{marker:02d} missing from model')
    try:
        _check_shift(load_protocol(), poses, marker, plan['xy_mm'], plan['target_xy_mm'], plan['yaw_deg'])
    except LayoutBlocked as exc:
        return str(exc)
    return None


def _mzi_pair(model, poses, protocol, marker):
    x, y, yaw = poses[marker]
    radial = math.atan2(y, x) + (math.pi if math.hypot(x, y) >= 350. else 0.)
    rejected = []
    for offset in (0, 45, -45, 90, -90, 135, -135, 180):
        direction = radial + math.radians(offset)
        target = [x + SHIFT_MM * math.cos(direction), y + SHIFT_MM * math.sin(direction)]
        try:
            _check_shift(protocol, poses, marker, (x, y), target, yaw)
        except LayoutBlocked as exc:
            rejected.append(dict(target_xy_mm=target, reason=str(exc)))
            continue
        pair = _pair(model, (x, y), yaw, marker, target=target, save_paths=True)
        if pair['success']:
            return dict(**pair, shift_direction_deg=math.degrees(direction) % 360.,
                        rejected_moves=rejected)
        rejected.append(dict(target_xy_mm=target, reason=pair['pick']['reason'] or pair['place']['reason']))
    return dict(success=False, rejected_moves=rejected)


def probe_mzi(*, screen='near', model=None):
    """Test local out-and-back moves with the other five carriers in position."""
    if model is None:
        model = scene.make_scene('mzi', screen=screen)
    poses = _home_poses(model)
    if set(poses) != set(_inventory()):
        raise ValueError('Expected all six MZI carriers in the scene')
    protocol = load_protocol()
    check_protocol(protocol, poses)
    return {f'ID{marker:02d}': _mzi_pair(model, poses, protocol, marker) for marker in poses}


def _runs(rows, *, require_protocol=False):
    """Return distinct runs of passing samples. Never bridge a failed probe."""
    runs = []
    def passed(item):
        return item['success'] and (not require_protocol or item['protocol_error'] is None)

    for ok, group in groupby(rows, key=passed):
        if ok:
            radii = [item['radius_mm'] for item in group]
            runs.append([radii[0], radii[-1]])
    return runs


def sweep(*, marker_id=4, yaw_deg=0., directions=16, height_mm=None):
    """Sweep 100–800 mm, refining observed changes at 5 mm intervals."""
    if directions < 1 or not math.isfinite(yaw_deg):
        raise ValueError('Expected positive direction count and finite tag yaw')
    model = make_model(marker_id, height_mm=height_mm)
    protocol = load_protocol()
    ring = protocol['bench']['arm_reachable_zone']
    inner, outer = ring['inner_radius_mm'], ring['outer_radius_mm']
    directions_report = []
    for deg in np.linspace(0., 360., directions, endpoint=False):
        unit = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])

        def probe(r):
            result = _pair(model, r*unit, yaw_deg, marker_id)
            # Compare with the nominal envelope without preempting wider
            # physical tests or treating a failed path as a protocol failure.
            issue = None
            try:
                _check_shift(protocol, {}, marker_id, r*unit, result['pick']['target_xy_mm'], yaw_deg)
            except LayoutBlocked as exc:
                issue = str(exc)
            return dict(radius_mm=r, in_crob_annulus=inner <= r <= outer, protocol_error=issue, **result)

        coarse = [probe(r) for r in range(100, 801, 25)]
        extra = {inner, outer} - set(range(100, 801, 25))
        for a, b in zip(coarse, coarse[1:]):
            if a['success'] != b['success']:
                extra.update(range(a['radius_mm'] + 5, b['radius_mm'], 5))
        rows = sorted(coarse + [probe(r) for r in sorted(extra)], key=lambda row: row['radius_mm'])
        directions_report.append(dict(angle_deg=deg, passing_sample_runs_mm=_runs(rows),
                                      passing_and_compliant_runs_mm=_runs(rows, require_protocol=True),
                                      probes=rows))
    height = float((model.numeric(f'bench_marker_{marker_id}').data[1] - lab.TABLE_Z)*1000.)
    return dict(marker_id=marker_id, tag_heading_deg=yaw_deg, height_mm=height, crob_annulus_mm=[inner, outer],
                footprint_radius_mm=base_radius(marker_id, _inventory()[marker_id]),
                protocol_sha256=protocol['sources'], directions=directions_report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('runs/bench_workspace'))
    parser.add_argument('--mzi', action='store_true',
                        help='Probe each MZI position with all six carriers present instead of sweeping')
    parser.add_argument('--screen', choices=['near', 'far'], default='near')
    parser.add_argument('--marker-id', type=int, choices=sorted(_inventory()), default=4)
    parser.add_argument('--tag-heading-deg', type=float, default=0.)
    parser.add_argument('--height-mm', type=float, help='Override the single module marker top above table')
    parser.add_argument('--directions', type=int, default=16)
    args = parser.parse_args()
    metadata = dict(model='xArm7 + G2 + D435', simulation_only=True,
                    frame='Base XY mm, direction CCW from +X. Tag heading 0 means local +Y along Base +X.',
                    method='Sampled kinematics with bilateral pad contact then rigid grasp. No dynamics.',
                    lift_mm=LIFT_MM, shift_mm=SHIFT_MM, approach_mm=APPROACH_MM,
                    cart_step_mm=CART_STEP_MM, joint_interpolation_step_rad=JOINT_STEP_RAD)
    if args.mzi:
        result = dict(**metadata, screen=args.screen, protocol_sha256=load_protocol()['sources'],
                      protocol_step_mm=PROTOCOL_STEP_MM, probes=probe_mzi(screen=args.screen))
        name = f'mzi_{args.screen}.json'
        for marker, pair in result['probes'].items():
            print(marker, pair['success'], pair.get('shift_direction_deg'), pair['rejected_moves'])
    else:
        result = dict(**metadata, **sweep(marker_id=args.marker_id, yaw_deg=args.tag_heading_deg,
                                         directions=args.directions, height_mm=args.height_mm))
        result['interpretation'] = ('Both directions pass the full cycle. A run connects consecutive '
                                    'passing samples only. CROB radii are a comparison, not a filter. '
                                    'Uses lab bench and fixture limits, without other movable objects.')
        name = 'sweep.json'
        for row in result['directions']:
            print(f"{row['angle_deg']:6.1f} deg", row['passing_sample_runs_mm'])
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / name
    path.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    print(path)


if __name__ == '__main__':
    main()
