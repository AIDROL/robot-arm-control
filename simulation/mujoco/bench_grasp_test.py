"""Offline lift and placement trials with the bench xArm7 + G2 actuators.

Independent trials start from a fresh scene. The planner screens a geometric path,
then the arm and gripper track it in MuJoCo. No body is prescribed, welded or
reset during motion. ROE gives a static holding force but no force-gap curve.
We approximate its pull on the selected module by a linear falloff over the
first mm. Neighbours in --mzi are free, supported by gravity and table friction.
ID01 is the lab's movable proxy, not the fixed ROE laser. No magnetic pull
is assumed when the template has no measured retention force.

Simulation only. Jaw tendon control, friction and magnet release are estimates.
No hardware I/O or change to the CROB reachable zone.
"""
import argparse
from itertools import groupby
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from hardware.id1_pick_place.arm import mzi_optics
from . import bench_scene, bench_workspace, lab_workbench as lab
from .g2_gripper import jaw_angle


# Desired unloaded servo opening. The simulated pads meet the model near
# 66 mm and compliance supplies the grip. There is no calibration between
# MuJoCo tendon torque and the real G2 force register.
CLOSE_MM = 62.
MIN_LIFT_MM = 35.   # 40 mm planned, up to 5 mm loss during transport
XY_TOL_MM = 2.
ANGLE_TOL_DEG = 2.


def _trajectory(path, dt):
    """Cubic time scaling along each sampled joint polyline, stopping at its ends."""
    first = path[0]
    for stage, rows in groupby(path, key=lambda p: p['stage']):
        points = [first, *rows]
        first = points[-1]
        qs = np.array([p['q_rad'] for p in points])
        xyz = np.array([p['tcp_base_mm'] for p in points])
        n = len(points) - 1
        transit = stage in ('approach', 'return_home')
        # Maximum time scaling rate is 1.5 / duration.
        dq = abs(np.diff(qs, axis=0)).max()
        ds = np.linalg.norm(np.diff(xyz, axis=0), axis=1).max()
        seconds = max(1.5 * n * dq / (1. if transit else .75),
                      1.5 * n * ds / (450. if transit else 100.),
                      1.9 if stage in ('close', 'release') else .1)
        steps = int(np.ceil(seconds / dt))
        u = np.arange(1, steps + 1) / steps
        along = n * u**2 * (3. - 2.*u)
        index = np.minimum(along.astype(int), n - 1)
        delta = qs[index + 1] - qs[index]
        position = qs[index] + (along - index)[:, None] * delta
        velocity = (6.*u*(1. - u)*n/(dt*steps))[:, None] * delta
        yield stage, position, velocity


def _settled_poses(model, data):
    """Roll and pitch about local axes, heading of tag +Y measured from Base +X."""
    mj.mj_forward(model, data)
    poses = {}
    for i in range(model.njnt):
        joint = model.joint(i)
        if joint.name.startswith('ID') and joint.name.endswith('_free'):
            name = joint.name[:-5]
            rot = Rotation.from_matrix(data.body(name).xmat.reshape(3, 3))
            poses[name] = dict(
                bottom_base_xyz_mm=list(lab.base_xyz_mm(data.site(name + '_support_bottom').xpos)),
                top_base_xyz_mm=list(lab.base_xyz_mm(data.site(name + '_top_marker').xpos)),
                rpy_deg=rot.as_euler('xyz', degrees=True).tolist())
    return poses


def _simulate(model, plan, magnet_n, close_mm, *, ongoing=None):
    name = f"ID{plan['marker_id']:02d}"
    orientation = Rotation.from_euler('z', plan['yaw_deg'], degrees=True)
    data = ongoing
    if data is None:
        data = mj.MjData(model)
        mj.mj_resetDataKeyframe(model, data, model.key('home').id)
        joint = data.joint(name + '_free')
        joint.qpos[:2] = lab.world_xy(*plan['xy_mm'])
        joint.qpos[3:] = orientation.as_quat()[[3, 0, 1, 2]]
    mj.mj_forward(model, data)

    body = data.body(name)
    bottom = data.site(name + '_support_bottom').xpos
    magnets = [(bottom, body.id, magnet_n)]
    if ongoing is not None:
        for marker, template in mzi_optics.load_protocol()['parts'].items():
            if marker != plan['marker_id'] and template['fwm']['holding_force_n']:
                tag = f'ID{marker:02d}'
                magnets.append((data.site(tag+'_support_bottom').xpos, data.body(tag).id,
                                template['fwm']['holding_force_n']))
    table = model.geom('workbench').id
    foot = model.geom(name + '_magnetic_base').id
    pads = [model.geom(s + '_finger_pad_1').id for s in ('left', 'right')]
    guard = lab.GantryGuard(model)
    gripper = model.actuator('gripper')
    opened = jaw_angle(plan['path'][0]['opening_mm'])
    angle = opened
    kp = model.actuator_gainprm[:7, 0]
    kd = -model.actuator_biasprm[:7, 2]
    force = np.zeros(6)
    pull, torque = np.zeros(3), np.zeros(3)
    dt = model.opt.timestep
    phases = {}
    checks = {}
    target = np.asarray(plan['target_xy_mm'])
    for stage, positions, velocities in _trajectory(plan['path'], dt):
        before = angle
        if stage == 'close':
            angle = jaw_angle(close_mm)
        if stage == 'release':
            angle = opened
        pad_min = np.full(2, np.inf)
        min_gap = np.inf
        for i, (q, v) in enumerate(zip(positions, velocities)):
            # Feed forward gravity and damping through the existing position
            # servos. MuJoCo still enforces ctrlrange and actuator force limits.
            data.ctrl[:7] = q + 3.*(q-data.qpos[:7]) + (
                (kd + model.dof_damping[:7]) * v + data.qfrc_bias[:7]) / kp
            command = before + (angle - before) * min(1., (i+1)*dt/.76)
            data.ctrl[gripper.id] = -command * gripper.biasprm[1] / gripper.gainprm[0]
            data.qfrc_applied[:] = 0.
            for point, body_id, strength in magnets:
                gap = (point[2] - lab.TABLE_Z) * 1000.
                pull[2] = -strength * min(1., max(0., 1. - gap))
                mj.mj_applyFT(model, data, pull, torque, point, body_id, data.qfrc_applied)
            mj.mj_step(model, data)
            violation = guard.violation(data)
            if violation:
                return dict(success=False, stage=stage, reason=violation, phases=phases)
            normal = np.zeros(2)
            support = 0.
            for j, contact in enumerate(data.contact):
                a, b = contact.geom
                if model.geom_bodyid[a] == body.id or b == table:
                    a, b = b, a
                if a == table and model.body(model.geom_bodyid[b]).name.startswith('ID'):
                    if b == foot:
                        mj.mj_contactForce(model, data, j, force)
                        support += force[0]
                    elif model.geom_bodyid[b] == body.id:
                        return dict(success=False, stage=stage, reason=name + ' tipped', phases=phases)
                    continue
                if (model.geom_bodyid[b] == body.id and a in pads
                        and stage in ('close', 'test_lift', 'transfer', 'place', 'release')):
                    mj.mj_contactForce(model, data, j, force)
                    normal[pads.index(a)] += force[0]
                    continue
                reason = f'unexpected contact {model.geom(a).name} / {model.geom(b).name}'
                return dict(success=False, stage=stage, reason=reason, phases=phases)
            pad_min = np.minimum(pad_min, normal)
            min_gap = min(min_gap, 1000.*(bottom[2]-lab.TABLE_Z))

        xy = np.array(lab.base_xyz_mm(bottom)[:2])
        rot = Rotation.from_matrix(body.xmat.reshape(3, 3))
        error = float(np.degrees((orientation.inv() * rot).magnitude()))
        gap = float(1000.*(bottom[2]-lab.TABLE_Z))
        phases[stage] = dict(time_s=data.time, bottom_xy_mm=xy.tolist(),
                             gap_mm=gap, min_gap_mm=float(min_gap), angle_error_deg=error,
                             pad_n=normal.tolist(), min_pad_n=pad_min.tolist(), support_n=float(support))
        if stage == 'close':
            checks['bilateral_grasp'] = min(normal) > .5
        if stage == 'test_lift':
            checks['test_lift'] = gap >= MIN_LIFT_MM and min(normal) > .5 and support == 0.
        if stage == 'transfer':
            checks['sustained_carry'] = min_gap >= MIN_LIFT_MM and min(pad_min) > .5
        if stage == 'place':
            checks['seated_before_release'] = support > .5 and abs(gap) < 1.
        if stage == 'release':
            checks['released'] = max(normal) == 0. and support > .5
        # Never start a transfer on a missed grasp or a failed test lift.
        if not all(checks.values()):
            return dict(success=False, stage=stage, reason=next(k for k in checks if not checks[k]),
                        phases=phases, checks={k: bool(v) for k, v in checks.items()})

    checks['at_target'] = np.linalg.norm(xy-target) <= XY_TOL_MM and error <= ANGLE_TOL_DEG
    checks['settled'] = (support > .5 and abs(gap) < 1.
                         and np.linalg.norm(xy - phases['release']['bottom_xy_mm']) < .5)
    checks['home'] = max(abs(data.qpos[:7]-model.key('home').qpos[:7])) < .01
    checks['stable_solver'] = not any(data.warning.number)
    failed = [name for name, good in checks.items() if not good]
    return dict(success=not failed, stage='complete', reason=', '.join(failed) or None,
                xy_error_mm=float(np.linalg.norm(xy-target)), phases=phases,
                settled_qpos=data.qpos.tolist(), settled_poses=_settled_poses(model, data),
                checks={key: bool(value) for key, value in checks.items()})


def run_trial(model, xy_mm, yaw_deg=0., *, target_xy_mm=None, magnet_n=None, close_mm=CLOSE_MM):
    """Plan and replay one independent ID04 pick, transfer, release and return."""
    plan = bench_workspace.plan_cycle(model, xy_mm, yaw_deg, target_xy_mm=target_xy_mm)
    return _replay(model, plan, magnet_n, close_mm)


def _replay(model, plan, magnet_n, close_mm, *, ongoing=None):
    protocol = mzi_optics.load_protocol()
    if magnet_n is None:
        magnet_n = protocol['parts'][plan['marker_id']]['fwm']['holding_force_n'] or 0.
    if not np.isfinite(magnet_n) or magnet_n < 0.:
        raise ValueError('Expected a nonnegative magnetic holding force')
    if not np.isfinite(close_mm) or not 0. <= close_mm <= 75.:
        raise ValueError('Expected a simulated jaw command in [0, 75] mm')
    report = {key: value for key, value in plan.items() if key != 'path'}
    report.update(magnet_n=magnet_n, close_mm=close_mm, dynamic=False,
                  protocol_sha256=protocol['sources'])
    if not plan['success']:
        return report
    # Only the isolated reach experiment deliberately probes outside CROB.
    issue = bench_workspace.protocol_error(model, plan)
    report['protocol_error'] = issue
    if issue and (model.jnt_type == mj.mjtJoint.mjJNT_FREE).sum() > 1:
        report.update(success=False, stage='protocol', reason=issue)
        return report
    # Elliptic friction and increased friction impedance reduce the slow slip
    # of a stationary two-pad grasp under MuJoCo's soft contact constraints.
    original = model.opt.cone, model.opt.impratio
    try:
        model.opt.cone, model.opt.impratio = mj.mjtCone.mjCONE_ELLIPTIC, 30.
        report.update(_simulate(model, plan, magnet_n, close_mm, ongoing=ongoing), dynamic=True)
    finally:
        model.opt.cone, model.opt.impratio = original
    return report


def assemble(screen='near'):
    """Start all six 25 mm to the right. Carry forward the entire dynamic state."""
    from .mzi_alignment import alignment
    model = bench_scene.make_scene('mzi', screen=screen)
    protocol = mzi_optics.load_protocol()
    goals = bench_workspace._home_poses(model)
    data = mj.MjData(model)
    home = model.key('home')
    mj.mj_resetDataKeyframe(model, data, home.id)
    for i, (x, y, _) in goals.items():
        data.joint(f'ID{i:02d}_free').qpos[:2] = lab.world_xy(x + bench_workspace.SHIFT_MM, y)
    mj.mj_forward(model, data)
    report = dict(simulation_only=True, hardware_authorized=False, screen=screen,
                  mechanical_success=False, mujoco=mj.__version__, protocol_sha256=protocol['sources'],
                  magnet_linear_range_mm=1., cone='elliptic', impratio=30., timestep_s=model.opt.timestep,
                  initial_shift_mm=[bench_workspace.SHIFT_MM, 0.], trials=[],
                  initial_poses=_settled_poses(model, data))
    for i in sorted(goals, key=lambda k: goals[k][0]):
        # The upright kinematic preview reads XY and heading from its key.
        # Do not copy soft-contact compression into a rigid clearance test.
        # The running simulation keeps the true tilt, Z, velocities and forces.
        for k in goals:
            tag = f'ID{k:02d}'
            a = model.joint(tag+'_free').qposadr[0]
            foot = data.site(tag+'_support_bottom').xpos
            roll, pitch, yaw = Rotation.from_matrix(data.body(tag).xmat.reshape(3, 3)).as_euler('xyz')
            if abs(foot[2]-lab.TABLE_Z) > .001 or np.hypot(roll, pitch) > np.deg2rad(ANGLE_TOL_DEG):
                raise ValueError(f'{tag} is not resting upright')
            home.qpos[a:a+2] = data.site(tag+'_top_marker').xpos[:2]
            home.qpos[a+3:a+7] = Rotation.from_euler('z', yaw).as_quat()[[3, 0, 1, 2]]
        poses = bench_workspace._home_poses(model)
        mzi_optics.check_protocol(protocol, poses)
        x, y, _ = goals[i]
        plan = bench_workspace.plan_cycle(model, poses[i][:2], poses[i][2], i, target_xy_mm=[x, y])
        trial = _replay(model, plan, None, CLOSE_MM, ongoing=data)
        report['trials'].append(trial)
        if not trial['success']:
            return report
    settled = _settled_poses(model, data)
    final = {int(tag[2:]): [*v['bottom_base_xyz_mm'][:2], v['rpy_deg'][2]] for tag, v in settled.items()}
    mzi_optics.check_protocol(protocol, final, bench_scene.optical_axes(data)[0])
    diagnostic = alignment(data, protocol['parts'])
    report.update(mechanical_success=True, elapsed_simulation_s=data.time, settled_poses=settled,
                  aligned_at_release=diagnostic['before']['valid'], optics=diagnostic)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    locations = parser.add_mutually_exclusive_group(required=True)
    locations.add_argument('--xy', type=float, nargs=2, action='append', help='ID04 Base XY in mm')
    locations.add_argument('--mzi-all', action='store_true', help='Probe all six carriers independently')
    locations.add_argument('--sequence', action='store_true', help='Place all six in one continuous simulation')
    parser.add_argument('--target-xy', type=float, nargs=2, help='Base XY in mm, default 25 mm radial transfer')
    parser.add_argument('--yaw-deg', type=float, default=0.)
    parser.add_argument('--both-ways', action='store_true', help='Also run independent reversed trials')
    parser.add_argument('--magnet-n', type=float, help='Override nominal ROE pull for sensitivity tests')
    scene = parser.add_mutually_exclusive_group()
    scene.add_argument('--mzi', action='store_true', help='Include the five other MZI modules')
    scene.add_argument('--height-mm', type=float, help='Tag height above the table in single-module mode')
    parser.add_argument('--screen', choices=('near', 'far'), default='near')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.sequence:
        if args.both_ways or args.mzi or args.height_mm is not None or args.target_xy or args.yaw_deg or args.magnet_n is not None:
            parser.error('--sequence accepts only --screen and --output')
        save(assemble(args.screen), args.output)
        return
    if args.mzi_all and (args.height_mm is not None or args.target_xy is not None or args.yaw_deg):
        parser.error('--mzi-all uses the MZI heights, target positions and headings')
    mzi = args.mzi or args.mzi_all
    model = (bench_scene.make_scene('mzi', screen=args.screen) if mzi
             else bench_workspace.make_model(height_mm=args.height_mm))
    trials = []
    if args.mzi_all:
        for name, pair in bench_workspace.probe_mzi(model=model).items():
            if not pair['success']:
                trials.append(dict(marker_id=int(name[2:]), success=False, dynamic=False,
                                   stage='plan', reason='no valid path', rejected_moves=pair['rejected_moves']))
                continue
            for direction in (('pick', 'place') if args.both_ways else ('pick',)):
                result = _replay(model, pair[direction], args.magnet_n, CLOSE_MM)
                trials.append(dict(result, direction=direction))
    for xy in args.xy or ():
        trial = run_trial(model, xy, args.yaw_deg, target_xy_mm=args.target_xy, magnet_n=args.magnet_n)
        trials.append(trial)
        if args.both_ways:
            trials.append(run_trial(model, trial['target_xy_mm'], args.yaw_deg,
                                    target_xy_mm=xy, magnet_n=args.magnet_n))
    report = dict(simulation_only=True, mzi=mzi, screen=args.screen if mzi else None,
                  timestep_s=model.opt.timestep, mujoco=mj.__version__,
                  cone='elliptic', impratio=30., magnet_linear_range_mm=1.,
                  xy_tol_mm=XY_TOL_MM, angle_tol_deg=ANGLE_TOL_DEG, min_lift_mm=MIN_LIFT_MM,
                  trials=trials)
    save(report, args.output)


def save(report, output):
    result = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(result + '\n')
    else:
        print(result)


if __name__ == '__main__':
    main()
