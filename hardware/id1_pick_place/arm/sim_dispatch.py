"""Guarded Mode 0 joint-waypoint execution for USB MZI.

The time grid is a planning reference. Native MoveJoint/MoveArcJoint controls
the actual timing. Never stream ServoJ, change mode or clear a warning here.
"""
from dataclasses import dataclass, replace
from math import ceil
import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import ArmError, checked_transform, rotation_error
from .sim_batch import plan_stroke
from .sim_joint import SimJointPlanner, SimPlanError
from .xarm import preview_mode


@dataclass(frozen=True)
class Point:
    angles: tuple
    speed: float
    acceleration: float
    radius: float
    chord_error_mm: float

    def params(self):
        return dict(angle=list(self.angles), speed=self.speed, mvacc=self.acceleration,
                    radius=self.radius, is_radian=True, wait=False)


def keyframes(line, *, compact_turn=False):
    # Bound the change in all coordinates. Equal arc increments avoid the
    # microscopic final commands produced by subsampling at fixed times.
    dq = np.max(np.abs(np.diff(line.q_rad, axis=0)), axis=1)
    dx = np.linalg.norm(np.diff(line.reference_m[:, :3, 3], axis=0), axis=1)
    rot = line.reference_m[:, :3, :3]
    dr = Rotation.from_matrix(rot[:-1].transpose(0, 2, 1) @ rot[1:]).magnitude()
    arc = np.r_[0., np.cumsum(np.maximum.reduce([dq/.040, dx/.016, dr/.040]))]
    if arc[-1] < 1.e-7:
        return []
    frames = np.unique(np.searchsorted(arc, np.linspace(0., arc[-1], ceil(arc[-1]) + 1)[1:]))
    frames[-1] = len(arc) - 1
    if compact_turn and len(frames) > 2:
        # An aligned TCP turn can be shared by several joints. Keep the original
        # soft first stop and 40 mrad joint / 16 mm travel sampling targets.
        # Review the *inside* of longer turns at the original angular density.
        first = frames[0]
        progress = np.r_[0., np.cumsum(np.maximum.reduce([dq/.040, dx/.016, dr/.080]))]
        count = ceil(progress[-1] - progress[first])
        if 0 < count < len(frames)-1:
            frames = np.unique(np.searchsorted(progress, np.linspace(progress[first],progress[-1],count+1)))
            frames[0], frames[-1] = first, len(arc)-1
    return frames.tolist()


def _high_traverse(line):
    start, goal = line.reference_m[[0, -1]]
    return (max(abs(start[2, 3]-.4), abs(goal[2, 3]-.4)) <= .001
            and np.min(line.tcp_m[:, 2, 3]) >= .399
            and np.linalg.norm(goal[:2, 3]-start[:2, 3]) > .001)


def compile_stroke(planner, line, motion, *, fk, wrist=False, check=None):
    """Fit the model reference against FK; check the chords, not just endpoints."""
    prev, a = line.q_rad[0].copy(), line.reference_m[0]
    points = []
    speed, acceleration = line.metrics['speed_m_s'], line.metrics['acceleration_m_s2']
    if not (0. < speed <= motion.speed_m_s and 0. < acceleration <= motion.acceleration_m_s2):
        raise ArmError('INVALID_SIM_RATES')
    last = 0
    last_tcp = a
    soft_entry = motion.mzi_cruise and not wrist and _high_traverse(line)
    compact = soft_entry and motion.mzi_speed_160 and speed > .040
    frames = keyframes(line, compact_turn=compact)
    for k in frames:
        b = line.reference_m[k]
        q = line.q_rad[k].copy() if wrist else planner.refine(line.q_rad[k], b, fk)
        delta = q - prev
        span = float(np.max(np.abs(delta)))
        if not 0. < span <= motion.path_step_rad + 1.e-8:
            raise ArmError('SIM_JOINT_STEP', f'index={k}, rad={span:.5f}')
        length = np.linalg.norm(b[:3, 3] - a[:3, 3])
        turn = Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).as_rotvec()
        n = max(2, ceil(length/motion.path_step_m), ceil(np.linalg.norm(turn)/motion.path_step_rad),
                ceil(span/(motion.path_step_rad/2)))
        if compact:
            n = max(n, ceil(np.linalg.norm(turn)/.020))
        error = 0.
        last_xyz = last_tcp[:3, 3]
        leverage = 0.
        model_xyz = [planner.fk(prev)[:3, 3]]
        for j in range(1, n+1):
            f = j / n
            qj = prev + f * delta
            tcp = checked_transform(fk(qj))
            model_xyz.append(planner.fk(qj)[:3, 3])
            if check is not None:
                check(qj, tcp)
            xyz = a[:3, 3] + f * (b[:3, 3]-a[:3, 3])
            expected = a[:3, :3] @ Rotation.from_rotvec(turn * f).as_matrix()
            mm = float(1000 * np.linalg.norm(tcp[:3, 3] - xyz))
            angle = Rotation.from_matrix(tcp[:3, :3].T @ expected).magnitude()
            error = max(error, mm)
            if mm > min(.60, 1000*motion.position_tolerance_m) or angle > min(.004, motion.rotation_tolerance_rad):
                raise ArmError('SIM_CHORD_ERROR', f'index={k}, mm={mm:.4f}, rad={angle:.5f}')
            leverage = max(leverage, float(np.linalg.norm(tcp[:3, 3]-last_xyz) * n / span))
            last_xyz = tcp[:3, 3]
        last_tcp = tcp
        # No extrapolation or time catch-up. The joint speed is also capped by
        # the reference peak over this interval and the local TCP displacement.
        peak = float(np.max(abs(np.diff(line.q_rad[last:k+1], axis=0)) /
                            np.diff(line.t_s[last:k+1])[:, None]))
        # Along a straight joint chord x'' = dx/ds * s'' + d²x/ds² * s'².
        # Use the smooth model for curvature (SDK FK is quantized). Reserve
        # margin for endpoint slopes and discretization. Controller blending
        # still requires separate on-site validation.
        h = span / n
        curvature = 1.2 * float(np.linalg.norm(np.diff(model_xyz, n=2, axis=0), axis=1).max()) / h**2
        leverage = max(1.e-9, leverage * 1.05 + curvature * h)
        v = min(motion.max_joint_speed_rad_s, line.metrics.get('joint_limit_rad_s', motion.max_joint_speed_rad_s),
                peak, speed / leverage,
                np.sqrt(.35 * acceleration / max(1.e-9, curvature)))
        if compact and points and k != frames[-1]:
            # Don't reserve centripetal acceleration for a speed the short
            # chord cannot reach. Solve v² = 2*span*a_joint with the same
            # TCP budget below. The factor 2 keeps the triangular peak
            # reachable even if the controller retry halves both rates.
            reach = 2. * span
            v = min(v, np.sqrt(.95 * acceleration * reach / (leverage + curvature * reach)))
        acc = min(motion.joint_acceleration_rad_s2, (.95*acceleration - curvature*v**2) / leverage)
        entry = soft_entry and not points
        if motion.mzi_cruise and (not points or k == frames[-1]):
            # Keep a margin below the rest-to-rest triangular peak on short
            # entry/exit chords. Do not request the cruise peak at the start.
            v = min(v, (.5 if entry else .8) * np.sqrt(acc * span))
        if not (np.isfinite([v, acc]).all() and v > 0. and acc > 0.):
            raise ArmError('INVALID_SIM_RATES')
        points.append(Point(tuple(map(float, q)), float(v), float(acc),
                            -1. if entry or k == frames[-1] or speed <= .005 else 0., error))
        last, prev, a = k, q, b
    return tuple(points)


def command_durations(q0, points):
    """Mode 0 may ramp independently even at radius=0. Use post-retry rates."""
    spans = np.max(np.abs(np.diff(np.vstack([q0, *[p.angles for p in points]]),axis=0)),axis=1)
    v = np.array([p.speed for p in points])
    a = np.array([p.acceleration for p in points])
    durations = np.where(spans <= v*v/a, 2*np.sqrt(spans/a), spans/v + v/a)
    if not np.isfinite(durations).all() or np.any(durations <= 0.):
        raise ArmError('INVALID_SIM_RATES')
    return durations


def _chain_progress(angles, knots, tolerance):
    # Euclidean projection to each line, then check per-axis tolerance without
    # folding a winding by 2*pi. A large branch displacement is always fatal.
    delta = np.diff(knots, axis=0)
    d = angles - knots[:-1]
    f = np.sum(delta*d, axis=1) / np.maximum(1.e-16, np.sum(delta*delta, axis=1))
    f = np.clip(f, 0., 1.)
    errors = d - f[:, None]*delta
    valid = np.max(abs(errors), axis=1) <= tolerance
    if not valid.any():
        raise ArmError('SIM_TRACKING_ERROR')
    index = int(np.argmin(np.where(valid, np.sum(errors**2,axis=1), np.inf)))
    return index, float(f[index])


def checked_rate(attr, value, bounds):
    if (np.shape(bounds) != (2,) or not all(type(b) in (float, int) or isinstance(b, np.floating)
            for b in bounds) or not np.isfinite(bounds).all() or not bounds[0] <= value <= bounds[1]):
        raise ArmError('SIM_CONTROLLER_RATE_RANGE', f'{attr} {value:.9g}, bounds={bounds}')
    return tuple(bounds)


def _rate_limits(sdk, point):
    return (checked_rate('joint_speed_limit', point.speed, getattr(sdk, 'joint_speed_limit', None)),
            checked_rate('joint_acc_limit', point.acceleration, getattr(sdk, 'joint_acc_limit', None)))


def dispatch(arm, start, q0, goal, speed, acceleration, *, monitor, path_monitor, deadline=None,
             wrist_goal=None, verified_path=None):
    motion = arm.config.motion
    from .joint_trace import CURRENT
    trace = CURRENT.get()
    if getattr(motion, 'mzi_speed_adaptive', False) and (
            not motion.mzi_speed_200 or getattr(trace, 'native_scope', None) != 'six'):
        raise ArmError('INVALID_NATIVE_DISPATCH', '逐段选速仅供原生六件批次使用')
    if (motion.mzi_speed_100 or motion.mzi_speed_200) and getattr(trace, 'native', False) is not True:
        raise ArmError('INVALID_NATIVE_DISPATCH', '100/50、200/80 仅供方案 A 原生执行器使用')
    if motion.mzi_unified and trace is None:
        raise ArmError('JOINT_FEEDBACK_UNAVAILABLE')
    if trace is not None and not motion.mzi_unified:
        raise ArmError('UNIFIED_CONFIG_MISMATCH')
    if not (arm.initialized and arm.supervised and arm.continuous_paths and arm.direct_planning
            and motion.mzi_sim_control and not motion.mzi_fast_empty and motion.mzi_pickup_margin
            and not arm.diagnose_remote_tcp and callable(arm.chain_canceled) and callable(monitor)
            and callable(path_monitor) and not arm._gripper_command_pending and not arm._at_contact
            and tuple(arm.config.robot.tcp_offset_mm_deg) == (0., 0., 172., 0., 0., 0.)
            and motion.transfer_tcp_z_mm == 400.):
        raise ArmError('INVALID_SIM_DISPATCH')
    arm._ready()
    arm._check_start(start, q0)
    if tuple(getattr(arm.sdk, 'version_number', ())) < (2, 7, 103):
        raise ArmError('SIM_CHECK_UNAVAILABLE')
    wrist = wrist_goal is not None
    if wrist:
        if (arm.carrying or abs(start[2, 3] - .4) > .001 or
                not np.allclose(q0[:6], wrist_goal[:6], atol=1e-7, rtol=0) or
                abs(wrist_goal[6]-q0[6]) > np.pi+1.e-6):
            raise ArmError('INVALID_SIM_WRIST')
        # Follow the actual wrist axis, including the measured residual tilt.
        goal = start.copy()
        goal[:3, :3] = start[:3, :3] @ Rotation.from_euler('z', wrist_goal[6]-q0[6]).as_matrix()
    planner = SimJointPlanner()
    def empty_check():
        if not arm.carrying:
            status, grip = arm.gripper_status(), arm.config.gripper
            if (status['fault'] or status['state'] != 'stopped' or
                    not abs(status['position_mm']-grip.open_mm) <= grip.tolerance_mm):
                raise ArmError('GRIPPER_NOT_RELEASED')
    empty_check()
    def guard():
        if trace is not None:
            trace.guard()
        arm._check_chain_cancel()
        if deadline is not None and arm.clock() >= deadline:
            raise ArmError('ALIGNMENT_TIMEOUT')
        arm._ready()
        arm._check_configured_setup()
        monitor()
    guard()
    arm.check_workspace(start)
    arm._joint_limits(q0)
    last_watch = arm.clock()
    def feedback(q):
        nonlocal last_watch
        arm._check_chain_cancel()
        if arm.clock() - last_watch > .1:
            guard()
            last_watch = arm.clock()
        return arm._forward_pose(q)
    def verify(q, pose):
        arm._joint_limits(q)
        arm.check_workspace(pose)
        path_monitor(pose)
    try:
        line = plan_stroke(planner, q0, start, goal, motion, speed, acceleration, wrist=wrist,
                           stage=getattr(trace, 'phase', None))
        if getattr(trace, 'native', False) is True:
            from .autoarm import execute
            return execute(arm, planner, line, trace, guard=guard, feedback=feedback,
                           empty_check=empty_check, monitor=monitor, path_monitor=path_monitor,
                           deadline=deadline, wrist_goal=wrist_goal, verified_path=verified_path)
        points = compile_stroke(planner, line, motion, fk=feedback, check=verify, wrist=wrist)
    except SimPlanError as exc:
        raise ArmError('SIM_REFERENCE_REJECTED', str(exc)) from exc
    if not points:
        arm._check_start(start, q0)
        return arm.wait_until_motion_complete(deadline, pose=goal, joints=q0, monitor=monitor,
                                               path_monitor=path_monitor)
    q_goal = np.array(points[-1].angles)
    if wrist and np.max(abs(q_goal - wrist_goal)) > 1.e-6:
        raise ArmError('INVALID_SIM_WRIST')
    knots = np.vstack([q0, *[p.angles for p in points]])
    # No controller-side clamping up to larger rates. Preview exactly the same
    # native commands that will later be issued in this same stationary state.
    arm._check_start(start, q0)
    limits = _rate_limits(arm.sdk, points[0])
    speed_scale = 1.
    high_empty = motion.mzi_cruise and not wrist and not arm.carrying and _high_traverse(line)
    # The independent empty return has a fixed eight-point sequence. As in
    # native MoveJ, only the *first* type-1 preview may be repeated once.
    retry_vertical = (getattr(trace,'phase',None)=='vertical_return' and len(points)==8
                      and not wrist and not arm.carrying and not high_empty
                      and arm.gripper_authorize is None and not motion.high_transit
                      and abs(goal[2,3]-.4)<1.e-8 and np.linalg.norm(goal[:2,3]-start[:2,3])<1.e-8
                      and tuple(arm.sdk.version_number)==(2,8,101))
    while True:
        for i, p in enumerate(points):
            guard()
            if _rate_limits(arm.sdk, p) != limits:
                raise ArmError('SIM_CONTROLLER_RATE_CHANGED')
            mode = preview_mode(i, len(points))
            previous = getattr(arm.sdk, 'only_check_result', None)
            try:
                arm._call('set_servo_angle', **p.params(), only_check_type=mode)
            except ArmError as exc:
                result = getattr(arm.sdk, 'only_check_result', None)
                code = int(result) if type(result) is not bool and isinstance(result, (int, np.integer)) else None
                if exc.code == 'SDK_ERROR':
                    exc.args = (f'{exc}, waypoint={i}, only_check_result={result}',)
                arm._event('sim_joint_preview_rejected', waypoint=i, only_check_type=mode,
                           check_result=code, error=str(exc), params=p.params(), speed_scale=speed_scale)
                if (retry_vertical and i==0 and mode==1 and exc.code=='SDK_ERROR'
                        and exc.vendor_method=='set_servo_angle' and exc.vendor_code==1 and code==24
                        and type(previous) is not bool and isinstance(previous,(int,np.integer)) and previous==0):
                    retry_vertical=False
                    guard()
                    arm._check_start(start,q0)
                    empty_check()
                    speeds=np.asarray(getattr(arm.sdk,'realtime_joint_speeds',()),dtype=float)
                    report=arm.report or {}
                    if not (arm.initialized and not arm.carrying and not arm._at_contact
                            and not arm._gripper_command_pending and arm.state(ready=True)==2
                            and report.get('state')==2 and report.get('cmdnum')==0
                            and report.get('error_code')==report.get('warn_code')==0
                            and speeds.shape==(7,) and np.max(abs(speeds))<=motion.settle_speed_rad_s
                            and np.max(abs(arm.read_joint_angles()-q0))<=.001):
                        raise ArmError('VERTICAL_RETURN_NOT_STATIONARY')
                    arm._event('vertical_same_rate_preview',first=p.params())
                    break
                if not (high_empty and speed_scale == 1. and i == 0 and mode == 1
                        and exc.code == 'SDK_ERROR' and exc.vendor_method == 'set_servo_angle'
                        and exc.vendor_code == 1 and code == 24 and previous in (None, 0)):
                    raise
                # No command has been issued. A changed start, active alarm or
                # queued motion invalidates the whole plan, including the retry.
                guard()
                arm._check_start(start, q0)
                if np.max(abs(arm.read_joint_angles() - q0)) > .001:
                    raise ArmError('START_POSE_CHANGED')
                if arm.carrying or arm._gripper_command_pending or arm._at_contact:
                    raise ArmError('INVALID_SIM_DISPATCH')
                empty_check()
                arm._before_motion(deadline)
                speed_scale = .5
                points = tuple(replace(pt, speed=pt.speed*speed_scale,
                                       acceleration=pt.acceleration*speed_scale)
                               for pt in points)
                for pt in points:
                    if _rate_limits(arm.sdk, pt) != limits:
                        raise ArmError('SIM_CONTROLLER_RATE_CHANGED')
                arm._event('sim_preview_speed_retry', speed_scale=speed_scale,
                           acceleration_scale=speed_scale, first=points[0].params())
                break
            result = getattr(arm.sdk, 'only_check_result', None)
            if type(result) is bool or not isinstance(result, (int, np.integer)) or result != 0:
                raise ArmError('SIM_CONTROLLER_REJECTED', f'index={i}, check_result={result}')
        else:
            break
    command_time = float(command_durations(q0, points).sum())
    timeout = max(motion.timeout_s, 3*float(line.t_s[-1])/speed_scale + 10., 1.25*command_time + 5.)
    arm._event('sim_joint_review', waypoints=len(points), trajectory=line.metrics, speed_scale=speed_scale,
               command_time_s=command_time, timeout_s=timeout,
               max_chord_error_mm=max(p.chord_error_mm for p in points), end_rad=q_goal.tolist())
    guard()
    arm._check_start(start, q0)
    if np.max(abs(arm.read_joint_angles() - q0)) > .001:
        raise ArmError('START_POSE_CHANGED')
    arm._before_motion(deadline)
    empty_check()
    if trace is not None:
        trace.begin(line, points, speed_scale)
    started = last_advance = arm.clock()
    end = started + timeout
    sent = completed = 0
    best = 0.
    lengths = np.r_[0., np.cumsum(np.max(abs(np.diff(knots,axis=0)),axis=1))]
    def fail(code):
        arm._event('sim_dispatch_interrupted', reason=code, sent=sent, total=len(points),
                   passed_knots=completed, elapsed_s=arm.clock()-started, timeout_s=timeout)
        raise ArmError(code, f'sent={sent}/{len(points)}, passed={completed}, elapsed={arm.clock()-started:.2f}s')

    def watch():
        nonlocal completed, last_advance, best
        if trace is not None:
            trace.guard()
        monitor()
        arm._check_chain_cancel()
        q = arm.read_joint_angles()
        arm._joint_limits(q)
        index, fraction = _chain_progress(q, knots[:sent+1], motion.joint_tolerance_rad)
        progress = lengths[index] + fraction*(lengths[index+1]-lengths[index])
        completed = max(completed, index + int(fraction >= 1.-1.e-8))
        # An ACK or nonempty firmware queue is not evidence of motion.
        # Require net forward progress, not just oscillation or fresh reports.
        if progress >= best + .00025:
            best, last_advance = progress, arm.clock()
        elif arm.clock()-last_advance >= 3.:
            fail('SIM_GOAL_NOT_SETTLED' if completed == len(points) else 'SIM_MOTION_STALLED')
    for p in points:
        while True:
            guard()
            if arm.clock() >= end:
                fail('SIM_DISPATCH_TIMEOUT')
            if sent:
                watch()
                actual = arm.read_tcp_pose()
                path_monitor(actual)
                arm.check_workspace(actual)
            queued = arm._call('get_cmdnum')
            if type(queued) is not int or queued < 0:
                raise ArmError('INVALID_QUEUE_FEEDBACK')
            # GET_CMDNUM excluded the firmware's look-ahead buffer on the
            # recorded ID21 run. Bound outstanding commands independently.
            if queued < 3 and sent-completed < 3:
                break
            arm.pause(.01)
        arm._ready()
        arm._check_chain_cancel()
        if deadline is not None and arm.clock() >= deadline:
            raise ArmError('ALIGNMENT_TIMEOUT')
        if arm.clock() >= end:
            fail('SIM_DISPATCH_TIMEOUT')
        if _rate_limits(arm.sdk, p) != limits:
            raise ArmError('SIM_CONTROLLER_RATE_CHANGED')
        if trace is not None:
            trace.push('request', index=sent)
        arm._write('set_servo_angle', **p.params())
        if trace is not None:
            trace.push('ack', index=sent)
        sent += 1
    result = arm.wait_until_motion_complete(deadline, pose=goal, joints=q_goal, monitor=watch,
                                             timeout=max(.05, end-arm.clock()), path_monitor=path_monitor)
    arm.check_workspace(result[0])
    if trace is not None:
        trace.guard()
        trace.push('settled', actual_q=arm.read_joint_angles().tolist())
    arm.last_cartesian_prediction = q_goal.copy()
    return result
