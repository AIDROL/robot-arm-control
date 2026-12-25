"""Sparse, absolute Mode 0 moves for the USB optical bench.

Inspired by AutoArm/AUTO-Arm/interferometer.py (joint staging, local Cartesian
approach and independent wrist turn). No borrowed poses, device setup or SDK
initialisation. Dense samples below are for screening/logging only.
"""
from dataclasses import dataclass
from math import ceil, sqrt

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .geometry import ArmError, rotation_error, supervised_cartesian_timeout
from .model_gap import require_model_agreement
from .photo_pose import is_photo, require_photo
from .sim_clearance import _link_boxes, screen_clearance
from .posture import staging_candidates
from .sim_cruise import cruise
from .sim_joint import SimJointPlanner, SimPlanError, SimTrajectory
from .xarm import IK_STEP_RAD, sdk_pose
from . import native_linear
from .sim_batch import ADAPTIVE_VERTICAL, validate_vertical


@dataclass(frozen=True)
class NativeCommand:
    kind: str
    speed: float       # rad/s for MoveJ, m/s for MoveL
    acceleration: float
    line: SimTrajectory
    duration: float    # ideal trapezoid; not firmware timing

    def sdk(self):
        common = dict(radius=-1., wait=False, is_radian=True)
        if self.kind == 'MoveJ':
            return 'set_servo_angle', (), dict(common, angle=self.line.q_end.tolist(),
                                               speed=self.speed, mvacc=self.acceleration)
        return 'set_position', tuple(sdk_pose(self.line.reference_m[-1])), dict(
            common, speed=1000.*self.speed, mvacc=1000.*self.acceleration, motion_type=0)

    def record(self):
        name, args, kw = self.sdk()
        detail = {}
        if 'vertical_options_s' in self.line.metrics:
            detail['vertical_options_s'] = self.line.metrics['vertical_options_s']
        if 'empty_return_options_s' in self.line.metrics:
            detail['empty_return_options_s'] = self.line.metrics['empty_return_options_s']
        return dict(**detail, kind=self.kind, method=name, args=args, kwargs=kw, ideal_s=self.duration,
                    end_q_rad=self.line.q_end.tolist(), joints_commanded=self.kind=='MoveJ',
                    predictor=self.line.metrics.get('control'),
                    posture_j1_delta_deg=self.line.metrics.get('posture_j1_delta_deg'),
                    slower_candidate_s=self.line.metrics.get('original_ideal_s'))


def _rates(span, speed, acceleration, slope, curvature, other_v, other_a):
    # For a path parameter u (max joint travel OR linear distance), reserve
    # acceleration for the curvature term d²x/du² * u_dot² on either drive.
    slope, curvature = max(slope*1.05, 1.e-9), max(curvature*1.1, 1.e-9)
    v = min(speed, other_v/slope, sqrt(.35*other_a/curvature))
    a = min(acceleration, (.95*other_a-curvature*v*v)/slope)
    if not (np.isfinite([span,v,a]).all() and span>0 and v>0 and a>0):
        raise ArmError('INVALID_NATIVE_RATES')
    # Do not request the cruise speed on a short, rest-to-rest move.
    v = min(v, sqrt(span*a))
    return float(v), float(a), float(span/v + v/a)


def _joint_reference(model, source, q1, motion, *, wrist, rate_scale=1.):
    """Check the actual synchronised joint chord, including its curved TCP."""
    q0 = source.q_rad[0]
    span = float(np.max(abs(q1-q0)))
    if span < 1.e-8:
        return None
    samples = np.linspace(q0, q1, 257)
    model._check_joints(samples)
    tcp = source.alignment @ model._fk_rows(samples)
    xyz = tcp[:,:3,3]
    if not wrist:
        # Outside the unobstructed overhead corridor use the original line.
        # Neither a low approach nor a loaded move is eligible for this test.
        if (xyz[:,2].min() < .399-1.e-8 or xyz[:,2].max() > .435
                or np.max(tcp[:,2,2]) > -np.cos(np.deg2rad(5.))):
            return None
        for _, center, half in _link_boxes(model, samples, tcp):
            if np.min(center[:,2]-half[:,2]) < 250.:
                return None
    m = source.metrics
    h = span/(len(samples)-1)
    slope = np.linalg.norm(np.diff(xyz,axis=0),axis=1).max()/h
    curvature = np.linalg.norm(np.diff(xyz,n=2,axis=0),axis=1).max()/h**2
    v, a, duration = _rates(span, m['joint_limit_rad_s'], motion.joint_acceleration_rad_s2,
                            slope, curvature, m['speed_m_s'], m['acceleration_m_s2'])
    if rate_scale != 1.:
        v, a = v*rate_scale, a*rate_scale
        duration = span/v + v/a
    # Generate a smooth *reference* on the existing 100 Hz comparison grid.
    # The controller receives only q1 and owns the real ramp.
    fraction = min(.5, v*v/(v*v+span*a))
    seconds = max(span/((1-fraction)*v), sqrt(1.5*span/((1-fraction)*fraction*a)))
    t = np.arange(max(8,ceil(100*seconds))+1)*.01
    s, _, _ = cruise(t/t[-1],fraction)
    q = q0 + s[:,None]*(q1-q0)
    poses = source.alignment @ model._fk_rows(q)
    vel = np.diff(poses[:,:3,3],axis=0)*100.
    dq = np.diff(q,axis=0)*100.
    metrics = dict(native='MoveJ', duration_s=float(t[-1]), samples=len(t),
                   peak_linear_speed_m_s=float(np.linalg.norm(vel,axis=1).max()),
                   peak_linear_acc_m_s2=float(np.linalg.norm(np.diff(vel,axis=0),axis=1).max()*100.),
                   peak_joint_speed_rad_s=float(abs(dq).max()),
                   peak_joint_acc_rad_s2=float(abs(np.diff(dq,axis=0)).max()*100.),
                   min_joint_margin_deg=float(np.degrees(np.minimum(q-model.low,model.high-q).min())))
    line = SimTrajectory(t,q,poses,poses.copy(),source.alignment,metrics)
    return NativeCommand('MoveJ',v,a,line,duration)


def _retime_linear(model,source,motion,v,a):
    from .sim_batch import plan_stroke
    start,goal = source.reference_m[[0,-1]]
    line = plan_stroke(model,source.q_rad[0],start,goal,motion,v,a)
    if not np.allclose(line.reference_m[-1],goal,rtol=0,atol=1.e-12):
        raise ArmError('NATIVE_RETIME_MISMATCH')
    # Eliminate roundoff without changing the original SDK pose.
    line.reference_m[-1] = goal
    line.metrics['native'] = 'MoveL'
    return line


def _adaptive_vertical(model, source, motion, baseline, span, ceiling):
    """Compare fully timed MoveL predictions before any SDK preview."""
    candidates = [baseline]
    acc = source.metrics['acceleration_m_s2']
    peak = min(ceiling, sqrt(span*acc))
    for cap in sorted({.050, .060, peak}):
        if cap > peak or cap <= baseline.speed:
            continue
        line, v, a = native_linear.bounded(model, source, motion, cap, acc)
        candidates.append(NativeCommand('MoveL', v, a, line, span/v+v/a))
    best = min(candidates, key=lambda cmd: cmd.duration)
    best.line.metrics['vertical_options_s'] = [float(cmd.duration) for cmd in candidates]
    return best


def compile_native(model, source, motion, stage, *, carrying=False, feedback_fk=None, wrist_goal=None,
                   timed_model=False):
    """One approved straight stroke or one high joint sweep. No SDK writes."""
    start, goal = source.reference_m[[0,-1]]
    m = source.metrics
    length = float(np.linalg.norm(goal[:3,3]-start[:3,3]))
    # A wrist-only MoveJ is governed by joint acceleration. Its input can
    # contain the site's generic TCP rate, which is not the empty XY setting.
    wrist = stage == 'pregrasp_rotation'
    adaptive = getattr(motion, 'mzi_speed_adaptive', False)
    rapid = getattr(motion, 'mzi_speed_300', False)
    vertical = adaptive and stage in ADAPTIVE_VERTICAL
    if vertical:
        validate_vertical(stage, start, goal, motion, m.get('vertical_request_m_s', 0.), m['acceleration_m_s2'])
        if (not 0 < m['speed_m_s'] <= min(.040, m['vertical_request_m_s'])
                or not 0 < m['joint_limit_rad_s'] <= np.deg2rad(10.)
                or (feedback_fk is not None and carrying != (stage != 'grasp_clearance'))):
            raise ArmError('INVALID_ADAPTIVE_VERTICAL', stage)
    if adaptive and stage == 'grasp_approach':
        if (abs(start[2,3]-goal[2,3]-.040) > motion.position_tolerance_m
                or np.linalg.norm(start[:2,3]-goal[:2,3]) > motion.position_tolerance_m
                or rotation_error(start,goal) > motion.rotation_tolerance_rad
                or m['acceleration_m_s2'] > .020 or carrying):
            raise ArmError('INVALID_ADAPTIVE_APPROACH', stage)
    if adaptive and stage in ('grasp_approach', 'trial_lift', 'trial_lift_motion', 'release_height'):
        approach, contact = (.040,.020) if rapid else (.010,.005)
        if m['speed_m_s'] > (approach if stage == 'grasp_approach' else contact):
            raise ArmError('SPEED_LIMIT', stage)
    if motion.mzi_speed_200:
        if not timed_model:
            raise ArmError('NATIVE_LINEAR_PROFILE', '200/80 要求已匹配的 MoveL 预测模型')
        if m['speed_m_s'] > .040:
            if (stage not in ('observation','observation_move','park','pregrasp_transfer',
                              'pregrasp_rotation','transfer')
                    or not motion.at_transit_height(start,goal) or m['speed_m_s'] > motion.speed_m_s
                    or m['joint_limit_rad_s'] > motion.max_joint_speed_rad_s
                    or (not wrist and np.linalg.norm(start[:2,3]-goal[:2,3]) <= .001)
                    or (carrying and stage != 'transfer')):
                raise ArmError('SPEED_LIMIT',stage)
            if not wrist and m['acceleration_m_s2'] > (.060 if carrying or stage=='transfer' else .150):
                raise ArmError('ACCELERATION_LIMIT',stage)
        elif m['joint_limit_rad_s'] > np.deg2rad(10.):
            raise ArmError('SPEED_LIMIT',stage)
    if motion.mzi_speed_100 and m['speed_m_s'] > .040:
        if (stage not in ('observation','observation_move','park','pregrasp_transfer',
                          'pregrasp_rotation','transfer')
                or not motion.at_transit_height(start,goal)
                or m['speed_m_s'] > .100 or m['joint_limit_rad_s'] > np.deg2rad(50.)
                or (not wrist and np.linalg.norm(start[:2,3]-goal[:2,3]) <= .001)):
            raise ArmError('SPEED_LIMIT',stage)
        if not wrist and m['acceleration_m_s2'] > .030:
            raise ArmError('ACCELERATION_LIMIT',stage)
    fast_empty = (motion.native_fast_empty and not wrist and m['speed_m_s'] > .040
                  and m['acceleration_m_s2'] > .030)
    if fast_empty and (carrying or stage not in ('observation','observation_move','park','pregrasp_transfer')
            or m['acceleration_m_s2']>.090 or m['speed_m_s']!=.160
            or not motion.at_transit_height(start,goal)
            or np.linalg.norm(start[:2,3]-goal[:2,3])<=.001):
        raise ArmError('ACCELERATION_LIMIT',stage)
    high = (stage in ('observation','observation_move','park','entry')
            and motion.at_transit_height(start,goal)
            and np.linalg.norm(start[:2,3]-goal[:2,3]) > .001)
    if wrist and (carrying or not motion.at_transit_height(start,goal)):
        raise ArmError('INVALID_NATIVE_WRIST')
    if (timed_model and (motion.mzi_speed_100 or motion.mzi_speed_200) and not carrying
            and stage == 'pregrasp_transfer' and motion.at_transit_height(start, goal)
            and np.linalg.norm(start[:2,3]-goal[:2,3]) > .001):
        for candidate in staging_candidates(model, source):
            if feedback_fk is not None:
                candidate = model.refine(candidate, goal, feedback_fk)
                model._check_joints(candidate)
                if np.max(abs(candidate - source.q_rad[0])) > np.deg2rad(50.):
                    continue
            sweep = _joint_reference(model, source, candidate, motion, wrist=False)
            if sweep is not None:
                sweep.line.metrics['posture_j1_delta_deg'] = float(np.degrees(candidate[0]-source.q_end[0]))
                return sweep
    if not carrying and (high or wrist):
        q1 = source.q_end
        if wrist:
            if (np.max(abs(q1[:6]-source.q_rad[0,:6])) > 1.e-7 or
                    (wrist_goal is not None and np.max(abs(q1-wrist_goal)) > 1.e-6)):
                raise ArmError('INVALID_NATIVE_WRIST')
        elif feedback_fk is not None:
            q1 = model.refine(q1,goal,feedback_fk)
        cmd = _joint_reference(model,source,q1,motion,wrist=wrist)
        if cmd is not None:
            if is_photo(goal) and not wrist:
                # After refinement, the controller FK is authoritative. The
                # local registration at q0 need not be exact at the far end.
                require_photo(feedback_fk(q1) if feedback_fk is not None else cmd.line.tcp_m[-1],q1)
            return cmd
        if high and is_photo(goal):
            # MoveL does not select the final seven-axis photo posture.
            raise ArmError('NATIVE_PHOTO_SWEEP_REJECTED')
    if length < 1.e-7:
        if rotation_error(start,goal) < 1.e-6:
            return None
        # A turn with zero translation has no meaningful mm/s path length.
        # Use the native rotation speed convention and retain Cartesian IK.
        length = rotation_error(start,goal)/np.pi
    # Numerical derivatives on an approximately uniform spatial grid, not on
    # time samples clustered at rest. Include simultaneous tool rotation.
    xyz = source.reference_m[:,:3,3]
    u = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))]
    if u[-1] < 1.e-7:
        r = start[:3,:3].T @ source.reference_m[:,:3,:3]
        u = Rotation.from_matrix(r).magnitude()
    if u[-1] <= 0.:
        raise ArmError('INVALID_NATIVE_PATH')
    count = max(8,ceil(length/.005))
    grid = np.linspace(0.,u[-1],count+1)
    q = np.column_stack([np.interp(grid,u,axis) for axis in source.q_rad.T])
    slope = abs(np.diff(q,axis=0)).max()*count/length
    curvature = abs(np.diff(q,n=2,axis=0)).max()*(count/length)**2
    v,a,duration = _rates(length,m['speed_m_s'],m['acceleration_m_s2'],slope,curvature,
                          m['joint_limit_rad_s'],motion.joint_acceleration_rad_s2)
    line = SimTrajectory(source.t_s,source.q_rad,source.tcp_m,source.reference_m,
                         source.alignment,dict(m,native='MoveL'))
    if timed_model and np.linalg.norm(goal[:3,3]-start[:3,3])>=1.e-7:
        line,v,a = native_linear.bounded(model,source,motion,v,a)
        duration = length/v+v/a
        # On long coupled turns (notably ID05), increasing acceleration can
        # lower the achievable cruise velocity after the curvature check.
        # Compare the former 100/50 request before preview, at the same
        # measured start. Firmware null motion depends on the chosen time.
        if (rapid and high and not carrying and duration > 4.):
            # A high return line can require a large wrist turn. Predict the
            # full seven-axis branch for each ramp, at the same measured pose.
            # Keep the original candidate when no shorter ramp is available.
            options = [(duration, line, v, a)]
            for cap, acc in ((.060,.060), (.100,.150), (.300,.150), (.300,.030)):
                if acc > m['acceleration_m_s2']:
                    continue
                peak = min(cap, m['speed_m_s'], sqrt(length*acc))
                trial, sv, sa = native_linear.bounded(model,source,motion,peak,acc)
                options.append((length/sv+sv/sa, trial, sv, sa))
            duration, line, v, a = min(options,key=lambda item:item[0])
            line.metrics['empty_return_options_s'] = [float(o[0]) for o in options]
        if (motion.mzi_speed_200 and stage=='transfer' and duration>10.
                and m['speed_m_s']>.100 and m['acceleration_m_s2']>.030):
            from .sim_batch import plan_stroke
            old = plan_stroke(model,source.q_rad[0],start,goal,motion,.100,.030)
            old.metrics['joint_limit_rad_s'] = min(m['joint_limit_rad_s'],np.deg2rad(50.))
            alternate = compile_native(model,old,motion,stage,carrying=carrying,timed_model=True)
            if alternate is not None and alternate.kind=='MoveL' and alternate.duration < duration:
                alternate.line.metrics['original_ideal_s'] = duration
                return alternate
    elif fast_empty and (v<m['speed_m_s'] or a<m['acceleration_m_s2']):
        line = _retime_linear(model,source,motion,v,a)
    cmd = NativeCommand('MoveL',v,a,line,duration)
    if vertical:
        return _adaptive_vertical(model,source,motion,cmd,length,m['vertical_request_m_s'])
    return cmd


def verify_native(traces, scan, problem, flows, canceled=lambda: False, *, sdk=None):
    """Transform the nominal IK solution, then screen what will actually be requested."""
    model = SimJointPlanner()
    native, rows = [], []
    # A changed MoveL endpoint posture also changes the next lift, lower
    # or return. Never splice it onto a chain with the former elbow.
    timed = sdk is None or tuple(sdk.version_number)==native_linear.FIRMWARE
    for i,stage,line in traces:
        if canceled():
            raise ArmError('JOB_CANCELED')
        motion = flows[i].config.motion
        try:
            if native and timed:
                from .sim_batch import plan_stroke
                previous=native[-1][2]
                line=plan_stroke(model,previous.q_end,previous.tcp_m[-1],line.reference_m[-1],
                                 motion,line.metrics.get('vertical_request_m_s',line.metrics['speed_m_s']),
                                 line.metrics['acceleration_m_s2'],stage=stage,
                                 wrist=stage=='pregrasp_rotation')
            cmd = compile_native(model,line,motion,stage,timed_model=timed)
        except SimPlanError as exc:
            raise ArmError('NATIVE_LINEAR_PROFILE',f'ID{i} {stage}: {exc}') from exc
        if cmd is None:
            continue
        if (motion.mzi_speed_100 or motion.mzi_speed_200) and cmd.kind=='MoveL':
            # Execution checks two independent envelopes. Reject a low elbow
            # while an alternative is still available, before any pick. The
            # nominal geometric line approximates the SDK's PHOTO_Q seeds.
            # Both checks are repeated on live feedback at dispatch.
            for source_name,forecast in (('geometric',line),('timed',cmd.line)):
                for name,center,half in _link_boxes(model,forecast.q_rad,forecast.tcp_m):
                    bottom=float(np.min(center[:,2]-half[:,2]))
                    if bottom < 250.:
                        raise ArmError('NATIVE_CLEARANCE',
                                       f'ID{i} {stage} {source_name} {name} Z={bottom:.2f} mm < 250 mm')
        if sdk is not None:
            _check_rates(sdk,cmd)
        rows.append(dict(marker=i,stage=stage,**cmd.record()))
        native.append((i,stage,cmd.line))
    clearance = screen_clearance(((i,s,t.tcp_m,t.q_rad) for i,s,t in native),scan,problem,planner=model)
    if not clearance['passed']:
        raise ArmError('NATIVE_CLEARANCE',str(clearance['violations'][:2]))
    return dict(passed=True,clearance=clearance,commands=rows,command_count=len(rows),
                ideal_motion_s=sum(r['ideal_s'] for r in rows)), native


def _check_rates(sdk,cmd):
    from .sim_dispatch import checked_rate
    prefix = 'joint' if cmd.kind=='MoveJ' else 'tcp'
    _,_,kw = cmd.sdk()
    return tuple(checked_rate(name,kw[key],getattr(sdk,name,None)) for key,name in
                 [('speed',prefix+'_speed_limit'),('mvacc',prefix+'_acc_limit')])


def _can_reduce_preview(cmd,stage,start,goal,motion):
    """Only screened empty transfers at transit height can change rates."""
    if not motion.at_transit_height(start,goal):
        return False
    if cmd.kind=='MoveJ':
        return stage in ('entry','observation_move','park','pregrasp_rotation')
    return (stage=='pregrasp_transfer' and abs(start[2,3]-goal[2,3]) < 1.e-6
            and rotation_error(start,goal) < 1.e-6
            and np.linalg.norm(start[:2,3]-goal[:2,3]) > .001)


def _reduced_preview(model,source,cmd,motion,wrist):
    """Preserve the screened endpoint and path. Rebuild the 100 Hz time base."""
    if cmd.kind=='MoveJ':
        slow = _joint_reference(model,source,cmd.line.q_end,motion,wrist=wrist,rate_scale=.5)
    else:
        start,goal = source.reference_m[[0,-1]]
        v,a = .5*cmd.speed,.5*cmd.acceleration
        if cmd.line.metrics.get('control')==native_linear.PROFILE:
            line,v,a=native_linear.bounded(model,source,motion,v,a)
        else:
            line = _retime_linear(model,source,motion,v,a)
        length = float(np.linalg.norm(goal[:3,3]-start[:3,3]))
        slow = NativeCommand('MoveL',v,a,line,length/v+v/a)
    if slow is None:
        raise ArmError('NATIVE_RATE_CHANGED')
    method,args,params = cmd.sdk()
    # The motion type, target (including any refined joints) and all flags
    # must survive retiming unchanged. No alternative IK or approximate move.
    params.update(speed=params['speed']*.5,mvacc=params['mvacc']*.5)
    if slow.sdk() != (method,args,params):
        raise ArmError('NATIVE_RETIME_MISMATCH')
    return slow


def _verified_linear(arm,model,cmd,tcp,guard):
    """Freeze a new curve from independently verified IK/FK BEFORE issuing a MoveL."""
    native_linear.require_default_ik(arm)
    seeds=native_linear.sample_by_distance(cmd.line,tcp)
    model._check_joints(seeds)
    curve=[seeds[0]]
    last=arm.clock()
    for seed,pose in zip(seeds[1:],tcp[1:]):
        arm._check_chain_cancel()
        if arm.clock()-last>.1:
            guard()
            last=arm.clock()
        arm._joint_limits(seed)
        q=arm._seeded_ik(sdk_pose(pose),seed)
        q=arm._continuous_ik_angles(curve[-1],q)
        confirmed = arm._verify_ik_pose(q,pose)
        require_model_agreement(model,q,confirmed,f'MoveL verified sample {len(curve)}')
        if np.max(abs(q-seed))>.03 or np.max(abs(q-curve[-1]))>IK_STEP_RAD:
            raise ArmError('NATIVE_BRANCH_DEVIATION','SDK 逆解与时域预测不一致，未下发')
        curve.append(q)
    curve=np.stack(curve)
    model._check_joints(curve)
    for joints,poses in ((curve,tcp),(cmd.line.q_rad,cmd.line.tcp_m)):
        for name,center,half in _link_boxes(model,joints,poses):
            if np.min(center[:,2]-half[:,2])<250.:
                raise ArmError('NATIVE_LINK_CLEARANCE',name)
    guard()
    return curve


def _near_curve(actual,poses):
    # Compare the TCP to the synchronised MoveJ curve, not a Cartesian chord.
    # The dense reference is at 100 Hz (<=1.6 mm and <=0.45 deg per tick).
    d = np.linalg.norm(poses[:,:3,3]-actual[:3,3],axis=1)
    close = poses[d <= .003,:3,:3]
    if (not len(close) or
            Rotation.from_matrix(actual[:3,:3].T @ close).magnitude().min() > np.deg2rad(1.)):
        raise ArmError('UNEXPECTED_PATH_DEVIATION','MoveJ 实测 TCP 偏离关节插值曲线')


def execute(arm, model, source, trace, *, guard, feedback, empty_check, monitor,
            path_monitor, deadline, wrist_goal, verified_path):
    """Check one complete command at rest, then issue at most once.

    Called only inside the supervised dispatch guard. Failure propagates to the
    existing stop handler. No clearing, replay after write, or implicit resume.
    """
    motion = arm.config.motion
    start,goal = source.reference_m[[0,-1]]
    q0 = source.q_rad[0]
    wrist = wrist_goal is not None
    stage = 'pregrasp_rotation' if wrist else trace.phase
    if (not trace.native or not motion.mzi_unified
            or (stage=='pregrasp_rotation' and not wrist)):
        raise ArmError('INVALID_NATIVE_DISPATCH')
    was_carrying = arm.carrying
    cmd = compile_native(model,source,motion,stage,carrying=was_carrying,
                         feedback_fk=feedback,wrist_goal=wrist_goal,
                         timed_model=tuple(arm.sdk.version_number)==native_linear.FIRMWARE)
    if stage=='entry' and getattr(trace,'entry_movej_only',False) and (cmd is None or cmd.kind!='MoveJ'):
        raise ArmError('PHOTO_ROUTE_REJECTED')
    if cmd is None:
        guard()
        arm._check_start(start,q0)
        return arm.wait_until_motion_complete(deadline,pose=goal,joints=q0,monitor=monitor,
                                              path_monitor=path_monitor)
    joint = cmd.kind=='MoveJ'
    q1 = cmd.line.q_end
    if joint:
        if arm.carrying:
            raise ArmError('INVALID_NATIVE_DISPATCH')
        # Validate sampled FK against the controller as well as the local XML.
        # Never dispatch samples. Progress is measured independently of time.
        span = np.max(abs(q1-q0))
        length = np.linalg.norm(np.diff(cmd.line.tcp_m[:,:3,3],axis=0),axis=1).sum()
        n = max(2,ceil(span/motion.path_step_rad),ceil(length/motion.path_step_m))
        measured_fk = []
        for q in np.linspace(q0,q1,n+1):
            actual = feedback(q)
            require_model_agreement(model,q,actual,f'{stage} MoveJ sample {len(measured_fk)}')
            arm._joint_limits(q)
            arm.check_workspace(actual)
            if wrist:
                path_monitor(actual)
            else:
                nominal = source.alignment @ model.fk(q)
                if (np.linalg.norm(nominal[:3,3]-actual[:3,3]) > .005 or
                        rotation_error(nominal,actual) > np.deg2rad(1.)):
                    raise ArmError('NATIVE_FK_MISMATCH')
                measured_fk.append(actual)
                if not .399-1.e-8 <= actual[2,3] <= .435 or actual[2,2] > -np.cos(np.deg2rad(5.)):
                    raise ArmError('NATIVE_SWEEP_OUTSIDE_CORRIDOR')
        if (np.linalg.norm(actual[:3,3]-goal[:3,3]) > motion.position_tolerance_m or
                rotation_error(actual,goal) > motion.rotation_tolerance_rad):
            raise ArmError('NATIVE_ENDPOINT_MISMATCH')
        if not wrist:
            # Follow the calibrated FK curve at runtime. Comparing a locally
            # registered XML pose to live FK can falsely reject a good return.
            samples = np.asarray(measured_fk)
            fraction = np.linspace(0.,1.,n+1)
            dense = np.linspace(0.,1.,10*n+1)
            swept = np.repeat(np.eye(4)[None],len(dense),axis=0)
            swept[:,:3,3] = np.column_stack([np.interp(dense,fraction,x) for x in samples[:,:3,3].T])
            swept[:,:3,:3] = Slerp(fraction, Rotation.from_matrix(samples[:,:3,:3]))(dense).as_matrix()
    else:
        # The firmware chooses the redundant axis on MoveL. Compare against
        # the *current* seeded SDK sweep, never the batch's nominal elbow.
        if not verified_path or len(verified_path)<2:
            raise ArmError('NATIVE_MISSING_IK')
        curve = np.stack([q for q,p in verified_path])
        tcp = np.stack([p for q,p in verified_path])
        model._check_joints(curve)
        if (not np.allclose(curve[0],q0,rtol=0,atol=1.e-8) or
                np.max(abs(np.diff(curve,axis=0)))>IK_STEP_RAD or
                not np.allclose(tcp[-1],goal,rtol=0,atol=1.e-7)):
            raise ArmError('NATIVE_BRANCH_DEVIATION')
        for name,center,half in _link_boxes(model,curve,tcp):
            if np.min(center[:,2]-half[:,2]) < 250.:
                raise ArmError('NATIVE_LINK_CLEARANCE',name)
        if cmd.line.metrics.get('control')==native_linear.PROFILE:
            curve=_verified_linear(arm,model,cmd,tcp,guard)
    # MoveL was already sampled through live IK / FK in XArm.move_pose.
    limits = _check_rates(arm.sdk,cmd)
    can_reduce = not was_carrying and _can_reduce_preview(cmd,stage,start,goal,motion)

    held_mm = arm.check_held() if was_carrying else None
    def check_stationary(recheck):
        guard()
        arm._check_start(start,q0)
        if (not arm.initialized or arm.carrying != was_carrying or arm._gripper_command_pending
                or arm._at_contact or (recheck and np.max(abs(arm.read_joint_angles()-q0)) > .001)):
            raise ArmError('START_POSE_CHANGED')
        empty_check()
        if recheck:
            # Confirm the stationary rich report as well as the active query.
            # The entry connection has no gripper command permission.
            state = arm.state(ready=True)
            report = arm.report or {}
            speeds = np.asarray(getattr(arm.sdk,'realtime_joint_speeds',()),dtype=float)
            if (state!=2 or arm.report_time is None or report.get('state')!=2
                    or report.get('cmdnum')!=0 or report.get('error_code')!=0 or report.get('warn_code')!=0
                    or speeds.shape!=(7,) or not np.isfinite(speeds).all()
                    or np.max(abs(speeds))>motion.settle_speed_rad_s):
                raise ArmError('NATIVE_RECHECK_NOT_STATIONARY')
            if was_carrying and (not arm.gripper_initialized or not np.isfinite(held_mm)
                    or not abs(arm.check_held()-held_mm)<=arm.config.gripper.tolerance_mm):
                raise ArmError('GRIPPER_OPENING_CHANGED')
        if limits != _check_rates(arm.sdk,cmd):
            raise ArmError('NATIVE_RATE_CHANGED')
        if cmd.line.metrics.get('control')==native_linear.PROFILE:
            native_linear.require_default_ik(arm)

    # Only a type-1 preview can be repeated. Keep the write below this loop.
    # The second call is identical. Preserve the former high, empty fallback
    # only if both checks explicitly returned the SDK 1 / preview 24 pair.
    original = cmd.sdk()
    for attempt in range(1,4):
        scale = .5 if attempt==3 else 1.
        if attempt==3:
            cmd = _reduced_preview(model,source,cmd,motion,wrist)
            if cmd.line.metrics.get('control')==native_linear.PROFILE:
                check_stationary(True)
                curve=_verified_linear(arm,model,cmd,tcp,guard)
        check_stationary(attempt>1)
        method,args,params = cmd.sdk()
        if attempt==2 and (method,args,params)!=original:
            raise ArmError('NATIVE_RECHECK_CHANGED')
        if attempt>1:
            arm._event('native_preview_same_rate_retry' if attempt==2 else 'native_preview_speed_retry',
                       attempt=attempt,only_check_type=1,speed_scale=scale,stage_name=stage,
                       command=cmd.record(),carrying=was_carrying,held_mm=held_mm)
        previous = getattr(arm.sdk,'only_check_result',None)
        try:
            arm._call(method,*args,only_check_type=1,**params)
        except ArmError as exc:
            code = getattr(arm.sdk,'only_check_result',None)
            arm._event('native_preview_rejected',stage_name=stage,method=method,check_result=code,
                       error=str(exc),command=cmd.record(),firmware=list(arm.sdk.version_number),
                       only_check_type=1,start_tcp_mm_rad=sdk_pose(start),start_q_rad=q0.tolist(),
                       rate_bounds=limits,attempt=attempt)
            fresh = (type(previous) is not bool and isinstance(previous,(int,np.integer))
                     and previous==(0 if attempt==1 else 24))
            if (fresh and exc.code=='SDK_ERROR' and exc.vendor_method==method and exc.vendor_code==1
                    and isinstance(code,(int,np.integer)) and code==24
                    and (attempt==1 or (attempt==2 and can_reduce and not arm.carrying))):
                continue
            exc.args = (f'{exc}, {stage} {cmd.kind}, only_check_result={code}',)
            raise
        check = getattr(arm.sdk,'only_check_result',None)
        if type(check) is bool or not isinstance(check,(int,np.integer)) or check != 0:
            raise ArmError('NATIVE_PREVIEW_REJECTED',f'{stage} {cmd.kind}, result={check}')
        if cmd.sdk()!=(method,args,params):
            raise ArmError('NATIVE_RECHECK_CHANGED')
        break
    else:
        raise ArmError('NATIVE_PREVIEW_REJECTED',stage)
    timeout = max(motion.timeout_s, 2.*max(cmd.duration,cmd.line.t_s[-1])+10.)
    if not joint:
        timeout = supervised_cartesian_timeout(np.linalg.norm(goal[:3,3]-start[:3,3]),
                                               cmd.speed,rotation_error(start,goal),minimum_s=timeout)
    check_stationary(attempt>1)
    if not joint:
        # Only report the accepted curve. A slower fallback changes the time
        # spent in null motion even if the Cartesian endpoint is identical.
        q1 = cmd.line.q_end
        arm._event('native_linear_branch',stage_name=stage,attempt=attempt,
                   speed_m_s=cmd.speed,acceleration_m_s2=cmd.acceleration,
                   model_gap_deg=float(np.degrees(abs(curve[-1]-q1).max())),
                   sdk_end_rad=curve[-1].tolist(),samples=len(curve),
                   predictor=cmd.line.metrics.get('control'))
    trace.begin_native(cmd,scale,verified=None if joint else (curve,tcp))
    arm._event('native_motion',stage_name=stage,command=cmd.record(),timeout_s=timeout,
               firmware=list(arm.sdk.version_number),only_check_type=1,check_result=0,
               start_tcp_mm_rad=sdk_pose(start),start_q_rad=q0.tolist(),rate_bounds=limits,attempt=attempt)
    if attempt>1:
        check_stationary(True)
    else:
        guard()
    arm._before_motion(deadline)
    trace.push('request',index=0)
    arm._write(method,*args,**params)
    trace.push('ack',index=0)
    advanced_at, best = arm.clock(), -np.inf
    chord = q1-q0

    def watch():
        trace.guard()
        arm._check_chain_cancel()
        monitor()
        q = arm.read_joint_angles()
        if joint:
            u = np.clip(float((q-q0)@chord)/max(1.e-16,float(chord@chord)),0.,1.)
            if np.max(abs(q-q0-u*chord)) > motion.joint_tolerance_rad:
                raise ArmError('NATIVE_JOINT_DEVIATION')
            progress = u*span
            advance(progress,.00025)
        else:
            gaps=np.max(abs(curve-q),axis=1)
            nearest=int(np.argmin(gaps))
            if gaps[nearest]>IK_STEP_RAD:
                arm._event('native_branch_rejected',stage_name=stage,actual_q_rad=q.tolist(),
                           nearest_index=nearest,nearest_q_rad=curve[nearest].tolist(),
                           max_error_rad=float(gaps[nearest]),limit_rad=IK_STEP_RAD)
                raise ArmError('NATIVE_BRANCH_DEVIATION',f'{stage} max gap {gaps[nearest]:.5f} rad')

    def advance(progress,epsilon):
        nonlocal best, advanced_at
        if progress > best+epsilon:
            advanced_at,best = arm.clock(),progress
        elif arm.clock()-advanced_at > 3.:
            raise ArmError('NATIVE_MOTION_STALLED',stage)

    def watch_tcp(pose):
        if joint and not wrist:
            _near_curve(pose,swept)
            if not .399-1.e-8 <= pose[2,3] <= .435 or pose[2,2] > -np.cos(np.deg2rad(5.)):
                raise ArmError('NATIVE_SWEEP_OUTSIDE_CORRIDOR')
        else:
            path_monitor(pose)
            if not joint:
                advance(-np.linalg.norm(pose[:3,3]-goal[:3,3])-.1*rotation_error(pose,goal),.000025)
    result = arm.wait_until_motion_complete(deadline,pose=goal,joints=q1 if joint else None,
                                             monitor=watch,path_monitor=watch_tcp,timeout=timeout)
    arm.check_workspace(result[0])
    trace.guard()
    trace.push('settled',actual_q=arm.read_joint_angles().tolist())
    arm.last_cartesian_prediction = q1.copy() if joint else curve[-1].copy()
    return result
