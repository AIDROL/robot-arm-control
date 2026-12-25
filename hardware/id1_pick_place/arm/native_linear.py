"""Empirical xArm7 MoveL predictor for the 2.8.101 bench with default IK weights.

The only physical target is still the tool pose. This module proposes a fixed
joint reference before the write. Neither the Jacobian nor measured feedback
can update that reference during motion. See diagnostics/branch-1804.
"""
from math import ceil,sqrt

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from .geometry import ArmError
from .sim_joint import SimJointPlanner, SimPlanError, SimTrajectory, _reference


FIRMWARE = (2,8,101)
GAIN = .25  # 1/s, fitted to earlier measured xArm 7 feedback, not a firmware specification.
PROFILE = 'xarm7_movel_28101_zero_equal_v1'


def require_default_ik(arm):
    try:
        data = np.asarray(arm._call('get_xarm7_ik_redundancy'))
    except (TypeError,ValueError) as exc:
        raise ArmError('NATIVE_REDUNDANCY_CONFIG','无效的冗余参数') from exc
    if (tuple(arm.sdk.version_number)!=FIRMWARE or data.shape!=(2,7) or data.dtype.kind not in 'fiu'
            or not np.array_equal(data,[[0.]*7,[1.]*7])):
        raise ArmError('NATIVE_REDUNDANCY_CONFIG','MoveL 预测要求 2.8.101、参考角全零、权重全 1')


def check_profile(arm):
    """Check the firmware-specific contract before even the empty photo sweep."""
    if tuple(arm.sdk.version_number)==FIRMWARE:
        require_default_ik(arm)


def estimate(model, start, q0, goal, speed, acc, *, speed_limit=.200):
    """Rest-to-rest line, exact orientation interpolation, time-weighted null motion."""
    delta = goal[:3,3]-start[:3,3]
    turn = Rotation.from_matrix(start[:3,:3].T@goal[:3,:3]).as_rotvec()
    length = np.linalg.norm(delta)
    if not (length>=1.e-7 and 0.<speed<=speed_limit<=.300 and 0.<acc<=.150):
        raise ArmError('NATIVE_LINEAR_PROFILE')
    v = min(speed,sqrt(length*acc))
    ramp = v/acc
    duration = length/v+ramp
    count = max(8,ceil(duration/.05),ceil(length/.004),ceil(np.linalg.norm(turn)/.020))
    if count>4000:
        raise ArmError('NATIVE_LINEAR_PROFILE')
    t = np.linspace(0.,duration,count+1)
    def fraction(times):
        s = np.where(times<ramp,.5*acc*times**2,
                     np.where(times>duration-ramp,length-.5*acc*(duration-times)**2,
                              v*(times-.5*ramp)))
        return np.clip(s/length,0.,1.)
    align = start@np.linalg.inv(model.fk(q0))
    # Firmware's measured null motion follows the stock geometry. Preserve
    # that reference independently, then project each knot onto calibrated FK.
    # Feeding a projected knot back into the predictor changes the branch.
    stock = SimJointPlanner(calibrated=False)
    stock_alignment = start @ np.linalg.inv(stock.fk(q0))
    reference_knots = _reference(start,delta,turn,fraction(t))
    targets = np.linalg.inv(stock_alignment) @ reference_knots
    qs = np.empty((count+1,7))
    qs[0] = q0
    for k,dt in enumerate(np.diff(t),1):
        before = qs[k-1]
        # ds=0 turns off the planner's separate spatial posture preference.
        primary = stock._solve(before,targets[k],0.,k)
        mid = .5*(before+primary)
        point,_ = stock._forward(mid)
        _,singular,vt = np.linalg.svd(stock._jacobian(point),full_matrices=True)
        if singular[-1]<=1.e-5*singular[0]:
            raise ArmError('NATIVE_LINEAR_RANK',f'knot={k}')
        n = vt[-1]
        # Midpoint integration of n.T @ dq/dt = -gain * n.T @ q.
        shift = n@(before-primary-GAIN*dt*mid)/(1.+.5*GAIN*dt)
        qs[k] = stock._solve(primary+n*shift,targets[k],0.,k)
    local = np.linalg.inv(align) @ reference_knots
    for k in range(1, count+1):
        qs[k] = model._solve(qs[k],local[k],0.,k)
    # Round the comparison grid up to 10 ms. Uniformly distribute the
    # rounding error instead of manufacturing a last-tick deceleration.
    ticks = np.arange(ceil(duration*100.)+1)*.01
    sample = np.linspace(0.,duration,len(ticks))
    spline = CubicSpline(t,qs,axis=0)
    q = spline(sample)
    q[0],q[-1] = q0,qs[-1]
    model._check_joints(q)
    poses = align@model._fk_rows(q)
    reference = _reference(start,delta,turn,fraction(sample))
    reference[0],reference[-1] = start,goal
    if (np.max(np.linalg.norm(poses[:,:3,3]-reference[:,:3,3],axis=1))>.0001 or
            np.max(abs(poses[:,:3,:3]-reference[:,:3,:3]))>.0005):
        raise ArmError('NATIVE_LINEAR_FK')
    dq = np.diff(q,axis=0)*100.
    # Interior prediction only. This does not measure transient braking.
    peak_v = float(max(abs(dq).max(),abs(spline(sample,1)).max()))
    peak_a = float(max(abs(spline(t,2)).max(),abs(np.diff(dq,axis=0)).max(initial=0.)*100.))
    meta = dict(native='MoveL',control=PROFILE,home_rad=[0.]*7,rate_per_s=GAIN,
                duration_s=float(ticks[-1]),samples=len(ticks),speed_m_s=float(speed),
                acceleration_m_s2=float(acc),peak_joint_speed_rad_s=peak_v,
                peak_joint_acc_rad_s2=peak_a,min_joint_margin_deg=float(np.degrees(
                    np.minimum(q-model.low,model.high-q).min())))
    return SimTrajectory(ticks,q,poses,reference,align,meta)


def bounded(model,source,motion,speed,acc):
    """Reintegrate whenever the selected rate changes. Never raise a request."""
    start,goal=source.reference_m[[0,-1]]
    limit=min(motion.max_joint_speed_rad_s,source.metrics['joint_limit_rad_s'])
    limits = {'speed_limit': .300} if getattr(motion,'mzi_speed_300',False) else {}
    for _ in range(6):
        try:
            line=estimate(model,start,source.q_rad[0],goal,speed,acc,**limits)
        except (np.linalg.LinAlgError,SimPlanError) as exc:
            raise ArmError('NATIVE_LINEAR_PROFILE',str(exc)) from exc
        m=line.metrics
        m.update(joint_limit_rad_s=limit)
        ratio=max(m['peak_joint_speed_rad_s']/limit,
                  sqrt(m['peak_joint_acc_rad_s2']/motion.joint_acceleration_rad_s2))
        if np.isfinite(ratio) and ratio<=.97:
            return line,speed,acc
        if not np.isfinite(ratio) or ratio>5:
            break
        reduction=.93/ratio
        speed*=reduction
        acc*=reduction**2
    raise ArmError('NATIVE_LINEAR_RATES','预测七轴速率无可用余量')


def sample_by_distance(line,poses):
    """Use the original SDK geometry samples, including all intermediate checks."""
    start,goal=line.reference_m[[0,-1],:3,3]
    delta=goal-start
    if delta@delta<1.e-14:
        raise ArmError('NATIVE_LINEAR_PROFILE')
    u=(line.reference_m[:,:3,3]-start)@delta
    s=(poses[:,:3,3]-start)@delta
    if (np.any(np.diff(s)<=0.) or np.max(abs(s[[0,-1]]-u[[0,-1]]))>1.e-10
            or np.min(np.diff(u)) < -1.e-12):
        raise ArmError('NATIVE_LINEAR_SAMPLES')
    return np.column_stack([np.interp(s,u,axis) for axis in line.q_rad.T])
