"""Time scaling shared by supervised USB Mode 0 jobs and offline replay.

Never change the geometric endpoints, the joint branch or configured limits.
A short stroke that cannot benefit keeps its original quintic reference.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from .sim_joint import SimTrajectory, _phase, _reference


def cruise(u, fraction):
    """C2 progress with cubic velocity ramps, stationary endpoints and constant cruise."""
    if not 0 < fraction <= .5:
        raise ValueError('Invalid ramp fraction')
    left = np.minimum(u, 1.-u)
    x = np.minimum(left/fraction, 1.)
    peak = 1./(1.-fraction)
    progress = peak*(fraction*(x**3-.5*x**4) + np.maximum(left-fraction, 0.))
    velocity = peak*x*x*(3.-2*x)
    acceleration = peak*6*x*(1.-x)/fraction
    return np.where(u <= .5, progress, 1.-progress), velocity, np.where(u <= .5, acceleration, -acceleration)


def compare_ramps(planner, line, motion):
    """Retain original endpoint poses and joint branch, search only time laws."""
    m = line.metrics
    speed, acc = m['speed_m_s'], m['acceleration_m_s2']
    joint_speed = min(motion.max_joint_speed_rad_s, m.get('joint_limit_rad_s', motion.max_joint_speed_rad_s))
    joint_acc = motion.joint_acceleration_rad_s2
    base = line.reference_m[0]
    end = line.reference_m[-1]
    delta = end[:3,3] - base[:3,3]
    turn = Rotation.from_matrix(base[:3,:3].T @ end[:3,:3]).as_rotvec()
    length, angle = np.linalg.norm(delta), np.linalg.norm(turn)
    # Parameterize the original solved q path by geometric progress, not time.
    nodes = _phase(line.t_s / line.t_s[-1])[0]
    selected = np.flatnonzero((nodes > 1.e-6) & (nodes < 1.-1.e-6))
    if len(selected) < 4:
        return line
    index = np.r_[0, selected, len(nodes)-1]
    curve = CubicSpline(nodes[index], line.q_rad[index], axis=0)
    best = line
    for fraction in (.06, .10, .16, .24, .34, .45):
        vmax = 1./(1.-fraction)
        amax = 1.5*vmax/fraction
        duration = max(.08, vmax*length/speed, np.sqrt(amax*length/acc),
                       vmax*angle/joint_speed, np.sqrt(amax*angle/joint_acc))
        for _ in range(5):
            n = int(np.ceil(duration * 100))
            duration = n/100.
            if duration >= best.t_s[-1]:
                break
            t = np.linspace(0., duration, n+1)
            s,v,a = cruise(t/duration, fraction)
            q = curve(s)
            q[[0,-1]] = line.q_rad[[0,-1]]
            planner._check_joints(q)
            tcp = line.alignment @ planner._fk_rows(q)
            dq = curve(s,1)
            jp = float(abs(dq*v[:,None]).max()/duration)
            ja = float(abs(curve(s,2)*v[:,None]**2 + dq*a[:,None]).max()/duration**2)
            velocity = np.diff(tcp[:,:3,3],axis=0)*100.
            lp = float(np.linalg.norm(velocity,axis=1).max())
            la = float(np.linalg.norm(np.diff(velocity,axis=0)*100.,axis=1).max())
            ratio = max(lp/speed, np.sqrt(la/acc), jp/joint_speed, np.sqrt(ja/joint_acc))
            if ratio > .999:
                duration *= ratio*1.003
                continue
            ref = _reference(base, delta, turn, s)
            dx = float(np.max(np.linalg.norm(tcp[:,:3,3]-ref[:,:3,3],axis=1))*1000.)
            dr = float(np.degrees(Rotation.from_matrix(tcp[:,:3,:3] @ ref[:,:3,:3].transpose(0,2,1)).magnitude().max()))
            if dx>.10 or dr>.05 or tcp[:,2,3].min()<=0:
                break
            metrics = dict(m, duration_s=duration, samples=n+1, ramp_fraction=fraction,
                           peak_linear_speed_m_s=lp, peak_linear_acc_m_s2=la,
                           peak_joint_speed_rad_s=jp, peak_joint_acc_rad_s2=ja,
                           peak_joint_step_deg=float(np.degrees(abs(np.diff(q,axis=0)).max())),
                           min_joint_margin_deg=float(np.degrees(np.minimum(q-planner.low,planner.high-q).min())),
                           max_position_error_mm=dx, max_orientation_error_deg=dr)
            best = SimTrajectory(t,q,tcp,ref,line.alignment,metrics)
            break
    return best
