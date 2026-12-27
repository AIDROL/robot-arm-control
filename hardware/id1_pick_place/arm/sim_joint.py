"""Offline xArm7 joint trajectories in Base, metres and radians.

This kinematic MuJoCo model has a rigid +172 mm tool extension and no gripper,
load, cable or table geometry. A start-pose correction is local registration,
not a replacement for calibration. No dynamics, collision or controller
acceptance is inferred. Nothing in this module connects to a device.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from .geometry import ArmError, checked_transform, rotation_error, transform
from .model_gap import POSITION_MM, ROTATION_DEG


MODEL = Path(__file__).resolve().parents[3] / "assets/xarm7_menagerie/xarm7_nohand.xml"
TCP_M = .172
CALIBRATION = Path(__file__).with_name("mzi_fk.json")
CALIBRATION_SHA256 = "28d14c13e39425b06da93c0bf52494075d4fef6c8779ee89955ca01fbb311a9d"


class SimPlanError(RuntimeError):
    def __init__(self, code, **details):
        self.code, self.details = code, details
        super().__init__(f"{code} {details}")


@dataclass(frozen=True)
class SimTrajectory:
    t_s: np.ndarray
    q_rad: np.ndarray
    tcp_m: np.ndarray
    reference_m: np.ndarray
    alignment: np.ndarray
    metrics: dict

    @property
    def q_end(self):
        return self.q_rad[-1].copy()


def _pose(x):
    try:
        return checked_transform(x).copy()
    except ArmError as e:
        raise SimPlanError("INVALID_TRANSFORM") from e


def _joints(values):
    try:
        q = np.asarray(values, dtype=float)
    except (TypeError, ValueError, OverflowError) as e:
        raise SimPlanError("INVALID_JOINTS") from e
    if q.shape != (7,) or not np.isfinite(q).all():
        raise SimPlanError("INVALID_JOINTS")
    return q.copy()


def _reference(start, delta, turn, s):
    out = np.broadcast_to(np.eye(4), (len(s), 4, 4)).copy()
    out[:, :3, :3] = start[:3, :3] @ Rotation.from_rotvec(s[:, None] * turn).as_matrix()
    out[:, :3, 3] = start[:3, 3] + s[:, None] * delta
    return out


def _phase(u):
    # Rest-to-rest quintic, with zero velocity and acceleration at both ends.
    return (u**3 * (10. + u * (-15. + 6. * u)),
            30. * u**2 * (1. - u)**2, 60. * u * (1. - u) * (1. - 2. * u))


class SimJointPlanner:
    """Single-threaded, deterministic kinematics. Never wrap measured joints."""

    def __init__(self, *, calibrated=True):
        m = self.model = mj.MjModel.from_xml_path(str(MODEL))
        self.data = mj.MjData(m)
        self.home = m.key("home").qpos.copy()
        self.low, self.high = m.jnt_range.T.copy()
        # Reserve one degree at each stop, plus the USB bench's J2 floor.
        self._lo = self.low + np.deg2rad(1.)
        self._lo[1] = max(self._lo[1], np.deg2rad(-116.))
        self._hi = self.high - np.deg2rad(1.)
        base = m.body("link_base")
        self._origin = base.pos.copy()
        self._tip = m.body("link7").id
        links = [m.body(f"link{i}").id for i in range(1, 8)]
        site = m.site("attachment_site")
        # Batch FK below is specialized to this serial chain. Fail explicitly
        # if the XML changes instead of silently using incorrect axes.
        if not (m.nq == m.nv == 7 and np.all(m.jnt_type == mj.mjtJoint.mjJNT_HINGE)
                and np.array_equal(m.jnt_bodyid, links)
                and np.array_equal(m.body_parentid[links], [base.id, *links[:-1]])
                and np.allclose(m.jnt_axis, [0, 0, 1]) and not np.any(m.jnt_pos)
                and not np.any(m.qpos0) and np.allclose(base.quat, [1, 0, 0, 0])
                and m.site_bodyid[site.id] == self._tip and not np.any(site.pos)
                and np.allclose(site.quat, [1, 0, 0, 0])):
            raise SimPlanError("UNSUPPORTED_MODEL")
        self._offsets = m.body_pos[links].copy()
        self._rest = Rotation.from_quat(m.body_quat[links][:, [1, 2, 3, 0]]).as_matrix()
        # Use the same static transforms for FK, Jacobians and link envelopes.
        # The fit is local to this USB bench and its 172 mm tool. The XML
        # remains available for historical offline comparisons.
        if calibrated:
            raw = CALIBRATION.read_bytes()
            if hashlib.sha256(raw).hexdigest() != CALIBRATION_SHA256:
                raise SimPlanError("INVALID_KINEMATIC_CALIBRATION")
            fit = json.loads(raw)
            if fit["tcp_m"] != TCP_M:
                raise SimPlanError("CALIBRATION_TOOL_MISMATCH")
            offsets = self._offsets + np.array(fit["offsets_delta_m"])
            rest = self._rest @ Rotation.from_rotvec(fit["local_rotvec_rad"]).as_matrix()
            m.body_pos[links] = offsets
            m.body_quat[links] = Rotation.from_matrix(rest).as_quat()[:, [3, 0, 1, 2]]
            self._offsets = offsets
            self._rest = rest
        self._jac = np.empty((6, 7))

    def _check_joints(self, q):
        if q.ndim not in (1, 2) or q.shape[-1] != 7 or not np.isfinite(q).all():
            raise SimPlanError("INVALID_JOINTS")
        margin = np.minimum(q - self._lo, self._hi - q)
        if margin.min() < -1e-12:
            k, j = divmod(int(margin.argmin()), 7)
            raise SimPlanError("JOINT_MARGIN", sample=k, axis=j + 1,
                               angle_deg=float(np.rad2deg(q.reshape(-1, 7)[k, j])),
                               deficit_deg=float(np.rad2deg(-margin.min())))

    def _forward(self, q):
        d = self.data
        d.qpos[:] = q
        mj.mj_kinematics(self.model, d)
        rot = d.xmat[self._tip].reshape(3, 3)
        return d.xpos[self._tip] + rot[:, 2] * TCP_M, rot

    def fk(self, q_rad):
        """Model Base TCP. Does not use or retain a prior segment's alignment."""
        q = _joints(q_rad)
        point, rot = self._forward(q)
        return transform(rot, point - self._origin)

    def _fk_rows(self, qs):
        """Vectorized replay of the XML's seven local Z hinges for dense samples."""
        n = len(qs)
        rows = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
        pos, rot = rows[:, :3, 3], rows[:, :3, :3]
        hinge = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
        for offset, rest, c, s in zip(self._offsets, self._rest, np.cos(qs.T), np.sin(qs.T)):
            pos += rot @ offset
            hinge[:, 0, 0] = hinge[:, 1, 1] = c
            hinge[:, 1, 0], hinge[:, 0, 1] = s, -s
            rot[:] = (rot @ rest) @ hinge
        pos += TCP_M * rot[:, :, 2]
        return rows

    def _jacobian(self, point):
        mj.mj_comPos(self.model, self.data)
        j = self._jac
        mj.mj_jac(self.model, self.data, j[:3], j[3:], point, self._tip)
        j[3:] *= .25
        return j

    def refine(self, q_seed, target, feedback_fk):
        """Fit a single nearby waypoint against a supplied Base TCP FK function.

        All seven values can change. Callers must exclude the measured start
        and single-axis wrist turns. This fit does not validate the path or
        the spacing between waypoints.
        """
        seed, target = _joints(q_seed), _pose(target)
        self._check_joints(seed)
        if target[2, 3] <= 0:
            raise SimPlanError("WORKSPACE_BOUNDARY")
        q = seed.copy()
        previous = np.inf
        for iteration in range(5):
            # Let any exception from the injected FK source propagate intact.
            actual = _pose(feedback_fk(q.copy()))
            dx = target[:3, 3] - actual[:3, 3]
            dr = Rotation.from_matrix(target[:3, :3] @ actual[:3, :3].T).as_rotvec()
            mm = float(np.linalg.norm(dx) * 1000.)
            deg = float(np.degrees(np.linalg.norm(dr)))
            if mm > 5. or deg > 1. or actual[2, 3] <= 0:
                raise SimPlanError("FK_FEEDBACK_MISMATCH", error_mm=mm, error_deg=deg)
            if mm <= .12 and deg <= .05:
                return q
            residual = np.concatenate((dx, .25 * dr))
            size = np.linalg.norm(residual)
            if size >= previous or iteration == 4:
                raise SimPlanError("FK_NOT_CONVERGED", error_mm=mm, error_deg=deg)
            previous = size
            point, _ = self._forward(q)
            j = self._jacobian(point)
            dq = j.T @ np.linalg.solve(j @ j.T + .005**2 * np.eye(6), residual)
            q += dq / max(1., np.max(np.abs(dq)) / .012)
            peak = float(np.max(np.abs(q - seed)))
            if peak > .03:
                raise SimPlanError("FK_CORRECTION_LIMIT", peak_rad=peak)
            self._check_joints(q)

    def _solve(self, seed, target, ds, index, *, home=None, return_weight=0.):
        # Damped least squares with orientation scaled to a 250 mm lever.
        # Apply the projected bias once per spatial interval, not once per
        # Newton iteration. No redundant drift while the reference is at rest.
        q = seed.copy()
        for it in range(24):
            point, rot = self._forward(q)
            dx = target[:3, 3] - (point - self._origin)
            dr = Rotation.from_matrix(target[:3, :3] @ rot.T).as_rotvec()
            if np.linalg.norm(dx) < 2e-8 and np.linalg.norm(dr) < 1e-7:
                self._check_joints(q)
                if np.max(np.abs(q - seed)) > .12:
                    raise SimPlanError("IK_BRANCH_CHANGE", knot=index)
                return q
            j = self._jacobian(point)
            residual = np.concatenate((dx, .25 * dr))
            if home is not None and it == 0:
                from .shared_servo import command_step
                full = j.copy()
                full[3:] *= 4.
                # Predict in physical Base units, project back onto the exact
                # geometric knot below. No controller I/O or time catch-up.
                q = command_step(full, dx, dr, q, q, home, self.model.jnt_range, ds/.12)
                if return_weight:
                    projector = np.eye(7) - np.linalg.pinv(full, rcond=1.e-6) @ full
                    shift = projector @ (home-q) * return_weight
                    q += shift / max(1., np.max(abs(shift))/.04)
                continue
            bias = np.zeros(7)
            if it == 0:
                # Keep a continuous multi-turn posture while moving away
                # from joint stops. Use the *signed* distances to each stop.
                repel = .08 / (q - self._lo + .08)**2 - .08 / (self._hi - q + .08)**2
                bias = ds * np.clip(.40 * (self.home - q) + repel, -4., 4.)
            gram = j @ j.T + .002**2 * np.eye(6)
            dq = bias + j.T @ np.linalg.solve(gram, residual - j @ bias)
            q += dq / max(1., np.max(np.abs(dq)) / .06)
        raise SimPlanError("IK_NOT_CONVERGED", knot=index, error_mm=float(np.linalg.norm(dx)*1000),
                           error_deg=float(np.degrees(np.linalg.norm(dr))))

    def plan(self, q0, goal, *, mode="cartesian", speed_m_s=.04, linear_acc_m_s2=.03,
             joint_speed_rad_s=.35, joint_acc_rad_s2=.8, dt_s=.02, measured_start=None,
             shared_home=None, photo_return=False):
        """Plan one rest-to-rest segment, preserving q0 and the Base goal.

        measured_start is an optional simultaneous Base TCP reading. The
        left-multiplicative SE(3) correction is fixed for the entire segment.
        For consecutive simulated segments pass the previous q_end and tcp_m[-1].
        The sampling and rate limits describe a kinematic reference only.
        """
        q0 = _joints(q0)
        if shared_home is not None:
            shared_home = _joints(shared_home)
            self._check_joints(shared_home)
        self._check_joints(q0)
        limits = (speed_m_s, linear_acc_m_s2, joint_speed_rad_s, joint_acc_rad_s2, dt_s)
        if (mode not in ("cartesian", "vertical", "wrist")
                or not all(isinstance(x, (int, float, np.number)) and not isinstance(x, bool)
                           and np.isfinite(x) and x > 0 for x in limits) or dt_s > .05):
            raise SimPlanError("INVALID_PLAN_OPTIONS")
        goal = _pose(goal)
        nominal = self.fk(q0)
        start = nominal if measured_start is None else _pose(measured_start)
        gap = float(np.linalg.norm(nominal[:3, 3] - start[:3, 3]) * 1000.)
        angle_gap = float(np.degrees(rotation_error(nominal, start)))
        if gap > POSITION_MM or angle_gap > ROTATION_DEG:
            raise SimPlanError("MODEL_START_MISMATCH", gap_mm=gap, gap_deg=angle_gap)
        align = start @ np.linalg.inv(nominal) if measured_start is not None else np.eye(4)
        delta = goal[:3, 3] - start[:3, 3]
        turn = Rotation.from_matrix(start[:3, :3].T @ goal[:3, :3]).as_rotvec()
        length, angle = float(np.linalg.norm(delta)), float(np.linalg.norm(turn))
        if min(start[2, 3], goal[2, 3]) <= 0 or length > 2.:
            raise SimPlanError("WORKSPACE_BOUNDARY")
        if mode == "vertical":
            if np.linalg.norm(delta[:2]) > 1e-6 or angle > 1e-5:
                raise SimPlanError("NOT_VERTICAL")
            delta[:2], turn[:] = 0., 0.
        pure = length <= 1e-6 and np.linalg.norm(turn[:2]) <= 1e-5
        if mode == "wrist" and not pure:
            raise SimPlanError("NOT_WRIST_ROTATION")
        if pure:
            delta[:], turn[:2] = 0., 0.
            q1 = q0.copy()
            q1[6] += turn[2]
            self._check_joints(q1)
            knots, qs = np.array([0., 1.]), np.array([q0, q1])
        else:
            n = max(8, int(np.ceil(max(length / .005, angle / .025))))
            knots = np.linspace(0., 1., n + 1)
            goals = np.linalg.inv(align) @ _reference(start, delta, turn, knots)
            qs = np.empty((n + 1, 7))
            qs[0] = q0
            for i in range(1, n + 1):
                extra = {} if shared_home is None else dict(home=shared_home,
                    return_weight=(1./(n-i+1) if photo_return else 0.))
                qs[i] = self._solve(qs[i-1], goals[i], max(length, .2 * angle) / n, i, **extra)
        spline = CubicSpline(knots, qs, axis=0)

        # Retiming keeps the entire solved path, including nullspace motion.
        # Check the spline derivatives and the actual forward-kinematic samples.
        duration = max(8 * dt_s, 1.875 * length / speed_m_s,
                       np.sqrt(5.774 * length / linear_acc_m_s2),
                       1.875 * angle / joint_speed_rad_s, np.sqrt(5.774 * angle / joint_acc_rad_s2))
        for _ in range(6):
            if not np.isfinite(duration) or duration > 600. or duration / dt_s > 100000:
                raise SimPlanError("TIMING_BOUNDARY", duration_s=float(duration))
            n = int(np.ceil(duration / dt_s))
            duration = n * dt_s
            t = np.linspace(0., duration, n + 1)
            s, v, a = _phase(t / duration)
            samples = spline(s)
            self._check_joints(samples)
            tcp = align @ self._fk_rows(samples)
            velocity = np.diff(tcp[:, :3, 3], axis=0) / dt_s
            acceleration = np.diff(velocity, axis=0) / dt_s
            linear_peak = float(np.max(np.linalg.norm(velocity, axis=1)))
            acc_peak = float(np.max(np.linalg.norm(acceleration, axis=1)))
            q_s = spline(s, 1)
            joint_peak = float(np.max(np.abs(q_s * v[:, None])) / duration)
            joint_acc = float(np.max(np.abs(spline(s, 2) * v[:, None]**2 + q_s * a[:, None])) / duration**2)
            ratio = max(linear_peak / speed_m_s, np.sqrt(acc_peak / linear_acc_m_s2),
                        joint_peak / joint_speed_rad_s, np.sqrt(joint_acc / joint_acc_rad_s2))
            if ratio <= 1. + 1e-10:
                break
            duration *= ratio * 1.002
        else:
            raise SimPlanError("TIMING_NOT_CONVERGED")
        ref = _reference(start, delta, turn, s)
        ref[-1] = goal
        err_mm = np.linalg.norm(tcp[:, :3, 3] - ref[:, :3, 3], axis=1) * 1000.
        err_deg = np.degrees(Rotation.from_matrix(
            tcp[:, :3, :3] @ ref[:, :3, :3].transpose(0, 2, 1)).magnitude())
        if err_mm.max() > .10 or err_deg.max() > .05 or tcp[:, 2, 3].min() <= 0:
            raise SimPlanError("TRACKING_ERROR", error_mm=float(err_mm.max()), error_deg=float(err_deg.max()))
        margins = np.minimum(samples - self.low, self.high - samples)
        metrics = dict(mode=mode, samples=len(t), duration_s=float(duration), hardware_authorized=False,
                       start_model_gap_mm=gap, start_model_gap_deg=angle_gap,
                       max_position_error_mm=float(err_mm.max()), max_orientation_error_deg=float(err_deg.max()),
                       min_joint_margin_deg=float(np.degrees(margins.min())),
                       peak_joint_step_deg=float(np.degrees(np.abs(np.diff(samples, axis=0)).max())),
                       peak_joint_speed_rad_s=joint_peak, peak_joint_acc_rad_s2=joint_acc,
                       peak_linear_speed_m_s=linear_peak, peak_linear_acc_m_s2=acc_peak)
        return SimTrajectory(t, samples, tcp, ref, align, metrics)
