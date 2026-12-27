"""UFACTORY SDK boundary for xArm7 plus xArm Gripper G2."""
from contextlib import contextmanager
import cProfile
import sys
from threading import Event
from time import monotonic, sleep
from datetime import datetime, timezone
from itertools import chain, groupby
from math import ceil
from typing import NamedTuple

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import ArmError, OBSERVATION_TCP_Z_M, checked_transform, rotation_error, supervised_cartesian_timeout, transform
from .model_gap import require_model_agreement
from .safety import check_pose, validate_path
from .strokes import path_radii, straight_stroke
from .transfer import JOINT_SPAN_DEG, transfer_stop


IK_STEP_RAD = .17
IK_REFINEMENTS_PER_LEG = 3
REMOTE_TRANSFER_M = .220


def _transfer_veto(rows):
    return any(row['stage'] == 'transfer' and row.get('static_tcp_limits') for row in rows)


def _stop_at_transfer_points(steps, radii):
    """Bound the next live TCP query to one already reviewed short leg."""
    return {i: r for i, r in radii.items() if steps[i][0] != 'transfer'}


def _ik_no_solution(error):
    return (getattr(error, 'vendor_method', None) == 'get_inverse_kinematics'
            and error.vendor_code == 10)


class WristPlan(NamedTuple):
    start: np.ndarray
    timestamp: float
    joints: np.ndarray
    goal: np.ndarray
    pose: np.ndarray


def sdk_pose(pose):
    pose = checked_transform(pose)
    return [*(1000. * pose[:3, 3]), *Rotation.from_matrix(pose[:3, :3]).as_euler("xyz")]


def preview_mode(index, count):
    """Start at the measured state, advance virtually, then close the chain."""
    if not 0 <= index < count:
        raise ArmError('INVALID_PREVIEW_MODE')
    return 1 if index == 0 else (2 if index == count - 1 else 3)


@contextmanager
def _sample_sdk_waits(span, *, enabled):
    """Observe the calling thread only. Never patch the SDK or probe the robot."""
    if not enabled or sys.getprofile() is not None:
        yield
        return
    profile = cProfile.Profile()
    profile.enable(subcalls=False, builtins=False)
    try:
        yield
    finally:
        profile.disable()
        # Inclusive time, so nested calls must not be summed. Keep no arguments.
        names = {'wait_until_not_pause', 'wait_until_cmdnum_lt_max', '__wait_sync',
                 'send_modbus_request', 'recv_modbus_response'}
        sample = {}
        for entry in profile.getstats():
            name = getattr(entry.code, 'co_name', None)
            if name in names:
                row = sample.setdefault(name, {'calls': 0, 'seconds': 0.})
                row['calls'] += entry.callcount
                row['seconds'] += round(entry.totaltime, 6)
        if sample:
            span['sdk_timing'] = sample


class XArm:
    def __init__(self, sdk, config, authorize=None, clock=monotonic, pause=sleep, *, gripper_authorize=None):
        self.sdk = sdk
        self.config = config
        self.supervised = False
        self.continuous_paths = False
        self._direct_protection = None
        # Set for a planned batch, including its supervised live segments.
        self.chain_canceled = None
        self.diagnose_remote_tcp = True
        self.supervised_pick_test = False
        self.supervised_force_authorized = False
        self.authorize = authorize
        self.gripper_authorize = gripper_authorize
        self.clock, self.pause = clock, pause
        self.initialized = False
        self.activated = False
        self.gripper_activated = False
        self.carrying = False
        self.last_cartesian_prediction = None
        self.gripper_initialized = False
        self._gripper_command_pending = False
        self._at_contact = False
        self.report_time = None
        self.report = None
        self.monitor = None
        self.emit = None
        # Local diagnostics only. A controller warning can be reported late,
        # so retain the last query and external writes between status reads.
        self._query_sample = None
        self._last_query = None
        self._write_attempts = 0
        self._last_write = None
        self.last_gripper_position = None
        self.last_gripper_error = None
        self.last_gripper_observed_at = None
        self.gripper_version = None

    @classmethod
    def connect(cls, config, authorize=None, *, gripper_authorize=None, feedback=None):
        from xarm.wrapper import XArmAPI

        sdk = XArmAPI(config.robot_ip, is_radian=True, do_not_open=True, check_tcp_limit=True,
                      check_joint_limit=True, check_cmdnum=True, enable_report=True, report_type="rich",
                      # Status and planning connections must not reconfigure the tool bus.
                      baud_checkset=gripper_authorize is not None)
        device = cls(sdk, config, authorize, gripper_authorize=gripper_authorize)
        report_ready = Event()

        def update_report(data):
            device.report = dict(data)
            device.report_time = monotonic()
            if feedback is not None:
                # Cached rich-report speeds in rad/s. Never poll in the callback.
                feedback(dict(data, joint_speed_rad_s=getattr(sdk,'realtime_joint_speeds',None)))
            report_ready.set()

        try:
            sdk.connect(timeout=2.)
            if not sdk.connected:
                raise ArmError("ROBOT_DISCONNECTED")
            sdk.set_timeout(1.)
            if not sdk.register_report_callback(update_report) or not report_ready.wait(2.):
                raise ArmError("ROBOT_REPORT_UNAVAILABLE")
        except BaseException:
            sdk.disconnect()
            raise
        return device

    def disconnect(self):
        self.sdk.disconnect()

    def _call(self, method, *args, **kwargs):
        if not self.sdk.connected:
            raise ArmError("ROBOT_DISCONNECTED")
        if method in ("is_tcp_limit", "get_inverse_kinematics", "is_joint_limit", "get_forward_kinematics"):
            query = dict(method=method)
            if self._query_sample is not None:
                query.update(self._query_sample)
            if method in ("is_tcp_limit", "get_inverse_kinematics"):
                query["xyz_mm"] = args[0][:3]
            phase = getattr(self.monitor, "phase", None)
            if isinstance(phase, str):
                query["phase"] = phase
            self._last_query = query
        try:
            result = getattr(self.sdk, method)(*args, **kwargs)
        except Exception as error:
            raise ArmError("SDK_COMMUNICATION_ERROR", method) from error
        if isinstance(result, (tuple, list)) and len(result) == 2:
            code, value = result
        else:
            code, value = result, None
        if isinstance(code, (bool, np.bool_)) or not isinstance(code, (int, np.integer)) or code != 0:
            error = ArmError("SDK_ERROR", f"{method} returned {code}")
            error.vendor_method = method
            error.vendor_code = int(code) if isinstance(code, (int, np.integer)) and not isinstance(code, bool) else None
            raise error
        return value

    def _permission(self, *, gripper=False):
        authorize = self.gripper_authorize if gripper else self.authorize
        if authorize is None:
            raise ArmError("GRIPPER_MOTION_UNAUTHORIZED" if gripper else "MOTION_UNAUTHORIZED")
        authorize()

    def _event(self, event, **data):
        if self.emit is not None:
            self.emit({"stage": "sdk", "event": event, **data})

    def _write(self, method, *args, gripper=False, **kwargs):
        self._permission(gripper=gripper)
        if getattr(self.config.motion,'mzi_unified',False):
            from .joint_trace import CURRENT
            recording = CURRENT.get()
            if recording is None:
                raise ArmError('JOINT_FEEDBACK_UNAVAILABLE')
            recording.guard()
            recording.push('sdk_write',method=method)
        self._event("command", method=method, arguments=args, options=kwargs)
        self._permission(gripper=gripper)
        if self.direct_planning:
            self._check_direct_protection()
        if gripper:
            self.gripper_activated = True
            if method == "set_gripper_g2_position":
                self._gripper_command_pending = True
        else:
            self.activated = True
        # Check-only set_position calls bypass _write and are not motion.
        self._write_attempts += 1
        write = self._last_write = dict(method=method, acknowledged=False)
        result = self._call(method, *args, **kwargs)
        write["acknowledged"] = True
        if method == "set_gripper_g2_position":
            self._gripper_command_pending = False
        self._event("acknowledged", method=method, vendor_code=0)
        return result

    def state(self, ready=False):
        if self.direct_planning:
            self._check_direct_protection()
        if self.report_time is not None and self.clock() - self.report_time > .5:
            raise ArmError("ROBOT_REPORT_STALE")
        state = self._call("get_state")
        faults = self._call("get_err_warn_code")
        query, self._last_query = self._last_query, None
        writes, self._write_attempts = self._write_attempts, 0
        last_write, self._last_write = self._last_write, None
        if (state not in (0, 1, 2) or faults not in ([0, 0], (0, 0))
                or self.sdk.axis != 7 or self.sdk.is_simulation_robot is not False
                or (ready and self.sdk.mode != 0)):
            error = ArmError("ROBOT_STATE_UNSAFE", f"state={state}, faults={faults}")
            error.controller_faults = faults
            if faults in ([0, 14], (0, 14)):
                if query and "xyz_mm" in query:
                    query["xyz_mm"] = [round(float(v), 3) for v in query["xyz_mm"]]
                error.controller_warning_context = dict(last_query=query, write_attempts=writes,
                                                        last_write=last_write)
                error.args = (f"{error}。W14 用户指令和参数无解。自上次状态读取以来，"
                              f"最近运动学查询={query}，外部写请求={writes}，最后写请求={last_write}。"
                              "最近查询不能证明是警告来源。保持停止，现场核对。",)
            raise error
        return state

    def read_tcp_pose(self):
        sample = np.asarray(self._call("get_position", is_radian=True), dtype=float)
        if sample.shape != (6,) or not np.isfinite(sample).all():
            raise ArmError("INVALID_TCP_FEEDBACK")
        return transform(Rotation.from_euler("xyz", sample[3:]).as_matrix(), sample[:3] / 1000.)

    def read_joint_angles(self):
        sample = np.asarray(self._call("get_servo_angle", is_radian=True), dtype=float)
        if sample.shape != (7,) or not np.isfinite(sample).all():
            raise ArmError("INVALID_JOINT_FEEDBACK")
        return sample

    def read_controller_setup(self):
        if not self.sdk.connected:
            raise ArmError("ROBOT_DISCONNECTED")
        if self.report_time is not None and self.clock() - self.report_time > .5:
            raise ArmError("ROBOT_REPORT_STALE")
        try:
            load, center = self.sdk.tcp_load
            tcp_offset = np.asarray(self.sdk.tcp_offset, dtype=float)
            world_offset = np.asarray(self.sdk.world_offset, dtype=float)
            center = np.asarray(center, dtype=float)
            values = np.r_[tcp_offset, world_offset, load, center]
        except (AttributeError, TypeError, ValueError) as error:
            raise ArmError("CONTROLLER_SETUP_UNAVAILABLE") from error
        if (tcp_offset.shape != (6,) or world_offset.shape != (6,) or center.shape != (3,)
                or np.ndim(load) != 0 or not np.isfinite(values).all()):
            raise ArmError("CONTROLLER_SETUP_UNAVAILABLE")
        return {"tcp_offset_mm_rad": tcp_offset.tolist(), "world_offset_mm_rad": world_offset.tolist(),
                "tool_load_kg": float(load), "tool_center_of_gravity_mm": center.tolist()}

    def _limit_feedback(self, kind, target):
        limited = self._call(f'is_{kind}_limit', target, is_radian=True)
        if type(limited) is not bool:
            raise ArmError(f'INVALID_{kind.upper()}_LIMIT_FEEDBACK')
        return limited

    def check_workspace(self, pose, *, contact=False):
        if self.supervised:
            target = sdk_pose(pose)
            if self._limit_feedback('tcp', target):
                xyz = [round(float(value), 3) for value in target[:3]]
                rpy = np.round(np.rad2deg(target[3:]), 3).tolist()
                raise ArmError('TCP_LIMIT', f'controller rejected xyz_mm={xyz}, rpy_deg={rpy}')
            return
        check_pose(pose, self.config, contact=contact, carrying=self.carrying)

    def _joint_limits(self, joints):
        if self.supervised:
            if (joints.shape != (7,) or not np.isfinite(joints).all()
                    or self._limit_feedback('joint', joints.tolist())):
                raise ArmError('JOINT_LIMIT')
            return
        motion = self.config.motion
        if motion.joint_min_rad is None or motion.joint_max_rad is None:
            raise ArmError("MOTION_SAFETY_UNCONFIGURED", "joint limits required")
        if (joints.shape != (7,) or not np.isfinite(joints).all()
                or not np.all((joints >= motion.joint_min_rad) & (joints <= motion.joint_max_rad))):
            raise ArmError("JOINT_LIMIT")

    def validate_pose(self, pose, *, contact=False):
        self.check_workspace(pose, contact=contact)
        target = sdk_pose(pose)
        if not self.supervised and self._call("is_tcp_limit", target, is_radian=True) is not False:
            raise ArmError("TCP_LIMIT")
        try:
            solution = self._call("get_inverse_kinematics", target, input_is_radian=True,
                                  return_is_radian=True)
        except ArmError as error:
            error.failed_pose_xyz_mm = np.round(target[:3], 3).tolist()
            error.failed_pose_rpy_deg = np.round(np.rad2deg(target[3:]), 3).tolist()
            raise
        joints = np.asarray(solution, dtype=float)
        self._joint_limits(joints)
        if not self.supervised and self._call("is_joint_limit", joints.tolist(), is_radian=True) is not False:
            raise ArmError("JOINT_LIMIT")
        return joints

    def _segment_samples(self, start, goal):
        start, goal = checked_transform(start), checked_transform(goal)
        delta = goal[:3, 3] - start[:3, 3]
        rv = Rotation.from_matrix(start[:3, :3].T @ goal[:3, :3]).as_rotvec()
        steps = max(1, ceil(np.linalg.norm(delta) / self.config.motion.path_step_m),
                    ceil(np.linalg.norm(rv) / self.config.motion.path_step_rad))
        for fraction in np.linspace(0., 1., steps + 1)[1:]:
            yield transform(start[:3, :3] @ Rotation.from_rotvec(fraction * rv).as_matrix(),
                            start[:3, 3] + fraction * delta)

    def _check_chain_cancel(self):
        if self.chain_canceled is not None and self.chain_canceled():
            raise ArmError("JOB_CANCELED")

    def _check_start(self, before, joints):
        self._check_chain_cancel()
        self._idle(ready=True)
        self._check_configured_setup()
        after = self.read_tcp_pose()
        if (np.linalg.norm(after[:3, 3] - before[:3, 3]) > .0005
                or rotation_error(before, after) > .005
                or np.max(np.abs(self.read_joint_angles() - joints)) > .005):
            raise ArmError('CONTROLLER_PREVIEW_POSITION_CHANGED')

    def _continuous_ik_angles(self, prior, raw):
        """Recover xArm7 multi-turn counts only for principal-value SDK replies.

        Never wrap joint feedback, joint commands or the measured reference.
        The returned values seed IK/FK checks only. They are never sent as
        commands, including in the separate USB joint-waypoint trial.
        """
        solution = raw.copy()
        for axis in (0, 2, 4, 6):
            if (abs(raw[axis]) <= np.pi + 1e-6 and abs(prior[axis]) >= np.pi - IK_STEP_RAD
                    and abs(abs(raw[axis]-prior[axis])-2*np.pi) <= IK_STEP_RAD):
                solution[axis] += np.copysign(2*np.pi, prior[axis]-raw[axis])
        if not np.array_equal(solution, raw):
            self._joint_limits(solution)
        return solution

    def _check_sample_tcp(self, sample, goal, index, count, label, *, live=False):
        try:
            self.check_workspace(sample)
        except ArmError as error:
            if error.code == 'TCP_LIMIT':
                error.step_index = index
                error.failed_sample = count
                error.at_goal = np.allclose(sample, goal, atol=1e-10, rtol=0)
                if not live:
                    error.args = (f'{error}; {label}, sample {count}',)
            raise

    def _seeded_ik(self, target, seed):
        solution = self._call("get_inverse_kinematics", target, input_is_radian=True,
                              return_is_radian=True, ref_angles=seed.tolist())
        q = np.asarray(solution, dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all():
            raise ArmError("INVALID_KINEMATICS")
        self._joint_limits(q)
        floor = self.config.motion.ik_j2_floor_deg
        if floor is not None and q[1] < np.deg2rad(floor):
            # The rejected sample never becomes a commanded joint target.
            # The existing route search can change grip, viewing pose or order.
            self._event('ik_j2_margin', j2_deg=float(np.rad2deg(q[1])), floor_deg=floor)
            raise ArmError('JOINT_LIMIT', f'J2 规划余量不足 {np.rad2deg(q[1]):.3f}° < {floor:g}°')
        return q

    def _verify_ik_pose(self, joints, sample):
        motion = self.config.motion
        fk = self._forward_pose(joints)
        if (np.linalg.norm(fk[:3, 3] - sample[:3, 3]) > motion.position_tolerance_m
                or rotation_error(fk, sample) > motion.rotation_tolerance_rad):
            raise ArmError("IK_FK_MISMATCH")
        return fk

    def _redundant_seeds(self, prior, current):
        """Reference angles only. Never command a predictor or an FK probe."""
        self._check_chain_cancel()
        self._idle(ready=True)
        self._check_configured_setup()
        # When retrying the endpoint the two half-steps have identical
        # Cartesian increments. At the midpoint there is no tangent yet:
        # current == prior and only the two null-space hints are available.
        predicted = current + (current - prior)
        if (np.max(np.abs(predicted - prior)) > IK_STEP_RAD
                or self._limit_feedback('joint', predicted.tolist())):
            predicted = current
        if not np.array_equal(predicted, current):
            yield 'tangent', predicted

        # Use the controller's own FK with the configured TCP. Differencing
        # rotations on SO(3) avoids a false jump at roll = +/- pi.
        self._check_chain_cancel()
        self._idle(ready=True)
        self._check_configured_setup()
        h = .002
        jacobian = np.empty((6, 7))
        for axis, offset in enumerate(h * np.eye(7)):
            self._check_chain_cancel()
            plus, minus = current + offset, current - offset
            if (self._limit_feedback('joint', plus.tolist())
                    or self._limit_feedback('joint', minus.tolist())):
                return
            a, b = self._forward_pose(plus), self._forward_pose(minus)
            jacobian[:3, axis] = (a[:3, 3] - b[:3, 3]) / (2*h)
            jacobian[3:, axis] = Rotation.from_matrix(a[:3, :3] @ b[:3, :3].T).as_rotvec() / (2*h)
        if not np.isfinite(jacobian).all():
            raise ArmError('INVALID_KINEMATICS')
        try:
            _, values, vectors = np.linalg.svd(jacobian, full_matrices=True)
        except np.linalg.LinAlgError as error:
            raise ArmError('INVALID_KINEMATICS') from error
        # A one-dimensional null space is only well defined at full row
        # rank. Avoid selecting a direction dominated by FK quantization.
        if values[-1] <= 1e-3 * values[0]:
            return
        offset = .02 * vectors[-1]
        for reference in sorted((predicted + offset, predicted - offset),
                                key=lambda q: np.linalg.norm(q - prior)):
            self._check_chain_cancel()
            if (np.max(np.abs(reference - prior)) <= IK_STEP_RAD
                    and np.max(np.abs(reference - current)) <= IK_STEP_RAD
                    and not self._limit_feedback('joint', reference.tolist())):
                yield 'null_space', reference

    def _ik_sample(self, target, sample, seed, joints, original, label, count, *, adaptive):
        """Check both the refined step and the full original interval."""
        alternatives = (self._redundant_seeds(original, joints)
                        if adaptive and original is not None else iter(()))
        method = 'previous'
        while True:
            try:
                raw = self._seeded_ik(target, seed)
                q = raw if self.diagnose_remote_tcp else self._continuous_ik_angles(joints, raw)
                reference = joints
                if original is not None and np.max(np.abs(q-original)) > np.max(np.abs(q-joints)):
                    reference = original
                delta = np.abs(q - reference)
                jump = float(np.max(delta))
                if jump > IK_STEP_RAD:
                    axis = int(np.argmax(delta)) + 1
                    self._event('ik_branch_change', segment=label, sample=count, axis=axis,
                                xyz_mm=np.round(target[:3], 3).tolist(),
                                previous_deg=np.rad2deg(reference).tolist(), solution_deg=np.rad2deg(q).tolist())
                    raise ArmError('IK_BRANCH_CHANGE', f'J{axis} {jump:.4f} rad, {label}, sample {count}')
            except ArmError as error:
                if not (_ik_no_solution(error) or error.code == 'IK_BRANCH_CHANGE'):
                    raise
                alternate = next(alternatives, None)
                if alternate is None:
                    raise
                method, seed = alternate
                self._check_chain_cancel()
                self._idle(ready=True)
                self._check_configured_setup()
                self._event('ik_reference_retry', segment=label, sample=count, method=method,
                            seed_rad=seed.tolist())
                continue
            feedback_tcp = self._verify_ik_pose(q, sample)
            if getattr(self.config.motion, 'mzi_unified', False):
                # Check the actual seeded SDK branch, not just the aligned simulation.
                # This runs in the batch, refined empty pick and live sampled chain.
                require_model_agreement(self._shared_predictor, q, feedback_tcp, f'{label} sample {count}')
            if method != 'previous':
                self._event('ik_redundant_solution', segment=label, sample=count, method=method,
                            peak_step_rad=jump, solution_rad=q.tolist())
            return q, jump, int(not np.array_equal(raw, q))

    def _diagnose_view_veto(self, sample, joints, index, count):
        """Compare a pose-only veto to a seeded solve. Never approve a move here."""
        self._check_chain_cancel()
        self._idle(ready=True)
        self._check_configured_setup()
        target = sdk_pose(sample)
        details = dict(step_index=index, sample=count, xyz_mm=np.round(target[:3], 3).tolist(),
                       rpy_deg=np.rad2deg(target[3:]).tolist(), seed_rad=joints.tolist())
        try:
            q = self._continuous_ik_angles(joints, self._seeded_ik(target, joints))
        except ArmError as error:
            if getattr(error, 'vendor_method', None) == 'get_inverse_kinematics' and error.vendor_code == 10:
                outcome = 'ik_rejected'
            elif error.code == 'JOINT_LIMIT':
                outcome = 'joint_limit'
            else:
                raise
        else:
            self._verify_ik_pose(q, sample)
            jump = float(np.max(np.abs(q - joints)))
            outcome = 'continuous' if jump <= .17 else 'branch_change'
            details.update(solution_rad=q.tolist(), peak_step_rad=jump)
        self._event('static_veto_ik_diagnostic', outcome=outcome, **details)
        return outcome

    def remote_splitter(self, start, end):
        """Eligibility for full path screening, never an authorization to move."""
        return bool(self.direct_planning and self.supervised and self.continuous_paths
                    and self.config.remote_review_part and self.config.grasp.symmetric_180
                    and self.config.placement.offset_m == 0. and not self.diagnose_remote_tcp
                    and np.linalg.norm(end[:2, 3] - start[:2, 3]) > REMOTE_TRANSFER_M)

    def _remote_lower(self, start, steps):
        """Require a complete, level, short-leg transfer and a vertical drop."""
        if len(steps) < 5:
            return False
        labels = tuple(label for label, _ in groupby(s[0] for s in steps))
        carry = ('lift', 'transfer', 'lower', 'release_height', 'retreat')
        pick = ('grasp_approach', 'trial_lift') + carry
        allowed = (carry,) if self.carrying else (pick, ('grasp_clearance',) + pick)
        if labels not in allowed or steps[-3][0] != 'lower' or steps[-2][0] != 'release_height':
            return False
        first = next(i for i, s in enumerate(steps) if s[0] == 'lower')
        transit = next(i for i, s in enumerate(steps) if s[0] == 'transfer')
        above = steps[first - 1][1]
        # Keep local checks strict within one ordinary 220 mm transit leg.
        if (not self.remote_splitter(start, above)
                or not self.remote_splitter(steps[transit-1][1], above)
                or any(np.linalg.norm(steps[i][1][:2, 3] - steps[i-1][1][:2, 3]) > REMOTE_TRANSFER_M + 1e-9
                       for i in range(transit, first))
                or any(abs(p[2, 3] - self.config.motion.transfer_height_m) > 1e-7
                       for _, p, _, _ in steps[transit-1:first])):
            return False
        previous = above
        for label, goal, _, _ in steps[first:]:
            if (np.linalg.norm(goal[:2, 3] - above[:2, 3]) > 1e-7 or rotation_error(above, goal) > 1e-6
                    or (goal[2, 3] <= previous[2, 3] if label == 'retreat' else goal[2, 3] >= previous[2, 3])):
                return False
            previous = goal
        return True

    def _continuous_chain(self, start, joints, steps, *, live, screen_transfer=None, tcp_prefix_count=1,
                          lower_vetoes=None, verified_path=None):
        """Validate a sampled joint branch. A virtual result never authorizes a live move."""
        try:
            return self._sampled_chain(start, joints, steps, live=live, screen_transfer=screen_transfer,
                                       tcp_prefix_count=tcp_prefix_count, lower_vetoes=lower_vetoes,
                                       verified_path=verified_path)
        finally:
            # A later standalone FK/joint query must not inherit the previous sample.
            self._query_sample = None

    def _sampled_chain(self, start, joints, steps, *, live, screen_transfer, tcp_prefix_count, lower_vetoes,
                       verified_path=None):
        if tuple(getattr(self.sdk, "version_number", ())) < (2, 7, 103):
            raise ArmError("SEEDED_IK_UNSUPPORTED")
        self._check_chain_cancel()
        self._joint_limits(joints)
        self.check_workspace(start)
        segments = []
        predictor = None
        if getattr(self.config.motion, 'mzi_unified', False):
            from .sim_joint import SimJointPlanner, SimPlanError
            from .photo_pose import PHOTO_Q
            predictor = getattr(self, '_shared_predictor', None)
            if predictor is None:
                self._shared_predictor = predictor = SimJointPlanner()
            require_model_agreement(predictor, joints, start, 'chain start')
        # None leaves unrelated workflows unchanged. False starts with the
        # ordinary route and defers extra TCP queries unless IK spans a large
        # joint range. Keep the exact samples, including any IK refinements.
        deferred = []
        low = high = None
        # For measured camera entry the first step is often only the vertical
        # clearance. Check the horizontal strokes too, never the virtual pickup.
        screen_view = (self.continuous_paths and not self.diagnose_remote_tcp
                       and self.config.motion.adaptive_observation)
        # Check the whole carry and drop before descending at the pickup.
        screen_splitter = screen_transfer is True and self.config.screen_symmetric_transfer
        review_lower = (not live and screen_splitter and lower_vetoes is not None and not lower_vetoes
                        and self._remote_lower(start, steps))
        review_origin = start
        lift = None
        if review_lower:
            transit = next(i for i, s in enumerate(steps) if s[0] == 'transfer')
            lift = steps[transit-1][1]
        for index, (label, goal, _, _) in enumerate(steps):
            self._idle(ready=True)
            self._check_configured_setup()
            warnings = 0
            principal_samples = 0
            peak = 0.
            samples = self._segment_samples(start, goal)
            # The batch's in-place pregrasp turn is commanded with J7 alone.
            # Do not let a redundant Cartesian seed redistribute it across J1-J6.
            wrist_turn = (not live and self.continuous_paths and not self.diagnose_remote_tcp
                          and label.startswith('ID ') and label.endswith(' pregrasp_rotation'))
            # A fitted carry path can be screened before closing the gripper.
            # Never use these static queries as approval for a live move.
            tracking = screen_transfer is not None and label == 'transfer'
            if tracking and low is None:
                low = high = joints
            check_tcp = (live or screen_splitter or index < tcp_prefix_count or index == 0 or (tracking and screen_transfer)
                         or (screen_view and label == 'observation_move'))
            previous = start
            retry = None
            refinements = 0
            adaptive = self.supervised and screen_view and not wrist_turn
            budget = IK_REFINEMENTS_PER_LEG if adaptive else 1
            count = 0
            while (sample := next(samples, None)) is not None:
                count += 1
                self._check_chain_cancel()
                target = sdk_pose(sample)
                self._query_sample = dict(segment=label, step_index=index, sample=count, live=live,
                                          xyz_mm=target[:3])
                if check_tcp:
                    try:
                        self._check_sample_tcp(sample, goal, index, count, label, live=live)
                    except ArmError as error:
                        if (not live and self.direct_planning and not self.carrying
                                and label == 'observation_move' and error.code == 'TCP_LIMIT'):
                            error.view_diagnosis = self._diagnose_view_veto(sample, joints, index, count)
                            error.view_veto_xy = sample[:2, 3].copy()
                        elif (not live and not self.direct_planning and not self.carrying
                              and label.startswith('ID ') and label.endswith(' observation')
                              and error.code == 'TCP_LIMIT'):
                            # A read-only planner may diagnose this exact sample with its
                            # predecessor. Never reuse a solution as a live authorization.
                            error.view_sample = sample.copy()
                            error.view_seed = joints.copy()
                            error.view_veto_xy = sample[:2, 3].copy()
                        # A virtual veto beyond the first short leg can only
                        # request arbitration. Live moves always raise here.
                        if not review_lower or error.code != 'TCP_LIMIT':
                            raise
                        remote = (label == 'transfer' and self.remote_splitter(review_origin, sample)
                                  and self.remote_splitter(lift, sample))
                        tail = (label in ('release_height', 'retreat')
                                and any(v['segment'] == 'lower' for v in lower_vetoes))
                        if not (remote or label == 'lower' or tail):
                            raise
                        warnings += 1
                        if not any(v['segment'] == label for v in lower_vetoes):
                            lower_vetoes.append(dict(segment=label, step_index=index, sample=count,
                                                     xyz_mm=np.round(target[:3], 3).tolist(),
                                                     rpy_deg=np.rad2deg(target[3:]).tolist(),
                                                     seed_deg=np.rad2deg(joints).tolist()))
                elif tracking:
                    deferred.append((sample, goal, index, count, label))
                elif self.diagnose_remote_tcp:
                    warnings += int(self._limit_feedback('tcp', target))
                try:
                    seed = joints
                    if wrist_turn and np.linalg.norm(sample[:3, 3] - previous[:3, 3]) < 1e-9:
                        turn = Rotation.from_matrix(previous[:3, :3].T @ sample[:3, :3]).as_rotvec()
                        if np.linalg.norm(turn[:2]) < 1e-6:
                            seed = joints.copy()
                            seed[6] += turn[2]
                            self._joint_limits(seed)
                    elif predictor is not None:
                        # Re-register at the last verified SDK solution. Use
                        # the shared posture as a seed only, still require
                        # independent controller IK, FK and continuity checks.
                        local = predictor.fk(joints) @ np.linalg.solve(previous, sample)
                        ds = max(np.linalg.norm(previous[:3,3]-sample[:3,3]),
                                 .2*rotation_error(previous, sample))
                        try:
                            seed = predictor._solve(joints, local, ds, count, home=PHOTO_Q)
                        except SimPlanError as exc:
                            raise ArmError('IK_BRANCH_CHANGE', str(exc)) from exc
                        self._joint_limits(seed)
                    original = retry[1] if retry is not None else None
                    q, jump, wrapped = self._ik_sample(target, sample, seed, joints, original,
                                                       label, count, adaptive=adaptive)
                    principal_samples += wrapped
                    if retry is not None and sample is retry[0]:
                        retry = None
                except ArmError as error:
                    ik_rejected = _ik_no_solution(error)
                    if ik_rejected or error.code in {"JOINT_LIMIT", "IK_BRANCH_CHANGE"}:
                        # Keep the exact rejected virtual sample. A physical J7 turn
                        # is not interchangeable with a redundant Cartesian solve.
                        self._event("ik_sample_rejected", segment=label, sample=count,
                                    reason="NO_SOLUTION" if ik_rejected else error.code,
                                    tcp_m=sample.tolist(), seed_rad=seed.tolist(),
                                    previous_rad=joints.tolist(), wrist_turn=bool(wrist_turn),
                                    live=bool(live))
                    if ((ik_rejected or error.code == 'IK_BRANCH_CHANGE')
                            and not self.diagnose_remote_tcp and retry is None and refinements < budget):
                        # No recursive subdivision. An independently failing
                        # interval can still be refined later in this leg.
                        refinements += 1
                        self._check_chain_cancel()
                        self._idle(ready=True)
                        self._check_configured_setup()
                        self._event('ik_seed_refinement', segment=label, sample=count, reason=error.code,
                                    xyz_mm=np.round(target[:3], 3).tolist())
                        retry = (sample, joints)
                        turn = Rotation.from_matrix(previous[:3, :3].T @ sample[:3, :3]).as_rotvec()
                        midpoint = transform(previous[:3, :3] @ Rotation.from_rotvec(.5 * turn).as_matrix(),
                                             .5 * (previous[:3, 3] + sample[:3, 3]))
                        samples = chain((midpoint, sample), samples)
                        count -= 1
                        continue
                    if ik_rejected:
                        error.failed_pose_xyz_mm = np.round(target[:3], 3).tolist()
                        error.failed_pose_rpy_deg = np.round(np.rad2deg(target[3:]), 3).tolist()
                        error.args = (f'{error}; {label}, sample {count}, '
                                      f'XYZ={error.failed_pose_xyz_mm} mm, seeded IK',)
                    if not (ik_rejected or error.code in {"JOINT_LIMIT", "IK_BRANCH_CHANGE"}):
                        raise
                    if live:
                        error.step_index = index
                        error.failed_sample = count
                        raise
                    failure = ArmError("CONTROLLER_PREVIEW_REJECTED", f"{label}, sample {count}: {error}")
                    failure.step_index = index
                    raise failure from error
                if verified_path is not None:
                    verified_path.append((q.copy(), sample.copy()))
                peak = max(peak, jump)
                if tracking:
                    low, high = np.minimum(low, q), np.maximum(high, q)
                joints = q
                previous = sample
            segments.append(dict(stage=label, samples=count, static_tcp_limits=warnings,
                                 ik_seed_refined=bool(refinements), ik_refinements=refinements,
                                 end_joints_deg=np.rad2deg(joints).tolist(), principal_samples=principal_samples,
                                 static_tcp_queried=bool(check_tcp or self.diagnose_remote_tcp),
                                 peak_joint_step_rad=peak))
            if tracking:
                span = float(np.rad2deg(np.max(high - low)))
                segments[-1]['joint_span_deg'] = span
                if deferred and span >= JOINT_SPAN_DEG:
                    for args in deferred:
                        self._check_chain_cancel()
                        sample, _, step, number, stage = args
                        self._query_sample = dict(segment=stage, step_index=step, sample=number,
                                                  live=False, xyz_mm=sample[:3, 3] * 1000.)
                        self._check_sample_tcp(*args)
                    for row in segments:
                        if row['stage'] == 'transfer':
                            row['static_tcp_queried'] = True
                    deferred.clear()
                    screen_transfer = True
            start = goal
        return joints if live else segments

    def check_path(self, waypoints, *, contact_last=False, contact_first=False):
        poses = tuple(waypoints)
        if self.supervised and not (contact_last or contact_first):
            if not poses:
                raise ArmError('INVALID_PATH')
            # The first measured batch leg is checked before motion initialization.
            # Reading its joint seed does not require enabling the arm. Keep the
            # older static check for virtual starts and unseeded SDKs.
            measured_batch = (not self.diagnose_remote_tcp and
                              tuple(getattr(self.sdk, "version_number", ())) >= (2, 7, 103))
            if (self.initialized or measured_batch) and self.chain_canceled is not None and len(poses) > 1:
                actual = self.read_tcp_pose()
                start = checked_transform(poses[0])
                if (np.linalg.norm(start[:3, 3] - actual[:3, 3]) <= .0005
                        and rotation_error(start, actual) <= .005):
                    before = self.read_joint_angles()
                    steps = [('measured_path', point, None, None) for point in poses[1:]]
                    solution = self._continuous_chain(actual, before, steps, live=True)
                    self._check_start(actual, before)
                    return solution
            joints = self.validate_pose(poses[0])
            for start, goal in zip(poses, poses[1:]):
                for sample in self._segment_samples(start, goal):
                    self._check_chain_cancel()
                    joints = self.validate_pose(sample)
            return joints
        validate_path(poses, self.config, contact_last=contact_last, contact_first=contact_first, carrying=self.carrying)
        joints = None
        for index, pose in enumerate(poses):
            contact = (contact_first and index == 0) or (contact_last and index == len(poses) - 1)
            joints = self.validate_pose(pose, contact=contact)
        return joints

    def _check_configured_setup(self):
        setup = self.read_controller_setup()
        config = self.config
        if not np.allclose(setup["tcp_offset_mm_rad"], config.sdk_tcp_offset_mm_rad, atol=.001, rtol=0):
            raise ArmError("TCP_OFFSET_MISMATCH")
        if not np.allclose(setup["world_offset_mm_rad"], 0., atol=.001, rtol=0):
            raise ArmError("CONTROLLER_BASE_OFFSET_MISMATCH")
        mass = config.robot.loaded.mass_kg if self.carrying else config.tool_load_kg
        center = config.robot.loaded.center_of_gravity_mm if self.carrying else config.tool_center_of_gravity_mm
        if mass is None or center is None:
            raise ArmError("TOOL_LOAD_UNCONFIGURED")
        if (abs(setup["tool_load_kg"] - mass) > .01
                or not np.allclose(setup["tool_center_of_gravity_mm"], center, atol=1., rtol=0)):
            raise ArmError("TOOL_LOAD_MISMATCH")

    def _preview_segment(self, label, pose, speed, acceleration, mode, before, joints, *, radius=-1.,
                         review_carrying=None, held_mm=None):
        """Retry only an initial, stationary, check-only speed rejection once."""
        if type(mode) is not int or mode not in (1, 2, 3):
            raise ArmError("INVALID_PREVIEW_MODE")
        target = sdk_pose(pose)
        params = dict(speed=1000. * speed, mvacc=1000. * acceleration, radius=radius,
                      wait=False, is_radian=True, only_check_type=mode)
        started = self.clock()
        try:
            self._call('set_position', *target, **params)
        except ArmError as error:
            raw = getattr(self.sdk, 'only_check_result', None)
            review_entry = ((review_carrying is False and label == 'grasp_clearance')
                            or (review_carrying is True and held_mm is not None and label == 'lift'))
            if not (mode == 1 and self.supervised and self.chain_canceled is not None
                    and (not self.direct_planning or review_entry)
                    and not self.diagnose_remote_tcp and self.config.motion.adaptive_observation
                    and error.code == 'SDK_ERROR' and error.vendor_code == 1
                    and isinstance(raw, (int, np.integer)) and raw == 24):
                raise
            # The bench has accepted identical first-leg requests on a second
            # check. Reconfirm the seed, setup and readiness before rechecking.
            seconds = round(self.clock() - started, 4)
            if self.direct_planning:
                self._check_review_state(review_carrying, before, joints, held_mm=held_mm)
            else:
                self._check_start(before, joints)
            self._event('controller_preview_entry_recheck', segment=label, check_result=24,
                        carrying=self.carrying, only_check_type=mode, speed_mm_s=params['speed'],
                        first_check_seconds=seconds)
            self._check_chain_cancel()
            self._call('set_position', *target, **params)

    @property
    def direct_planning(self):
        return self._direct_protection is not None

    def _check_direct_protection(self):
        """Read the rich report only. Never enable, change, or reset controller safeguards."""
        timestamp = self.report_time
        if timestamp is None or not 0. <= self.clock() - timestamp <= .5:
            raise ArmError('ROBOT_REPORT_STALE')
        enabled = tool = sensitivity = None
        try:
            enabled, tool, parameters = self.sdk.self_collision_params
            sensitivity = self.sdk.collision_sensitivity
            signature = (enabled, tool, tuple(parameters), sensitivity)
            # UFACTORY set_collision_tool_model uses code 9 for the xArm Gripper G2.
            if (enabled != 1 or tool != 9 or np.shape(parameters) != (6,) or not np.isfinite(parameters).all()
                    or sensitivity not in range(1, 6)
                    or (self._direct_protection is not None and signature != self._direct_protection)):
                raise ValueError
        except (AttributeError, ValueError, TypeError) as error:
            raise ArmError('SELF_COLLISION_CHECK_UNAVAILABLE',
                           f'直接模式要求自碰撞检测开启、G2 工具模型和有效灵敏度，运行期间参数须保持不变。'
                           f'本次回读 enabled={enabled!r}, tool={tool!r}, sensitivity={sensitivity!r}') from error
        return signature

    def enable_direct_planning(self):
        """Opt in on a new, supervised batch connection, never on a read-only planner."""
        motion = self.config.motion
        if (self.initialized or self.activated or self.gripper_initialized or self.gripper_activated
                or self.carrying or self._at_contact or self._gripper_command_pending or self.direct_planning
                or not self.supervised or not self.supervised_pick_test or not self.continuous_paths
                or self.diagnose_remote_tcp or not callable(self.chain_canceled)
                or not motion.adaptive_observation or not motion.combine_transfer_motion
                or self.config.placement.offset_m != 0. or self.config.trial.verification_mode != 'manual'):
            raise ArmError('INVALID_DIRECT_PLAN')
        self._permission()
        self._permission(gripper=True)
        self._check_chain_cancel()
        self._idle(ready=True)
        self._check_configured_setup()
        self._direct_protection = self._check_direct_protection()
        self._event('direct_protection_verified', tool=self._direct_protection[1],
                    collision_sensitivity=self._direct_protection[-1])

    def _observation_lookahead(self, steps, xy):
        if xy is None:
            return steps
        xy = np.asarray(xy, dtype=float)
        if (not steps or any(s[0] != 'observation_move' for s in steps)
                or not self.supervised or not self.continuous_paths or self.diagnose_remote_tcp
                or not callable(self.chain_canceled) or not self.config.motion.adaptive_observation
                or self.carrying or self._gripper_command_pending or self._at_contact
                or xy.shape != (2,) or not np.isfinite(xy).all()):
            raise ArmError('INVALID_OBSERVATION_PREVIEW')
        _, observation, speed, acc = steps[-1]
        pickup = observation.copy()
        pickup[:2, 3] = xy
        return [*steps, ('coarse_pickup', pickup, speed, acc)]

    @staticmethod
    def check_direct_rates(steps, motion):
        for stage, _, speed, acceleration in steps:
            limit = motion.speed_m_s
            if getattr(motion, 'high_transit', False) and stage not in (
                    'observation', 'observation_move', 'pregrasp_transfer', 'pregrasp_rotation', 'transfer', 'park'):
                limit = min(limit, .040)
            if getattr(motion, 'mzi_speed_adaptive', False):
                from .sim_batch import ADAPTIVE_VERTICAL
                if stage in ADAPTIVE_VERTICAL:
                    limit = min(.200 if motion.mzi_speed_300 else .100, motion.speed_m_s)
                    if acceleration > .030:
                        raise ArmError('ACCELERATION_LIMIT', stage)
                elif stage in ('grasp_approach', 'trial_lift', 'release_height'):
                    approach, contact = (.040, .020) if motion.mzi_speed_300 else (.010, .005)
                    limit = min(limit, approach if stage == 'grasp_approach' else contact)
            if motion.mzi_fast_empty and stage in ('observation', 'observation_move', 'pregrasp_transfer', 'park'):
                limit = min(.050, 1.25 * limit)
            if stage in ('grasp_approach', 'trial_lift', 'release_height'):
                limit = min(limit, motion.approach_speed_m_s)
            if not 0. < speed <= limit:
                raise ArmError('SPEED_LIMIT', stage)
            if getattr(motion, 'mzi_speed_200', False) and speed > .040:
                if stage == 'transfer' and acceleration > .060:
                    raise ArmError('ACCELERATION_LIMIT', stage)
                if stage != 'pregrasp_rotation' and acceleration > .150:
                    raise ArmError('ACCELERATION_LIMIT', stage)
            if (getattr(motion, 'mzi_speed_100', False) and speed > .040
                    and stage != 'pregrasp_rotation' and acceleration > .030):
                raise ArmError('ACCELERATION_LIMIT', stage)
            if not 0. < acceleration <= motion.acceleration_m_s2:
                raise ArmError('ACCELERATION_LIMIT', stage)

    def plan_direct_chain(self, steps, *, coarse_pickup_xy=None, screen_transfer=None, forecast_lower_veto=False,
                          transfer_review=False, held_mm=None, repeat_lift_review=False):
        """Plan from measured joints. A disputed remote path needs a complete firmware check."""
        if not self.direct_planning:
            raise ArmError('DIRECT_MODE_REQUIRED')
        labels = tuple(name for name, _ in groupby(step[0] for step in steps))
        carry = ('lift', 'transfer', 'lower', 'release_height', 'retreat')
        pickup = ('grasp_approach', 'trial_lift') + carry
        empty = (('observation_move',), ('pregrasp_transfer',), ('park',),
                 pickup, ('grasp_clearance',) + pickup)
        allowed = (carry,) if self.carrying else empty
        if labels not in allowed or self._gripper_command_pending or self._at_contact:
            raise ArmError('INVALID_DIRECT_PLAN')
        self.check_direct_rates(steps, self.config.motion)
        self._check_chain_cancel()
        self._permission()
        self._permission(gripper=True)
        self._idle(ready=True)
        self._check_configured_setup()
        if self.carrying:
            self.check_held()
        start, _ = self.read_settled_pose()
        joints = self.read_joint_angles()
        path = self._observation_lookahead(steps, coarse_pickup_xy)
        started = self.clock()
        extra = {'screen_transfer': screen_transfer} if screen_transfer is not None else {}
        vetoes = []
        reviewable = screen_transfer is True and self._remote_lower(start, path)
        if ((held_mm is not None and (not self.carrying or not np.isfinite(held_mm)))
                or (repeat_lift_review and (held_mm is None or not reviewable))
                or (forecast_lower_veto and (not reviewable or self.carrying))
                or (transfer_review and not reviewable)):
            raise ArmError('INVALID_DIRECT_PLAN')
        if reviewable:
            extra['lower_vetoes'] = vetoes
        rows = self._continuous_chain(start, joints, path, live=False, **extra)
        if (not rows or len(rows) != len(path)
                or any(row.get('stage') != step[0] for row, step in zip(rows, path))):
            raise ArmError('DIRECT_PLAN_INCOMPLETE')
        stop_at = transfer_stop(steps, rows) if screen_transfer is not None else None
        radii = path_radii(start, steps, stop_at=stop_at)
        transfer_review = transfer_review or _transfer_veto(rows)
        if vetoes or forecast_lower_veto or transfer_review or repeat_lift_review:
            self._check_start(start, joints)
            self._event('lower_review_required', marker_id=self.config.vision.marker_id, carrying=self.carrying,
                        transfer_review=transfer_review, repeat_lift_review=repeat_lift_review,
                        forecast_veto=forecast_lower_veto, first_veto=vetoes[0] if vetoes else None,
                        step_count=len(steps))
            try:
                rows = self.preview_cartesian_chain(steps, screen_transfer=True, review_lower=True,
                                                    transfer_review=transfer_review, held_mm=held_mm)
            except ArmError as error:
                # Never reroute a failed review. Only a stationary entry speed
                # rejection can qualify for a fresh, slower, mandatory review.
                error.lower_review_failed = True
                error.transfer_review = transfer_review or getattr(error, 'transfer_review', False)
                raise
            self._check_start(start, joints)
            transfer_review = transfer_review or _transfer_veto(rows)
            if transfer_review:
                radii = _stop_at_transfer_points(steps, radii)
            if (len(rows) != len(steps) or any(
                    row.get('stage') != steps[i][0] or row.get('step_index') != i
                    or row.get('only_check_type') != preview_mode(i, len(steps))
                    or row.get('static_tcp_queried') is not True
                    or row.get('radius_mm') != radii.get(i, -1.)
                    or row.get('speed_mm_s') != round(steps[i][2] * 1000., 6)
                    or row.get('acceleration_mm_s2') != round(steps[i][3] * 1000., 6)
                    or row.get('target_tcp_mm_rad') != sdk_pose(steps[i][1])
                    or row.get('transfer_review') is not transfer_review
                    or row.get('lower_review_passed') is not True
                    for i, row in enumerate(rows))):
                raise ArmError('CONTROLLER_PREVIEW_INCOMPLETE')
            self._event('lower_review_passed', marker_id=self.config.vision.marker_id,
                        carrying=self.carrying, step_count=len(steps),
                        transfer_review=transfer_review)
            return rows
        rows = rows[:len(steps)]
        for index, row in enumerate(rows):
            source = start if index == 0 else steps[index - 1][1]
            row.update(step_index=index, radius_mm=radii.get(index, -1.), leg_start_tcp_m=source.tolist())
        if self.carrying:
            self.check_held()
        self._check_start(start, joints)
        self._event('direct_path_planned', first_segment=labels[0], controller_steps=0,
                    kinematic_steps=len(path), through_points=len(radii), carrying=self.carrying,
                    measured_start_joints_rad=joints.tolist(),
                    elapsed_seconds=round(self.clock() - started, 4))
        return rows

    def _require_batch_planner(self):
        if (self.authorize is not None or self.gripper_authorize is not None
                or not self.supervised or self.diagnose_remote_tcp or not callable(self.chain_canceled)
                or self.initialized or self.activated or self.gripper_initialized or self.gripper_activated
                or self.carrying or self._gripper_command_pending or self._at_contact or self.direct_planning):
            raise ArmError('INVALID_BATCH_PREVIEW')

    def plan_direct_batch(self, steps, *, entry_count):
        """Read-only nominal plan before START. This connection cannot execute a path."""
        self._require_batch_planner()
        motion = self.config.motion
        if (type(entry_count) is not int or not 0 < entry_count <= len(steps)
                or not self.continuous_paths or not motion.adaptive_observation
                or not motion.combine_transfer_motion or self.config.placement.offset_m != 0.
                or self.config.trial.verification_mode != 'manual'):
            raise ArmError('INVALID_BATCH_PREVIEW')
        self._check_chain_cancel()
        self._idle(ready=True)
        self._check_configured_setup()
        protection = self._check_direct_protection()
        start, _ = self.read_settled_pose()
        joints = self.read_joint_angles()
        started = self.clock()
        details = dict(first_segment=steps[0][0], kinematic_steps=len(steps), controller_steps=0,
                       entry_tcp_steps=entry_count)
        self._event('direct_batch_started', **details)
        try:
            rows = self._continuous_chain(start, joints, steps, live=False, tcp_prefix_count=entry_count)
            if (not rows or len(rows) != len(steps)
                    or any(row.get('stage') != steps[i][0] or 'only_check_type' in row
                           or (i < entry_count and row.get('static_tcp_queried') is not True)
                           for i, row in enumerate(rows))):
                raise ArmError('DIRECT_PLAN_INCOMPLETE')
            for i, row in enumerate(rows):
                row['step_index'] = i
        finally:
            self._require_batch_planner()
            self.read_settled_pose()
            self._check_start(start, joints)
            if self._check_direct_protection() != protection:
                raise ArmError('SELF_COLLISION_CHECK_UNAVAILABLE', '整轮规划期间保护参数发生变化')
        self._event('direct_batch_planned', **details, elapsed_seconds=round(self.clock() - started, 4))
        return rows

    def _check_review_state(self, carrying, start, joints, *, held_mm=None):
        self._permission()
        self._permission(gripper=True)
        self._check_start(start, joints)
        if (not self.initialized or not self.gripper_initialized or self.carrying != carrying
                or self._gripper_command_pending or self._at_contact):
            raise ArmError('INVALID_DIRECT_PLAN')
        if carrying:
            position = self.check_held()
            if held_mm is not None and abs(position - held_mm) > self.config.gripper.tolerance_mm:
                raise ArmError('GRIPPER_OPENING_CHANGED')
        else:
            status = self.gripper_status()
            grip = self.config.gripper
            if (status['fault'] or status['state'] != 'stopped'
                    or abs(status['position_mm'] - grip.open_mm) > grip.tolerance_mm):
                raise ArmError('GRIPPER_NOT_RELEASED')
        self._check_chain_cancel()

    def preview_cartesian_chain(self, steps, *, slow_after_s=None, firmware_prefix_count=None,
                                coarse_pickup_xy=None, screen_transfer=None, review_lower=False,
                                transfer_review=False, held_mm=None):
        """Check the chain from one measured seed. Only a read-only plan may defer firmware checks."""

        if (transfer_review or held_mm is not None) and not review_lower:
            raise ArmError('INVALID_DIRECT_PLAN')
        if coarse_pickup_xy is not None and (firmware_prefix_count is not None or slow_after_s is not None):
            raise ArmError('INVALID_OBSERVATION_PREVIEW')
        firmware_steps = steps
        kinematic_steps = self._observation_lookahead(steps, coarse_pickup_xy)
        if firmware_prefix_count is not None:
            if (type(firmware_prefix_count) is not int or not 0 < firmware_prefix_count <= len(steps)
                    or slow_after_s is not None):
                raise ArmError('INVALID_BATCH_PREVIEW')
            self._require_batch_planner()
            self._check_chain_cancel()
            firmware_steps = steps[:firmware_prefix_count]
        count = len(firmware_steps)
        if tuple(getattr(self.sdk, "version_number", ())) < (1, 11, 100):
            raise ArmError('CONTROLLER_PREVIEW_UNSUPPORTED')
        self._idle(ready=True)
        self._check_configured_setup()
        before, _ = self.read_settled_pose()
        joints = self.read_joint_angles()
        if not steps:
            raise ArmError("INVALID_PATH")
        carrying = self.carrying
        if review_lower:
            if (screen_transfer is not True or firmware_prefix_count is not None or slow_after_s is not None
                    or coarse_pickup_xy is not None or not self._remote_lower(before, steps)):
                raise ArmError('INVALID_DIRECT_PLAN')
            self.check_direct_rates(steps, self.config.motion)
            self._check_review_state(carrying, before, joints, held_mm=held_mm)
        # These are cached rich-report fields. Do not add another SDK request
        # between two virtual steps just to collect timing context.
        self._event('controller_preview_started', first_segment=steps[0][0], step_count=count,
                    kinematic_step_count=len(kinematic_steps),
                    firmware=list(self.sdk.version_number),
                    reduced_mode=getattr(self.sdk, 'is_reduced_mode', None),
                    tcp_speed_limit=getattr(self.sdk, 'tcp_speed_limit', None),
                    tcp_acc_limit=getattr(self.sdk, 'tcp_acc_limit', None),
                    tcp_jerk=getattr(self.sdk, 'tcp_jerk', None),
                    self_collision_params=getattr(self.sdk, 'self_collision_params', None))
        diagnostics = []
        preview_error = None
        started = self.clock()
        try:
            if self.supervised:
                extra = {'screen_transfer': screen_transfer} if screen_transfer is not None else {}
                if review_lower:
                    extra['lower_vetoes'] = []
                diagnostics = self._continuous_chain(before, joints, kinematic_steps, live=False, **extra)
                self._check_start(before, joints)
                if review_lower and (len(diagnostics) != count or any(
                        r.get('stage') != s[0] or r.get('static_tcp_queried') is not True
                        for r, s in zip(diagnostics, steps))):
                    raise ArmError('CONTROLLER_PREVIEW_INCOMPLETE')
            if firmware_prefix_count is not None or coarse_pickup_xy is not None:
                if (not diagnostics or len(diagnostics) != len(kinematic_steps)
                        or any(row.get('stage') != kinematic_steps[i][0] for i, row in enumerate(diagnostics))):
                    raise ArmError('CONTROLLER_PREVIEW_INCOMPLETE')
                diagnostics = diagnostics[:len(steps)]
                for i in range(count, len(steps)):
                    diagnostics[i]['step_index'] = i
            stop_at = transfer_stop(firmware_steps, diagnostics) if screen_transfer is not None else None
            radii = path_radii(before, firmware_steps, stop_at=stop_at) if self.continuous_paths else {}
            if review_lower and (transfer_review or _transfer_veto(diagnostics)):
                transfer_review = True
                radii = _stop_at_transfer_points(firmware_steps, radii)
            started_checks = self.clock()
            for index, (label, pose, speed, acceleration) in enumerate(firmware_steps):
                self._check_chain_cancel()
                if review_lower:
                    self._check_review_state(carrying, before, joints, held_mm=held_mm)
                if firmware_prefix_count is not None:
                    self._require_batch_planner()
                mode = preview_mode(index, count)
                source = before if index == 0 else steps[index-1][1]
                # The intended leg and displacement from the measured start
                # can differ substantially. Neither reveals the firmware seed.
                span = dict(radius_mm=radii.get(index, -1.),
                            distance_mm=round(float(np.linalg.norm(pose[:3, 3] - source[:3, 3])) * 1000., 3),
                            chain_start_distance_mm=round(float(np.linalg.norm(pose[:3, 3] - before[:3, 3])) * 1000., 3),
                            turn_deg=round(float(np.degrees(rotation_error(source, pose))), 3))
                checked_at = self.clock()
                try:
                    sample = (index < 2 and self.supervised and self.authorize is None
                              and self.gripper_authorize is None and callable(self.chain_canceled))
                    with _sample_sdk_waits(span, enabled=sample):
                        options = {'radius': radii[index]} if index in radii else {}
                        if review_lower and index == 0:
                            options.update(review_carrying=carrying, held_mm=held_mm)
                        self._preview_segment(label, pose, speed, acceleration, mode, before, joints, **options)
                        if review_lower:
                            raw = getattr(self.sdk, 'only_check_result', None)
                            if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)) or raw != 0:
                                raise ArmError('CONTROLLER_PREVIEW_INCOMPLETE', f'{label} check_result={raw}')
                except ArmError as error:
                    if error.code != 'SDK_ERROR' or getattr(error, 'vendor_method', None) != 'set_position':
                        raise
                    # Snapshot the check-only subcode before any more SDK calls.
                    # A generic SDK return (e.g. 1) does not identify the rejecting leg.
                    raw = getattr(self.sdk, 'only_check_result', None)
                    check_result = int(raw) if isinstance(raw, (int, np.integer)) and not isinstance(raw, bool) else None
                    xyz = np.round(pose[:3, 3] * 1000., 3).tolist()
                    record = dict(segment=label, step_index=index, only_check_type=mode, **span,
                                  vendor_code=error.vendor_code, check_result=check_result,
                                  check_seconds=round(self.clock() - checked_at, 4),
                                  measured_chain_start_xyz_mm=np.round(before[:3, 3] * 1000., 3).tolist(),
                                  xyz_mm=xyz, speed_mm_s=round(speed * 1000., 6),
                                  acceleration_mm_s2=round(acceleration * 1000., 6))
                    # Only mode 1 starts from the measured arm. Later checks
                    # use the firmware's intermediate posture, not these joints.
                    if index == 0:
                        record.update(start_tcp_mm_rad=sdk_pose(before),
                                      start_joints_deg=np.rad2deg(joints).tolist())
                    if diagnostics:
                        record['ik_peak_step_deg'] = float(np.rad2deg(diagnostics[index]['peak_joint_step_rad']))
                    self._event('controller_preview_failed', **record)
                    reason = {21: 'kinematic error', 24: 'speed exceeds limit'}.get(check_result)
                    detail = (f'check-only {label}, step={index}, mode={mode}, XYZ={xyz} mm, '
                              f'speed={speed * 1000.:g} mm/s, {error}, check_result={check_result}, '
                              f'check_seconds={record["check_seconds"]}')
                    if reason:
                        detail += f' ({reason})'
                    # Only known path/speed rejections may enter route selection or speed retry.
                    if error.vendor_code != 1 or check_result not in (21, 24):
                        error.preview_failure = record
                        error.args = (detail,)
                        raise
                    rejected = ArmError('CONTROLLER_PREVIEW_REJECTED', detail)
                    rejected.preview_failure = record
                    rejected.step_index = index
                    rejected.check_result = check_result
                    raise rejected from error
                if diagnostics:
                    if self.continuous_paths:
                        diagnostics[index]['leg_start_tcp_m'] = source.tolist()
                    if review_lower:
                        diagnostics[index].update(target_tcp_mm_rad=sdk_pose(pose),
                                                  transfer_review=transfer_review,
                                                  acceleration_mm_s2=round(acceleration * 1000., 6))
                    diagnostics[index].update(step_index=index, step_count=count, only_check_type=mode, **span,
                                              speed_mm_s=round(1000. * speed, 6),
                                              check_seconds=round(self.clock() - checked_at, 4))
                    self._event('controller_preview_checked', **diagnostics[index])
                    seconds = diagnostics[index]['check_seconds']
                    if slow_after_s is not None and seconds >= slow_after_s:
                        # Discard this partial chain. A replacement must start
                        # at mode 1 and pass every check including the final leg.
                        raise ArmError('BATCH_PREVIEW_SLOW', f'{label} 预检耗时 {seconds:.4f} 秒')
        except ArmError as error:
            preview_error = error
            if review_lower:
                error.transfer_review = transfer_review
            raise
        finally:
            try:
                self.read_settled_pose()
                self._check_start(before, joints)
                if review_lower:
                    self._check_review_state(carrying, before, joints, held_mm=held_mm)
                if firmware_prefix_count is not None:
                    self._require_batch_planner()
            except ArmError as status_error:
                if preview_error is not None:
                    status_error.args = (f'{status_error}; preceding preview: {preview_error}',)
                    if hasattr(preview_error, 'preview_failure'):
                        status_error.preview_failure = preview_error.preview_failure
                raise
        if review_lower:
            for row in diagnostics:
                row['lower_review_passed'] = True
        self._event('controller_preview_finished', first_segment=steps[0][0],
                    kinematic_steps=len(kinematic_steps), controller_steps=count, through_points=len(radii),
                    kinematics_seconds=round(started_checks - started, 4),
                    check_seconds=round(sum(row['check_seconds'] for row in diagnostics[:count]), 4),
                    elapsed_seconds=round(self.clock() - started, 4))
        return diagnostics

    def set_load_state(self, carrying):
        """Switch only to a fully specified, reviewed payload while stationary."""
        load = self.config.robot.loaded if carrying else self.config.robot.unloaded
        if not load.verified or load.mass_kg is None or load.center_of_gravity_mm is None:
            raise ArmError("TOOL_LOAD_UNCONFIGURED")
        self._permission()
        self._idle(ready=True)
        self.read_settled_pose()
        self._write("set_tcp_load", load.mass_kg, list(load.center_of_gravity_mm), wait=True)
        deadline = self.clock() + 2.
        while True:
            setup = self.read_controller_setup()
            if (abs(setup["tool_load_kg"] - load.mass_kg) <= .01
                    and np.allclose(setup["tool_center_of_gravity_mm"], load.center_of_gravity_mm, atol=1., rtol=0)):
                break
            if self.clock() >= deadline:
                raise ArmError("TOOL_LOAD_MISMATCH")
            self.pause(.05)
        self.carrying = carrying
        self._event("load_state", carrying=carrying, mass_kg=load.mass_kg,
                    center_of_gravity_mm=load.center_of_gravity_mm)

    def initialize_motion(self):
        self._permission()
        self.initialized = False
        self._idle()
        self._check_configured_setup()
        motion = self.config.motion
        if motion.speed_m_s is None or motion.acceleration_m_s2 is None:
            raise ArmError("MOTION_SAFETY_UNCONFIGURED", "speed and acceleration are required")
        tcp, _ = self.read_settled_pose()
        self.check_workspace(tcp)
        self._joint_limits(self.read_joint_angles())
        self._write("motion_enable", enable=True)
        self.state()
        self._write("set_mode", 0)
        self.state()
        self._write("set_state", 0)
        self.state(ready=True)
        self.initialized = True

    def _check_force(self):
        config = self.config.gripper
        if config.verified_max_force is None and self.supervised and self.supervised_force_authorized:
            return
        if config.verified_max_force is None or not 1 <= config.force <= min(config.verified_max_force, 100):
            raise ArmError("GRIPPER_FORCE_UNVERIFIED")

    def initialize_gripper(self):
        self._permission(gripper=True)
        self.gripper_initialized = False
        self._check_force()
        self._idle()
        self.read_settled_pose()
        self.read_gripper_position()
        self._write("set_gripper_enable", gripper=True, enable=True, check_baud=False)
        self.read_gripper_position()
        self.gripper_initialized = True

    def _ready(self):
        self._permission()
        if not self.initialized:
            raise ArmError("MOTION_NOT_INITIALIZED")
        self.state(ready=True)

    def _idle(self, *, ready=False):
        if self.state(ready=ready) not in (0, 2) or self._call("get_cmdnum") != 0:
            raise ArmError("ROBOT_NOT_IDLE")

    def _require_fast_empty(self):
        if not (self.config.motion.mzi_fast_empty and self.supervised and self.direct_planning
                and self.continuous_paths and callable(self.chain_canceled) and self.gripper_initialized
                and not self.carrying and not self._gripper_command_pending and not self._at_contact):
            raise ArmError('INVALID_EMPTY_TRAVEL')
        self._check_chain_cancel()
        status = self.gripper_status()
        grip = self.config.gripper
        if (status['fault'] or status['state'] != 'stopped'
                or not abs(status['position_mm'] - grip.open_mm) <= grip.tolerance_mm):
            raise ArmError('GRIPPER_NOT_RELEASED')

    def move_pose(self, pose, speed, deadline=None, monitor=None, *, contact=False, contact_first=False,
                  acceleration=None, via=(), expected_start=None, empty_stage=None):
        self.last_cartesian_prediction = None
        prediction = None
        verified = {}
        self._ready()
        if self._at_contact != bool(contact_first):
            raise ArmError("CONTACT_PATH_INVALID", "retreat requires the previous authorized contact approach")
        motion = self.config.motion
        if not 0 < speed <= (.050 if empty_stage is not None else motion.speed_m_s):
            raise ArmError("SPEED_LIMIT")
        acceleration = motion.acceleration_m_s2 if acceleration is None else acceleration
        if not 0 < acceleration <= motion.acceleration_m_s2:
            raise ArmError("ACCELERATION_LIMIT")
        current = self.read_tcp_pose()
        if empty_stage is not None:
            if (empty_stage not in ('observation_move', 'pregrasp_transfer', 'park')
                    or contact or contact_first or monitor is None or acceleration > .030):
                raise ArmError('INVALID_EMPTY_TRAVEL')
            self._require_fast_empty()
            before = current
            for point in (*via, pose):
                if not speed <= motion.empty_leg_speed(empty_stage, before, point):
                    raise ArmError('SPEED_LIMIT', empty_stage)
                before = point
        start_joints = self.read_joint_angles()
        self._joint_limits(start_joints)
        if expected_start is not None and (
                np.linalg.norm(current[:3, 3] - expected_start[:3, 3]) > motion.position_tolerance_m
                or rotation_error(current, expected_start) > motion.rotation_tolerance_rad):
            raise ArmError('CONTROLLER_PREVIEW_POSITION_CHANGED')
        if via:
            if (not self.continuous_paths or expected_start is None or not self.supervised or self.chain_canceled is None
                    or monitor is None or contact or contact_first
                    or not straight_stroke(current, [*via, pose], measured=True)):
                raise ArmError('CONTROLLER_PREVIEW_PATH_CHANGED')
        if contact or contact_first:
            # Retain the planned Z but take the same XY and orientation as the
            # latest measured start. Reject drift beyond the settled tolerance.
            pose = checked_transform(pose)
            if (np.linalg.norm(current[:2, 3] - pose[:2, 3]) > motion.position_tolerance_m
                    or rotation_error(current, pose) > motion.rotation_tolerance_rad):
                raise ArmError("CONTACT_PATH_INVALID", "start drifted from vertical contact reference")
            vertical_goal = current.copy()
            vertical_goal[2, 3] = pose[2, 3]
            pose = vertical_goal
        if self.supervised and self.chain_canceled is not None:
            self._check_configured_setup()
            if contact or contact_first:
                validate_path((current, pose), self.config, contact_last=contact, contact_first=contact_first,
                              carrying=self.carrying)
            legs = [("live", p, speed, acceleration) for p in (*via, pose)]
            try:
                from .joint_trace import CURRENT
                if getattr(CURRENT.get(), 'native', False) is True:
                    verified['verified_path'] = [(start_joints.copy(), current.copy())]
                prediction = self._continuous_chain(current, start_joints, legs, live=True, **verified)
            except ArmError as error:
                # Only a sampled geometry veto in this read-only block can
                # produce this marker. A start veto, a failed write, or a
                # fault while monitoring a queued stroke must never produce it.
                if (expected_start is not None and not self.carrying and not contact and not contact_first
                        and getattr(error, 'failed_sample', 0) > 0
                        and (error.code in {'TCP_LIMIT', 'JOINT_LIMIT', 'IK_BRANCH_CHANGE'}
                             or (getattr(error, 'vendor_method', None) == 'get_inverse_kinematics'
                                 and getattr(error, 'vendor_code', None) == 10))):
                    error.unissued_start = current.copy(), start_joints.copy()
                raise
            self._check_start(current, start_joints)
        else:
            self.check_path([current, pose], contact_last=contact, contact_first=contact_first)
        path_monitor = None
        timeout = motion.timeout_s
        nearest = [None for _ in via]
        if self.supervised:
            monitored_start, monitored_goal = current.copy(), pose.copy()
            delta = monitored_goal[:3,3] - monitored_start[:3,3]
            length2 = float(delta @ delta)
            rv = Rotation.from_matrix(monitored_start[:3,:3].T @ monitored_goal[:3,:3]).as_rotvec()
            angle2 = float(rv @ rv)
            timeout = supervised_cartesian_timeout(np.sqrt(length2), speed, np.sqrt(angle2), minimum_s=timeout)
            def path_monitor(actual):
                position_progress = np.clip(float((actual[:3,3]-monitored_start[:3,3]) @ delta)/length2, 0, 1) if length2 else 0.
                rotation_progress = position_progress
                if length2 <= motion.position_tolerance_m ** 2 and angle2 > 0:
                    actual_rv = Rotation.from_matrix(monitored_start[:3,:3].T @ actual[:3,:3]).as_rotvec()
                    rotation_progress = np.clip(float(actual_rv @ rv)/angle2, 0, 1)
                expected = transform(monitored_start[:3,:3] @ Rotation.from_rotvec(rotation_progress*rv).as_matrix(),
                                     monitored_start[:3,3] + position_progress*delta)
                position_error = np.linalg.norm(actual[:3,3]-expected[:3,3])
                orientation_error = rotation_error(actual, expected)
                if position_error > .003 or orientation_error > np.deg2rad(1):
                    raise ArmError('UNEXPECTED_PATH_DEVIATION',
                                   f'position={position_error * 1000:.3f} mm, orientation={np.rad2deg(orientation_error):.3f} deg')
                # Only sample cached reports. A nearby speed is evidence for
                # tuning, not proof of uninterrupted motion between reports.
                if via and self.report_time is not None:
                    speed_mm_s = getattr(self.sdk, 'realtime_tcp_speed', None)
                    if isinstance(speed_mm_s, (float, int, np.number)) and np.isfinite(speed_mm_s):
                        for i, middle in enumerate(via):
                            gap = float(np.linalg.norm(actual[:3,3] - middle[:3,3])) * 1000.
                            if nearest[i] is None or gap < nearest[i]['distance_mm']:
                                nearest[i] = dict(distance_mm=gap, speed_mm_s=abs(float(speed_mm_s)),
                                                  report_age_s=max(0., self.clock() - self.report_time))
        # Live IK can take several seconds. Recheck the hold after planning,
        # before issuing the first motion command for this loaded leg.
        if self.supervised and self.carrying and monitor is not None:
            monitor()
        if empty_stage is not None:
            # Check the measured opening again after the live IK sweep.
            self._require_fast_empty()
        self._before_motion(deadline)
        if getattr(motion, 'mzi_sim_control', False):
            if contact or contact_first or empty_stage is not None:
                raise ArmError('INVALID_SIM_DISPATCH')
            from .sim_dispatch import dispatch
            return dispatch(self, current, start_joints, pose, speed, acceleration,
                            monitor=monitor, path_monitor=path_monitor, deadline=deadline, **verified)
        # One stationary start and one final wait. Do not enter a new stage
        # or queue through any corner. The CLI stops the arm on partial failure.
        for i, point in enumerate((*via, pose)):
            if via:
                self._check_chain_cancel()
                if deadline is not None and self.clock() >= deadline:
                    raise ArmError('ALIGNMENT_TIMEOUT')
                if i:
                    self._ready()
                    self._check_configured_setup()
                    monitor()
                    sample = self.read_tcp_pose()
                    path_monitor(sample)
                    self.check_workspace(sample)
                    self._joint_limits(self.read_joint_angles())
                    self._check_chain_cancel()
            self._write("set_position", *sdk_pose(point), speed=speed * 1000., mvacc=acceleration * 1000.,
                        radius=0. if i < len(via) else -1., wait=False, is_radian=True)
        result = self.wait_until_motion_complete(deadline, pose=pose, monitor=monitor, timeout=timeout,
                                                 path_monitor=path_monitor,
                                                 contact=contact or contact_first)
        self.check_workspace(result[0], contact=contact)
        if via:
            self._event("through_point_feedback", nearest=nearest)
        self._at_contact = bool(contact)
        if isinstance(prediction, np.ndarray):
            self.last_cartesian_prediction = prediction.copy()
        return result

    def _forward_pose(self, joints):
        target = np.asarray(self._call("get_forward_kinematics", joints.tolist(), input_is_radian=True,
                                       return_is_radian=True), dtype=float)
        if target.shape != (6,) or not np.isfinite(target).all():
            raise ArmError("INVALID_KINEMATICS")
        if self._last_query and self._last_query["method"] == "get_forward_kinematics":
            self._last_query.setdefault("xyz_mm", target[:3].copy())
        return transform(Rotation.from_euler("xyz", target[3:]).as_matrix(), target[:3] / 1000.)

    def _check_j7_tcp(self, actual, pose, orientation=None):
        position_tol = self.config.motion.position_tolerance_m
        angle_tol = self.config.motion.rotation_tolerance_rad
        if (np.linalg.norm(pose[:3, 3] - actual[:3, 3]) > position_tol
                or np.linalg.norm(pose[:3, 2] - [0, 0, -1]) > 2 * np.sin(angle_tol / 2)
                or (orientation is not None and (rotation_error(pose, orientation) > angle_tol
                    or np.linalg.norm(pose[:3, 3] - orientation[:3, 3]) > position_tol))):
            raise ArmError('J7_TCP_MISMATCH')
        self.check_workspace(pose)
        if not self.supervised and self._call("is_tcp_limit", sdk_pose(pose), is_radian=True) is not False:
            raise ArmError("TCP_LIMIT")

    def plan_j7(self, poses, emit, monitor, *, manual=False):
        """Read-only wrist sweep. Its projected joints never authorize a command."""
        self._permission()
        if not manual:
            self._ready()
        self._idle(ready=True)
        self._check_configured_setup()
        actual, timestamp = self.read_settled_pose()
        joints = self.read_joint_angles()
        motion = self.config.motion
        self._check_j7_tcp(actual, actual)
        start_fk = self._forward_pose(joints)
        self._check_j7_tcp(actual, start_fk, actual)
        # A virtual FK probe establishes the sign without moving the hardware.
        probe = joints.copy()
        probe[6] += .01
        probe_rotation = Rotation.from_matrix(start_fk[:3, :3].T @ self._forward_pose(probe)[:3, :3]).as_rotvec()
        if abs(abs(probe_rotation[2]) - .01) > .001 or np.linalg.norm(probe_rotation[:2]) > .001:
            raise ArmError('J7_AXIS_MISMATCH')
        sign = np.sign(probe_rotation[2])
        candidates = []
        for pose in poses:
            yaw = Rotation.from_matrix(actual[:3, :3].T @ pose[:3, :3]).as_euler('xyz')[2]
            # Farther turns in the same direction traverse the nearer solution.
            candidates.extend((joints[6] + sign * yaw + turn * 2 * np.pi, pose)
                              for turn in (0, -1, 1))
        candidates.sort(key=lambda item: abs(item[0] - joints[6]))
        emit({'event': 'j7_candidates', 'current_j7_deg': float(np.rad2deg(joints[6])),
              'candidate_j7_deg': [float(np.rad2deg(angle)) for angle, _ in candidates]})
        for angle, pose in candidates:
            goal = joints.copy()
            goal[6] = angle
            try:
                steps = max(1, ceil(abs(angle - joints[6]) / motion.path_step_rad))
                for row in np.linspace(joints, goal, steps + 1):
                    monitor()
                    if motion.joint_min_rad is not None and motion.joint_max_rad is not None:
                        bad = np.flatnonzero((row < motion.joint_min_rad) | (row > motion.joint_max_rad))
                        if len(bad):
                            raise ArmError('JOINT_LIMIT', ', '.join(f'J{i+1}' for i in bad))
                    if self._limit_feedback('joint', row.tolist()):
                        if np.array_equal(row, joints):
                            raise ArmError('J7_START_JOINT_LIMIT', f'angles_deg={np.rad2deg(row).tolist()}')
                        raise ArmError('JOINT_LIMIT', f'J7 at {np.rad2deg(row[6]):.3f} deg')
                    self._check_j7_tcp(actual, self._forward_pose(row))
                self._check_j7_tcp(actual, self._forward_pose(goal), pose)
            except ArmError as error:
                if error.code not in {'JOINT_LIMIT', 'TCP_LIMIT', 'J7_TCP_MISMATCH', 'WORKSPACE_LIMIT',
                                      'CORRIDOR_LIMIT', 'TCP_MINIMUM_HEIGHT', 'TOOL_ENVELOPE_LIMIT'}:
                    raise
                emit({'event': 'j7_candidate_rejected', 'target_j7_deg': float(np.rad2deg(angle)), 'reason': str(error)})
                continue
            break
        else:
            raise ArmError('NO_SAFE_J7_ROTATION', 'see j7_candidate_rejected for candidate and limit details')
        return WristPlan(actual, timestamp, joints, goal, pose)

    def rotate_j7(self, poses, emit, monitor, *, manual=False, confirm=None, empty_pregrasp=False):
        """Rotate solely about J7 using measured joints and controller FK."""
        actual, timestamp, joints, goal, pose = self.plan_j7(poses, emit, monitor, manual=manual)
        angle = goal[6]
        motion = self.config.motion
        speed = motion.max_joint_speed_rad_s
        if empty_pregrasp:
            if manual or not abs(actual[2, 3] - OBSERVATION_TCP_Z_M) <= min(.001, motion.position_tolerance_m):
                raise ArmError('INVALID_EMPTY_TRAVEL')
            speed = motion.empty_j7_rad_s
        emit({'event': 'j7_selected', 'current_j7_deg': float(np.rad2deg(joints[6])),
              'target_j7_deg': float(np.rad2deg(angle)), 'delta_j7_deg': float(np.rad2deg(angle - joints[6])),
              'speed_rad_s': speed})
        if abs(angle - joints[6]) < 1e-8:
            self._check_j7_tcp(actual, actual, pose)
            return (actual, timestamp), pose
        if confirm is not None and confirm(actual, pose) is not True:
            raise ArmError('MOTION_UNAUTHORIZED', 'J7 path clearance not confirmed')
        monitor()
        if empty_pregrasp:
            self._require_fast_empty()
        self._before_motion(None)
        latest = self.read_joint_angles()
        if not np.allclose(latest, joints, atol=.001, rtol=0):
            raise ArmError('START_POSE_CHANGED', 'joints moved after J7 planning')
        def watch():
            monitor()
            feedback = self.read_joint_angles()
            if (np.max(np.abs(feedback[:6] - joints[:6])) > motion.joint_tolerance_rad
                    or not min(joints[6], angle) - motion.joint_tolerance_rad <= feedback[6]
                    <= max(joints[6], angle) + motion.joint_tolerance_rad):
                raise ArmError('UNEXPECTED_PATH_DEVIATION', 'joint feedback departed from J7 path')
        if getattr(motion, 'mzi_sim_control', False):
            if manual or empty_pregrasp:
                raise ArmError('INVALID_SIM_DISPATCH')
            from .sim_dispatch import dispatch
            settled = dispatch(self, actual, joints, pose, motion.speed_m_s, motion.acceleration_m_s2,
                               monitor=watch, path_monitor=lambda p: self._check_j7_tcp(actual, p),
                               wrist_goal=goal)
            self._check_j7_tcp(actual, settled[0], pose)
            return settled, pose
        self._write('set_servo_angle', servo_id=7, angle=float(angle), is_radian=True, wait=False,
                    speed=speed, mvacc=motion.joint_acceleration_rad_s2)
        settled = self._wait_until_stationary(joints=goal, monitor=watch,
                                             path_monitor=lambda p: self._check_j7_tcp(actual, p),
                                             timeout=max(motion.timeout_s, 2 * abs(angle - joints[6]) / speed + 10),
                                             validate_motion=True, manual=manual)
        self._check_j7_tcp(actual, settled[0], pose)
        return settled, pose

    def move_joints(self, joints, speed, deadline=None):
        self._ready()
        if self._at_contact:
            raise ArmError("CONTACT_PATH_INVALID")
        joints = np.asarray(joints, dtype=float)
        self._joint_limits(joints)
        current = self.read_joint_angles()
        self._joint_limits(current)
        self.check_workspace(self.read_tcp_pose())
        motion = self.config.motion
        if not 0 < speed <= motion.max_joint_speed_rad_s:
            raise ArmError("SPEED_LIMIT")
        if self._call("is_joint_limit", joints.tolist(), is_radian=True) is not False:
            raise ArmError("JOINT_LIMIT")
        steps = max(1, ceil(np.max(np.abs(joints - current)) / motion.path_step_rad))
        for sample in np.linspace(current, joints, steps + 1):
            self.check_workspace(self._forward_pose(sample))
        self._before_motion(deadline)
        self._write("set_servo_angle", angle=joints.tolist(), speed=speed, mvacc=motion.joint_acceleration_rad_s2,
                    wait=False, is_radian=True)
        return self.wait_until_motion_complete(deadline, joints=joints)

    def _before_motion(self, deadline):
        if deadline is not None and self.clock() >= deadline:
            raise ArmError("ALIGNMENT_TIMEOUT")
        self._idle(ready=True)

    def read_settled_pose(self):
        """Read stationary controller pose without acquiring motion or gripper permission."""
        self._idle()
        return self._wait_until_stationary(validate_motion=False)

    def wait_until_motion_complete(self, deadline=None, *, pose=None, joints=None, monitor=None, contact=False,
                                   timeout=None, path_monitor=None):
        return self._wait_until_stationary(deadline, pose=pose, joints=joints, monitor=monitor,
                                           timeout=timeout, path_monitor=path_monitor,
                                           contact=contact, validate_motion=True)

    def _wait_until_stationary(self, deadline=None, *, pose=None, joints=None, monitor=None,
                               contact=False, validate_motion, timeout=None, path_monitor=None, manual=False):
        motion = self.config.motion
        end = self.clock() + (motion.timeout_s if timeout is None else timeout)
        if deadline is not None:
            end = min(end, deadline)
        previous = None
        last_speed_report = self.report_time
        speed_samples = 0
        peak_tcp_mm_s = 0.
        peak_joint_rad_s = np.zeros(7)
        record_speed = self.emit is not None and (pose is not None or joints is not None)
        while self.clock() < end:
            if validate_motion:
                if manual:
                    self._permission()
                    self.state(ready=True)
                else:
                    self._ready()
            else:
                self._idle()
            if monitor is not None:
                monitor()
            current = self.read_tcp_pose()
            if path_monitor is not None:
                path_monitor(current)
            angles = self.read_joint_angles()
            now = self.clock()
            if validate_motion:
                self.check_workspace(current, contact=contact)
                self._joint_limits(angles)
                if contact and pose is not None and (
                    np.linalg.norm(current[:2, 3] - pose[:2, 3]) > motion.position_tolerance_m
                    or rotation_error(current, pose) > motion.rotation_tolerance_rad
                ):
                    raise ArmError("CONTACT_PATH_INVALID", "measured pose departed from vertical contact segment")
            if self.monitor is not None:
                report = self.report or {}
                self.monitor.sample(now, {"target_tcp": pose.tolist() if pose is not None else None,
                    "actual_tcp": current.tolist(), "joint_angles": angles.tolist(),
                    "controller_state": report.get("state"), "controller_error": report.get("error_code"),
                    "controller_warning": report.get("warn_code"),
                    "controller_report_age_s": max(0., now - self.report_time) if self.report_time is not None else None,
                    "gripper_position": self.last_gripper_position,
                    "gripper_error": self.last_gripper_error,
                    "gripper_observed_at": self.last_gripper_observed_at})
            report_time = self.report_time
            if record_speed and report_time is not None and report_time != last_speed_report:
                last_speed_report = report_time
                tcp = getattr(self.sdk, "realtime_tcp_speed", np.nan)
                joints_speed = getattr(self.sdk, "realtime_joint_speeds", ())
                if len(joints_speed) == 7 and np.isfinite([tcp, *joints_speed]).all():
                    peak_tcp_mm_s = max(peak_tcp_mm_s, abs(tcp))
                    peak_joint_rad_s = np.maximum(peak_joint_rad_s, np.abs(joints_speed))
                    speed_samples += 1
            idle = self.state(ready=validate_motion) in (0, 2) and self._call("get_cmdnum") == 0
            at_pose = pose is None or (np.linalg.norm(current[:3, 3] - pose[:3, 3]) <= motion.position_tolerance_m
                                      and rotation_error(current, pose) <= motion.rotation_tolerance_rad)
            at_joints = joints is None or np.max(np.abs(angles - joints)) <= motion.joint_tolerance_rad
            if idle and at_pose and at_joints and previous is not None and now < end:
                last, last_angles, last_time = previous
                dt = now - last_time
                if (dt >= .035 and np.linalg.norm(current[:3, 3] - last[:3, 3]) <= motion.settle_speed_m_s * dt
                        and rotation_error(last, current) <= motion.settle_speed_rad_s * dt
                        and np.max(np.abs(angles - last_angles)) <= motion.settle_speed_rad_s * dt):
                    if speed_samples:
                        self._event("motion_speed_feedback", samples=speed_samples,
                                    peak_tcp_mm_s=peak_tcp_mm_s, peak_j7_deg_s=float(np.rad2deg(peak_joint_rad_s[6])),
                                    peak_joint_deg_s=np.rad2deg(peak_joint_rad_s).tolist())
                    return current, self.clock()
            previous = (current, angles, now) if idle and at_pose and at_joints else None
            self.pause(.05)
        raise ArmError("ALIGNMENT_TIMEOUT" if deadline is not None and self.clock() >= deadline else "MOTION_NOT_SETTLED")

    def stop(self):
        """Attempt a latched controller stop after this session has written to the arm."""
        if not (self.activated or self.gripper_activated):
            return False
        self.initialized = False
        self.gripper_initialized = False
        self._call("set_state", 4)
        if self._call("get_state") != 4:
            return False
        first_pose = self.read_tcp_pose()
        first_joints = self.read_joint_angles()
        first_time = self.clock()
        self.pause(.1)
        second_pose = self.read_tcp_pose()
        second_joints = self.read_joint_angles()
        elapsed = self.clock() - first_time
        if elapsed < .035 or self._call("get_state") != 4:
            return False
        if self.report_time is not None and self.clock() - self.report_time > .5:
            return False
        limits = self.config.motion
        # The controller stop has no documented independent G2 motor stop. A
        # failed or interrupted vendor wait leaves the gripper state unknown.
        return bool(not self._gripper_command_pending
                    and np.linalg.norm(first_pose[:3, 3] - second_pose[:3, 3]) <= limits.settle_speed_m_s * elapsed
                    and rotation_error(first_pose, second_pose) <= limits.settle_speed_rad_s * elapsed
                    and np.max(np.abs(first_joints - second_joints)) <= limits.settle_speed_rad_s * elapsed)

    def read_gripper_position(self):
        value = self._call("get_gripper_g2_position", check_baud=False)
        fault = self._call("get_gripper_err_code", check_baud=False)
        self.last_gripper_position = value if isinstance(value, (int, float)) and np.isfinite(value) else None
        self.last_gripper_error = fault
        self.last_gripper_observed_at = datetime.now(timezone.utc).isoformat()
        self._event("gripper_feedback", opening_mm=self.last_gripper_position, gripper_fault=fault)
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float)) or not 0 <= value <= 84 or fault != 0:
            error = ArmError("GRIPPER_FEEDBACK_INVALID", f"position={value!r}, fault={fault!r}")
            error.gripper_fault = fault
            raise error
        return float(value)

    def gripper_status(self):
        for name in ("get_gripper_status", "get_gripper_version", "get_gripper_g2_position", "get_gripper_err_code"):
            if not callable(getattr(self.sdk, name, None)):
                raise ArmError("GRIPPER_STATUS_UNSUPPORTED", name)
        if self.gripper_version is None:
            version = self._call("get_gripper_version")
            if not isinstance(version, str) or len(version.split('.')) != 3 or any(not part.isdigit() for part in version.split('.')):
                raise ArmError("GRIPPER_VERSION_INVALID")
            if tuple(map(int, version.split('.'))) < (3, 4, 3):
                raise ArmError("GRIPPER_STATUS_UNSUPPORTED", f"firmware {version} requires >= 3.4.3")
            self.gripper_version = version
        raw = self._call("get_gripper_status")
        if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, np.integer)) or not 0 <= raw <= 65535:
            raise ArmError("GRIPPER_STATUS_INVALID")
        state = int(raw) & 3
        if state == 3:
            raise ArmError("GRIPPER_STATUS_INVALID")
        position = self._call("get_gripper_g2_position", check_baud=False)
        fault = self._call("get_gripper_err_code", check_baud=False)
        if (isinstance(position, (bool, np.bool_)) or not isinstance(position, (int, float))
                or not np.isfinite(position) or not 0 <= position <= 84
                or isinstance(fault, (bool, np.bool_)) or not isinstance(fault, (int, np.integer))):
            raise ArmError('GRIPPER_FEEDBACK_INVALID')
        self.last_gripper_position, self.last_gripper_error = float(position), int(fault)
        self.last_gripper_observed_at = datetime.now(timezone.utc).isoformat()
        return {"version": self.gripper_version, "raw_status": int(raw),
                "state": ("stopped", "moving", "grasping")[state],
                "enabled": ((int(raw) >> 2) & 3) == 2, "position_mm": float(position),
                "fault": int(fault)}

    def g2_probe_sample(self):
        """Read the G2 monitoring registers through the SDK, without register writes."""
        status = self.gripper_status()
        # Read status, speed, Q-axis current and bus current in one transaction.
        response = self._call("set_rs485_data", [8, 3, 0, 0, 0, 4], min_res_len=11)
        if (not isinstance(response, (list, bytes, bytearray)) or len(response) != 11
                or list(response[:3]) != [8, 3, 8]):
            raise ArmError("G2_MONITOR_RESPONSE_INVALID")
        words = [int.from_bytes(bytes(response[i:i + 2]), "big") for i in (3, 5, 7, 9)]
        return {**status, "register_status": words[0], "speed_raw": words[1],
                "q_axis_current_raw": words[2], "bus_current_raw": words[3]}

    def check_held(self):
        supervised_test = self.supervised and self.supervised_pick_test
        status = self.g2_probe_sample() if supervised_test else self.gripper_status()
        self._event('gripper_status', **status)
        position = status["position_mm"]
        if status["fault"] != 0:
            raise ArmError('GRIPPER_FEEDBACK_INVALID', f"fault={status['fault']}")
        limits = self.config.gripper.held_mm
        if ((not supervised_test and not status["enabled"]) or status["state"] != "grasping"
                or (limits is not None and not limits[0] <= position <= limits[1])):
            raise ArmError("GRIPPER_CLOSE_FAILED", f"raw_status={status['raw_status']}, state={status['state']}, enabled={status['enabled']}, position_mm={position}, fault={status['fault']}")
        if supervised_test:
            config = self.config.gripper
            if not config.close_mm < position < config.open_mm - config.tolerance_mm:
                raise ArmError('GRIPPER_CLOSE_FAILED', f'implausible held opening: {position} mm')
            if (status['register_status'] & 3 != 2
                    or not status['q_axis_current_raw'] or not status['bus_current_raw']):
                raise ArmError('GRIPPER_ACTIVE_HOLD_UNCONFIRMED')
        return position

    def grip_position(self, target):
        """Issue one bounded G2 position command after confirming the arm is stationary."""
        self._permission(gripper=True)
        if not self.gripper_initialized:
            raise ArmError("GRIPPER_NOT_INITIALIZED")
        self._check_force()
        config = self.config.gripper
        if (type(target) is not int or not 0 <= target <= 84 or not 15 <= config.speed_mm_s <= 225
                or not 0 < config.timeout_s <= 10):
            raise ArmError("INVALID_GRIPPER_COMMAND")
        before, _ = self.read_settled_pose()
        self.read_gripper_position()
        self._write("set_gripper_g2_position", target, gripper=True,
                    speed=config.speed_mm_s, force=config.force, wait=True,
                    timeout=config.timeout_s, check_baud=False, wait_motion=False)
        self._permission(gripper=True)
        result = self.read_settled_pose()
        motion = self.config.motion
        if (np.linalg.norm(result[0][:3, 3] - before[:3, 3]) > motion.position_tolerance_m
                or rotation_error(before, result[0]) > motion.rotation_tolerance_rad):
            raise ArmError("MOTION_NOT_SETTLED", "TCP changed during gripper command")
        self.read_gripper_position()
        return result

    def open_gripper(self):
        config = self.config.gripper
        settled = self.grip_position(config.open_mm)
        if abs(self.read_gripper_position() - config.open_mm) > config.tolerance_mm:
            raise ArmError("GRIPPER_OPEN_FAILED")
        return settled

    def close_gripper(self):
        settled = self.grip_position(self.config.gripper.close_mm)
        self.check_held()
        return settled
