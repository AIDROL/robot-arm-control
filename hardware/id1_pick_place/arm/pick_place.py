"""Common pick/place workflow for hardware and offline devices.

Adapted from Platform toolkits/arm/pick_place.py at 527c3819f0e8fbd2bbd766d043a9b987a93c420d.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol

import numpy as np

from .camera import FreshFrames
from .geometry import (
    ArmError,
    checked_transform,
    grasp_pose,
    observation_pose,
    nominal_observation_pose,
    OBSERVATION_TCP_Z_M,
    release_pose,
    rotation_error,
    translated,
    trial_depth,
    yaw_of,
)
from .perception import MarkerTracker
from .pregrasp import align_rgb, measure_marker, rotate_target, select_target


def utc():
    return datetime.now(timezone.utc).isoformat()


def at_z(pose, z):
    target = pose.copy()
    target[2, 3] = z
    return target


class CoarseLocator(Protocol):
    def source_xy_m(self) -> tuple[float, float]: ...


@dataclass(frozen=True)
class PlacementObservation:
    """Future external observation of the marker center in SI units."""

    object_id: str
    x: float
    y: float
    z: float
    roll: float
    pitch: float
    yaw: float
    frame_id: str
    timestamp: datetime
    calibration_id: str
    validity: bool


class PlacementVerifier(Protocol):
    def observe_placement(self, object_id: str, not_before: datetime) -> PlacementObservation: ...


@dataclass(frozen=True)
class PickRecord:
    marker_id: int
    pick_tcp: np.ndarray
    tcp_from_marker: np.ndarray
    raised_tcp: np.ndarray
    raised_joints_rad: np.ndarray
    gripper_mm: float
    pose_source: str = "observed"

    def to_dict(self):
        result = {
            "marker_id": self.marker_id,
            "pick_tcp": self.pick_tcp.tolist(),
            "tcp_from_marker": self.tcp_from_marker.tolist(),
            "raised_tcp": self.raised_tcp.tolist(),
            "raised_joints_rad": self.raised_joints_rad.tolist(),
            "gripper_mm": self.gripper_mm,
        }
        if self.pose_source != "observed":
            result["pose_source"] = self.pose_source
        return result

    @classmethod
    def from_dict(cls, data):
        try:
            if not isinstance(data, dict) or set(data) not in (set(cls.__dataclass_fields__), set(cls.__dataclass_fields__) - {"pose_source"}):
                raise ValueError("pick record fields")
            source = data.get("pose_source", "observed")
            if source not in {"observed", "pregrasp_estimate"}:
                raise ValueError("pick pose source")
            marker, gripper = data["marker_id"], data["gripper_mm"]
            joints = np.asarray(data["raised_joints_rad"], dtype=float)
            if (type(marker) is not int or marker < 0 or type(gripper) not in (int, float)
                    or not np.isfinite(gripper) or not 0 <= gripper <= 84
                    or joints.shape != (7,) or not np.isfinite(joints).all()):
                raise ValueError("pick record values")
            return cls(marker, checked_transform(data["pick_tcp"]),
                       checked_transform(data["tcp_from_marker"]), checked_transform(data["raised_tcp"]),
                       joints, float(gripper), source)
        except (TypeError, ValueError, ArmError) as error:
            raise ArmError("INVALID_PICK_RECORD") from error


class PickPlace:
    def __init__(self, config, arm, camera, emit, canceled=lambda: False,
                 *, allow_negative_release=False, coarse_locator: CoarseLocator | None = None, confirm_lift=None,
                 confirm_motion=None, auto_once=False):
        self.config, self.arm = config, arm
        self.frames = FreshFrames(camera)
        self.emit, self.canceled = emit, canceled
        self.allow_negative_release = allow_negative_release
        self.coarse_locator = coarse_locator
        self.confirm_lift = confirm_lift if confirm_lift is not None else getattr(arm, "confirm_lift", None)
        self.confirm_motion = confirm_motion
        self.auto_once = auto_once
        self._confirmed_motion_stages = set()
        self._stage_paths = {}
        self.tracker = self._tracker()
        self.iterations = 0
        self.current_phase = "preflight"
        self.motion_completed = False
        self.grasp_verified = False
        self.object_gripped = False
        self.lift_completed = False
        self.object_lifted = False
        self.placement_confirmed = False

    def _tracker(self, locked_id=None):
        vision = self.config.vision
        return MarkerTracker(vision.marker_dictionary, vision.marker_selection, vision.marker_id,
                             locked_id=locked_id)

    def _source_xy(self):
        values = (self.coarse_locator.source_xy_m() if self.coarse_locator is not None
                  else self.config.task.source_xy_m)
        if values is None:
            raise ArmError("TASK_SOURCE_REQUIRED")
        result = np.asarray(values, dtype=float)
        if result.shape != (2,) or not np.isfinite(result).all():
            raise ArmError("INVALID_COARSE_XY")
        return result

    def _check_cancel(self):
        if self.canceled():
            raise ArmError("JOB_CANCELED")

    @contextmanager
    def phase(self, name):
        self.current_phase = name
        if self.arm.monitor is not None:
            self.arm.monitor.phase = name
        started = self.arm.clock()
        row = {"stage": name, "started_at": utc()}
        self.emit({**row, "event": "started"})
        details = {}
        try:
            self._check_cancel()
            yield details
        except BaseException as error:
            details.update(error=str(error), error_code=getattr(error, "code", type(error).__name__))
            for key in ("vendor_method", "vendor_code", "gripper_fault", "controller_faults"):
                if hasattr(error, key):
                    details[key] = getattr(error, key)
            raise
        finally:
            self.emit({**row, **details, "event": "ended", "ended_at": utc(),
                       "duration_s": self.arm.clock() - started})

    def _pose_matches(self, first, second):
        limits = self.config.motion
        return (np.linalg.norm(first[:3, 3] - second[:3, 3]) <= limits.position_tolerance_m
                and rotation_error(first, second) <= limits.rotation_tolerance_rad)

    def _motion_watch(self, check_held):
        self._check_cancel()
        if check_held:
            self.arm.check_held()

    def _move(self, name, goal, *, speed=None, check_held=False, deadline=None,
              contact=False, contact_first=False, acceleration=None):
        with self.phase(name) as details:
            self._motion_watch(check_held)
            if self.arm.supervised:
                stage = {'observation_move': 'observation', 'align_correction': 'align',
                         'grasp_clearance': 'grasp_approach',
                         'pregrasp_transfer': 'pregrasp_transfer', 'pregrasp_rotation': 'pregrasp_transfer'}.get(name, name)
                if stage not in self._confirmed_motion_stages:
                    start = self.arm.read_tcp_pose()
                    if self.confirm_motion is None or self.confirm_motion(stage, start, goal) is not True:
                        raise ArmError('MOTION_UNAUTHORIZED')
                    self._confirmed_motion_stages.add(stage)
                self._check_cancel()
            limit = self.config.motion.speed_m_s
            speed = limit if speed is None else speed
            details.update(target_tcp_m=goal.tolist(), speed_m_s=speed, acceleration_m_s2=acceleration)
            initial_joints = self.arm.read_joint_angles() if name == 'pregrasp_rotation' else None
            motion_started = self.arm.clock()
            joint7_samples = [(motion_started, float(initial_joints[6]))] if initial_joints is not None else []
            def watch():
                self._motion_watch(check_held)
                if initial_joints is not None:
                    joint7_samples.append((self.arm.clock(), float(self.arm.read_joint_angles()[6])))
            sample = self.arm.move_pose(goal, speed, deadline=deadline,
                                        monitor=watch,
                                        contact=contact, contact_first=contact_first,
                                        acceleration=acceleration)
            details.update(actual_tcp_m=sample[0].tolist(),
                           actual_joints_rad=self.arm.read_joint_angles().tolist())
            if initial_joints is not None:
                elapsed = self.arm.clock() - motion_started
                delta = details['actual_joints_rad'][6] - initial_joints[6]
                joint7_samples.append((self.arm.clock(), details['actual_joints_rad'][6]))
                rates = [abs(b[1]-a[1])/(b[0]-a[0]) for a, b in zip(joint7_samples, joint7_samples[1:]) if b[0] > a[0]]
                details.update(motion_type='cartesian_yaw', joint7_delta_rad=float(delta),
                               joint7_net_abs_rad_s=abs(float(delta))/elapsed if elapsed > 0 else None,
                               joint7_peak_sampled_abs_rad_s=max(rates) if rates else None,
                               joint7_speed_is_not_commanded=True)
            self._motion_watch(check_held)
            return sample

    def _observe(self, sample, timeout, details, *, fresh_after=None):
        tcp, settled = sample
        # librealsense may first deliver a frame queued before the settling barrier.
        holdoff = max(0., settled + .080 - self.arm.clock())
        if holdoff >= timeout:
            raise ArmError("CAMERA_TIMEOUT")
        self.arm.pause(holdoff)
        self._check_cancel()
        if fresh_after is not None:
            self.arm._idle(ready=True)
            if not self._pose_matches(tcp, self.arm.read_tcp_pose()):
                raise ArmError("MOTION_NOT_SETTLED")
        before_capture = self.arm.clock()
        barrier = max(settled, fresh_after) if fresh_after is not None else settled
        frame = self.frames.capture(barrier, timeout - holdoff)
        details["rgbd_capture_s"] = self.arm.clock() - before_capture
        self._check_cancel()
        if fresh_after is not None:
            self.arm._idle(ready=True)
        if not self._pose_matches(tcp, self.arm.read_tcp_pose()):
            raise ArmError("MOTION_NOT_SETTLED")
        details.update(frame=frame.number, camera_time_s=frame.timestamp_s,
                       observation_tcp_m=tcp.tolist())
        return frame

    @staticmethod
    def _log_observation(details, obs):
        details.update(marker_id=obs.marker_id, corners_px=obs.corners_px.tolist(),
                       corners_base_m=obs.corners_base_m.tolist(), marker_pose_m=obs.pose.tolist(),
                       marker_xyz_m=obs.pose[:3, 3].tolist(), marker_yaw_rad=obs.yaw_rad,
                       marker_depth_m=obs.depth_m, marker_depth_valid=True)

    def _acquire(self, sample, deadline, details, *, coarse_xy=None):
        vision = self.config.vision
        opts = vision
        base_from_camera = sample[0] @ self.config.tcp_from_camera
        while (remaining := deadline - self.arm.clock()) > 0:
            try:
                frame = self._observe(sample, min(remaining, vision.frame_timeout_s), details)
                obs = self.tracker.estimate(frame, base_from_camera, coarse_xy, opts)
                self._log_observation(details, obs)
                if self.arm.clock() >= deadline:
                    break
                return frame, obs
            except ArmError as error:
                if error.code == "CAMERA_TIMEOUT" and self.arm.clock() >= deadline:
                    details.setdefault("last_acquisition_error", error.code)
                    break
                if error.code not in {"MARKER_NOT_DETECTED", "INVALID_DEPTH", "STALE_FRAME"}:
                    raise
                details.update(marker_depth_valid=False, last_acquisition_error=error.code)
                self.arm.pause(min(.02, max(0., deadline - self.arm.clock())))
        raise ArmError("ALIGNMENT_TIMEOUT", details.get("last_acquisition_error"))

    def vision_test(self):
        self.config.tcp_from_camera  # Fail before any capture without a hand-eye transform.
        with self.phase("vision") as details:
            sample = self.arm.read_settled_pose()
            _, observation = self._acquire(sample, self.arm.clock() + self.config.vision.timeout_s, details)
        return observation

    def candidate_vision_test(self, *, preview=None, sample=None):
        """Read-only single observation with an explicitly unverified candidate."""
        if self.config.calibration.calibration_source != "measured":
            raise ArmError("HAND_EYE_UNAVAILABLE", "measured candidate required")
        candidate = self.config.candidate_tcp_from_camera
        with self.phase("candidate_vision") as details:
            reuse_sample = sample is not None
            if sample is None:
                started = self.arm.clock()
                sample = self.arm.read_settled_pose()
                details["settle_s"] = self.arm.clock() - started
            started = self.arm.clock()
            deadline = started + max(5., self.config.vision.frame_timeout_s)
            while True:
                remaining = deadline - self.arm.clock()
                if remaining <= 0:
                    raise ArmError("CAMERA_TIMEOUT", "no fresh synchronized RGB-D frame within 5 seconds")
                try:
                    timeout = min(remaining, self.config.vision.frame_timeout_s)
                    if reuse_sample:
                        frame = self._observe(sample, timeout, details, fresh_after=started)
                    else:
                        frame = self._observe(sample, timeout, details)
                    break
                except ArmError as error:
                    if error.code not in {"STALE_FRAME", "CAMERA_TIMEOUT"}:
                        raise
                    self._check_cancel()
                    self.arm.pause(min(.02, max(0., deadline - self.arm.clock())))
            started = self.arm.clock()
            observation = self.tracker.estimate(frame, sample[0] @ candidate, None, self.config.vision)
            details["aruco_and_plane_s"] = self.arm.clock() - started
            if preview is not None:
                preview(frame, observation, sample[0])
            self._log_observation(details, observation)
            details.update(calibration_status=self.config.calibration.calibration_status,
                           candidate_only=True, absolute_accuracy_verified=False)
        return observation

    def _path_to(self, current, target, clearance_z, *, rotate_during_translation=False):
        """Clear vertically before changing XY or orientation, then descend."""
        clear = at_z(current, max(current[2, 3], target[2, 3], clearance_z))
        oriented = clear.copy()
        oriented[:3, :3] = target[:3, :3]
        above = at_z(target, clear[2, 3])
        path = [current]
        waypoints = (clear, above, target) if rotate_during_translation else (clear, oriented, above, target)
        for pose in waypoints:
            if not np.allclose(pose, path[-1], rtol=0, atol=1e-12):
                path.append(pose)
        return path

    def _go_to_observation(self, coarse_xy, *, gripper_needed):
        config, motion = self.config, self.config.motion
        with self.phase("preflight") as details:
            current = self.arm.read_settled_pose()
            goal = nominal_observation_pose(current[0], config.tcp_from_camera, coarse_xy, config.vision.observation_m)
            path = self._path_to(current[0], goal, OBSERVATION_TCP_Z_M,
                                 rotate_during_translation=motion.combine_observation_motion)
            self._stage_paths['observation'] = path
            details["planned_tcp_m"] = [pose.tolist() for pose in path]
        with self.phase("initialize"):
            self.arm.initialize_motion()
            if gripper_needed:
                self.arm.initialize_gripper()
                self._grip("open", closing=False)
        sample = current
        profile = getattr(motion.pregrasp_profiles, motion.pregrasp_profile)
        for waypoint in path[1:]:
            sample = self._move("observation_move", waypoint, speed=profile.observation_mm_s/1000.,
                                acceleration=profile.transfer_acceleration_mm_s2/1000.)
        return sample

    def _align(self, coarse_xy, sample):
        config, arm = self.config, self.arm
        opts = config.vision
        deadline = arm.clock() + opts.timeout_s
        for index in range(opts.max_corrections + 1):
            with self.phase("align") as details:
                frame, obs = self._acquire(sample, deadline, details, coarse_xy=coarse_xy)
                current = sample[0]
                corrected = observation_pose(obs.pose[:2, 3], config.tcp_from_camera,
                                             current[:3, :3], current[2, 3], obs.pose[2, 3])
                error = corrected[:2, 3] - current[:2, 3]
                distance = float(np.linalg.norm(error))
                pixels = float(np.linalg.norm(obs.center_px - frame.k[:2, 2]))
                details.update(iteration=index, planar_error_m=distance, pixel_error=pixels)
                if distance <= opts.planar_tolerance_m and pixels <= opts.pixel_tolerance:
                    return obs
                if index == opts.max_corrections:
                    raise ArmError("ALIGNMENT_NOT_CONVERGED")
                delta = error * min(1., opts.max_correction_m / max(distance, 1e-12))
                goal = translated(current, [*delta, 0.])
                details["target_tcp_m"] = goal.tolist()
                sample = self._move("align_correction", goal, deadline=deadline)
                self.iterations += 1
        raise ArmError("ALIGNMENT_NOT_CONVERGED")

    def align_test(self):
        self._confirmed_motion_stages.clear()
        self._stage_paths.clear()
        coarse = self._source_xy()
        sample = self._go_to_observation(coarse, gripper_needed=False)
        def move(sample, goal, distance, deadline):
            return self._move("align_correction", goal, deadline=deadline)
        frame, detection, sample = align_rgb(sample, self.config.tcp_from_camera, self.observe_rgb, move,
            self.arm.clock, self.canceled, lambda row: self.emit({"stage": "align_rgb", "event": "sample", **row}),
            distance=self.config.vision.observation_m, tolerance_px=self.config.vision.pixel_tolerance,
            max_corrections=self.config.vision.max_corrections, bands=self.config.vision.alignment_bands,
            timeout=self.config.vision.timeout_s)
        return detection

    def _grasp_targets(self, observation, current_tcp):
        config = self.config
        grasp = config.grasp
        if not config.vision.refine_yaw:
            raise ArmError("YAW_REFINEMENT_REQUIRED")
        arguments = (observation.pose, grasp.marker_to_pinch_m, config.gripper.tcp_to_pinch_m,
                     grasp.closing_axis_tcp, grasp.yaw_adjustment_rad)
        current = self.arm.read_joint_angles()
        choices = []
        exclusions = {"WORKSPACE_LIMIT", "TCP_MINIMUM_HEIGHT", "TOOL_TABLE_LIMIT", "JOINT_LIMIT",
                      "TCP_LIMIT", "TOOL_ENVELOPE_LIMIT", "CORRIDOR_LIMIT"}
        for flipped in ((False, True) if grasp.symmetric_180 else (False,)):
            target = grasp_pose(*arguments, flipped=flipped)
            pre = at_z(target, target[2, 3] + config.motion.pregrasp_clearance_m)
            path = self._path_to(current_tcp, pre, config.motion.observation_tcp_z_m)
            try:
                self.arm.check_path([*path, target])
                joints = self.arm.validate_pose(target)
            except ArmError as error:
                rejected_ik = error.code == "SDK_ERROR" and getattr(error, "vendor_method", None) == "get_inverse_kinematics"
                if not grasp.symmetric_180 or (error.code not in exclusions and not rejected_ik):
                    raise
                continue
            choices.append((float(np.linalg.norm(joints - current)), path, target))
        if not choices:
            raise ArmError("NO_SAFE_GRASP_ORIENTATION")
        _, path, target = min(choices, key=lambda item: item[0])
        return path, target

    def _pregrasp(self, *, gripper_needed):
        self._confirmed_motion_stages.clear()
        self._stage_paths.clear()
        if self.config.grasp.closing_axis_tcp is None:
            raise ArmError("MOTION_SAFETY_UNCONFIGURED", "closing axis is required")
        coarse = self._source_xy()
        sample = self._go_to_observation(coarse, gripper_needed=gripper_needed)
        hand_eye = self.config.tcp_from_camera
        profile = getattr(self.config.motion.pregrasp_profiles, self.config.motion.pregrasp_profile)
        def move(sample, goal, distance, deadline):
            speed = profile.coarse_mm_s if distance > 10 else profile.fine_mm_s
            return self._move("align_correction", goal, deadline=deadline, speed=speed/1000.,
                              acceleration=profile.alignment_acceleration_mm_s2/1000.)
        _, _, sample = align_rgb(sample, hand_eye, self.observe_rgb, move,
                                  self.arm.clock, self.canceled,
                                  lambda row: self.emit({'stage': 'align_rgb', 'event': 'sample', **row}),
                                  distance=self.config.vision.observation_m,
                                  tolerance_px=self.config.vision.pixel_tolerance,
                                  max_corrections=self.config.vision.max_corrections,
                                  bands=self.config.vision.alignment_bands)
        obs, quality = self.measure_center(sample, hand_eye)
        with self.phase("plan_grasp") as details:
            horizontal, target = select_target(self.arm, self.config, obs, sample)
            self._stage_paths['pregrasp_transfer'] = [sample[0], horizontal]
            if not self.config.grasp.symmetric_180:
                self._stage_paths['pregrasp_transfer'].append(target.pregrasp_tcp)
            details.update(pregrasp_tcp_m=target.pregrasp_tcp.tolist(), grasp_tcp_m=target.grasp_tcp.tolist(),
                           depth_m=quality.depth_m, depth_spread_m=quality.temporal_range_m)
        if not np.allclose(sample[0], horizontal, atol=1e-9):
            sample = self._move("pregrasp_transfer", horizontal, speed=profile.transfer_mm_s/1000.,
                                acceleration=profile.transfer_acceleration_mm_s2/1000.)
        with self.phase("pregrasp_rotation") as details:
            confirm_j7 = None
            if self.arm.supervised and self.config.grasp.symmetric_180:
                def confirm_j7(start, goal):
                    return self.confirm_motion is not None and self.confirm_motion('pregrasp_rotation', start, goal)
            elif self.arm.supervised and 'pregrasp_transfer' not in self._confirmed_motion_stages:
                if self.confirm_motion is None or self.confirm_motion(
                        'pregrasp_transfer', sample[0], target.pregrasp_tcp) is not True:
                    raise ArmError('MOTION_UNAUTHORIZED')
            actual, grasp = rotate_target(self.arm, self.config, target,
                                          lambda row: self.emit({'stage': 'pregrasp_rotation', **row}),
                                          self._check_cancel, confirm=confirm_j7)
            details.update(actual_tcp_m=actual[0].tolist(), target_tcp_m=actual[0].tolist())
        return obs, grasp

    def observe_rgb(self, sample, preview=None):
        tcp, settled = sample
        deadline = self.arm.clock() + self.config.vision.frame_timeout_s
        while True:
            self._check_cancel()
            remaining = deadline - self.arm.clock()
            if remaining <= 0:
                raise ArmError('CAMERA_TIMEOUT')
            try:
                frame = self.frames.capture_rgb(settled, remaining)
                break
            except ArmError as error:
                if error.code != 'STALE_FRAME':
                    raise
                self.arm.pause(min(.01, max(0., deadline-self.arm.clock())))
        if not self._pose_matches(tcp, self.arm.read_tcp_pose()):
            raise ArmError('MOTION_NOT_SETTLED')
        detection = self.tracker.detect(frame)
        if preview is not None:
            preview(frame, detection, tcp)
        return frame, detection

    def measure_center(self, sample, hand_eye):
        for attempt in range(3):
            frames = []
            try:
                for _ in range(5):
                    self._check_cancel()
                    frames.append(self.frames.capture(sample[1], self.config.vision.frame_timeout_s))
                    if not self._pose_matches(sample[0], self.arm.read_tcp_pose()):
                        raise ArmError('MOTION_NOT_SETTLED')
                obs, quality = measure_marker(frames, self.tracker, sample, hand_eye, self.config.vision)
                self.emit({'stage': 'depth_measurement', 'event': 'sample', 'marker_id': obs.marker_id,
                           'depth_m': quality.depth_m, 'valid_fractions': quality.valid_fractions,
                           'mad_m': quality.mad_m, 'spread_m': quality.temporal_range_m,
                           'marker_yaw_rad': obs.yaw_rad})
                return obs, quality
            except ArmError as error:
                if attempt == 2 or error.code not in {'INVALID_DEPTH', 'INCONSISTENT_DEPTH', 'CAMERA_TIMEOUT', 'STALE_FRAME'}:
                    raise
                self.emit({'stage': 'depth_measurement', 'event': 'retry', 'attempt': attempt+1, 'error_code': error.code})

    def pregrasp_test(self):
        observation, target = self._pregrasp(gripper_needed=False)
        return {"marker_id": observation.marker_id, "target_tcp_m": target.tolist(),
                "pregrasp_actual_tcp_m": self.arm.read_tcp_pose().tolist()}

    def _grip(self, name, *, closing):
        with self.phase(name) as details:
            grip = self.config.gripper
            details.update(target_gripper_mm=grip.close_mm if closing else grip.open_mm,
                           gripper_speed_mm_s=grip.speed_mm_s, gripper_force_command=grip.force)
            result = self.arm.close_gripper() if closing else self.arm.open_gripper()
            details.update(actual_tcp_m=result[0].tolist(), gripper_mm=self.arm.read_gripper_position(),
                           gripper_error=self.arm.last_gripper_error)
            return result

    def _observe_held(self, sample, details):
        frame = self._observe(sample, self.config.vision.frame_timeout_s, details)
        depth = self.tracker.depth(frame, self.config.trial.depth)
        details.update(marker_id=self.tracker.marker_id, marker_depth_m=depth, marker_depth_valid=True)
        return depth, frame

    def _trial_rgbd(self, closed, marker_id):
        config, arm = self.config, self.arm
        opts = config.trial
        with self.phase("trial_lift") as details:
            before_log, after_log = {}, {}
            details.update(before=before_log, after=after_log, actual_pick_tcp_z_m=float(closed[0][2, 3]))
            try:
                arm.check_held()
                before, before_frame = self._observe_held(closed, before_log)
                goal = translated(closed[0], [0., 0., opts.lift_m])
                raised = self._move("trial_lift_motion", goal, speed=config.motion.approach_speed_m_s,
                                    check_held=True)
                if rotation_error(closed[0], raised[0]) > opts.attitude_tolerance_rad:
                    raise ArmError("TRIAL_LIFT_UNVERIFIED", "attitude changed")
                after, after_frame = self._observe_held(raised, after_log)
                gripper_mm = arm.check_held()
            except ArmError as error:
                if error.code in {"CAMERA_DISCONNECTED", "CAMERA_TIMEOUT", "STALE_FRAME", "INVALID_RGBD_FRAME",
                                  "DEPTH_RGB_SIZE_MISMATCH", "MARKER_NOT_DETECTED", "MARKER_AMBIGUOUS",
                                  "MARKER_ID_MISMATCH", "INVALID_DEPTH", "GRIPPER_CLOSE_FAILED",
                                  "GRIPPER_FEEDBACK_INVALID", "MOTION_NOT_SETTLED"}:
                    raise ArmError("TRIAL_LIFT_UNVERIFIED", error.code) from error
                raise
            displacement = raised[0][:3, 3] - closed[0][:3, 3]
            axis = (closed[0][:3, :3] @ config.tcp_from_camera[:3, :3])[:, 2]
            details.update(depth_delta_m=after - before, stationary_prediction_m=float(-axis @ displacement),
                           gripper_mm=gripper_mm)
            trial_depth(before, after, displacement, axis, opts)
            vision = config.vision.model_copy(update={"depth": opts.depth})
            try:
                obs = self.tracker.estimate(before_frame, closed[0] @ config.tcp_from_camera, None, vision)
                after_obs = self.tracker.estimate(after_frame, raised[0] @ config.tcp_from_camera, None, vision)
            except ArmError as error:
                raise ArmError("TRIAL_LIFT_UNVERIFIED", f"closed marker pose: {error.code}") from error
            self._log_observation(before_log, obs)
            self._log_observation(after_log, after_obs)
            before_relative = np.linalg.solve(closed[0], obs.pose)
            after_relative = np.linalg.solve(raised[0], after_obs.pose)
            shift = np.linalg.norm(before_relative[:3, 3] - after_relative[:3, 3])
            angle = rotation_error(before_relative, after_relative)
            details.update(relative_translation_change_m=float(shift), relative_rotation_change_rad=float(angle))
            if opts.slip_translation_mm is None or opts.slip_rotation_deg is None:
                raise ArmError("TRIAL_LIFT_UNVERIFIED", "slip thresholds unconfigured")
            if shift > opts.slip_translation_mm / 1000 or angle > np.deg2rad(opts.slip_rotation_deg):
                raise ArmError("TRIAL_LIFT_SLIP")
            details["trial_lift_result"] = "verified"
            self.grasp_verified = True
            self.object_gripped = self.lift_completed = self.object_lifted = True
            return PickRecord(marker_id, closed[0], np.linalg.solve(closed[0], obs.pose), raised[0],
                              arm.read_joint_angles(), float(gripper_mm))

    def _trial(self, closed, obs):
        if self.config.trial.verification_mode == 'rgbd':
            return self._trial_rgbd(closed, obs.marker_id)
        arm = self.arm
        profile = getattr(self.config.motion.pregrasp_profiles, self.config.motion.pregrasp_profile)
        with self.phase('trial_lift') as details:
            before = arm.check_held()
            self.object_gripped = True
            goal = translated(closed[0], [0., 0., .03])
            def monitor():
                self._check_cancel()
                current = arm.check_held()
                if abs(current - before) > self.config.gripper.tolerance_mm:
                    raise ArmError('GRIPPER_OPENING_CHANGED')
            if arm.supervised and arm.supervised_pick_test:
                hold_until = arm.clock() + 3.
                while arm.clock() < hold_until:
                    arm._idle(ready=True)
                    monitor()
                    arm.pause(min(.2, max(0., hold_until - arm.clock())))
                monitor()
                details['active_hold_checked_s'] = 3.
            with self.phase('trial_lift_motion'):
                if arm.supervised and (self.confirm_motion is None or self.confirm_motion('trial_lift_motion', closed[0], goal) is not True):
                    raise ArmError('MOTION_UNAUTHORIZED')
                monitor()
                if profile.trial_mm_s / 1000. > self.config.motion.approach_speed_m_s:
                    raise ArmError('SPEED_LIMIT', 'trial profile exceeds approach limit')
                raised = arm.move_pose(goal, profile.trial_mm_s / 1000., monitor=monitor,
                                       acceleration=profile.approach_acceleration_mm_s2 / 1000.)
            if not self._pose_matches(raised[0], goal):
                raise ArmError('TRIAL_LIFT_UNVERIFIED', 'target not reached')
            self.lift_completed = True
            self._check_cancel()
            if not self.auto_once and (self.confirm_lift is None or self.confirm_lift() is not True):
                raise ArmError('TRIAL_LIFT_UNVERIFIED', 'operator did not confirm lift')
            self._check_cancel()
            gripper_mm = arm.check_held()
            if abs(gripper_mm - before) > self.config.gripper.tolerance_mm:
                raise ArmError('GRIPPER_OPENING_CHANGED')
            self.object_lifted = not self.auto_once
            self.grasp_verified = True
            details.update(object_gripped=True, lift_completed=True, object_lifted=self.object_lifted, grasp_verified=True,
                           verification_method='g2_hold_after_trial_lift' if self.auto_once else 'operator_confirmation',
                           pose_source='pregrasp_estimate', gripper_mm=gripper_mm)
            return PickRecord(obs.marker_id, closed[0], np.linalg.solve(closed[0], obs.pose), raised[0],
                              arm.read_joint_angles(), gripper_mm, 'pregrasp_estimate')

    def _pick(self):
        if not self.config.trial.enabled:
            raise ArmError("TRIAL_LIFT_REQUIRED")
        motion = self.config.motion
        profile = getattr(motion.pregrasp_profiles, motion.pregrasp_profile)
        if motion.speed_mm_s is None or motion.acceleration_mm_s2 is None or motion.approach_speed_mm_s is None:
            raise ArmError('MOTION_SAFETY_UNCONFIGURED', 'motion limits are required')
        if (max(profile.observation_mm_s, profile.coarse_mm_s, profile.fine_mm_s, profile.transfer_mm_s,
                profile.approach_mm_s, profile.trial_mm_s) > motion.speed_mm_s
                or max(profile.approach_mm_s, profile.trial_mm_s) > motion.approach_speed_mm_s):
            raise ArmError('SPEED_LIMIT', 'configured profile exceeds the motion limit')
        if max(profile.transfer_acceleration_mm_s2, profile.alignment_acceleration_mm_s2,
               profile.approach_acceleration_mm_s2) > motion.acceleration_mm_s2:
            raise ArmError('ACCELERATION_LIMIT', 'configured profile exceeds the motion limit')
        load = self.config.robot.loaded
        if not load.verified or load.mass_kg is None or load.center_of_gravity_mm is None or not self.config.robot.unloaded.verified:
            raise ArmError("TOOL_LOAD_UNCONFIGURED")
        if self.config.trial.verification_mode == 'rgbd' and (self.config.trial.slip_translation_mm is None or self.config.trial.slip_rotation_deg is None):
            raise ArmError("TRIAL_LIFT_UNVERIFIED", "slip thresholds unconfigured")
        self.arm._permission()
        self.arm._permission(gripper=True)
        self.arm._check_force()
        self.arm.gripper_status()
        obs, target = self._pregrasp(gripper_needed=True)
        current = self.arm.read_tcp_pose()
        if target[2, 3] >= current[2, 3]:
            raise ArmError('GRASP_HEIGHT_INVALID')
        trial = translated(target, [0., 0., self.config.trial.lift_m])
        transit_speed = motion.clearance_transit_m_s
        if (self.arm.supervised and transit_speed is not None
                and current[2, 3] - target[2, 3] > motion.pregrasp_clearance_m + motion.position_tolerance_m):
            clearance = at_z(target, target[2, 3] + motion.pregrasp_clearance_m)
            self._stage_paths["grasp_approach"] = [current, clearance, target]
            self.arm.check_path([current, clearance, target, trial])
            self._move("grasp_clearance", clearance, speed=transit_speed,
                       acceleration=profile.lift_acceleration_mm_s2 / 1000.)
        else:
            self.arm.check_path([target, trial])
        if profile.approach_mm_s / 1000. > self.config.motion.approach_speed_m_s:
            raise ArmError('SPEED_LIMIT', 'approach profile exceeds approach limit')
        self._move("grasp_approach", target, speed=profile.approach_mm_s / 1000.,
                   acceleration=profile.approach_acceleration_mm_s2 / 1000.)
        closed = self._grip("close", closing=True)
        self.object_gripped = True
        self.arm.set_load_state(True)
        return self._trial(closed, obs)

    def pick_test(self):
        return self._pick()

    def approach_test(self):
        clearance = self.config.motion.approach_test_clearance_mm
        if clearance is None:
            raise ArmError('APPROACH_TEST_CLEARANCE_REQUIRED')
        self.arm._check_force()
        _, target = self._pregrasp(gripper_needed=False)
        goal = translated(target, [0., 0., clearance / 1000.])
        current = self.arm.read_tcp_pose()
        if goal[2,3] >= current[2,3]:
            raise ArmError('APPROACH_TEST_HEIGHT_INVALID')
        self.arm.check_path([current, goal])
        self.arm.initialize_gripper()
        self._grip('open', closing=False)
        profile = getattr(self.config.motion.pregrasp_profiles, self.config.motion.pregrasp_profile)
        if profile.approach_mm_s / 1000. > self.config.motion.approach_speed_m_s:
            raise ArmError('SPEED_LIMIT', 'approach profile exceeds approach limit')
        actual = self._move('approach_test', goal, speed=profile.approach_mm_s / 1000.,
                            acceleration=profile.approach_acceleration_mm_s2 / 1000.)
        return {'actual_tcp_m': actual[0].tolist(), 'clearance_mm': clearance}

    def check_placement_permission(self):
        if self.config.task.target_xy_m is None:
            raise ArmError("TASK_TARGET_REQUIRED")
        if (self.config.placement.offset_m < 0 and
                not (self.allow_negative_release and self.config.safety.negative_release_offset_verified)):
            raise ArmError("NEGATIVE_RELEASE_UNAUTHORIZED",
                           "verified contact permission and this run's authorization are required")
        if self.config.placement.offset_m < -self.config.motion.contact_allowance_m:
            raise ArmError("NEGATIVE_RELEASE_ALLOWANCE")
        motion = self.config.motion
        if any(value is None for value in (motion.transfer_height_m, motion.pregrasp_clearance_m,
                                           motion.retreat_clearance_m, motion.approach_speed_m_s,
                                           motion.release_speed_m_s)):
            raise ArmError("MOTION_SAFETY_UNCONFIGURED", "transfer and release limits are required")

    def _place_path(self, start, record):
        self.check_placement_permission()
        config, motion = self.config, self.config.motion
        target_yaw = config.task.target_yaw_rad
        if target_yaw is None:
            target_yaw = yaw_of(record.pick_tcp @ record.tcp_from_marker)
        release = release_pose(record.pick_tcp, record.tcp_from_marker, config.task.target_xy_m,
                               target_yaw, config.placement.offset_m)
        # Keep the carried object's reference geometry at or above the nominal
        # contact height until the separately checked final release segment.
        pre_release = at_z(release, release[2, 3] + motion.pregrasp_clearance_m)
        if motion.transfer_height_m < max(start[2, 3], pre_release[2, 3]):
            raise ArmError("TRANSFER_HEIGHT_TOO_LOW")
        lift = at_z(start, motion.transfer_height_m)
        above = at_z(lift, motion.transfer_height_m)
        above[:2, 3] = release[:2, 3]
        rotated = at_z(release, motion.transfer_height_m)
        retreat = at_z(release, release[2, 3] + motion.retreat_clearance_m)
        contact = config.placement.offset_m < 0.
        if self.arm.supervised:
            self.arm.check_path([start, lift, above])
            self.arm.check_path([rotated, pre_release, release], contact_last=contact)
        else:
            self.arm.check_path([start, lift, above, rotated, pre_release, release], contact_last=contact)
        self.arm.check_path([release, retreat], contact_first=contact)
        return lift, above, rotated, pre_release, release

    def validate_pick_record(self, record):
        if record.pose_source != 'observed':
            raise ArmError('PICK_RECORD_OBSERVATION_REQUIRED')
        self.check_placement_permission()
        with self.phase("continuation_check") as details:
            self.arm.carrying = True
            self.arm._check_configured_setup()
            sample = self.arm.read_settled_pose()
            motion = self.config.motion
            if not self._pose_matches(sample[0], record.raised_tcp):
                raise ArmError("PICK_RECORD_TCP_MISMATCH")
            joints = self.arm.read_joint_angles()
            if np.max(np.abs(joints - record.raised_joints_rad)) > motion.joint_tolerance_rad:
                raise ArmError("PICK_RECORD_JOINT_MISMATCH")
            gripper = self.arm.check_held()
            if abs(gripper - record.gripper_mm) > self.config.gripper.tolerance_mm:
                raise ArmError("PICK_RECORD_GRIPPER_MISMATCH")
            self.tracker = self._tracker(locked_id=record.marker_id)
            _, frame = self._observe_held(sample, details)
            opts = self.config.vision.model_copy(update={"depth": self.config.trial.depth})
            obs = self.tracker.estimate(frame, sample[0] @ self.config.tcp_from_camera, None, opts)
            self._log_observation(details, obs)
            relative = np.linalg.solve(sample[0], obs.pose)
            if not self._pose_matches(relative, record.tcp_from_marker):
                raise ArmError("PICK_RECORD_MARKER_POSE_MISMATCH")
            details.update(gripper_mm=gripper, actual_tcp_m=sample[0].tolist(), actual_joints_rad=joints.tolist())
            self._place_path(sample[0], record)

    def _place(self, record, *, initialize):
        motion = self.config.motion
        with self.phase("plan_placement") as details:
            current = self.arm.read_settled_pose()[0]
            if not self._pose_matches(current, record.raised_tcp):
                raise ArmError("PICK_RECORD_TCP_MISMATCH")
            lift, above, rotated, pre_release, release = self._place_path(current, record)
            details.update(actual_pick_tcp_z_m=float(record.pick_tcp[2, 3]), release_tcp_m=release.tolist(),
                           planned_tcp_m=[pose.tolist() for pose in (lift, above, rotated, pre_release, release)])
        if initialize:
            with self.phase("initialize"):
                self.arm.check_held()
                self.arm.initialize_motion()
                self.arm.initialize_gripper()
                self.arm.check_held()
        self.grasp_verified = True
        profile = getattr(motion.pregrasp_profiles, motion.pregrasp_profile)
        self._move("lift", lift, check_held=True, speed=profile.lift_mm_s / 1000.,
                   acceleration=profile.lift_acceleration_mm_s2 / 1000.)
        if self.arm.supervised:
            self._move("transfer", above, check_held=True, speed=profile.transfer_mm_s / 1000.,
                       acceleration=profile.transfer_acceleration_mm_s2 / 1000.)
            with self.phase("rotate_at_transfer_height"):
                self.arm.rotate_j7(
                    [rotated], self.emit, lambda: self._motion_watch(True),
                    confirm=lambda start, goal: self.confirm_motion is not None
                    and self.confirm_motion("rotate_at_transfer_height", start, goal),
                )
        else:
            self._move("transfer", above, check_held=True)
            self._move("rotate_at_transfer_height", rotated, check_held=True)
        if self.arm.supervised:
            transit_speed = motion.clearance_transit_m_s
            lower_acceleration = (profile.lift_acceleration_mm_s2 if transit_speed is not None
                                  else profile.approach_acceleration_mm_s2)
            self._move("lower", pre_release, speed=transit_speed or profile.approach_mm_s / 1000.,
                       check_held=True, acceleration=lower_acceleration / 1000.)
        else:
            self._move("lower", pre_release, speed=motion.approach_speed_m_s, check_held=True)
        contact = self.config.placement.offset_m < 0.
        if contact:
            settled = self.arm.read_settled_pose()[0]
            if not self._pose_matches(settled, pre_release):
                raise ArmError("MOTION_NOT_SETTLED")
            release = at_z(settled, release[2, 3])
        released = self._move("release_height", release, speed=motion.release_speed_m_s,
                              check_held=True, contact=contact)
        with self.phase("before_open") as details:
            actual_release = released[0]
            retreat = at_z(actual_release, actual_release[2, 3] + motion.retreat_clearance_m)
            self.arm.check_path([actual_release, retreat], contact_first=contact)
            details.update(actual_release_tcp_z_m=float(actual_release[2, 3]), retreat_tcp_m=retreat.tolist())
        if self.arm.supervised:
            if self.confirm_motion is None or self.confirm_motion("release", actual_release, actual_release) is not True:
                raise ArmError("MOTION_UNAUTHORIZED")
            self._motion_watch(True)
        self._grip("release", closing=False)
        self.arm.set_load_state(False)
        if self.arm.supervised:
            self._move("retreat", retreat, speed=profile.lift_mm_s / 1000.,
                       acceleration=profile.lift_acceleration_mm_s2 / 1000., contact_first=contact)
        else:
            self._move("retreat", retreat, speed=motion.approach_speed_m_s, contact_first=contact)
        self.motion_completed = True
        return {"motion_completed": self.motion_completed, "grasp_verified": self.grasp_verified,
                "placement_confirmed": self.placement_confirmed, "marker_id": record.marker_id}

    def place_test(self, record):
        """Place a record previously validated and atomically claimed by the caller."""
        return self._place(record, initialize=True)

    def pick_place(self):
        self.check_placement_permission()
        if self.auto_once and (not self.arm.supervised or not self.arm.supervised_pick_test
                               or self.config.trial.verification_mode != 'manual'):
            raise ArmError('AUTO_ONCE_REQUIRES_G2_TRIAL', 'requires supervised G2 trial configuration')
        if self.arm.supervised and self.config.task.target_yaw_rad is None:
            raise ArmError("TASK_TARGET_REQUIRED", "target.yaw_deg is required for supervised placement")
        return self._place(self._pick(), initialize=False)
