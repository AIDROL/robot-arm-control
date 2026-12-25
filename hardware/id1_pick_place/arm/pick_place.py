"""Common pick/place workflow for hardware and offline devices.

Adapted from Platform toolkits/arm/pick_place.py at 527c3819f0e8fbd2bbd766d043a9b987a93c420d.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol

import numpy as np
from scipy.spatial.transform import Rotation

from .camera import FreshFrames
from .geometry import (
    ArmError,
    cartesian_turn_waypoints,
    checked_transform,
    grasp_pose,
    observation_pose,
    nominal_observation_pose,
    marker_pose,
    OBSERVATION_TCP_Z_M,
    release_pose,
    rotation_error,
    translated,
    trial_depth,
    wrap_yaw,
    yaw_of,
)
from .m02 import EMPTY_SWEEP_WEIGHT_MM_PER_RAD, base_sweep_rad, park_pose
from .strokes import checked_stages, straight_stroke, strokes
from .transfer import JOINT_SPAN_DEG, can_reroute, kinematic_rejection, needs_screen, transfer_corners, transfer_metrics
from .perception import MarkerTracker
from .pregrasp import CENTER_FRAMES, align_rgb, measure_marker, opposite_grasp, plan_target, rotate_target, select_target


def utc():
    return datetime.now(timezone.utc).isoformat()


def at_z(pose, z):
    target = pose.copy()
    target[2, 3] = z
    return target


def transit_waypoints(start, goals, split, *, pickup=False, max_distance=.25, max_turn_deg=75.):
    """Keep original corners and use identical subgoals in preview and execution."""
    if not split:
        return goals
    result = []
    for goal in goals:
        delta = goal[:3, 3] - start[:3, 3]
        turn = Rotation.from_matrix(start[:3, :3].T @ goal[:3, :3]).as_rotvec()
        # Bound long check-only requests without changing rates or rounding corners.
        count = 2 if pickup else int(np.ceil(max(1., np.linalg.norm(delta) / max_distance,
                                                   np.linalg.norm(turn) / np.deg2rad(max_turn_deg))))
        for index in range(1, count):
            fraction = index / count
            mid = start.copy()
            mid[:3, 3] += fraction * delta
            mid[:3, :3] = start[:3, :3] @ Rotation.from_rotvec(fraction * turn).as_matrix()
            result.append(mid)
        result.append(goal)
        start = goal
    return result


# Bound distance / rate, not acceleration time or firmware response latency.
PICK_LEG_SECONDS = 4.
PICK_VERTICAL_LEG_M = .075
# Report controller latency without rejecting a successful chain.
PREGRIP_SLOW_NOTICE_SECONDS = 6.
MARKER_RETRY_LIMIT = 12
MARKER_RETRY_SECONDS = 3.
PICK_ONLY_STAGES = {'grasp_clearance', 'grasp_approach', 'trial_lift'}
EMPTY_ENTRY_STAGES = {'observation', 'observation_move', 'pregrasp_transfer', 'park'}


def pick_waypoints(start, goal, profile, rate=None):
    goals = transit_waypoints(start, [goal], profile.split_long_moves, pickup=True)
    if rate is None:
        return goals
    return transit_waypoints(start, goals, profile.split_long_moves, max_distance=PICK_LEG_SECONDS * rate)


def bound_pick_steps(origin, steps, motion, *, measured_entry=False):
    profile = getattr(motion.pregrasp_profiles, motion.pregrasp_profile)
    if not profile.split_long_moves:
        return steps
    previous = origin
    result = []
    for stage, pose, rate, acc in steps:
        # Nominal cycles and refined chains use the same entry rates. Each
        # measured restart is a separate first leg, even within a whole cycle.
        entering = measured_entry and (not result or stage != result[-1][0])
        if entering and stage in EMPTY_ENTRY_STAGES and profile.empty_entry_mm_s is not None:
            rate = min(rate, profile.empty_entry_mm_s / 1000.)
        goals = [pose]
        if stage in ('grasp_clearance', 'lift') and previous is not None:
            # Keep the original midpoint and both endpoints.
            cap = profile.grasp_entry_mm_s if stage == 'grasp_clearance' else profile.lift_entry_mm_s
            if entering and cap is not None and cap / 1000. < rate:
                entry = cap / 1000.
                points = transit_waypoints(previous, goals, True, max_distance=PICK_LEG_SECONDS * entry)
                previous = points[0]
                result.append((stage, previous, entry, acc))
                if len(points) == 1:
                    continue
            goals = transit_waypoints(previous, goals, True, max_distance=PICK_LEG_SECONDS * rate)
        result.extend((stage, goal, rate, acc) for goal in goals)
        previous = pose
    return result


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
                 confirm_motion=None, auto_once=False, planned_observation_yaw=None, planned_grasp_flip=None,
                 planned_route=None, planned_observation_style=None, short_legs=False, staged_view=False):
        self.config, self.arm = config, arm
        self.frames = FreshFrames(camera)
        self.emit, self.canceled = emit, canceled
        self.allow_negative_release = allow_negative_release
        self.coarse_locator = coarse_locator
        self.confirm_lift = confirm_lift if confirm_lift is not None else getattr(arm, "confirm_lift", None)
        self.confirm_motion = confirm_motion
        self.auto_once = auto_once
        self.planned_observation_yaw = planned_observation_yaw
        self.planned_observation_style = planned_observation_style
        self.short_legs = short_legs
        self.staged_view = staged_view
        self.planned_grasp_flip = planned_grasp_flip
        self.planned_route = planned_route
        self._confirmed_motion_stages = set()
        self._stage_paths = {}
        self._preview_speed_limits = {}
        self._checked_vertical = {}
        self._checked_stages = {}
        self._transfer_preference = 'sync'
        self._transfer_screened = False
        self._forecast_lower_veto = False
        self._transfer_review = False
        self._empty_entry = {}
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
        from .joint_trace import CURRENT
        trace = CURRENT.get()
        if trace is not None:
            trace.phase = name
            trace.push('phase')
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
            for key in ("vendor_method", "vendor_code", "gripper_fault", "controller_faults",
                        "failed_pose_xyz_mm", "failed_pose_rpy_deg"):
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

    def _move_path(self, name, legs, acceleration, *, check_held=False):
        """Dispatch only the points authorized by the current measured preview."""
        if not legs:
            return None
        motion = self.config.motion
        if (getattr(motion,'mzi_speed_300',False) and name in ('observation_move','park')
                and self.arm.continuous_paths):
            if check_held or self.object_gripped or self.arm.carrying:
                raise ArmError('INVALID_EMPTY_TRAVEL')
            acceleration = motion.empty_acceleration
        if self.arm.continuous_paths:
            rate_cap = self._preview_speed_limits.get(name, np.inf)
            requested = [(p, min(rate_cap, v)) for p,v in legs]
            if name in self._empty_entry:
                requested[0] = (requested[0][0], self._empty_entry[name][1])
            commands = strokes(self._checked_stages.pop(name, None), requested, acceleration)
        else:
            commands = [(p, v, (), None) for p,v in legs]
        for goal, speed, via, start in commands:
            options = dict(via=via, expected_start=start) if start is not None else {}
            acc = acceleration(speed) if callable(acceleration) else acceleration
            result = self._move(name, goal, speed=speed, acceleration=acc,
                                check_held=check_held, **options)
        return result

    def _move(self, name, goal, *, speed=None, check_held=False, deadline=None,
              contact=False, contact_first=False, acceleration=None, via=(), expected_start=None):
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
            if speed is None:
                speed = self.config.motion.speed_m_s
            speed = min(speed, self._preview_speed_limits.get(name, speed))
            if name in self._empty_entry:
                checked, rate = self._empty_entry.pop(name)
                if not np.allclose(checked, via[0] if via else goal, atol=1e-10, rtol=0) or not 0 < rate <= speed:
                    raise ArmError('CONTROLLER_PREVIEW_PATH_CHANGED')
                speed = rate
            details.update(target_tcp_m=goal.tolist(), speed_m_s=speed, acceleration_m_s2=acceleration)
            if via:
                details.update(through_tcp_m=[p.tolist() for p in via])
            initial_joints = self.arm.read_joint_angles() if name == 'pregrasp_rotation' else None
            motion_started = self.arm.clock()
            joint7_samples = [(motion_started, float(initial_joints[6]))] if initial_joints is not None else []
            def watch():
                self._motion_watch(check_held)
                if initial_joints is not None:
                    joint7_samples.append((self.arm.clock(), float(self.arm.read_joint_angles()[6])))
            options = dict(via=via, expected_start=expected_start) if expected_start is not None else {}
            if self.config.motion.mzi_fast_empty and name in ('observation_move', 'pregrasp_transfer', 'park'):
                if self.object_gripped or check_held:
                    raise ArmError('INVALID_EMPTY_TRAVEL')
                options['empty_stage'] = name
            sample = self.arm.move_pose(goal, speed, deadline=deadline,
                                        monitor=watch,
                                        contact=contact, contact_first=contact_first,
                                        acceleration=acceleration, **options)
            details.update(actual_tcp_m=sample[0].tolist(),
                           actual_joints_rad=self.arm.read_joint_angles().tolist())
            prediction = getattr(self.arm, 'last_cartesian_prediction', None)
            if isinstance(prediction, np.ndarray):
                details.update(live_ik_end_rad=prediction.tolist(),
                               actual_minus_ik_deg=np.rad2deg(details['actual_joints_rad'] - prediction).tolist())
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

    def _transit(self, start, goals, *, max_distance=.220):
        # A slower controller took nearly 8 s for a 90-degree turn or a
        # 210 mm lift. Subdivide long legs when requested, preserving corners,
        # endpoints and rates in both the nominal and measured paths.
        return transit_waypoints(start, goals, self.short_legs, max_distance=max_distance, max_turn_deg=55.)

    def _pickup_vertical(self, start, goal, profile, rate=None):
        # Both clearance and the post-trial lift start new measured chains.
        # The second 104 mm descent check alone took 7.68–8.00 s on ID21.
        # Keep the first two vertical legs together within 150 mm.
        return self._transit(start, pick_waypoints(start, goal, profile, rate), max_distance=PICK_VERTICAL_LEG_M)

    def _path_to(self, current, target, clearance_z, *, rotate_during_translation=False, via_xy=None):
        """Clear vertically before changing XY or orientation, then descend."""
        motion = self.config.motion
        clear = at_z(current, max(current[2, 3], target[2, 3], clearance_z))
        above = at_z(target, clear[2, 3])
        # Empty Z400 departures can read a few microns high or low. A separate
        # correction can be below MoveJoint's minimum speed. Plan from the
        # unmodified measurement to the exact plane over the first XY leg.
        if (motion.mzi_unified and clearance_z == target[2, 3] == OBSERVATION_TCP_Z_M
                and abs(current[2, 3] - clearance_z) <= min(.00005, motion.position_tolerance_m)
                and np.linalg.norm(current[:2, 3] - target[:2, 3]) > .001):
            clear, above = current, target
        oriented = clear.copy()
        oriented[:3, :3] = target[:3, :3]
        path = [current]
        waypoints = [clear, above, target] if rotate_during_translation else [clear, oriented, above, target]
        if via_xy is not None:
            corner = at_z(oriented, above[2, 3])
            corner[:2, 3] = via_xy
            if rotate_during_translation:
                first = np.linalg.norm(via_xy - clear[:2, 3])
                second = np.linalg.norm(above[:2, 3] - via_xy)
                initial = clear[:3, :3]
                turn = Rotation.from_matrix(initial.T @ above[:3, :3]).as_rotvec()
                corner[:3, :3] = initial @ Rotation.from_rotvec(first / (first + second) * turn).as_matrix()
            waypoints.insert(-2, corner)
        for pose in waypoints:
            if not np.allclose(pose, path[-1], rtol=0, atol=1e-12):
                path.extend(cartesian_turn_waypoints(path[-1], pose))
        profile = getattr(motion.pregrasp_profiles, motion.pregrasp_profile)
        goals = transit_waypoints(current, path[1:], profile.split_long_moves)
        return [current, *self._transit(current, goals)]

    def _empty_travel_steps(self, stage, path):
        """Build identical empty-leg rates for the batch, measured preview and dispatch."""
        motion = self.config.motion
        profile = getattr(motion.pregrasp_profiles, motion.pregrasp_profile)
        legs = [(goal, motion.empty_leg_speed(stage, start, goal)) for start,goal in zip(path,path[1:])]
        # Mixed empty routes use separate ramps only on the new profile.
        # The same speed-to-ramp rule is checked again during dispatch.
        fast = (motion.native_fast_empty and stage in ('observation','observation_move','park','pregrasp_transfer')
                and all(speed == .160 for _,speed in legs))
        acc = .090 if fast else profile.transfer_acceleration_mm_s2 / 1000.
        if motion.mzi_speed_300 and stage in ('observation', 'observation_move', 'park'):
            # A preceding slow rise must not throttle the next Z400 traverse.
            return [(stage, goal, v, motion.empty_acceleration(v)) for goal,v in legs]
        if motion.mzi_speed_200:
            acc = .150 if legs and all(rate == motion.speed_m_s for _,rate in legs) else .030
        return [(stage, goal, speed, acc) for goal,speed in legs]

    def park_steps(self, start):
        from .photo_pose import photo_pose
        unified = self.config.motion.mzi_unified
        goal = photo_pose() if unified else park_pose()
        motion = self.config.motion
        path = self._path_to(start, goal, max(goal[2, 3], motion.transfer_height_m or 0.),
                             rotate_during_translation=True,
                             via_xy=np.array([.279, -.260]) if unified and start[1,3] < -.20 else None)
        return self._empty_travel_steps('park', path)

    def park_after_release(self):
        """Stay inside the last supervised session, including its stop handler."""
        self._check_cancel()
        if (not (self.motion_completed and self.arm.supervised and self.auto_once)
                or self.arm.carrying or self.object_gripped):
            raise ArmError('PARK_NOT_READY')
        self.arm._idle(ready=True)
        self.arm._check_configured_setup()
        grip = self.arm.gripper_status()
        cfg = self.config.gripper
        if (grip['state'] != 'stopped' or grip['fault']
                or not abs(grip['position_mm'] - cfg.open_mm) <= cfg.tolerance_mm):
            raise ArmError('GRIPPER_NOT_RELEASED')
        start, _ = self.arm.read_settled_pose()
        steps = self.park_steps(start)
        if steps:
            self._preview_refined_chain(steps)
            self._move_path('park', [(p,v) for _,p,v,_ in steps], steps[0][3])
        self._check_cancel()
        actual, _ = self.arm.read_settled_pose()
        if self.config.motion.mzi_unified:
            from .photo_pose import require_photo
            require_photo(actual, self.arm.read_joint_angles())
        elif not self._pose_matches(actual, park_pose()):
            raise ArmError('PARK_POSE_MISMATCH')
        return {'park_completed': True, 'park_tcp_m': actual.tolist()}

    def _go_to_observation(self, coarse_xy, *, gripper_needed):
        motion = self.config.motion
        blocked = set()
        staged = None
        with self.phase("preflight") as details:
            current = self.arm.read_settled_pose()
            check_pickup = gripper_needed and self._needs_coarse_pickup_check()
            adaptive = (check_pickup and self.auto_once and self.short_legs and self.planned_observation_style
                        and self.planned_observation_yaw is not None and self.arm.continuous_paths
                        and self.arm.chain_canceled is not None and not self.arm.diagnose_remote_tcp)
            if adaptive:
                candidates = [] if self.staged_view and self.arm.direct_planning else None
                try:
                    path = self._plan_batch_view(current[0], coarse_xy, details, blocked, candidates=candidates)
                except ArmError as error:
                    if error.code != 'OBSERVATION_PATH_REJECTED' or not candidates:
                        raise
                    path, staged = self._plan_empty_midpoint(current[0], coarse_xy, candidates[0], details)
            else:
                path = self._plan_observation(current[0], coarse_xy, details, check_pickup=check_pickup)
            self._stage_paths['observation'] = path
        with self.phase("initialize"):
            self.arm.initialize_motion()
            if gripper_needed:
                self.arm.initialize_gripper()
                self._grip("open", closing=False)
        if len(path) == 1:
            return current

        def execute(points):
            steps = self._empty_travel_steps('observation_move', points)
            return self._move_path('observation_move', [(p, v) for _, p, v, _ in steps],steps[0][3])
        if staged is not None:
            # No retry handler around either dispatch. A partial move or a
            # rejected second half must leave the claw empty and the cycle stopped.
            goal, seed = staged
            self._check_empty_view(current[0], seed, opened=True)
            execute(path)
            with self.phase('observation_midpoint') as details:
                actual, _ = self.arm.read_settled_pose()
                measured = self.arm.read_joint_angles()
                self._check_empty_view(actual, measured, opened=True)
                if (np.linalg.norm(actual[:3, 3] - path[-1][:3, 3]) > .0005
                        or rotation_error(actual, path[-1]) > .005):
                    raise ArmError('CONTROLLER_PREVIEW_POSITION_CHANGED')
                self.emit(dict(stage=self.current_phase, event='empty_view_midpoint',
                               xyz_mm=np.round(actual[:3, 3] * 1000., 3).tolist(),
                               measured_joints_rad=measured.tolist()))
                path = [actual, *self._transit(actual, cartesian_turn_waypoints(actual, goal))]
                details['planned_tcp_m'] = [p.tolist() for p in path]
                self._preview_observation(path, coarse_xy, details, check_pickup=True)
                self._check_empty_view(actual, measured, opened=True)
                self._stage_paths['observation'] = path
                self._confirmed_motion_stages.discard('observation')
            return execute(path)
        try:
            return execute(path)
        except ArmError as error:
            # The arm may reach the clearance plane with different joints
            # from the virtual seed. Never replay an issued or partial stroke.
            if not adaptive or not hasattr(error, 'unissued_start'):
                raise
            actual, joints = error.unissued_start
            if abs(actual[2, 3] - OBSERVATION_TCP_Z_M) > .0005:
                raise
            with self.phase('observation_replan') as details:
                self._check_empty_view(actual, joints, opened=True)
                details['rejected_stroke'] = str(error)
                blocked.add(yaw_of(path[-1]))
                path = self._plan_batch_view(actual, coarse_xy, details, blocked, clearance_joints=joints)
                self._stage_paths['observation'] = path
                self._confirmed_motion_stages.discard('observation')
        # One replacement from a settled empty pose. No catch around this move.
        return execute(path)

    def _check_empty_view(self, current, joints, *, opened):
        self._check_cancel()
        if self.object_gripped or self.arm.carrying:
            raise ArmError('INVALID_OBSERVATION_PREVIEW')
        self.arm._check_start(current, joints)
        if opened:
            status = self.arm.gripper_status()
            grip = self.config.gripper
            # The supervised G2 reports only the motion bits on this bench
            # (e.g. raw 2 throughout an active hold). Require the acknowledged
            # initialization and verify the measured opening and stopped state.
            if (not self.arm.gripper_initialized or status['fault'] or status['state'] != 'stopped'
                    or abs(status['position_mm'] - grip.open_mm) > grip.tolerance_mm):
                raise ArmError('GRIPPER_NOT_RELEASED')

    def _batch_views(self, current, xy, blocked, *, after_clearance):
        if not after_clearance:
            # Resolve the requested style strictly before considering alternatives.
            yield next(self._observation_paths(current, xy)), self.planned_observation_style
        # Only after an explicit geometric veto. Keep the same marker under
        # the optical axis, using the calibrated camera offset at each yaw.
        choices = []
        for path, style in self._observation_options(current, xy):
            if style not in ('current/direct/1', 'current/direct/0'):
                continue
            if self.config.motion.combine_observation_motion and style.endswith('/0'):
                continue
            goal = path[-1]
            if any(abs(wrap_yaw(yaw_of(goal) - yaw)) < 1e-6 for yaw in blocked):
                continue
            if after_clearance and style.endswith('/1'):
                # Use the measured Z (often 399.9985 mm) without commanding
                # a second micrometre-scale vertical clearance adjustment.
                motion = self.config.motion
                profile = getattr(motion.pregrasp_profiles, motion.pregrasp_profile)
                goals = transit_waypoints(current, cartesian_turn_waypoints(current, goal),
                                           profile.split_long_moves)
                path = [current, *self._transit(current, goals)]
            if len(path) > 1:
                choices.append((path, style))
        # Prefer a shorter base sweep as well as a short camera-to-pickup path.
        def cost(option):
            goal = option[0][-1]
            travel = np.linalg.norm(goal[:2, 3] - current[:2, 3]) + np.linalg.norm(goal[:2, 3] - xy)
            sweep = base_sweep_rad(current[:2, 3], goal[:2, 3])
            return (travel * 1000. + EMPTY_SWEEP_WEIGHT_MM_PER_RAD * sweep, rotation_error(current, goal))
        yield from sorted(choices, key=cost)

    def _view_schedules(self, current, xy, blocked, seed, *, after_clearance):
        """Exhaust the uninterrupted views before trying a turn on the clearance plane."""
        turns = []
        for path, style in self._batch_views(current, xy, blocked, after_clearance=after_clearance):
            yield path, style
            # Only reached after a recoverable rejection. Keep the original
            # chord and camera target. Never reissue a stroke after a write.
            if (self.arm.direct_planning and style == 'current/direct/1'
                    and rotation_error(current, path[-1]) > .005
                    and np.linalg.norm(current[:2, 3] - path[-1][:2, 3]) > .001):
                turns.append(path[-1])
        for goal in turns:
            self._check_empty_view(current, seed, opened=after_clearance)
            try:
                # Changing the rotation schedule cannot repair a veto at
                # the shared endpoint. Do not replan the prefix in this case.
                self.arm.check_workspace(goal)
            except ArmError as error:
                if error.code != 'TCP_LIMIT':
                    raise
                continue
            path = self._path_to(current, goal, OBSERVATION_TCP_Z_M, rotate_during_translation=False)
            yield path, 'current/direct/0'

    @staticmethod
    def can_stage_view(path, style, error):
        """Only a distant veto on a straight, level empty crossing qualifies."""
        current, goal = path[0], path[-1]
        if (style != 'current/direct/1' or error.code != 'TCP_LIMIT'
                or getattr(error, 'failed_sample', 0) <= 0 or not hasattr(error, 'view_veto_xy')
                or current[2, 3] > OBSERVATION_TCP_Z_M or abs(goal[2, 3] - OBSERVATION_TCP_Z_M) >= 1e-9):
            return False
        delta = goal[:2, 3] - current[:2, 3]
        flat = [p for p in path[1:] if np.linalg.norm(p[:2, 3] - current[:2, 3]) > 1e-9]
        return (np.linalg.norm(delta) > .220
                and (error.view_veto_xy - current[:2, 3]) @ delta > .5 * (delta @ delta)
                and straight_stroke(at_z(current, OBSERVATION_TCP_Z_M), flat))

    def empty_view_legs(self, current, goal):
        """Use the identical physical midpoint for the batch forecast and the empty approach."""
        clear = at_z(current, OBSERVATION_TCP_Z_M)
        turn = Rotation.from_matrix(clear[:3, :3].T @ goal[:3, :3]).as_rotvec()
        mid = clear.copy()
        mid[:2, 3] = .5 * (clear[:2, 3] + goal[:2, 3])
        mid[:3, :3] = clear[:3, :3] @ Rotation.from_rotvec(.5 * turn).as_matrix()
        prefix = self._path_to(current, mid, OBSERVATION_TCP_Z_M, rotate_during_translation=True)
        tail = self._transit(mid, [goal])
        return prefix, tail

    def _plan_empty_midpoint(self, current, xy, candidate, details):
        """Prove geometric continuity to the camera and grant only the empty prefix."""
        goal, seed = candidate
        self._check_empty_view(current, seed, opened=False)
        if (not self.staged_view or not self.arm.direct_planning or self.arm._at_contact
                or self.arm._gripper_command_pending or self.planned_route is not None):
            raise ArmError('INVALID_OBSERVATION_PREVIEW')
        prefix, tail = self.empty_view_legs(current, goal)
        mid = prefix[-1]
        proposed = self._empty_travel_steps('observation_move', [*prefix, *tail])
        forecast = self.arm._observation_lookahead(proposed, xy)
        split = len(prefix) - 1
        # As for the coarse pickup, suffix IK is advisory only. This label
        # is not a legal motion stage. No forecast rows reach checked_stages.
        forecast[split:len(proposed)] = [('future_observation', p, v, a) for _, p, v, a in proposed[split:]]
        rows = self.arm._continuous_chain(current, seed, forecast, live=False, tcp_prefix_count=split)
        if (len(rows) != len(forecast) or any(r['stage'] != s[0] for r, s in zip(rows, forecast))
                or not all(r['static_tcp_queried'] for r in rows[:split])):
            raise ArmError('CONTROLLER_PREVIEW_INCOMPLETE')
        self._check_empty_view(current, seed, opened=False)
        self._preview_observation(prefix, xy, details, check_pickup=False)
        details.update(observation_style='staged', planned_tcp_m=[p.tolist() for p in prefix],
                       observation_yaw_deg=float(np.rad2deg(yaw_of(goal))), future_view_tcp_m=goal.tolist())
        self.emit(dict(stage=self.current_phase, event='empty_view_prefix',
                       xyz_mm=np.round(mid[:3, 3]*1000., 3).tolist()))
        return prefix, candidate

    def _plan_batch_view(self, current, xy, details, blocked, *, clearance_joints=None, candidates=None):
        after_clearance = clearance_joints is not None
        seed = clearance_joints if after_clearance else self.arm.read_joint_angles()
        rejected = []
        for path, style in self._view_schedules(current, xy, blocked, seed, after_clearance=after_clearance):
            self._check_cancel()
            yaw = yaw_of(path[-1])
            details.update(observation_yaw_deg=float(np.rad2deg(yaw)), observation_style=style,
                           planned_tcp_m=[p.tolist() for p in path])
            if len(path) == 1:
                return self._plan_observation(current, xy, details, check_pickup=True)
            self._empty_entry.pop('observation_move', None)
            try:
                self._preview_observation(path, xy, details, check_pickup=True)
            except ArmError as error:
                # Only a sampled camera/virtual-pickup failure can be repaired
                # by changing the view. A measured start veto has no step index.
                index = getattr(error, 'step_index', None)
                if not (type(index) is int and 0 <= index < len(path) and
                        ((error.code == 'TCP_LIMIT' and getattr(error, 'failed_sample', 0) > 0)
                         or kinematic_rejection(error)
                         or (error.code == 'CONTROLLER_PREVIEW_REJECTED'
                             and getattr(error, 'check_result', None) == 21))):
                    raise
                if index < len(path) - 1 and all(
                        np.linalg.norm(p[:2, 3] - current[:2, 3]) < 1e-9
                        and rotation_error(current, p) < 1e-7 for p in path[1:index + 2]):
                    # Every camera yaw shares the same vertical clearance.
                    raise
                self._check_empty_view(current, seed, opened=after_clearance)
                if (candidates is not None and not candidates and not after_clearance
                        and getattr(error, 'view_diagnosis', None) == 'continuous'
                        and self.can_stage_view(path, style, error)):
                    candidates.append((path[-1].copy(), seed.copy()))
                blocked.add(yaw)
                rejected.append(dict(yaw_deg=details['observation_yaw_deg'], style=style, reason=str(error)))
                details['rejected_observation_paths'] = rejected
                continue
            if blocked:
                self._check_empty_view(current, seed, opened=after_clearance)
                self.emit(dict(stage=self.current_phase, event='observation_route_selected',
                               after_clearance=after_clearance, rejected_views=len(blocked),
                               yaw_deg=details['observation_yaw_deg'], style=style,
                               xyz_mm=np.round(path[-1][:3, 3] * 1000., 3).tolist()))
            return path
        last = rejected[-1]['reason'] if rejected else details.get('rejected_stroke', '')
        raise ArmError('OBSERVATION_PATH_REJECTED', f'{len(blocked)} views rejected. {last}')

    def _observation_paths(self, current, coarse_xy):
        # Regenerate with the fresh scan, preserving the selected corner and
        # rotation schedule. Candidate indices change when yaw is prioritised.
        for path, style in self._observation_options(current, coarse_xy):
            if self.planned_observation_style is None:
                yield path
            elif (style == self.planned_observation_style and self.planned_observation_yaw is not None
                  and abs(wrap_yaw(yaw_of(path[-1]) - self.planned_observation_yaw)) < 1e-6):
                yield path
                return
        if self.planned_observation_style is not None:
            raise ArmError('OBSERVATION_ROUTE_CHANGED')

    def _observation_options(self, current, coarse_xy):
        from .m02 import mzi_view_rejection

        config = self.config
        motion = config.motion
        args = current, config.tcp_from_camera, coarse_xy, config.vision.observation_m
        transferred = (checked_transform(self.planned_route["observation_tcp_m"])
                       if self.planned_route is not None else None)
        default = transferred if transferred is not None else nominal_observation_pose(*args)
        if not motion.adaptive_observation:
            path = self._path_to(current, default, OBSERVATION_TCP_Z_M,
                                 rotate_during_translation=motion.combine_observation_motion)
            if error := mzi_view_rejection(config, path):
                raise error
            yield path, 'fixed'
            return

        # Rotate the calibrated camera offset toward the part to reduce TCP reach.
        offset = np.asarray(coarse_xy) - default[:2, 3]
        inward = wrap_yaw(np.arctan2(coarse_xy[1], coarse_xy[0]) - np.arctan2(offset[1], offset[0]))
        yaws = []
        outward = wrap_yaw(inward + np.pi)
        candidates = ((yaw_of(transferred),) if transferred is not None else
                      (self.planned_observation_yaw, inward, 0., inward - np.pi / 6, inward + np.pi / 6,
                       outward, outward - np.pi / 6, outward + np.pi / 6))
        # With a fixed optical axis target the TCP follows a circle around the
        # marker. Its two tangent points from the base bound the available
        # bearings. They may be reachable when all seven radial views fail.
        radius, offset_length = np.linalg.norm(coarse_xy), np.linalg.norm(offset)
        if transferred is None and self.short_legs and 0. < offset_length < radius:
            tangent = np.arccos(offset_length / radius)
            candidates += (wrap_yaw(inward + tangent), wrap_yaw(inward - tangent))
        for yaw in candidates:
            if yaw is None:
                continue
            if all(abs(wrap_yaw(yaw - other)) > np.deg2rad(2.) for other in yaws):
                yaws.append(yaw)

        def segment_radius(first, last):
            delta = last - first
            distance_squared = delta @ delta
            fraction = np.clip(-(first @ delta) / distance_squared, 0., 1.) if distance_squared else 0.
            return np.linalg.norm(first + fraction * delta)

        detours = []
        yielded_direct = False
        rejection = None
        for yaw in yaws:
            goal = transferred if transferred is not None else nominal_observation_pose(*args, yaw=yaw)
            departure, arrival = current[:2, 3], goal[:2, 3]
            direct_radius = segment_radius(departure, arrival)
            corners = [np.array([departure[0], arrival[1]]), np.array([arrival[0], departure[1]])]
            bypasses = [(min(segment_radius(departure, corner), segment_radius(corner, arrival)), corner, axis)
                        for corner, axis in zip(corners, ('y-first', 'x-first'))]
            bypasses.sort(key=lambda item: -item[0])
            starts = [current]
            if (current[2, 3] > OBSERVATION_TCP_Z_M + motion.position_tolerance_m
                    and np.linalg.norm(goal[:2, 3]) > np.linalg.norm(current[:2, 3])):
                starts.insert(0, at_z(current, OBSERVATION_TCP_Z_M))
            for start in starts:
                entry = 'current' if start is current else 'lower'
                modes = (True, False) if motion.combine_observation_motion else (False,)
                for combine in modes:
                    path = self._path_to(start, goal, OBSERVATION_TCP_Z_M, rotate_during_translation=combine)
                    path = path if start is current else [current, *path]
                    if error := mzi_view_rejection(config, path):
                        rejection = error
                        continue
                    yielded_direct = True
                    yield path, f'{entry}/direct/{int(combine)}'
                for radius, corner, axis in bypasses:
                    if radius <= direct_radius + 1e-6:
                        continue
                    for combine in modes:
                        path = self._path_to(start, goal, OBSERVATION_TCP_Z_M,
                                             rotate_during_translation=combine, via_xy=corner)
                        path = path if start is current else [current, *path]
                        if error := mzi_view_rejection(config, path):
                            rejection = error
                            continue
                        detours.append((path, f'{entry}/{axis}/{int(combine)}'))
        if not yielded_direct and not detours and rejection is not None:
            raise rejection
        yield from detours

    def _needs_coarse_pickup_check(self):
        return (self.config.motion.adaptive_observation and self.arm.supervised
                and self.planned_route is None
                and np.allclose(self.config.grasp.marker_to_pinch_m[:2], 0.))

    def _observation_checks(self, path, coarse_xy, *, check_pickup):
        yield False, path
        if check_pickup:
            above_pickup = path[-1].copy()
            above_pickup[:2, 3] = coarse_xy
            yield True, [path[-1], above_pickup]

    def _preview_observation(self, path, coarse_xy, details, *, check_pickup):
        """Validate remote points from their predecessors, with a live veto on every move."""
        steps = self._empty_travel_steps('observation_move', path)
        lookahead = None
        if check_pickup:
            above = path[-1].copy()
            above[:2, 3] = coarse_xy
            details['coarse_pickup_tcp_m'] = above.tolist()
            if not np.allclose(above, path[-1], atol=1e-12, rtol=0):
                # Automatic runs always remeasure with D435 and preview the actual
                # transfer from rest. The coarse estimate is never dispatched.
                if self.auto_once and self.arm.continuous_paths and self._needs_coarse_pickup_check():
                    lookahead = above[:2, 3]
                    details['coarse_pickup_check'] = 'kinematics_only'
                else:
                    steps.extend(self._pregrasp_transit_steps([above]))
        self._preview_refined_chain(steps, coarse_pickup_xy=lookahead)
        details['observation_preview'] = ('measured_start_direct_ik_fk' if self.arm.direct_planning is True
                                          else 'measured_start_continuous_ik_firmware')

    @staticmethod
    def _observation_ik_rejected(error):
        return (getattr(error, 'vendor_method', None) == 'get_inverse_kinematics'
                and error.vendor_code == 10)

    def _plan_observation(self, current, coarse_xy, details, *, check_pickup=False):
        rejected = []
        pickup_failure = None
        for path in self._observation_paths(current, coarse_xy):
            self._check_cancel()
            yaw_deg = float(np.rad2deg(yaw_of(path[-1])))
            details.update(planned_tcp_m=[pose.tolist() for pose in path], observation_yaw_deg=yaw_deg)
            # Even a single observation move can have a future pickup leg.
            # Check that leg from the predicted camera posture, not from rest.
            chained = (self.arm.supervised and self.planned_observation_yaw is not None
                       and self.arm.chain_canceled is not None and len(path) > 1)
            pickup_segment = False
            try:
                if chained:
                    self._preview_observation(path, coarse_xy, details, check_pickup=check_pickup)
                    return path
                for pickup_segment, waypoints in self._observation_checks(path, coarse_xy, check_pickup=check_pickup):
                    if pickup_segment:
                        above_pickup = waypoints[-1]
                        details['coarse_pickup_tcp_m'] = above_pickup.tolist()
                    elif self.arm.supervised:
                        # A detour cannot repair an endpoint veto from this posture.
                        # Still sample the complete path for every viable candidate.
                        self.arm.check_workspace(waypoints[-1])
                    self.arm.check_path(waypoints)
            except ArmError as error:
                ik = self._observation_ik_rejected(error)
                pose_detail = (f'; xyz_mm={error.failed_pose_xyz_mm}, rpy_deg={error.failed_pose_rpy_deg}'
                               if ik else '')
                if pickup_segment and (ik or error.code in {'TCP_LIMIT', 'JOINT_LIMIT'}):
                    xy_mm = np.round(np.asarray(coarse_xy) * 1000., 2).tolist()
                    pickup_failure = failure = ArmError('PICKUP_CLEARANCE_REJECTED',
                        f'Hik source XY={xy_mm} mm at Z={above_pickup[2, 3] * 1000.:g} mm; {error}{pose_detail}')
                elif ik:
                    failure = ArmError('OBSERVATION_IK_REJECTED', f'{error}{pose_detail}')
                else:
                    failure = error
                if ik:
                    failure.vendor_method = error.vendor_method
                    failure.vendor_code = error.vendor_code
                    failure.failed_pose_xyz_mm = error.failed_pose_xyz_mm
                    failure.failed_pose_rpy_deg = error.failed_pose_rpy_deg
                if (not self.config.motion.adaptive_observation
                        or (not ik and error.code not in {'TCP_LIMIT', 'JOINT_LIMIT'})):
                    raise failure
                rejected.append({'yaw_deg': yaw_deg, 'error': str(failure)})
                details['rejected_observation_paths'] = rejected
                # Do not retry after a controller warning or another change in readiness.
                try:
                    self.arm._idle(ready=True)
                except ArmError as state_error:
                    details['replan_controller_state'] = str(state_error)
                    raise failure from state_error
            else:
                return path
        if pickup_failure is not None:
            raise pickup_failure
        raise ArmError('OBSERVATION_PATH_REJECTED', f'{len(rejected)} paths rejected; last: {rejected[-1]["error"]}')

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
            timeout=self.config.vision.timeout_s,
            observation_yaw=yaw_of(self._stage_paths['observation'][-1]))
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

    def _pregrasp(self, *, gripper_needed, preflight_placement=False):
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
        measured = None
        if self.planned_observation_yaw is not None:
            try:
                rgb_center = None
                if self.tracker.marker_id is None:
                    _, detection = self.observe_rgb(sample)
                    rgb_center = detection.center_px
                measured = self.measure_center(sample, hand_eye, attempts=1, aligned_center=rgb_center)
            except ArmError as error:
                if error.code not in {'MARKER_NOT_DETECTED', 'CAMERA_TIMEOUT', 'STALE_FRAME', 'INVALID_DEPTH',
                                      'INVALID_DEPTH_ROI', 'INCONSISTENT_DEPTH', 'MARKER_UNSTABLE'}:
                    raise
                self.emit({'stage': 'depth_measurement', 'event': 'align_needed', 'error_code': error.code})
        if measured is None:
            _, aligned, sample = align_rgb(
                sample, hand_eye, self.observe_rgb, move, self.arm.clock, self.canceled,
                lambda row: self.emit({'stage': 'align_rgb', 'event': 'sample', **row}),
                distance=self.config.vision.observation_m, tolerance_px=self.config.vision.pixel_tolerance,
                max_corrections=self.config.vision.max_corrections, bands=self.config.vision.alignment_bands,
                observation_yaw=yaw_of(self._stage_paths['observation'][-1]))
            measured = self.measure_center(sample, hand_eye, aligned_center=aligned.center_px)
        obs, quality = measured
        if self.planned_route is not None:
            with self.phase("plan_grasp") as details:
                config = self.config
                grasp = config.grasp
                target = plan_target(obs.pose, sample[0], grasp.marker_to_pinch_m,
                                     config.gripper.tcp_to_pinch_m, grasp.closing_axis_tcp,
                                     grasp.yaw_adjustment_rad, flipped=self.planned_grasp_flip)
                path = [sample[0], *cartesian_turn_waypoints(sample[0], target.pregrasp_tcp)]
                if not self._pose_matches(sample[0], target.pregrasp_tcp):
                    self.arm.check_path(path)
                    self._preview_refined_chain(self._pregrasp_transit_steps(path[1:]))
                else:
                    path = path[:1]
                self._stage_paths["pregrasp_transfer"] = path
                details.update(pregrasp_tcp_m=target.pregrasp_tcp.tolist(), grasp_tcp_m=target.grasp_tcp.tolist(),
                               depth_m=quality.depth_m, depth_spread_m=quality.temporal_range_m)
            for label, goal, speed, acceleration in self._pregrasp_transit_steps(path[1:]):
                self._move(label, goal, speed=speed, acceleration=acceleration)
            return obs, target.grasp_tcp
        with self.phase("plan_grasp") as details:
            details.update(coarse_xy_mm=(coarse * 1000.).tolist(),
                           measured_marker_xyz_mm=(obs.pose[:3, 3] * 1000.).tolist(),
                           marker_to_pinch_mm=list(self.config.grasp.marker_to_pinch_mm),
                           correction_xy_mm=((obs.pose[:2, 3] - coarse) * 1000.).tolist())
            horizontal, target = select_target(self.arm, self.config, obs, sample)
            approach = self._empty_travel_steps('pregrasp_transfer', [sample[0], horizontal])
            if (self.arm.supervised and self.planned_observation_yaw is not None
                    and not np.allclose(sample[0], horizontal, atol=1e-9)):
                self._preview_refined_chain(approach)
            self._stage_paths['pregrasp_transfer'] = [sample[0], horizontal]
            if not self.config.grasp.symmetric_180:
                self._stage_paths['pregrasp_transfer'].append(target.pregrasp_tcp)
            details.update(pregrasp_tcp_m=target.pregrasp_tcp.tolist(), grasp_tcp_m=target.grasp_tcp.tolist(),
                           depth_m=quality.depth_m, depth_spread_m=quality.temporal_range_m)
        if not np.allclose(sample[0], horizontal, atol=1e-9):
            sample = self._move("pregrasp_transfer", horizontal, speed=approach[0][2],
                                acceleration=approach[0][3])
        with self.phase("pregrasp_rotation") as details:
            if self.config.motion.mzi_fast_empty and (self.object_gripped or self.arm.carrying):
                raise ArmError('INVALID_EMPTY_TRAVEL')
            confirm_j7 = None
            if self.arm.supervised and self.config.grasp.symmetric_180:
                def confirm_j7(start, goal):
                    return self.confirm_motion is not None and self.confirm_motion('pregrasp_rotation', start, goal)
            elif self.arm.supervised and 'pregrasp_transfer' not in self._confirmed_motion_stages:
                if self.confirm_motion is None or self.confirm_motion(
                        'pregrasp_transfer', sample[0], target.pregrasp_tcp) is not True:
                    raise ArmError('MOTION_UNAUTHORIZED')
            flipped = self.planned_grasp_flip
            if (preflight_placement and self._adaptive_transfer() and self.config.screen_symmetric_transfer
                    and flipped is not None):
                flipped = self._splitter_grasp(sample[0], obs.pose, target)
                details['grasp_flipped'] = flipped
            actual, grasp = rotate_target(self.arm, self.config, target,
                                          lambda row: self.emit({'stage': 'pregrasp_rotation', **row}),
                                          self._check_cancel, confirm=confirm_j7, flipped=flipped)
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
        if detection.wide_window:
            self.emit({'stage': 'align_rgb', 'event': 'wide_window_detection',
                       'marker_id': detection.marker_id, 'frame_number': int(frame.number)})
        if preview is not None:
            preview(frame, detection, tcp)
        return frame, detection

    def measure_center(self, sample, hand_eye, *, attempts=3, aligned_center=None):
        """Require a fresh uninterrupted depth window at the same locked observation."""
        vision = self.config.vision
        locked = self.tracker.marker_id
        retries = misses = 0
        deadline = None
        last_frame = last_miss = None

        def capture_window():
            nonlocal last_frame
            for _ in range(CENTER_FRAMES):
                self._check_cancel()
                timeout = vision.frame_timeout_s
                if deadline is not None:
                    timeout = min(timeout, deadline - self.arm.clock())
                    if timeout <= 0:
                        raise ArmError('CAMERA_TIMEOUT', 'marker recovery deadline')
                last_frame = self.frames.capture(sample[1], timeout)
                self._check_cancel()
                if not self._pose_matches(sample[0], self.arm.read_tcp_pose()):
                    raise ArmError('MOTION_NOT_SETTLED')
                numbers.append(int(last_frame.number))
                yield last_frame

        while True:
            numbers = []
            try:
                obs, quality = measure_marker(capture_window(), self.tracker, sample, hand_eye, vision)
                self._check_cancel()
                wide_frames = [n for n, d in zip(numbers, quality.detections) if d.wide_window]
                if (misses or wide_frames) and aligned_center is not None and any(
                        np.linalg.norm(d.center_px - aligned_center) > vision.pixel_tolerance
                        for d in quality.detections):
                    raise ArmError('MARKER_UNSTABLE', 'marker moved since RGB alignment')
                if misses and self.arm.supervised:
                    self.arm._idle(ready=True)
                if deadline is not None and self.arm.clock() >= deadline:
                    raise ArmError('CAMERA_TIMEOUT', 'marker recovery deadline')
            except ArmError as error:
                # Keep the one-shot observation shortcut and the original depth
                # error budget. Missing tags never reset either freshness watermark.
                if attempts <= 1:
                    raise
                if error.code == 'MARKER_NOT_DETECTED' and locked is not None and numbers:
                    last_miss = last_frame
                    if deadline is None:
                        deadline = self.arm.clock() + MARKER_RETRY_SECONDS
                    misses += 1
                    retry = misses <= MARKER_RETRY_LIMIT
                elif error.code in {'INVALID_DEPTH', 'INCONSISTENT_DEPTH', 'CAMERA_TIMEOUT', 'STALE_FRAME'}:
                    retries += 1
                    retry = retries < attempts
                else:
                    raise
                row = dict(stage='depth_measurement', marker_id=locked, attempt=retries+misses,
                           error_code=error.code, frame_number=numbers[-1] if numbers else None,
                           marker_misses=misses)
                if not retry or (deadline is not None and self.arm.clock() >= deadline):
                    if last_miss is not None:
                        error.missed_frame = last_miss
                        self.emit(dict(row, event='reacquire_failed', missed_frame_number=int(last_miss.number)))
                    raise
                self.emit(dict(row, event='retry'))
                self._check_cancel()
                if deadline is not None and self.arm.supervised:
                    self.arm._idle(ready=True)
                continue
            self.emit({'stage': 'depth_measurement', 'event': 'sample', 'marker_id': obs.marker_id,
                       'frame_numbers': numbers, 'marker_misses': misses,
                       'wide_window_frames': wide_frames,
                       'depth_m': quality.depth_m, 'valid_fractions': quality.valid_fractions,
                       'mad_m': quality.mad_m, 'spread_m': quality.temporal_range_m,
                       'marker_yaw_rad': obs.yaw_rad})
            return obs, quality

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
                speed = self._preview_speed_limits.get('trial_lift', config.motion.approach_speed_m_s)
                raised = self._move("trial_lift_motion", goal, speed=speed, check_held=True)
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
                speed = self._preview_speed_limits.get('trial_lift', profile.trial_mm_s / 1000.)
                if speed > self.config.motion.approach_speed_m_s:
                    raise ArmError('SPEED_LIMIT', 'trial profile exceeds approach limit')
                raised = arm.move_pose(goal, speed, monitor=monitor,
                                       acceleration=profile.approach_acceleration_mm_s2 / 1000.)
                details['speed_m_s'] = speed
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

    def _pick(self, *, preflight_placement=False):
        self._transfer_preference = 'sync'
        self._transfer_screened = False
        self._forecast_lower_veto = False
        self._transfer_review = False
        self._preview_speed_limits.clear()
        self._empty_entry.clear()
        self._checked_vertical.clear()
        if not self.config.trial.enabled:
            raise ArmError("TRIAL_LIFT_REQUIRED")
        motion = self.config.motion
        profile = getattr(motion.pregrasp_profiles, motion.pregrasp_profile)
        if motion.speed_mm_s is None or motion.acceleration_mm_s2 is None or motion.approach_speed_mm_s is None:
            raise ArmError('MOTION_SAFETY_UNCONFIGURED', 'motion limits are required')
        if (max(profile.observation_mm_s, profile.coarse_mm_s, profile.fine_mm_s, profile.transfer_mm_s,
                profile.approach_mm_s, profile.trial_mm_s, profile.lift_mm_s,
                profile.retreat_mm_s or 0.) > motion.speed_mm_s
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
        gripper = self.arm.gripper_status()
        if gripper["fault"] != 0:
            raise ArmError("GRIPPER_FEEDBACK_INVALID", f"fault={gripper['fault']}")
        if gripper["state"] != "stopped":
            raise ArmError("GRIPPER_NOT_RELEASED", f"state={gripper['state']}")
        obs, target = self._pregrasp(gripper_needed=True, preflight_placement=preflight_placement)
        current = self.arm.read_tcp_pose()
        if target[2, 3] >= current[2, 3]:
            raise ArmError('GRASP_HEIGHT_INVALID')
        trial = translated(target, [0., 0., self.config.trial.lift_m])
        if preflight_placement and self.arm.supervised:
            with self.phase('placement_preflight') as details:
                self._place_path(trial, target, np.linalg.solve(target, obs.pose), details=details,
                                 preview_prefix=self._approach_steps(current, target, trial), preview_origin=current)
        transit_speed = motion.grasp_clearance_m_s
        if (self.arm.supervised and transit_speed is not None
                and current[2, 3] - target[2, 3] > motion.pregrasp_clearance_m + motion.position_tolerance_m):
            clearance = at_z(target, target[2, 3] + motion.pregrasp_clearance_m)
            legs = self._vertical_legs('grasp_clearance', current, clearance, transit_speed)
            descent = [pose for pose, _ in legs]
            self._stage_paths["grasp_approach"] = [current, *descent, target]
            # Both modes sampled the descent, approach and trial from one seed.
            # is_tcp_limit cannot take a virtual seed.
            # Each move_pose checks its live leg. Recheck the low path together
            # from measured clearance before authorizing the final approach.
            checked_descent = (preflight_placement and self.arm.initialized
                               and self.arm.chain_canceled is not None
                               and 'grasp_clearance' in self._checked_vertical)
            if not checked_descent:
                self.arm.check_path([current, *descent, target, trial])
            self._move_path('grasp_clearance', legs, profile.lift_acceleration_mm_s2 / 1000.)
            if checked_descent:
                actual = self.arm.read_tcp_pose()
                if not self._pose_matches(actual, clearance):
                    raise ArmError("CONTROLLER_PREVIEW_POSITION_CHANGED")
                self.arm.check_path([actual, target, trial])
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

    def _placement_geometry(self, start, pick_tcp, tcp_from_marker):
        self.check_placement_permission()
        config, motion = self.config, self.config.motion
        target_yaw = config.task.target_yaw_rad
        if target_yaw is None:
            target_yaw = yaw_of(pick_tcp @ tcp_from_marker)
        release = release_pose(pick_tcp, tcp_from_marker, config.task.target_xy_m,
                               target_yaw, config.placement.offset_m)
        # Keep the carried object's reference geometry at or above the nominal
        # contact height until the separately checked final release segment.
        pre_release = at_z(release, release[2, 3] + motion.pregrasp_clearance_m)
        transfer_height = motion.transfer_height_m
        if self.planned_route is not None:
            transfer_height = float(self.planned_route["transfer_tcp_m"][2][3])
        if transfer_height < max(start[2, 3], pre_release[2, 3]):
            raise ArmError("TRANSFER_HEIGHT_TOO_LOW")
        lift_height = transfer_height if self.planned_route is None else float(self.planned_route["lift_tcp_m"][2][3])
        lift = at_z(start, lift_height)
        above = at_z(lift, transfer_height)
        above[:2, 3] = release[:2, 3]
        rotated = at_z(release, transfer_height)
        retreat = at_z(release, release[2, 3] + motion.retreat_clearance_m)
        combine_transfer = self.arm.supervised and motion.combine_transfer_motion
        if combine_transfer:
            planned_turn = self.planned_route["transfer_turn_rad"] if self.planned_route is not None else None
            travel = cartesian_turn_waypoints(lift, rotated, preferred_yaw=planned_turn)
            profile = getattr(motion.pregrasp_profiles, motion.pregrasp_profile)
            travel = self._transit(lift, transit_waypoints(lift, travel, profile.split_long_moves))
        else:
            travel = [above]
        return lift, travel, rotated, pre_release, release, retreat

    def _approach_steps(self, current, pick, trial):
        motion = self.config.motion
        profile = getattr(motion.pregrasp_profiles, motion.pregrasp_profile)
        steps = []
        if (motion.grasp_clearance_m_s is not None and
                current[2, 3] - pick[2, 3] > motion.pregrasp_clearance_m + motion.position_tolerance_m):
            clearance = at_z(pick, pick[2, 3] + motion.pregrasp_clearance_m)
            steps.extend(('grasp_clearance', pose, motion.grasp_clearance_m_s,
                          profile.lift_acceleration_mm_s2 / 1000.)
                         for pose in self._pickup_vertical(current, clearance, profile))
        acceleration = profile.approach_acceleration_mm_s2 / 1000.
        if self.config.trial.verification_mode == 'rgbd':
            trial_speed, trial_acceleration = motion.approach_speed_m_s, motion.acceleration_m_s2
        else:
            trial_speed, trial_acceleration = profile.trial_mm_s / 1000., acceleration
        steps.extend((('grasp_approach', pick, profile.approach_mm_s / 1000., acceleration),
                      ('trial_lift', trial, trial_speed, trial_acceleration)))
        return steps

    def _placement_steps(self, geometry, start):
        motion = self.config.motion
        profile = getattr(motion.pregrasp_profiles, motion.pregrasp_profile)
        lift, travel, rotated, pre_release, release, retreat = geometry
        transfer_acc = profile.transfer_acceleration_mm_s2 / 1000.
        lift_acc = profile.lift_acceleration_mm_s2 / 1000.
        approach_acc = profile.approach_acceleration_mm_s2 / 1000.
        steps = [('lift', pose, profile.lift_mm_s / 1000., lift_acc)
                 for pose in self._pickup_vertical(start, lift, profile)]
        steps.extend(('transfer', pose, profile.transfer_mm_s / 1000., transfer_acc) for pose in travel)
        if not motion.combine_transfer_motion:
            steps.extend(('rotate_at_transfer_height', pose, profile.transfer_mm_s / 1000., transfer_acc)
                         for pose in cartesian_turn_waypoints(travel[-1], rotated))
        steps.extend(('lower', pose, motion.clearance_transit_m_s or profile.approach_mm_s / 1000.,
                      lift_acc if motion.clearance_transit_m_s is not None else approach_acc)
                     for pose in self._transit(rotated, [pre_release], max_distance=.120))
        steps.extend((('release_height', release, motion.release_speed_m_s, motion.acceleration_m_s2),
                      ('retreat', retreat, (profile.retreat_mm_s or profile.lift_mm_s) / 1000., lift_acc)))
        return steps

    def _pregrasp_transit_steps(self, poses):
        motion = self.config.motion
        profile = getattr(motion.pregrasp_profiles, motion.pregrasp_profile)
        return [('pregrasp_transfer', pose, profile.transfer_mm_s / 1000.,
                 profile.transfer_acceleration_mm_s2 / 1000.) for pose in poses]

    def nominal_cycle(self, start, marker_xyz, marker_yaw, *, observation_path, alternate_grasp=False):
        """Plan one phase sequence from the batch snapshot, without reading devices."""
        cfg = self.config
        motion = cfg.motion
        profile = getattr(motion.pregrasp_profiles, motion.pregrasp_profile)
        path = observation_path
        camera_pose = path[-1]
        marker = marker_pose(marker_xyz, marker_yaw)
        options = [(flipped, plan_target(marker, camera_pose, cfg.grasp.marker_to_pinch_m, cfg.gripper.tcp_to_pinch_m,
                               cfg.grasp.closing_axis_tcp, cfg.grasp.yaw_adjustment_rad, flipped=flipped))
                   for flipped in ((False, True) if cfg.grasp.symmetric_180 else (False,))]
        options.sort(key=lambda option: rotation_error(camera_pose, option[1].pregrasp_tcp))
        flipped, target = options[-1] if alternate_grasp else options[0]
        above = camera_pose.copy()
        above[:2, 3] = target.pregrasp_tcp[:2, 3]
        pick = target.grasp_tcp
        trial = translated(pick, [0., 0., cfg.trial.lift_m])
        transfer_acc = profile.transfer_acceleration_mm_s2 / 1000.
        steps = self._empty_travel_steps('observation', path)
        if self.planned_route is not None:
            steps.extend(self._pregrasp_transit_steps(cartesian_turn_waypoints(camera_pose, target.pregrasp_tcp)))
        else:
            steps.extend(self._empty_travel_steps('pregrasp_transfer', [camera_pose, above]))
            # The nominal Cartesian check models the turn. The live J7
            # command retains its own measured joint and FK checks.
            turns = cartesian_turn_waypoints(above, target.pregrasp_tcp)
            steps.extend(('pregrasp_rotation', pose, profile.transfer_mm_s / 1000., transfer_acc)
                         for pose in self._transit(above, turns))
        steps.extend(self._approach_steps(target.pregrasp_tcp, pick, trial))
        steps.extend(self._placement_steps(self._placement_geometry(trial, pick, np.linalg.solve(pick, marker)), trial))
        return yaw_of(camera_pose), flipped, steps

    def _vertical_legs(self, name, start, goal, nominal):
        motion = self.config.motion
        profile = getattr(motion.pregrasp_profiles, motion.pregrasp_profile)
        rate = self._preview_speed_limits.get(name, nominal)
        if name in self._checked_vertical:
            checked_start, legs = self._checked_vertical[name]
            if (not np.allclose(checked_start, start, atol=1e-10, rtol=0)
                    or not np.allclose(legs[-1][0], goal, atol=1e-10, rtol=0)
                    or any(not 0 < speed <= rate <= nominal for _, speed in legs)):
                raise ArmError('CONTROLLER_PREVIEW_PATH_CHANGED')
            return legs
        return [(point, rate) for point in self._pickup_vertical(start, goal, profile, rate)]

    def _preview_refined_chain(self, steps, *, origin=None, before_grip=False, coarse_pickup_xy=None,
                               screen_transfer=None, trial_record=None):
        motion = self.config.motion
        profile = getattr(motion.pregrasp_profiles, motion.pregrasp_profile)
        self._checked_vertical.clear()
        self._checked_stages.clear()
        direct = self.arm.direct_planning is True
        if direct and not (self.auto_once and self.short_legs and self.planned_observation_yaw is not None
                           and self.planned_observation_style and self.planned_route is None):
            raise ArmError('INVALID_DIRECT_PLAN')
        if before_grip:
            if origin is None or self.object_gripped or self.arm.carrying:
                raise ArmError('INVALID_PREGRIP_STATE')
            seed = self.arm.read_joint_angles()
        # Only the current pick's verified trial can enable a loaded recheck.
        # Anchor every attempt to the same feedback, never a newly shifted grip.
        held_entry = (direct and not before_grip and (trial_record is not None or motion.mzi_remote_review)
                      and screen_transfer is True and self.config.remote_review_part)
        if held_entry:
            if (origin is None or trial_record is None or trial_record.marker_id != self.config.vision.marker_id
                    or not self.object_gripped or not self.arm.carrying
                    or not self.grasp_verified or not self.lift_completed):
                raise ArmError('TRIAL_LIFT_UNVERIFIED')
            seed = trial_record.raised_joints_rad
        first_rate = None
        entry_retries = 0
        initial_speeds = {stage: self._preview_speed_limits.get(stage, speed) for stage, _, speed, _ in steps}
        speed_limits = self._preview_speed_limits.copy()
        retries = {}
        factors = (2. / 3., 1. / 3.)
        require_review = direct and before_grip and self._forecast_lower_veto
        review_transfer = direct and screen_transfer is not None and self._transfer_review
        slower_review = False
        while True:
            self._check_cancel()
            candidate = bound_pick_steps(origin, [
                (stage, pose, min(speed, speed_limits.get(stage, speed)), acc) for stage, pose, speed, acc in steps
            ], motion, measured_entry=True)
            if first_rate is not None:
                name, goal, _, acc = candidate[0]
                first_rate = min(first_rate, candidate[0][2])
                entry = ([goal] if name in EMPTY_ENTRY_STAGES else
                         transit_waypoints(origin, [goal], True, max_distance=PICK_LEG_SECONDS * first_rate))
                candidate[:1] = [(name, point, first_rate, acc) for point in entry]
            options = {'screen_transfer': screen_transfer} if screen_transfer is not None else {}
            if held_entry:
                options['held_mm'] = trial_record.gripper_mm
                options['repeat_lift_review'] = slower_review
            elif require_review:
                options['forecast_lower_veto'] = True
            if review_transfer:
                options['transfer_review'] = True
            if coarse_pickup_xy is not None:
                options['coarse_pickup_xy'] = coarse_pickup_xy
            try:
                if direct:
                    checks = self.arm.plan_direct_chain(candidate, **options)
                else:
                    checks = self.arm.preview_cartesian_chain(candidate, **options)
            except ArmError as error:
                if slower_review:
                    # The replacement must stand on its own. In particular a
                    # fresh transfer failure must not restart at nominal speed.
                    raise
                if screen_transfer is not None and not getattr(error, 'lower_review_failed', False):
                    error.transfer_rejected = can_reroute(error, candidate)
                if error.code != 'CONTROLLER_PREVIEW_REJECTED' or getattr(error, 'check_result', None) != 24:
                    raise
                if direct:
                    # Only an unissued, stationary mode-1 vertical entry. Keep
                    # all collinear points at one rate and recheck the
                    # entire chain even if the original static veto disappears.
                    refused = getattr(error, 'preview_failure', {})
                    stage = 'lift' if held_entry else 'grasp_clearance'
                    if not ((held_entry or before_grip) and screen_transfer is True
                            and self.object_gripped == held_entry and self.arm.carrying == held_entry
                            and getattr(error, 'lower_review_failed', False)
                            and refused.get('vendor_code') == 1 and refused.get('check_result') == 24
                            and refused.get('step_index') == 0 and refused.get('only_check_type') == 1
                            and refused.get('segment') == candidate[0][0] == stage
                            and candidate[0][2] > .020):
                        raise
                    self._check_cancel()
                    self.arm._check_review_state(held_entry, origin, seed,
                                                 held_mm=trial_record.gripper_mm if held_entry else None)
                    require_review = True
                    review_transfer = review_transfer or getattr(error, 'transfer_review', False)
                    slower_review = True
                    speed_limits[stage] = .020
                    self.emit(dict(stage=stage, event='controller_preview_speed_retry', carrying=held_entry,
                                   scope='stage', step_index=0, check_result=24,
                                   retry_speed_mm_s=20., full_review=True))
                    continue
                stage = candidate[error.step_index][0]
                attempt = retries.get(stage, 0)
                # Release has its own configured speed. A separate J7 turn uses a joint rate.
                if stage in {'release_height', 'rotate_at_transfer_height'} or attempt == len(factors):
                    raise
                speed = initial_speeds[stage] * factors[attempt]
                rejected_rate = candidate[error.step_index][2]
                if rejected_rate <= speed:
                    speed = rejected_rate * factors[0]
                # A rejection starting at the measured pose applies to that leg.
                # Keep the remainder at nominal rates only if a fresh full check passes.
                vertical = (origin is not None and profile.split_long_moves
                            and stage in ('grasp_clearance', 'lift'))
                first_only = (error.step_index == 0 and attempt == 0 and len(candidate) > 1
                              and candidate[1][0] == stage and (vertical or stage in EMPTY_ENTRY_STAGES))
                if first_only:
                    if entry_retries >= 3:
                        raise
                    entry_retries += 1
                    first_rate = speed = rejected_rate * factors[0]
                else:
                    retries[stage] = attempt + 1
                    speed_limits[stage] = speed
                self.emit({'stage': stage, 'event': 'controller_preview_speed_retry',
                           'scope': 'first_leg' if first_only else 'stage', 'step_index': error.step_index,
                           'check_result': 24, 'retry_speed_mm_s': round(speed * 1000., 3)})
            else:
                self._check_cancel()
                if before_grip:
                    if (not checks or len(checks) != len(candidate)
                            or any(row.get('stage') != step[0] for row, step in zip(checks, candidate))):
                        raise ArmError('CONTROLLER_PREVIEW_INCOMPLETE')
                    # Latency alone does not invalidate a successful preview.
                    # The loaded path is checked anew from the measured trial lift.
                    placement = [row for row in checks if row['stage'] not in PICK_ONLY_STAGES]
                    if not placement:
                        raise ArmError('CONTROLLER_PREVIEW_INCOMPLETE')
                    if not direct:
                        slowest = max(placement, key=lambda row: row['check_seconds'])
                        seconds = slowest['check_seconds']
                        if seconds >= PREGRIP_SLOW_NOTICE_SECONDS:
                            self.emit(dict(stage='placement_preflight', event='controller_preview_slow',
                                           segment=slowest['stage'], check_seconds=seconds,
                                           threshold_s=PREGRIP_SLOW_NOTICE_SECONDS))
                            self._check_cancel()
                    if self.object_gripped or self.arm.carrying:
                        raise ArmError('INVALID_PREGRIP_STATE')
                    self.arm._check_start(origin, seed)
                if screen_transfer is not None:
                    transfer = [row for row in checks if row['stage'] == 'transfer']
                    if held_entry and slower_review:
                        self.arm._check_review_state(True, origin, seed, held_mm=trial_record.gripper_mm)
                    review_transfer = review_transfer or any(row.get('transfer_review') for row in checks)
                    if direct and (require_review or review_transfer or any(row.get('static_tcp_limits') for row in checks)):
                        if (len(checks) != len(candidate)
                                or not all(row.get('lower_review_passed') is True for row in checks)):
                            raise ArmError('CONTROLLER_PREVIEW_INCOMPLETE')
                        if review_transfer:
                            if (not all(row.get('transfer_review') is True for row in checks)
                                    or any(row.get('radius_mm') != -1. for row in transfer)):
                                raise ArmError('CONTROLLER_PREVIEW_INCOMPLETE')
                            # Retain the full check and the short stops when
                            # rebuilding from the measured trial-lift pose.
                            self._transfer_review = True
                    if (screen_transfer and self.config.screen_symmetric_transfer
                            and not all(row.get('static_tcp_queried') is True for row in checks)):
                        raise ArmError('CONTROLLER_PREVIEW_INCOMPLETE')
                    if (not transfer or ((screen_transfer or transfer[-1]['joint_span_deg'] >= JOINT_SPAN_DEG)
                                         and not all(row.get('static_tcp_queried') is True for row in transfer))):
                        raise ArmError('CONTROLLER_PREVIEW_INCOMPLETE')
                if self.arm.continuous_paths:
                    self._checked_stages = checked_stages(candidate, checks, before_grip=before_grip)
                if (origin is not None and candidate
                        and candidate[0][0] in ('grasp_clearance', 'lift')):
                    name = candidate[0][0]
                    legs = [(point, speed) for label, point, speed, _ in candidate if label == name]
                    self._checked_vertical[name] = (origin.copy(), legs)
                if candidate and candidate[0][0] in EMPTY_ENTRY_STAGES and candidate[0][2] < steps[0][2]:
                    self._empty_entry[candidate[0][0]] = (candidate[0][1].copy(), candidate[0][2])
                self._preview_speed_limits = speed_limits
                return checks

    def _adaptive_transfer(self):
        return (self.arm.supervised and self.planned_observation_yaw is not None
                and self.config.placement.offset_m >= 0. and self.auto_once and self.short_legs
                and self.config.motion.combine_transfer_motion and self.planned_route is None
                and self.arm.continuous_paths and not self.arm.diagnose_remote_tcp)

    def _splitter_grasp(self, current, marker, target):
        """Compare the two grips while still empty. Never move to test a candidate."""
        preferred = bool(self.planned_grasp_flip)
        self._checked_stages.clear()
        self._checked_vertical.clear()
        seed = self.arm.read_joint_angles()
        self._check_empty_view(current, seed, opened=True)
        self.arm._joint_limits(seed)
        self.arm.check_workspace(current)
        failures = []
        pending = None
        flips = (preferred, not preferred)
        if self.config.motion.mzi_sim_control:
            from .sim_sequence import ranked_flips
            changed = (self.planned_observation_yaw is None or
                       abs(wrap_yaw(yaw_of(current) - self.planned_observation_yaw)) > np.deg2rad(2.))
            turn = wrap_yaw(yaw_of(current) - yaw_of(target.grasp_tcp) + (np.pi if preferred else 0.))
            if changed or abs(seed[6] + turn) > np.deg2rad(240.):
                flips = ranked_flips(current, target.grasp_tcp, preferred, start_j7_rad=seed[6])
            self.emit(dict(stage='pregrasp_rotation', event='measured_flip_order',
                           planned_flip=preferred, view_changed=changed, candidates=list(flips),
                           measured_j7_deg=float(np.degrees(seed[6]))))
        for flipped in flips:
            pick = opposite_grasp(target.grasp_tcp) if flipped else target.grasp_tcp
            trial = translated(pick, [0., 0., self.config.trial.lift_m])
            geometry = self._placement_geometry(trial, pick, np.linalg.solve(pick, marker))
            end = geometry[2]
            info = dict(stage='pregrasp_rotation', marker_id=self.config.vision.marker_id,
                        flipped=flipped, preferred=preferred,
                        pickup_yaw_deg=float(np.rad2deg(yaw_of(pick))),
                        transfer_yaw_deg=float(np.rad2deg(yaw_of(end))),
                        target_tcp_m=end.tolist(), measured_start_joints_rad=seed.tolist())
            # For eligible remote paths the sweep checks the endpoint in sequence.
            # A standalone query from the pickup cannot see that predecessor.
            try:
                if not self.arm.remote_splitter(current, end):
                    self.arm.check_workspace(end)
            except ArmError as error:
                if error.code != 'TCP_LIMIT':
                    raise
                rejected = error
            else:
                rejected = None
            self._check_empty_view(current, seed, opened=True)
            if rejected is None:
                pose = opposite_grasp(target.pregrasp_tcp) if flipped else target.pregrasp_tcp
                style, rejected = self._forecast_splitter(pose, pick, trial, geometry, info, current, seed)
                self._check_empty_view(current, seed, opened=True)
                if rejected is None:
                    if 'lower_veto' in info:
                        # Prefer a fully clear grip, then a clear transfer
                        # with only the final vertical approach in dispute.
                        if (pending is None or (pending[2]['lower_veto']['segment'] == 'transfer'
                                                and info['lower_veto']['segment'] == 'lower')):
                            pending = flipped, style, info
                        self.emit(dict(info, event='splitter_lower_review_pending', style=style))
                        continue
                    self._transfer_preference = style
                    self._transfer_screened = True
                    self.emit(dict(info, event='splitter_grasp_selected', style=style))
                    return flipped
            self.emit(dict(info, event='splitter_grasp_rejected', reason=str(rejected)))
            failures.append(rejected)
        if pending is not None:
            flipped, style, info = pending
            self._transfer_preference = style
            self._transfer_screened = True
            self._forecast_lower_veto = True
            self._transfer_review = info['lower_veto']['segment'] == 'transfer'
            self.emit(dict(info, event='splitter_grasp_selected', style=style))
            return flipped
        last = failures[-1]
        last.args = (f'{last}。ID{self.config.vision.marker_id:02d} 两种对称夹法均未通过，未转腕、未下降。'
                     f'首选夹法被拒原因为 {failures[0]}。',)
        raise last

    def _forecast_splitter(self, pose, pick, trial, geometry, info, current, seed):
        """Seed IK with the actual J1–J6 and projected J7. No executable stages are cached."""
        def record(row):
            self.emit(dict(info, **row))

        try:
            wrist = self.arm.plan_j7([pose], record, self._check_cancel)
        except ArmError as error:
            if error.code != 'NO_SAFE_J7_ROTATION':
                raise
            return None, error
        self.arm._check_start(current, seed)
        origin = self.arm._forward_pose(wrist.goal)
        prefix = self._approach_steps(origin, pick, trial)
        lift, nominal, end, *tail = geometry
        for style, travel in self._transfer_options(lift, end, nominal).items():
            self._check_cancel()
            transfer_metrics(lift, end, travel)
            path = self._placement_steps((lift, travel, end, *tail), trial)
            steps = bound_pick_steps(origin, [*prefix, *path], self.config.motion, measured_entry=True)
            vetoes = []
            options = {'lower_vetoes': vetoes} if self.arm.direct_planning and self.config.remote_review_part else {}
            try:
                rows = self.arm._continuous_chain(origin, wrist.goal, steps, live=False, screen_transfer=True, **options)
            except ArmError as error:
                if not can_reroute(error, steps):
                    if (kinematic_rejection(error) is not None
                            or (error.code == 'TCP_LIMIT' and getattr(error, 'failed_sample', 0) > 0)):
                        return None, error
                    raise
                record(dict(event='splitter_forecast_rejected', style=style, reason=str(error)))
                self._check_empty_view(current, seed, opened=True)
                last = error
                continue
            if (len(rows) != len(steps) or any(row['stage'] != step[0] or row.get('static_tcp_queried') is not True
                                               for row, step in zip(rows, steps))):
                raise ArmError('CONTROLLER_PREVIEW_INCOMPLETE')
            if vetoes:
                info['lower_veto'] = vetoes[0]
            return style, None
        return None, last

    def _transfer_options(self, lift, target, nominal_travel):
        options = {'sync': nominal_travel}
        profile = getattr(self.config.motion.pregrasp_profiles, self.config.motion.pregrasp_profile)
        for style, corner in transfer_corners(lift, target, splitter=self.config.vision.marker_id in (4, 5)):
            goals = transit_waypoints(lift, [corner, target], profile.split_long_moves)
            options[style] = self._transit(lift, goals)
        return options

    def _transfer_failure(self, error, stage, attempts, before_grip, origin, seed, target):
        """Report a common endpoint veto separately from route-specific failures."""
        phase = '闭爪前' if before_grip else '试提后'
        message = f'{phase}已检查 {attempts} 条搬运路线，均未通过。'
        limited = None
        if attempts == 0:
            limited = True
            message = f'{phase}从实测姿态查询搬运终点被拒，已跳过共用此终点的绕行路线。'
        elif (before_grip and error.code == 'TCP_LIMIT'
              and (self.config.vision.marker_id in (4, 5) or self.config.screen_symmetric_transfer)):
            self._check_cancel()
            self.arm._check_start(origin, seed)
            try:
                self.arm.check_workspace(target)
            except ArmError as veto:
                if veto.code != 'TCP_LIMIT':
                    raise
                limited = True
            else:
                limited = False
            self.arm._check_start(origin, seed)
            message += ('从当前关节姿态静态查询，搬运终点也报限位。' if limited
                        else '搬运终点静态查询通过，路径中间仍有限位。')
        self.emit(dict(stage=stage, event='transfer_routes_exhausted', attempts=attempts,
                       before_grip=before_grip, target_tcp_limit=limited,
                       target_tcp_m=target.tolist(), measured_start_joints_rad=seed.tolist()))
        error.args = (f'{error}。{message}',)

    def _plan_transfer(self, geometry, start, prefix, origin, details, *, trial_record=None):
        """Try only geometric alternatives, before any command in this chain."""
        lift, nominal, target, *tail = geometry
        routes = self._transfer_options(lift, target, nominal)
        before_grip = bool(prefix)
        stage = 'placement_preflight' if before_grip else 'plan_placement'
        if self._transfer_preference in routes:
            # Always rebuild from the measured wrist or trial lift.
            first = self._transfer_preference
            routes = {first: routes[first], **routes}
        seed = self.arm.read_joint_angles()
        remote = self.config.remote_review_part and self.arm.remote_splitter(origin, target)
        if (self.config.vision.marker_id in (4, 5) or self.config.screen_symmetric_transfer) and (
                remote or self._transfer_screened or needs_screen(lift, target)):
            self._checked_stages.clear()
            self._checked_vertical.clear()
            self._motion_watch(not before_grip)
            self.arm._check_start(origin, seed)
            self.arm.check_workspace(origin)
            try:
                if not remote:
                    self.arm.check_workspace(target)
            except ArmError as error:
                if error.code != 'TCP_LIMIT':
                    raise
                self._motion_watch(not before_grip)
                self.arm._check_start(origin, seed)
                self._transfer_failure(error, stage, 0, before_grip, origin, seed, target)
                raise
            self._motion_watch(not before_grip)
            self.arm._check_start(origin, seed)
        for attempt, (style, travel) in enumerate(routes.items(), 1):
            if attempt > 1:
                self._motion_watch(not before_grip)
                self.arm._check_start(origin, seed)
            candidate = (lift, travel, target, *tail)
            metrics = transfer_metrics(lift, target, travel)
            steps = [*prefix, *self._placement_steps(candidate, start)]
            screen = (remote or self._transfer_screened or attempt > 1 or style != 'sync' or needs_screen(lift, target))
            try:
                rows = self._preview_refined_chain(steps, origin=origin, before_grip=before_grip,
                                                   screen_transfer=screen, trial_record=trial_record)
            except ArmError as error:
                if not getattr(error, 'transfer_rejected', False):
                    raise
                self.emit(dict(stage=stage, event='transfer_route_rejected', style=style,
                               before_grip=before_grip, step_index=error.step_index, reason=str(error),
                               attempt=attempt, **metrics))
                if attempt == len(routes):
                    self._transfer_failure(error, stage, attempt, before_grip, origin, seed, target)
                    raise
                continue
            if attempt > 1:
                self.arm._check_start(origin, seed)
            transfer = [row for row in rows if row['stage'] == 'transfer']
            screened = all(row['static_tcp_queried'] for row in transfer)
            stroke_count = sum(row['radius_mm'] == -1. for row in transfer)
            if style.endswith('_reverse') and (not screened or stroke_count < 2
                                                or (not self._transfer_review and stroke_count != 2)):
                raise ArmError('INVALID_TRANSFER_PATH', '反向搬运需要两段完整检查的路径')
            if before_grip:
                self._transfer_preference = style
                self._transfer_screened = screened
            report = dict(style=style, attempts=attempt, before_grip=before_grip, screened=screened,
                          strokes=stroke_count, **metrics,
                          joint_span_deg=round(transfer[-1]['joint_span_deg'], 2),
                          peak_joint_step_deg=round(float(np.rad2deg(max(
                              row['peak_joint_step_rad'] for row in transfer))), 3))
            self.emit(dict(stage=stage, event='transfer_route_selected', **report))
            if details is not None:
                details['transfer_route'] = report
            return candidate

    def _place_path(self, start, pick_tcp, tcp_from_marker, *, details=None, preview_prefix=(), preview_origin=None,
                    trial_record=None):
        geometry = self._placement_geometry(start, pick_tcp, tcp_from_marker)
        config = self.config
        combine_transfer = self.arm.supervised and config.motion.combine_transfer_motion
        contact = config.placement.offset_m < 0.
        refined = self.arm.supervised and self.planned_observation_yaw is not None and not contact
        adaptive = self._adaptive_transfer()
        if adaptive:
            geometry = self._plan_transfer(geometry, start, preview_prefix,
                                           preview_origin if preview_prefix else start, details,
                                           trial_record=trial_record)
        lift, travel, rotated, pre_release, release, retreat = geometry
        if details is not None:
            waypoints = [lift, *travel]
            if not combine_transfer:
                waypoints.append(rotated)
            waypoints.extend((pre_release, release))
            details.update(release_tcp_m=release.tolist(),
                           combine_transfer_motion=combine_transfer,
                           planned_tcp_m=[pose.tolist() for pose in waypoints])
        if adaptive:
            return lift, travel, rotated, pre_release, release
        if refined:
            self._preview_refined_chain([*preview_prefix, *self._placement_steps(geometry, start)],
                                        origin=preview_origin if preview_prefix else start,
                                        before_grip=bool(preview_prefix))
        elif self.arm.supervised:
            self.arm.check_path([start, lift, *travel])
            self.arm.check_path([rotated, pre_release, release], contact_last=contact)
            self.arm.check_path([release, retreat], contact_first=contact)
        else:
            self.arm.check_path([start, lift, *travel, rotated, pre_release, release], contact_last=contact)
            self.arm.check_path([release, retreat], contact_first=contact)
        return lift, travel, rotated, pre_release, release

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
            self._place_path(sample[0], record.pick_tcp, record.tcp_from_marker)

    def _check_direct_trial(self, record):
        self.arm._check_start(record.raised_tcp, record.raised_joints_rad)
        if abs(self.arm.check_held() - record.gripper_mm) > self.config.gripper.tolerance_mm:
            raise ArmError('GRIPPER_OPENING_CHANGED')

    def _place(self, record, *, initialize):
        motion = self.config.motion
        with self.phase("plan_placement") as details:
            current = self.arm.read_settled_pose()[0]
            if not self._pose_matches(current, record.raised_tcp):
                raise ArmError("PICK_RECORD_TCP_MISMATCH")
            if self.arm.direct_planning is True:
                if (initialize or not self.arm.carrying or not self.object_gripped
                        or not self.grasp_verified or not self.lift_completed):
                    raise ArmError('TRIAL_LIFT_UNVERIFIED')
                self._check_direct_trial(record)
                details['raised_joints_rad'] = record.raised_joints_rad.tolist()
            details['actual_pick_tcp_z_m'] = float(record.pick_tcp[2, 3])
            lift, travel, rotated, pre_release, release = self._place_path(
                current, record.pick_tcp, record.tcp_from_marker, details=details, trial_record=record)
            if self.arm.direct_planning is True:
                self._check_direct_trial(record)
        if initialize:
            with self.phase("initialize"):
                self.arm.check_held()
                self.arm.initialize_motion()
                self.arm.initialize_gripper()
                self.arm.check_held()
        self.grasp_verified = True
        profile = getattr(motion.pregrasp_profiles, motion.pregrasp_profile)
        ascent = self._vertical_legs('lift', current, lift, profile.lift_mm_s / 1000.)
        self._stage_paths["lift"] = [current, *(pose for pose, _ in ascent)]
        self._move_path("lift", ascent, profile.lift_acceleration_mm_s2 / 1000., check_held=True)
        if self.arm.supervised:
            self._stage_paths["transfer"] = [lift, *travel]
            self._move_path("transfer", [(p, profile.transfer_mm_s / 1000.) for p in travel],
                            profile.transfer_acceleration_mm_s2 / 1000., check_held=True)
            if not motion.combine_transfer_motion:
                with self.phase("rotate_at_transfer_height"):
                    self.arm.rotate_j7(
                        [rotated], self.emit, lambda: self._motion_watch(True),
                        confirm=lambda start, goal: self.confirm_motion is not None
                        and self.confirm_motion("rotate_at_transfer_height", start, goal),
                    )
        else:
            self._move("transfer", travel[0], check_held=True)
            self._move("rotate_at_transfer_height", rotated, check_held=True)
        if self.arm.supervised:
            transit_speed = motion.clearance_transit_m_s
            lower_acceleration = (profile.lift_acceleration_mm_s2 if transit_speed is not None
                                  else profile.approach_acceleration_mm_s2)
            descent = self._transit(rotated, [pre_release], max_distance=.120)
            self._stage_paths["lower"] = [rotated, *descent]
            self._move_path("lower", [(p, transit_speed or profile.approach_mm_s / 1000.) for p in descent],
                            lower_acceleration / 1000., check_held=True)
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
        self.object_gripped = False
        self.arm.set_load_state(False)
        if self.arm.supervised:
            self._move("retreat", retreat, speed=(profile.retreat_mm_s or profile.lift_mm_s) / 1000.,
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
        return self._place(self._pick(preflight_placement=True), initialize=False)
