"""Aligned D435 input and shared frame freshness checks."""
from collections import deque
from dataclasses import dataclass
from threading import Condition, Lock, RLock
from time import monotonic, time

import numpy as np

from .geometry import ArmError


@dataclass(frozen=True)
class Frame:
    rgb: np.ndarray
    depth_m: np.ndarray
    k: np.ndarray
    distortion: tuple[float, ...]
    distortion_model: str
    number: int
    timestamp_s: float
    captured_monotonic: float


@dataclass(frozen=True)
class RGBFrame:
    rgb: np.ndarray
    k: np.ndarray
    distortion: tuple[float, ...]
    distortion_model: str
    number: int
    timestamp_s: float
    captured_monotonic: float


class FreshFrames:
    def __init__(self, camera):
        self.camera = camera
        self.last_number = -1
        self.last_timestamp = -np.inf

    def capture(self, settled_at, timeout=2.):
        fetch = getattr(self.camera, "capture_after", None)
        if fetch is not None:
            return self._check(fetch(settled_at, timeout), settled_at)
        return self._check(self.camera.capture(timeout), settled_at)

    def capture_rgb(self, settled_at, timeout=2.):
        fetch = getattr(self.camera, "capture_after", None)
        if fetch is not None:
            return self._check(fetch(settled_at, timeout, rgb_only=True), settled_at)
        return self._check(self.camera.capture_rgb(timeout), settled_at)

    def _check(self, frame, settled_at):
        if (not np.isfinite([settled_at, frame.timestamp_s, frame.captured_monotonic]).all()
                or frame.number <= self.last_number or frame.timestamp_s <= self.last_timestamp
                or frame.captured_monotonic <= settled_at):
            raise ArmError("STALE_FRAME")
        self.last_number, self.last_timestamp = frame.number, frame.timestamp_s
        return frame


class ReplayCamera:
    def __init__(self, frames):
        self.frames = iter(frames)

    def capture(self, timeout):
        try:
            return next(self.frames)
        except StopIteration as error:
            raise ArmError("CAMERA_TIMEOUT", "RGB-D recording exhausted") from error

    def capture_rgb(self, timeout):
        return self.capture(timeout)


class D435:
    def __init__(self, serial, rs=None, *, width=640, height=480, fps=30, max_frame_age_s=.5):
        if isinstance(max_frame_age_s, (bool, np.bool_)) or not np.isfinite(max_frame_age_s) or max_frame_age_s <= 0:
            raise ValueError("max_frame_age_s must be finite and positive")
        if rs is None:
            import pyrealsense2 as rs
        self.rs = rs
        self.serial = serial
        self.width, self.height, self.fps = width, height, fps
        self.max_frame_age_s = float(max_frame_age_s)
        self.pipeline = rs.pipeline()
        self.profile = None
        self.last_depth = -1
        self.last_color = -1
        self.last_depth_timestamp = -np.inf
        self.last_color_timestamp = -np.inf
        self.intrinsics = None
        self.rgb_only = False
        self._independent = False
        self._condition = Condition()
        self._rgb_lock = Lock()
        self._rgbd_lock = Lock()
        self._watermark_lock = Lock()
        self._lifecycle_lock = RLock()
        self._accepting = False
        self._cleanup_required = False
        self._generation = 0
        self._state = "stopped"
        self._opened = []
        self._started = []
        self._streams = {"color": deque(maxlen=8), "depth": deque(maxlen=8)}

    def start(self, *, rgb_only=False):
        with self._lifecycle_lock:
            return self._start(rgb_only=rgb_only)

    def _start(self, *, rgb_only=False):
        if self.profile is not None or self._opened:
            raise ArmError("CAMERA_ALREADY_STREAMING")
        self._state = "starting"
        rs = self.rs
        try:
            cfg = rs.config()
            cfg.enable_device(self.serial)
            cfg.enable_stream(rs.stream.color, self.width, self.height, rs.format.rgb8, self.fps)
            if not rgb_only:
                cfg.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
            resolved = cfg.resolve(rs.pipeline_wrapper(self.pipeline))
            device = resolved.get_device()
            if device.get_info(rs.camera_info.name).split()[-1] != "D435":
                raise ArmError("CAMERA_MODEL_MISMATCH")
            for sensor in device.query_sensors():
                if sensor.supports(rs.option.global_time_enabled):
                    sensor.set_option(rs.option.global_time_enabled, 1)
            self.rgb_only = rgb_only
            if rgb_only and not hasattr(resolved, "get_streams"):
                self.profile = self.pipeline.start(cfg)
                self._independent = False
            else:
                self._start_sensors(resolved, device)
            if not rgb_only:
                self.scale = device.first_depth_sensor().get_depth_scale()
                if not np.isfinite(self.scale) or not 0 < self.scale <= .01:
                    raise ArmError("INVALID_DEPTH_SCALE")
                self.align = rs.align(rs.stream.color)
            self.last_depth = -1
            self.last_color = -1
            self.last_depth_timestamp = -np.inf
            self.last_color_timestamp = -np.inf
            self.intrinsics = None
            with self._condition:
                self._generation += 1
                self._accepting = True
                self._state = "streaming"
                self._condition.notify_all()
        except Exception as error:
            try:
                self._stop()
            except ArmError as cleanup:
                raise ArmError("CAMERA_STOP_FAILED", f"start failed: {error}; cleanup failed: {cleanup}") from error
            if isinstance(error, ArmError):
                raise
            raise ArmError("CAMERA_DISCONNECTED", str(error)) from error

    def _start_sensors(self, resolved, device):
        """Open selected sensor profiles under one owner, with raw-frame callbacks."""
        selected = {profile.unique_id(): profile for profile in resolved.get_streams()}
        sensors = []
        for sensor in device.query_sensors():
            ids = {p.unique_id() for p in sensor.get_stream_profiles()}
            profiles = [selected.pop(uid) for uid in ids if uid in selected]
            if profiles:
                sensors.append((sensor, profiles))
        if selected or not sensors:
            raise ArmError("CAMERA_DISCONNECTED", "resolved streams have no sensor")
        self._independent = True
        self._streams = {"color": deque(maxlen=8), "depth": deque(maxlen=8)}
        if not self.rgb_only:
            self._composite = self.rs.processing_block(self._make_composite)
            self._composite.start(self._receive_composite)
        for sensor, profiles in sensors:
            sensor.open(profiles)
            self._opened.append(sensor)
        self.profile = resolved
        for sensor, _ in sensors:
            sensor.start(self._receive_frame)
            self._started.append(sensor)

    def _receive_frame(self, frame):
        kind = frame.profile.stream_type()
        name = "color" if kind == self.rs.stream.color else "depth" if kind == self.rs.stream.depth else None
        if name is not None:
            with self._condition:
                self._streams[name].append(frame)
                self._condition.notify_all()

    def _make_composite(self, depth, source):
        source.frame_ready(source.allocate_composite_frame([depth, self._pair_color]))

    def _receive_composite(self, frame):
        self._composite_frame = frame.as_frameset()

    def stop(self):
        with self._lifecycle_lock:
            return self._stop()

    def _stop(self):
        with self._condition:
            self._accepting = False
            self._generation += 1
            self._state = "stopping"
            self._condition.notify_all()
        with self._watermark_lock:
            self._release_resources()

    def _release_resources(self):
        # Release SDK frame references before closing sensors, including on retry.
        self._pair_color = None
        self._composite_frame = None
        errors = []
        if self._independent:
            for sensor in reversed(self._started[:]):
                try:
                    sensor.stop()
                    self._started.remove(sensor)
                except Exception as error:
                    errors.append(f"sensor stop: {error}")
            for sensor in reversed(self._opened[:]):
                if sensor in self._started:
                    continue
                try:
                    sensor.close()
                    self._opened.remove(sensor)
                except Exception as error:
                    errors.append(f"sensor close: {error}")
        elif self.profile is not None:
            try:
                self.pipeline.stop()
            except Exception as error:
                errors.append(f"pipeline stop: {error}")
        if errors:
            self._cleanup_required = True
            self._state = "cleanup_failed"
            raise ArmError("CAMERA_STOP_FAILED", "; ".join(errors))
        self.profile = None
        self._cleanup_required = False
        self._independent = False
        self._state = "stopped"
        with self._condition:
            for frames in self._streams.values():
                frames.clear()

    def status(self):
        return {"serial": self.serial,
                "streaming": self._accepting or bool(self._started) or (self._cleanup_required and not self._independent),
                "cleanup_required": self._cleanup_required, "state": self._state}

    def get_camera_intrinsics(self):
        if self.intrinsics is None:
            raise ArmError("INTRINSICS_UNAVAILABLE")
        return self.intrinsics

    def preview_rgb(self):
        """Copy the latest color callback without consuming a vision frame."""
        with self._condition:
            colors = self._streams["color"]
            if not self._accepting or not colors:
                return None
            frame = colors[-1]
        now = time()
        timestamp = frame.get_timestamp() / 1000.
        if (not np.isfinite(timestamp) or timestamp > now + .010 or self._too_old(frame, now)
                or frame.get_frame_timestamp_domain() != self.rs.timestamp_domain.global_time):
            return None
        return np.asanyarray(frame.get_data()).copy()

    def _color_data(self, color):
        intr = color.profile.as_video_stream_profile().intrinsics
        rgb = np.asanyarray(color.get_data()).copy()
        if rgb.shape != (self.height, self.width, 3):
            raise ArmError("DEPTH_RGB_SIZE_MISMATCH")
        k = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1.]])
        self.intrinsics = (k, tuple(intr.coeffs), str(intr.model).rsplit(".", 1)[-1])
        return rgb

    def _wait_streams(self, deadline, *, rgb_only):
        rejected = False
        self._acquire_until(self._condition, deadline)
        try:
            generation = self._generation
            while self._accepting and self._generation == generation:
                if monotonic() > deadline:
                    break
                colors, depths, fresh_colors, fresh_depths = self._candidates()
                if rgb_only and colors:
                    rejected |= not bool(fresh_colors)
                    if fresh_colors:
                        return fresh_colors[-1]
                elif colors and depths:
                    rejected |= not fresh_colors or not fresh_depths
                    pair = self._matching_pair(fresh_colors, fresh_depths)
                    if pair is not None:
                        return pair
                    rejected = True
                remaining = deadline - monotonic()
                if remaining <= 0:
                    break
                self._condition.wait(remaining)
            if not self._accepting or self._generation != generation:
                raise ArmError("CAMERA_DISCONNECTED")
        finally:
            self._condition.release()
        try:
            connected = any(device.get_info(self.rs.camera_info.serial_number) == self.serial
                            for device in self.rs.context().query_devices())
        except RuntimeError:
            connected = False
        raise ArmError(("STALE_FRAME" if rejected else "CAMERA_TIMEOUT") if connected else "CAMERA_DISCONNECTED")

    def _candidates(self):
        """Call with the condition held; depth must follow the last color observation."""
        colors = [f for f in self._streams["color"] if f.get_frame_number() > self.last_color]
        depths = [f for f in self._streams["depth"] if f.get_frame_number() > self.last_depth]
        now = time()
        fresh_colors = [f for f in colors if not self._too_old(f, now)
                        and not f.get_timestamp() / 1000. <= self.last_color_timestamp]
        depth_barrier = max(self.last_depth_timestamp, self.last_color_timestamp)
        fresh_depths = [f for f in depths if not self._too_old(f, now)
                        and not f.get_timestamp() / 1000. <= depth_barrier]
        return colors, depths, fresh_colors, fresh_depths

    @staticmethod
    def _matching_pair(colors, depths):
        for color in reversed(colors):
            if depths:
                depth = min(depths, key=lambda f: abs(f.get_timestamp() - color.get_timestamp()))
                delta = abs(depth.get_timestamp() - color.get_timestamp())
                if not np.isfinite(delta) or delta <= 40.:
                    return depth, color
        return None

    def _too_old(self, frame, now):
        timestamp = frame.get_timestamp() / 1000.
        return np.isfinite(timestamp) and now - timestamp > self.max_frame_age_s

    @staticmethod
    def _acquire_until(lock, deadline):
        if not lock.acquire(timeout=max(0., deadline - monotonic())):
            raise ArmError("CAMERA_TIMEOUT")
        if monotonic() > deadline:
            lock.release()
            raise ArmError("CAMERA_TIMEOUT")

    def capture_rgb(self, timeout):
        """Capture color independently of depth delivery."""
        return self._read(timeout, rgb_only=True)

    def capture(self, timeout):
        return self._read(timeout, rgb_only=False)

    def capture_after(self, settled_at, timeout, *, rgb_only=False):
        """Skip valid queued exposures from before the arm settled."""
        if not np.isfinite(settled_at):
            raise ArmError("STALE_FRAME", "invalid settled barrier")
        return self._read(timeout, rgb_only=rgb_only, settled_at=settled_at)

    def _read(self, timeout, *, rgb_only, settled_at=None):
        deadline = monotonic() + max(0., timeout)
        lock, read = (self._rgb_lock, self._capture_rgb) if rgb_only else (self._rgbd_lock, self._capture)
        self._acquire_until(lock, deadline)
        try:
            # Keep one clock reference, stream generation and deadline while
            # draining the queue. Never retry an invalid frame or SDK error.
            wall_before, monotonic_before = time(), monotonic()
            generation = self._generation
            skipped = False
            while True:
                try:
                    frame = read(deadline, wall_before, monotonic_before, generation)
                except ArmError as error:
                    if skipped and error.code == "CAMERA_TIMEOUT":
                        raise ArmError("STALE_FRAME", "no post-settle frame before timeout") from error
                    raise
                if not np.isfinite(frame.captured_monotonic):
                    raise ArmError("STALE_FRAME", "invalid capture time")
                if settled_at is None or frame.captured_monotonic > settled_at:
                    return frame
                skipped = True
                if monotonic() >= deadline:
                    raise ArmError("STALE_FRAME", "no post-settle frame before timeout")
        finally:
            lock.release()

    def _capture_rgb(self, deadline, wall_before, monotonic_before, generation):
        if self.profile is None:
            raise ArmError("CAMERA_DISCONNECTED")
        while True:
            try:
                if self._independent:
                    color = self._wait_streams(deadline, rgb_only=True)
                else:
                    frames = self.pipeline.wait_for_frames(max(1, int(max(0., deadline - monotonic()) * 1000)))
                    color = frames.get_color_frame()
                if not color:
                    raise ArmError("INVALID_RGB_FRAME")
            except RuntimeError as error:
                if isinstance(error, ArmError):
                    raise
                connected = any(device.get_info(self.rs.camera_info.serial_number) == self.serial
                                for device in self.rs.context().query_devices())
                raise ArmError("CAMERA_TIMEOUT" if connected else "CAMERA_DISCONNECTED", str(error)) from error
            self._acquire_until(self._watermark_lock, deadline)
            try:
                if self._independent and (not self._accepting or generation != self._generation):
                    raise ArmError("CAMERA_DISCONNECTED")
                if self._independent and (color.get_frame_number() <= self.last_color
                                          or color.get_timestamp() / 1000. <= self.last_color_timestamp
                                          or self._too_old(color, time())):
                    continue
                return self._finish_rgb(color, wall_before, monotonic_before, deadline)
            finally:
                self._watermark_lock.release()

    def _finish_rgb(self, color, wall_before, monotonic_before, deadline):
        if self.profile is None:
            raise ArmError("CAMERA_DISCONNECTED")
        received = monotonic()
        wall_offset = time() - received
        timestamp = color.get_timestamp() / 1000.
        number = color.get_frame_number()
        if (abs(wall_offset - (wall_before - monotonic_before)) > .005
                or color.get_frame_timestamp_domain() != self.rs.timestamp_domain.global_time
                or not np.isfinite(timestamp) or timestamp - wall_offset > received + .010
                or self._too_old(color, time())
                or number <= self.last_color or timestamp <= self.last_color_timestamp):
            raise ArmError("STALE_FRAME", "color clock unavailable or frame repeated")
        rgb = self._color_data(color)
        if self._too_old(color, time()):
            raise ArmError("STALE_FRAME", "color frame expired during processing")
        if monotonic() > deadline:
            raise ArmError("CAMERA_TIMEOUT")
        self.last_color, self.last_color_timestamp = number, timestamp
        return RGBFrame(rgb, *self.intrinsics, number, float(timestamp),
                        float(timestamp - wall_offset - .010))

    def _capture(self, deadline, wall_before, monotonic_before, generation):
        rs = self.rs
        if self.profile is None:
            raise ArmError("CAMERA_DISCONNECTED")
        if self.rgb_only:
            raise ArmError("DEPTH_UNAVAILABLE", "camera started in RGB-only mode")
        while True:
            try:
                if self._independent:
                    raw_depth, raw_color = self._wait_streams(deadline, rgb_only=False)
                    frames = None
                else:
                    frames = self.pipeline.wait_for_frames(max(1, int(max(0., deadline - monotonic()) * 1000)))
                    raw_depth, raw_color = frames.get_depth_frame(), frames.get_color_frame()
                if not raw_depth or not raw_color:
                    raise ArmError("INVALID_RGBD_FRAME")
            except RuntimeError as error:
                if isinstance(error, ArmError):
                    raise
                connected = any(device.get_info(rs.camera_info.serial_number) == self.serial
                                for device in rs.context().query_devices())
                raise ArmError("CAMERA_TIMEOUT" if connected else "CAMERA_DISCONNECTED", str(error)) from error
            self._acquire_until(self._watermark_lock, deadline)
            try:
                if self._independent and (not self._accepting or generation != self._generation):
                    raise ArmError("CAMERA_DISCONNECTED")
                if self._independent and (raw_color.get_frame_number() <= self.last_color
                                          or raw_depth.get_frame_number() <= self.last_depth
                                          or raw_color.get_timestamp() / 1000. <= self.last_color_timestamp
                                          or raw_depth.get_timestamp() / 1000. <= self.last_depth_timestamp
                                          or raw_depth.get_timestamp() / 1000. <= self.last_color_timestamp
                                          or self._too_old(raw_color, time()) or self._too_old(raw_depth, time())):
                    continue
                return self._finish_rgbd(raw_depth, raw_color, frames, wall_before, monotonic_before, deadline)
            finally:
                self._watermark_lock.release()

    def _finish_rgbd(self, raw_depth, raw_color, frames, wall_before, monotonic_before, deadline):
        rs = self.rs
        if self.profile is None:
            raise ArmError("CAMERA_DISCONNECTED")
        received = monotonic()
        wall_offset = time() - received
        if (abs(wall_offset - (wall_before - monotonic_before)) > .005
                or any(stream.get_frame_timestamp_domain() != rs.timestamp_domain.global_time
                       for stream in (raw_depth, raw_color))):
            raise ArmError("STALE_FRAME", "camera capture clock is unavailable")
        depth_number = raw_depth.get_frame_number()
        timestamps = np.asarray([raw_depth.get_timestamp(), raw_color.get_timestamp()]) / 1000.
        captured = float(timestamps.min() - wall_offset - .010)
        color_number = raw_color.get_frame_number()
        if (depth_number <= self.last_depth or color_number <= self.last_color or not np.isfinite(timestamps).all()
                or timestamps[0] <= self.last_depth_timestamp or timestamps[1] <= self.last_color_timestamp
                or timestamps[0] <= self.last_color_timestamp
                or self._too_old(raw_depth, time()) or self._too_old(raw_color, time())
                or timestamps.max() - wall_offset > received + .010 or np.ptp(timestamps) > .040):
            raise ArmError("STALE_FRAME", "RGB-D pair is repeated or out of sync")
        try:
            if self._independent:
                self._pair_color = raw_color
                self._composite_frame = None
                self._composite.invoke(raw_depth)
                frames = self._composite_frame
                if not frames:
                    raise ArmError("INVALID_RGBD_FRAME", "composite frame unavailable")
            rgbd = self.align.process(frames)
            depth, color = rgbd.get_depth_frame(), rgbd.get_color_frame()
        except RuntimeError as error:
            if isinstance(error, ArmError):
                raise
            raise ArmError("CAMERA_DISCONNECTED", str(error)) from error
        if not depth or not color:
            raise ArmError("INVALID_RGBD_FRAME")
        rgb = self._color_data(color)
        depth_m = np.asanyarray(depth.get_data()).astype(np.float32) * self.scale
        if depth_m.shape != (self.height, self.width):
            raise ArmError("DEPTH_RGB_SIZE_MISMATCH")
        depth_m[depth_m == 0] = np.nan
        now = time()
        if self._too_old(raw_depth, now) or self._too_old(raw_color, now):
            raise ArmError("STALE_FRAME", "RGB-D pair expired during processing")
        if monotonic() > deadline:
            raise ArmError("CAMERA_TIMEOUT")
        self.last_depth, self.last_color = depth_number, color_number
        self.last_depth_timestamp, self.last_color_timestamp = timestamps
        return Frame(rgb, depth_m, *self.intrinsics, color_number,
                     float(timestamps[1]), captured)
