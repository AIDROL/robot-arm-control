"""Offline D435 acquisition tests using the documented sensor-level SDK surface."""
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from arm.camera import D435, FreshFrames
from arm.geometry import ArmError


class Profile:
    def __init__(self, kind, uid):
        self.kind, self.uid = kind, uid
        self.intrinsics = SimpleNamespace(fx=100., fy=101., ppx=1., ppy=1.,
                                          coeffs=[0.] * 5, model="distortion.none")

    def unique_id(self):
        return self.uid

    def stream_type(self):
        return self.kind

    def as_video_stream_profile(self):
        return self


class Sample:
    def __init__(self, profile, number, timestamp=None, domain="global", data=None):
        self.profile, self.number, self.domain = profile, number, domain
        self.timestamp = time.time() - .02 if timestamp is None else timestamp
        self.data = data if data is not None else (
            np.full((2, 2, 3), number, np.uint8) if profile.kind == "color"
            else np.array([[0, 500], [600, 700]], np.uint16))

    def get_frame_number(self):
        return self.number

    def get_frame_timestamp_domain(self):
        return self.domain

    def get_timestamp(self):
        return self.timestamp * 1000

    def get_data(self):
        return self.data


class Sensor:
    def __init__(self, profile):
        self.profile = profile
        self.opened = False
        self.callback = None

    def supports(self, option):
        return True

    def set_option(self, option, value):
        pass

    def get_stream_profiles(self):
        return [self.profile]

    def open(self, profiles):
        assert not self.opened
        self.opened = True

    def start(self, callback):
        self.callback = callback

    def emit(self, number, **kwargs):
        self.callback(Sample(self.profile, number, **kwargs))

    def stop(self):
        self.callback = None

    def close(self):
        self.opened = False


class Frameset:
    def __init__(self, frames):
        self.frames = {f.profile.kind: f for f in frames}

    def as_frameset(self):
        return self

    def get_color_frame(self):
        return self.frames.get("color")

    def get_depth_frame(self):
        return self.frames.get("depth")


class ProcessingBlock:
    def __init__(self, process):
        self.process = process

    def start(self, output):
        self.output = output

    def invoke(self, frame):
        source = SimpleNamespace(allocate_composite_frame=Frameset, frame_ready=self.output)
        self.process(frame, source)


class FakeRS:
    stream = SimpleNamespace(color="color", depth="depth")
    format = SimpleNamespace(rgb8="rgb8", z16="z16")
    option = SimpleNamespace(global_time_enabled="global")
    camera_info = SimpleNamespace(name="name", serial_number="serial")
    timestamp_domain = SimpleNamespace(global_time="global")
    processing_block = ProcessingBlock

    def __init__(self):
        self.color = Sensor(Profile("color", 1))
        self.depth = Sensor(Profile("depth", 2))
        self.sensors = [self.color, self.depth]
        self.configured = []
        self.aligned = []
        self.connected = True

    def get_info(self, info):
        return "Intel RealSense D435" if info == "name" else "serial"

    def query_sensors(self):
        return self.sensors

    def first_depth_sensor(self):
        return SimpleNamespace(get_depth_scale=lambda: .001)

    def get_device(self):
        return self

    def get_streams(self):
        return [s.profile for s in self.sensors if s.profile.kind in self.configured]

    def config(self):
        return SimpleNamespace(enable_device=lambda serial: None,
                               enable_stream=lambda stream, *args: self.configured.append(stream),
                               resolve=lambda wrapper: self)

    def pipeline(self):
        return SimpleNamespace(wait_for_frames=lambda *a: pytest.fail("pipeline frameset requested"))

    def pipeline_wrapper(self, pipeline):
        return pipeline

    def align(self, stream):
        def process(frames):
            self.aligned.append(frames)
            return frames
        return SimpleNamespace(process=process)

    def context(self):
        return SimpleNamespace(query_devices=lambda: [self] if self.connected else [])


@pytest.fixture
def setup_camera():
    rs = FakeRS()
    cam = D435("serial", rs, width=2, height=2)
    yield cam, rs
    cam.stop()


def test_preview_copies_color_without_consuming_rgbd_frames(setup_camera):
    cam, rs = setup_camera
    cam.start()
    assert cam.preview_rgb() is None
    timestamp = time.time() - .02
    rs.depth.emit(2, timestamp=timestamp)
    rs.color.emit(5, timestamp=timestamp + .002)

    preview = cam.preview_rgb()
    np.testing.assert_array_equal(preview, np.full((2, 2, 3), 5))
    preview.fill(0)
    assert cam.last_color == cam.last_depth == -1
    np.testing.assert_array_equal(cam.capture(.1).rgb, np.full((2, 2, 3), 5))
    rs.color.emit(6, timestamp=time.time() - 2.)
    assert cam.preview_rgb() is None


def test_color_continues_during_depth_outage_and_rgbd_recovers(setup_camera):
    cam, rs = setup_camera
    cam.start()
    assert cam.status()["streaming"]
    fresh = FreshFrames(cam)
    settled = time.monotonic() - 1
    rs.color.emit(1)
    assert fresh.capture_rgb(settled, .1).number == 1
    rs.color.emit(2)
    assert fresh.capture_rgb(settled, .1).number == 2
    with pytest.raises(ArmError, match="CAMERA_TIMEOUT"):
        cam.capture(.01)
    timestamp = time.time() - .02
    rs.depth.emit(8, timestamp=timestamp)
    rs.color.emit(3, timestamp=timestamp + .002)
    sample = fresh.capture(settled, .1)
    assert sample.number == 3
    assert sample.depth_m[1, 0] == pytest.approx(.6)
    assert np.isnan(sample.depth_m[0, 0])
    assert rs.aligned[-1].get_color_frame().get_frame_number() == 3
    assert rs.aligned[-1].get_depth_frame().get_frame_number() == 8
    cam.stop()
    assert not cam.status()["streaming"]
    assert all(not sensor.opened for sensor in rs.sensors)


def test_rgb_does_not_wait_for_an_inflight_depth_capture(setup_camera):
    cam, rs = setup_camera
    cam.start()
    done = threading.Event()
    errors = []

    def capture_depth():
        try:
            cam.capture(.3)
        except ArmError as error:
            errors.append(error.code)
        finally:
            done.set()

    worker = threading.Thread(target=capture_depth)
    worker.start()
    time.sleep(.02)
    rs.color.emit(1)
    before = time.monotonic()
    assert cam.capture_rgb(.1).number == 1
    assert time.monotonic() - before < .15
    cam.stop()
    worker.join(1)
    assert done.is_set()
    assert errors == ["CAMERA_DISCONNECTED"]


def test_double_start_preserves_existing_streams(setup_camera):
    cam, rs = setup_camera
    cam.start()
    with pytest.raises(ArmError):
        cam.start()
    assert cam.status()["streaming"]
    rs.color.emit(1)
    assert cam.capture_rgb(.1).number == 1


def test_rejects_out_of_sync_frames_before_alignment(setup_camera):
    cam, rs = setup_camera
    cam.start()
    timestamp = time.time() - .1
    rs.depth.emit(1, timestamp=timestamp)
    rs.color.emit(1, timestamp=timestamp + .05)
    with pytest.raises(ArmError, match="STALE_FRAME"):
        cam.capture(.1)
    assert not rs.aligned


def test_sensor_with_multiple_profiles_for_same_stream_opens_once(setup_camera):
    cam, rs = setup_camera
    rs.color.get_stream_profiles = lambda: [rs.color.profile, Profile("color", 1)]
    cam.start()
    rs.color.emit(1)
    assert cam.capture_rgb(.1).number == 1


def test_restart_discards_pending_frames_and_resets_watermarks(setup_camera):
    cam, rs = setup_camera
    cam.start()
    rs.color.emit(42)
    assert cam.capture_rgb(.1).number == 42
    rs.color.emit(43)
    cam.stop()
    rs.configured.clear()
    cam.start()
    with pytest.raises(ArmError, match="CAMERA_TIMEOUT"):
        cam.capture_rgb(.01)
    rs.color.emit(1)
    assert cam.capture_rgb(.1).number == 1


def test_partial_start_failure_closes_all_open_sensors(setup_camera):
    cam, rs = setup_camera
    def fail(callback):
        raise RuntimeError("start failed")
    rs.depth.start = fail
    with pytest.raises(ArmError, match="CAMERA_DISCONNECTED"):
        cam.start()
    assert not cam.status()["streaming"]
    assert all(not sensor.opened for sensor in rs.sensors)
    assert rs.color.callback is None


def test_rgb_only_sensor_mode_never_opens_depth(setup_camera):
    cam, rs = setup_camera
    cam.start(rgb_only=True)
    assert rs.color.opened and not rs.depth.opened
    rs.color.emit(1)
    assert cam.capture_rgb(.1).number == 1
    with pytest.raises(ArmError, match="DEPTH_UNAVAILABLE"):
        cam.capture(.1)


@pytest.mark.parametrize("domain,timestamp", [("hardware", None), ("global", float("nan")),
                                                ("global", float("inf")), ("global", "future")])
def test_rgb_rejects_invalid_clock(domain, timestamp, setup_camera):
    cam, rs = setup_camera
    cam.start()
    if timestamp == "future":
        timestamp = time.time() + 2
    rs.color.emit(1, domain=domain, timestamp=timestamp)
    with pytest.raises(ArmError, match="STALE_FRAME"):
        cam.capture_rgb(.1)


def test_rgb_rejects_regressed_timestamp_and_fresh_barrier(setup_camera):
    cam, rs = setup_camera
    cam.start()
    timestamp = time.time() - .02
    rs.color.emit(1, timestamp=timestamp)
    assert cam.capture_rgb(.1).number == 1
    rs.color.emit(2, timestamp=timestamp - .001)
    with pytest.raises(ArmError, match="STALE_FRAME"):
        cam.capture_rgb(.1)
    rs.color.emit(3, timestamp=timestamp + .001)
    with pytest.raises(ArmError, match="STALE_FRAME"):
        FreshFrames(cam).capture_rgb(time.monotonic(), .1)


def test_rgbd_rejects_non_global_depth_and_disconnected_timeout(setup_camera):
    cam, rs = setup_camera
    cam.start()
    timestamp = time.time() - .02
    rs.color.emit(1, timestamp=timestamp)
    rs.depth.emit(1, timestamp=timestamp, domain="hardware")
    with pytest.raises(ArmError, match="STALE_FRAME"):
        cam.capture(.1)
    assert not rs.aligned
    cam.stop()
    rs.configured.clear()
    cam.start()
    rs.connected = False
    with pytest.raises(ArmError, match="CAMERA_DISCONNECTED"):
        cam.capture(.01)


def test_depth_pair_uses_closest_timestamp_and_independent_frame_numbers(setup_camera):
    cam, rs = setup_camera
    cam.start()
    timestamp = time.time() - .05
    rs.depth.emit(1, timestamp=timestamp)
    rs.depth.emit(3, timestamp=timestamp + .03)
    rs.color.emit(10, timestamp=timestamp + .028)
    result = cam.capture(.1)
    assert result.number == 10
    assert rs.aligned[-1].get_depth_frame().number == 3


def test_invalid_depth_scale_stops_sensors(setup_camera):
    cam, rs = setup_camera
    rs.first_depth_sensor = lambda: SimpleNamespace(get_depth_scale=lambda: 0.)
    with pytest.raises(ArmError, match="INVALID_DEPTH_SCALE"):
        cam.start()
    assert all(not sensor.opened for sensor in rs.sensors)
    assert not cam.status()["streaming"]


def test_duplicate_frame_is_not_returned_twice(setup_camera):
    cam, rs = setup_camera
    cam.start()
    rs.color.emit(1)
    cam.capture_rgb(.1)
    rs.color.emit(1)
    with pytest.raises(ArmError, match="CAMERA_TIMEOUT"):
        cam.capture_rgb(.01)


def test_stopped_camera_wakes_waiter_without_depth(setup_camera):
    cam, rs = setup_camera
    cam.start()
    results = []
    def wait():
        try:
            cam.capture(1)
        except ArmError as error:
            results.append(error.code)
    worker = threading.Thread(target=wait)
    worker.start()
    time.sleep(.02)
    cam.stop()
    worker.join(.5)
    assert not worker.is_alive()
    assert results == ["CAMERA_DISCONNECTED"]


def test_color_copy_is_not_mutated_by_reused_sensor_buffer(setup_camera):
    cam, rs = setup_camera
    cam.start()
    data = np.ones((2, 2, 3), np.uint8)
    rs.color.emit(1, data=data)
    result = cam.capture_rgb(.1)
    data[:] = 99
    assert np.all(result.rgb == 1)


def test_unsynchronized_depth_waits_for_new_match(setup_camera):
    cam, rs = setup_camera
    cam.start()
    t = time.time() - .1
    rs.depth.emit(1, timestamp=t)
    rs.color.emit(1, timestamp=t + .06)
    result, failures = [], []
    def capture():
        try:
            result.append(cam.capture(.5))
        except ArmError as exc:
            failures.append(exc.code)
    worker = threading.Thread(target=capture)
    worker.start()
    time.sleep(.03)
    assert worker.is_alive(), failures
    rs.depth.emit(2, timestamp=t + .06)
    worker.join(.5)
    assert not worker.is_alive()
    assert not failures
    assert result[0].number == 1
    assert rs.aligned[-1].get_depth_frame().number == 2


def test_rgbd_reselects_when_rgb_consumes_selected_color(setup_camera, monkeypatch):
    cam, rs = setup_camera
    cam.start()
    t = time.time() - .03
    rs.color.emit(1, timestamp=t)
    rs.depth.emit(1, timestamp=t)
    selected = threading.Event()
    release = threading.Event()
    original = cam._wait_streams
    def delayed(timeout, *, rgb_only):
        frames = original(timeout, rgb_only=rgb_only)
        if not rgb_only and not selected.is_set():
            selected.set()
            assert release.wait(1)
        return frames
    monkeypatch.setattr(cam, "_wait_streams", delayed)
    result, failures = [], []
    def capture():
        try:
            result.append(cam.capture(.5))
        except ArmError as exc:
            failures.append(exc.code)
    worker = threading.Thread(target=capture)
    worker.start()
    assert selected.wait(1)
    assert cam.capture_rgb(.1).number == 1
    release.set()
    rs.color.emit(2, timestamp=t + .01)
    rs.depth.emit(2, timestamp=t + .01)
    worker.join(1)
    assert not worker.is_alive()
    assert not failures
    assert result[0].number == 2


def test_expired_rgb_and_rgbd_frames_are_not_returned():
    rs = FakeRS()
    cam = D435("serial", rs, width=2, height=2, max_frame_age_s=.05)
    cam.start()
    old = time.time() - 1
    rs.color.emit(1, timestamp=old)
    rs.depth.emit(1, timestamp=old)
    with pytest.raises(ArmError):
        cam.capture_rgb(.02)
    with pytest.raises(ArmError):
        cam.capture(.02)
    new = time.time() - .01
    rs.color.emit(2, timestamp=new)
    rs.depth.emit(2, timestamp=new)
    assert cam.capture(.1).number == 2
    cam.stop()


def test_failed_stop_preserves_resources_and_retry(setup_camera):
    cam, rs = setup_camera
    cam.start()
    original_stop = rs.depth.stop
    attempts = []
    def fail_once():
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("USB close failure")
        original_stop()
    rs.depth.stop = fail_once
    with pytest.raises(ArmError, match="CAMERA_STOP_FAILED"):
        cam.stop()
    state = cam.status()
    assert state["cleanup_required"]
    assert state["streaming"]
    assert rs.depth.opened
    with pytest.raises(ArmError):
        cam.start()
    cam.stop()
    assert len(attempts) == 2
    assert not cam.status()["cleanup_required"]
    assert not rs.depth.opened


def test_start_waits_for_concurrent_stop_to_finish(setup_camera):
    cam, rs = setup_camera
    cam.start()
    entered, release = threading.Event(), threading.Event()
    original_stop = rs.depth.stop
    def slow_stop():
        entered.set()
        assert release.wait(1)
        original_stop()
    rs.depth.stop = slow_stop
    failures = []
    def stop():
        try:
            cam.stop()
        except Exception as exc:
            failures.append(exc)
    stopper = threading.Thread(target=stop)
    stopper.start()
    assert entered.wait(1)
    started = threading.Event()
    def start():
        try:
            cam.start()
        except Exception as exc:
            failures.append(exc)
        started.set()
    starter = threading.Thread(target=start)
    starter.start()
    try:
        assert not started.wait(.03)
    finally:
        release.set()
        stopper.join(1)
        starter.join(1)
    assert not failures
    assert started.is_set()
    assert cam.status()["streaming"]


def test_rgb_reselects_when_rgbd_consumes_selected_color(setup_camera, monkeypatch):
    cam, rs = setup_camera
    cam.start()
    t = time.time() - .03
    rs.color.emit(1, timestamp=t)
    rs.depth.emit(1, timestamp=t)
    selected, release = threading.Event(), threading.Event()
    original = cam._wait_streams
    def delayed(timeout, *, rgb_only):
        frames = original(timeout, rgb_only=rgb_only)
        if rgb_only and not selected.is_set():
            selected.set()
            assert release.wait(1)
        return frames
    monkeypatch.setattr(cam, "_wait_streams", delayed)
    result, failures = [], []
    def capture():
        try:
            result.append(cam.capture_rgb(.5))
        except ArmError as exc:
            failures.append(exc.code)
    worker = threading.Thread(target=capture)
    worker.start()
    assert selected.wait(1)
    assert cam.capture(.1).number == 1
    release.set()
    rs.color.emit(2, timestamp=t + .01)
    worker.join(1)
    assert not worker.is_alive()
    assert not failures
    assert result[0].number == 2


def test_sensor_close_failure_preserves_cleanup_for_retry(setup_camera):
    cam, rs = setup_camera
    cam.start()
    original = rs.depth.close
    calls = []
    def close():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("close failed")
        original()
    rs.depth.close = close
    with pytest.raises(ArmError, match="CAMERA_STOP_FAILED"):
        cam.stop()
    assert cam.status()["cleanup_required"]
    assert rs.depth.opened
    assert rs.depth.callback is None
    with pytest.raises(ArmError):
        cam.capture_rgb(.01)
    cam.stop()
    assert len(calls) == 2
    assert not cam.status()["cleanup_required"]


def test_old_pipeline_rgb_frame_is_rejected(monkeypatch):
    from arm import camera
    rs = FakeRS()
    color = Sample(rs.color.profile, 1, timestamp=999.)
    pair = SimpleNamespace(get_color_frame=lambda: color)
    device = SimpleNamespace(get_info=lambda _: "Intel RealSense D435", query_sensors=lambda: [])
    rs.config = lambda: SimpleNamespace(enable_device=lambda serial: None,
                                        enable_stream=lambda *args: None,
                                        resolve=lambda _: SimpleNamespace(get_device=lambda: device))
    rs.pipeline = lambda: SimpleNamespace(start=lambda _: object(), stop=lambda: None,
                                          wait_for_frames=lambda _: pair)
    monkeypatch.setattr(camera, "time", lambda: 1000.)
    monkeypatch.setattr(camera, "monotonic", lambda: 40.)
    cam = D435("serial", rs, width=2, height=2, max_frame_age_s=.1)
    cam.start(rgb_only=True)
    with pytest.raises(ArmError, match="STALE_FRAME"):
        cam.capture_rgb(.1)
    cam.stop()


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan"), True])
def test_maximum_frame_age_must_be_positive_and_finite(value):
    with pytest.raises(ValueError):
        D435("serial", FakeRS(), max_frame_age_s=value)


def test_status_reports_stopping_until_sensor_close_finishes(setup_camera):
    cam, rs = setup_camera
    cam.start()
    entered, release = threading.Event(), threading.Event()
    original = rs.depth.close
    def slow_close():
        entered.set()
        assert release.wait(1)
        original()
    rs.depth.close = slow_close
    worker = threading.Thread(target=cam.stop)
    worker.start()
    assert entered.wait(1)
    try:
        assert cam.status()["state"] == "stopping"
    finally:
        release.set()
        worker.join(1)
    assert cam.status()["state"] == "stopped"


def test_stop_waits_for_inflight_alignment_before_closing_sensors(setup_camera):
    cam, rs = setup_camera
    cam.start()
    entered, release, stopped = threading.Event(), threading.Event(), threading.Event()
    original = cam.align.process
    def slow_align(pair):
        entered.set()
        assert release.wait(1)
        return original(pair)
    cam.align.process = slow_align
    t = time.time() - .02
    rs.color.emit(1, timestamp=t)
    rs.depth.emit(1, timestamp=t)
    errors = []
    def capture():
        try:
            cam.capture(.5)
        except ArmError as exc:
            errors.append(exc.code)
    capturer = threading.Thread(target=capture)
    capturer.start()
    assert entered.wait(1)
    def stop():
        cam.stop()
        stopped.set()
    stopper = threading.Thread(target=stop)
    stopper.start()
    try:
        assert not stopped.wait(.03)
        assert all(s.opened for s in rs.sensors)
    finally:
        release.set()
        capturer.join(1)
        stopper.join(1)
    assert stopped.is_set()


def test_config_failure_leaves_camera_stopped(setup_camera):
    cam, rs = setup_camera
    def fail():
        raise RuntimeError("config failed")
    rs.config = fail
    with pytest.raises(ArmError, match="CAMERA_DISCONNECTED"):
        cam.start()
    assert cam.status()["state"] == "stopped"
    assert not cam.status()["cleanup_required"]


def test_start_failure_with_failed_cleanup_remains_retryable(setup_camera):
    cam, rs = setup_camera
    def start_failure(callback):
        raise RuntimeError("start broke")
    rs.depth.start = start_failure
    original = rs.color.close
    calls = []
    def close():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("close broke")
        original()
    rs.color.close = close
    with pytest.raises(ArmError, match="CAMERA_STOP_FAILED.*start broke.*close broke"):
        cam.start()
    assert cam.status()["state"] == "cleanup_failed"
    assert cam.status()["cleanup_required"]
    assert rs.color.opened
    cam.stop()
    assert not rs.color.opened
    assert cam.status()["state"] == "stopped"


def test_pairing_skips_nearest_depth_with_regressed_timestamp(setup_camera):
    cam, rs = setup_camera
    cam.start()
    t = time.time() - .1
    rs.color.emit(1, timestamp=t)
    rs.depth.emit(1, timestamp=t)
    cam.capture(.1)
    rs.depth.emit(2, timestamp=t - .001)
    rs.depth.emit(3, timestamp=t + .034)
    rs.color.emit(2, timestamp=t + .015)
    result = cam.capture(.1)
    assert result.number == 2
    assert rs.aligned[-1].get_depth_frame().number == 3


def test_pairing_skips_newest_color_with_regressed_timestamp(setup_camera):
    cam, rs = setup_camera
    cam.start()
    t = time.time() - .1
    rs.color.emit(1, timestamp=t)
    rs.depth.emit(1, timestamp=t)
    cam.capture(.1)
    rs.color.emit(2, timestamp=t + .01)
    rs.color.emit(3, timestamp=t - .001)
    rs.depth.emit(2, timestamp=t + .01)
    assert cam.capture(.1).number == 2


@pytest.mark.parametrize("method,lock_name", [("capture_rgb", "_rgb_lock"),
                                               ("capture", "_rgbd_lock"),
                                               ("capture_rgb", "_watermark_lock"),
                                               ("capture", "_watermark_lock"),
                                               ("capture_rgb", "_condition"),
                                               ("capture", "_condition")])
def test_capture_lock_wait_counts_towards_timeout(setup_camera, method, lock_name):
    cam, rs = setup_camera
    cam.start()
    t = time.time() - .01
    rs.color.emit(1, timestamp=t)
    rs.depth.emit(1, timestamp=t)
    lock = getattr(cam, lock_name)
    errors, done = [], threading.Event()
    def capture():
        try:
            getattr(cam, method)(.04)
        except ArmError as error:
            errors.append(error.code)
        finally:
            done.set()
    lock.acquire()
    worker = threading.Thread(target=capture)
    worker.start()
    try:
        assert done.wait(.2), "capture exceeded timeout while waiting for lock"
        assert errors == ["CAMERA_TIMEOUT"]
    finally:
        lock.release()
        worker.join(1)


@pytest.mark.parametrize("method", ["capture_rgb", "capture"])
def test_frame_expiring_during_processing_is_not_delivered(method):
    rs = FakeRS()
    cam = D435("serial", rs, width=2, height=2, max_frame_age_s=.05)
    cam.start()
    t = time.time() - .01
    rs.color.emit(1, timestamp=t)
    rs.depth.emit(1, timestamp=t)
    if method == "capture":
        original = cam.align.process
        def slow_process(frames):
            time.sleep(.07)
            return original(frames)
        cam.align.process = slow_process
    else:
        original = cam._color_data
        def slow_color(frame):
            time.sleep(.07)
            return original(frame)
        cam._color_data = slow_color
    try:
        with pytest.raises(ArmError, match="STALE_FRAME"):
            getattr(cam, method)(.3)
        assert cam.last_color == -1
    finally:
        cam.stop()


def test_stop_releases_pair_and_composite_frame_references(setup_camera):
    import gc
    import weakref
    cam, rs = setup_camera
    cam.start()
    t = time.time() - .01
    rs.color.emit(1, timestamp=t)
    rs.depth.emit(1, timestamp=t)
    cam.capture(.1)
    color_ref = weakref.ref(rs.aligned[-1].get_color_frame())
    depth_ref = weakref.ref(rs.aligned[-1].get_depth_frame())
    rs.aligned.clear()
    cam.stop()
    gc.collect()
    assert color_ref() is None
    assert depth_ref() is None


def test_regressed_depth_waits_until_forward_timestamp_arrives(setup_camera):
    cam, rs = setup_camera
    cam.start()
    t = time.time() - .1
    rs.color.emit(1, timestamp=t)
    rs.depth.emit(1, timestamp=t)
    cam.capture(.1)
    rs.color.emit(2, timestamp=t + .02)
    rs.depth.emit(2, timestamp=t - .001)
    result, errors = [], []
    def capture():
        try:
            result.append(cam.capture(.3))
        except ArmError as error:
            errors.append(error.code)
    worker = threading.Thread(target=capture)
    worker.start()
    time.sleep(.02)
    assert worker.is_alive(), errors
    rs.depth.emit(3, timestamp=t + .02)
    worker.join(1)
    assert not worker.is_alive()
    assert not errors
    assert result[0].number == 2


@pytest.mark.parametrize("method", ["capture_rgb", "capture"])
def test_processing_that_exceeds_capture_deadline_cannot_deliver(method):
    rs = FakeRS()
    cam = D435("serial", rs, width=2, height=2)
    cam.start()
    t = time.time() - .01
    rs.color.emit(1, timestamp=t)
    rs.depth.emit(1, timestamp=t)
    original = cam._color_data
    def slow_color(frame):
        time.sleep(.07)
        return original(frame)
    cam._color_data = slow_color
    try:
        with pytest.raises(ArmError, match="CAMERA_TIMEOUT"):
            getattr(cam, method)(.04)
        assert cam.last_color == -1
    finally:
        cam.stop()


def test_concurrent_timestamp_advance_reselects_pair(setup_camera, monkeypatch):
    cam, rs = setup_camera
    cam.start()
    t = time.time() - .05
    rs.color.emit(3, timestamp=t + .01)
    rs.depth.emit(1, timestamp=t + .01)
    selected, release = threading.Event(), threading.Event()
    original = cam._wait_streams
    def delayed(deadline, *, rgb_only):
        frames = original(deadline, rgb_only=rgb_only)
        if not rgb_only and not selected.is_set():
            selected.set()
            assert release.wait(1)
        return frames
    monkeypatch.setattr(cam, "_wait_streams", delayed)
    result, failures = [], []
    def capture():
        try:
            result.append(cam.capture(.5))
        except ArmError as error:
            failures.append(error.code)
    worker = threading.Thread(target=capture)
    worker.start()
    assert selected.wait(1)
    rs.color.emit(2, timestamp=t + .02)
    assert cam.capture_rgb(.1).number == 2
    release.set()
    rs.color.emit(4, timestamp=t + .03)
    rs.depth.emit(2, timestamp=t + .03)
    worker.join(1)
    assert not worker.is_alive()
    assert not failures
    assert result[0].number == 4


def test_rgbd_waits_for_depth_newer_than_last_observation(setup_camera):
    cam, rs = setup_camera
    cam.start()
    t = time.time() - .1
    rs.color.emit(1, timestamp=t)
    cam.capture_rgb(.1)
    rs.depth.emit(1, timestamp=t - .005)
    rs.color.emit(2, timestamp=t + .01)
    result, failures = [], []
    def capture():
        try:
            result.append(cam.capture(.4))
        except ArmError as error:
            failures.append(error.code)
    worker = threading.Thread(target=capture)
    worker.start()
    time.sleep(.03)
    try:
        assert worker.is_alive(), "RGB-D returned depth from before the observation"
        rs.depth.emit(2, timestamp=t + .005)
    finally:
        worker.join(1)
    assert not failures
    assert result[0].number == 2
    assert rs.aligned[-1].get_depth_frame().number == 2
