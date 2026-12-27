"""Offline checks for local USB camera frames queued during motion."""
import pytest

from arm import camera
from arm.geometry import ArmError
from test_d435_stream_acquisition import FakeRS


@pytest.fixture
def streaming(monkeypatch):
    now = [10.1]
    monkeypatch.setattr(camera, "monotonic", lambda: now[0])
    monkeypatch.setattr(camera, "time", lambda: 1000. + now[0])
    rs = FakeRS()
    cam = camera.D435("serial", rs, width=2, height=2)
    cam.start()
    try:
        yield cam, rs, now
    finally:
        cam.stop()


@pytest.mark.parametrize("rgb_only", [True, False])
def test_waits_for_post_settle_exposure(streaming, monkeypatch, rgb_only):
    cam, rs, now = streaming
    # In RGB-D mode even a post-settle color paired with earlier depth is unsafe.
    rs.color.emit(1, timestamp=1009.995 if rgb_only else 1010.020)
    if not rgb_only:
        rs.depth.emit(1, timestamp=1009.995)

    def deliver(remaining):
        assert cam.last_color == 1
        assert remaining == pytest.approx(.15)
        now[0] += .03
        rs.color.emit(2, timestamp=1010.080)
        if not rgb_only:
            rs.depth.emit(2, timestamp=1010.078)

    monkeypatch.setattr(cam._condition, "wait", deliver)
    fresh = camera.FreshFrames(cam)
    fetch = fresh.capture_rgb if rgb_only else fresh.capture
    frame = fetch(10., timeout=.15)
    assert frame.number == fresh.last_number == 2
    assert frame.captured_monotonic > 10.
    assert cam.last_depth == (-1 if rgb_only else 2)


def test_old_exposures_share_one_deadline(streaming, monkeypatch):
    cam, rs, now = streaming
    rs.color.emit(1, timestamp=1009.95)
    waits = []

    def deliver(remaining):
        waits.append(remaining)
        if len(waits) == 1:
            now[0] += .03
            rs.color.emit(2, timestamp=1009.99)
        else:
            now[0] += remaining + .001

    monkeypatch.setattr(cam._condition, "wait", deliver)
    with pytest.raises(ArmError, match="STALE_FRAME"):
        cam.capture_after(10., .05, rgb_only=True)
    assert waits == pytest.approx([.05, .02])
    assert not cam._rgb_lock.locked()


def test_bad_clock_is_not_a_pre_settle_retry(streaming, monkeypatch):
    cam, rs, _ = streaming
    rs.color.emit(1, timestamp=1009.99)
    rs.depth.emit(1, timestamp=1009.99, domain="hardware")
    monkeypatch.setattr(cam._condition, "wait", lambda *_: pytest.fail("invalid clock retried"))
    with pytest.raises(ArmError, match="camera capture clock is unavailable"):
        cam.capture_after(10., .1)
    assert not rs.aligned


def test_disconnect_after_queued_frame_is_preserved(streaming, monkeypatch):
    cam, rs, now = streaming
    rs.color.emit(1, timestamp=1009.99)
    rs.depth.emit(1, timestamp=1009.99)

    def disconnect(remaining):
        rs.connected = False
        now[0] += remaining + .001

    monkeypatch.setattr(cam._condition, "wait", disconnect)
    with pytest.raises(ArmError, match="CAMERA_DISCONNECTED"):
        cam.capture_after(10., .1)


def test_nonfinite_barrier_is_rejected_before_consuming_frames(streaming):
    cam, rs, _ = streaming
    rs.color.emit(1, timestamp=1010.05)
    with pytest.raises(ArmError, match="STALE_FRAME"):
        cam.capture_after(float("nan"), .1, rgb_only=True)
    assert cam.last_color == -1
