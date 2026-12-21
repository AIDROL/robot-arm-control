"""D435 regression for 20261216T043409Z-aa36e87a11, frame 1106.

Synthetic inputs keep the private bench photograph out of the test suite.
"""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from arm.camera import Frame
from arm.geometry import ArmError
from arm.perception import MarkerTracker
from test_d435_reacquire import locked_camera


def marker(part=22, *, dark=True, damaged=False):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    cells = cv2.aruco.generateImageMarker(dictionary, part, 102)
    if damaged:
        cells[17:34, 17:34] ^= 255  # Corrupt one data cell.
    gray = np.full((180, 250), 12 if dark else 128, np.uint8)
    gray[34:146, 67:179] = 24 if dark else 255
    gray[39:141, 72:174] = np.where(cells, 24 if dark else 255, 4 if dark else 0)
    gray = cv2.GaussianBlur(gray, (7, 7), 1.4)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def frame(rgb, number=1):
    return Frame(rgb, np.full(rgb.shape[:2], .3), np.eye(3), (), 'none', number,
                 float(number), float(number))


@pytest.mark.parametrize('part', [1, 2, 5, 21, 22])
def test_dim_tag_can_lock_on_the_same_frame_without_reusing_it(part):
    tracker = MarkerTracker('DICT_4X4_50', 'specified_id', part)
    rgb = marker(part)
    original = rgb.copy()
    sample = frame(rgb)
    detected = tracker.detect(sample)
    assert detected.marker_id == tracker.marker_id == part
    assert detected.wide_window
    np.testing.assert_allclose(detected.center_px, [122.5, 89.5], atol=.6)
    np.testing.assert_array_equal(rgb, original)
    with pytest.raises(ArmError, match='STALE_FRAME'):
        tracker.detect(sample)


def test_bright_frame_and_visible_wrong_id_never_use_second_detector():
    tracker = MarkerTracker('DICT_4X4_50', 'specified_id', 22)
    assert not tracker.detect(frame(marker(dark=False))).wide_window
    # A wrong ID in the ordinary pass must never be overridden by a dim match.
    rgb = np.hstack([marker(21, dark=False), marker(22)])
    with pytest.raises(ArmError, match='MARKER_ID_MISMATCH'):
        tracker.detect(frame(rgb, 2))
    assert tracker.marker_id == 22


def test_wide_window_still_checks_center_against_rgb_reference():
    flow, sample, _, events = locked_camera()
    capture = flow.frames.camera.capture

    def shifted(timeout):
        item = capture(timeout)
        return replace(item, rgb=marker(), depth_m=np.full((180, 250), .32))

    flow.frames.camera.capture = shifted
    with pytest.raises(ArmError, match='MARKER_UNSTABLE'):
        flow.measure_center(sample, flow.config.tcp_from_camera, attempts=1,
                            aligned_center=np.array([132.5, 89.5]))
    assert not events and not flow.arm.sdk.commands


@pytest.mark.parametrize('case, code', [
    ('duplicate', 'MARKER_AMBIGUOUS'), ('other', 'MARKER_ID_MISMATCH'),
    ('damaged', 'MARKER_NOT_DETECTED'), ('blank', 'MARKER_NOT_DETECTED'),
])
def test_dim_retry_still_rejects_conflicts_and_invalid_codes(case, code):
    tracker = MarkerTracker('DICT_4X4_50', 'specified_id', 22, locked_id=22)
    rgb = {'duplicate': np.hstack([marker(), marker()]), 'other': marker(21),
           'damaged': marker(damaged=True), 'blank': np.zeros_like(marker())}[case]
    with pytest.raises(ArmError, match=code):
        tracker.detect(frame(rgb))
    assert tracker.marker_id == 22


@pytest.mark.parametrize('bad_depth', [False, True])
def test_dim_fusion_requires_real_depth_and_five_distinct_frames(bad_depth):
    flow, sample, numbers, events = locked_camera()
    source = flow.frames.camera.capture

    def dim(timeout):
        item = source(timeout)
        depth = np.full((180, 250), np.nan if bad_depth else .32)
        k = item.k.copy()
        k[:2, 2] = [122.5, 89.5]
        rgb = marker(dark=len(numbers) % 2 == 1)
        return replace(item, rgb=rgb, depth_m=depth, k=k)

    flow.frames.camera.capture = dim
    if bad_depth:
        with pytest.raises(ArmError, match='INVALID_DEPTH'):
            flow.measure_center(sample, flow.config.tcp_from_camera)
        assert not any(e['event'] == 'sample' for e in events)
    else:
        obs, quality = flow.measure_center(sample, flow.config.tcp_from_camera)
        assert obs.marker_id == 22
        assert quality.frame_count == len(set(numbers)) == 5
        assert quality.depth_m == pytest.approx(.32)
        assert len(events) == 1 and events[0]['event'] == 'sample'
        assert events[0]['wide_window_frames'] == numbers[::2]
        assert events[0]['marker_misses'] == 0
    assert not flow.arm.sdk.commands
