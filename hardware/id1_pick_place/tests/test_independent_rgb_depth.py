"""Offline contract tests for independent RGB and center-ROI depth fusion."""
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from arm.camera import Frame
from arm.geometry import ArmError
from arm.perception import MarkerTracker as RealMarkerTracker


def MarkerTracker(*args, **kwargs):
    # Historical clock arguments remain accepted but acquisition owns the clocks.
    kwargs.setdefault("clock", lambda: 20.)
    kwargs.setdefault("wall_clock", lambda: kwargs["clock"]() + 90.)
    return RealMarkerTracker(*args, **kwargs)


def image(*ids):
    gray = np.full((200, 320), 255, np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for index, marker_id in enumerate(ids):
        x = 30 + index * 140
        gray[60:140, x:x + 80] = cv2.aruco.generateImageMarker(dictionary, marker_id, 80)
    return np.repeat(gray[:, :, None], 3, axis=2)


def frame(number, depth=.4, ids=(7,)):
    array = np.full((200, 320), depth, float)
    return Frame(image(*ids), array, np.eye(3), (), "none", number,
                 100. + number * .03, 10. + number * .03)


def rgb_frame(number, ids=(7,)):
    sample = frame(number, ids=ids)
    return SimpleNamespace(rgb=sample.rgb, number=sample.number,
                           timestamp_s=sample.timestamp_s,
                           captured_monotonic=sample.captured_monotonic)


def quality(**changes):
    from arm.perception import DepthFusionOptions
    values = dict(minimum_m=.2, maximum_m=.8, roi_radius_px=3,
                  minimum_pixels=20, valid_fraction=.7, max_mad_m=.005,
                  max_temporal_range_m=.02, minimum_frames=3, edge_margin_px=3.,
                  inlier_radius_m=.005, minimum_inlier_fraction=.8)
    values.update(changes)
    return DepthFusionOptions(**values)


def test_rgb_detect_has_no_depth_dependency_and_locks_identity():
    tracker = MarkerTracker("DICT_4X4_50")
    rgb_only = rgb_frame(1)
    result = tracker.detect(rgb_only)
    assert result.marker_id == tracker.marker_id == 7
    np.testing.assert_allclose(result.center_px, [69.5, 99.5], atol=1)
    assert result.corners_px.shape == (4, 2)
    with pytest.raises(ArmError, match="MARKER_ID_MISMATCH"):
        tracker.detect(rgb_frame(2, ids=(8,)))


def test_rgb_detection_rejects_duplicate_selected_id():
    tracker = MarkerTracker("DICT_4X4_50", "specified_id", 7)
    with pytest.raises(ArmError, match="MARKER_AMBIGUOUS"):
        tracker.detect(rgb_frame(1, ids=(7, 7)))
    assert tracker.marker_id is None


def test_depth_fusion_center_roi_metrics_do_not_use_plane(monkeypatch):
    import arm.perception as perception
    monkeypatch.setattr(perception, "_plane_corners", lambda *a: pytest.fail("plane fitting used"))
    tracker = MarkerTracker("DICT_4X4_50", locked_id=7)
    frames = [frame(1, .4), frame(2, .401), frame(3, .402)]
    frames[0].depth_m[0, :] = np.nan
    result = tracker.fuse_depth(frames, quality(), settled_at=10.)
    assert result.marker_id == 7
    assert result.depth_m == pytest.approx(.401)
    assert result.valid_fractions == pytest.approx((1, 1, 1))
    assert result.mad_m == pytest.approx((0, 0, 0))
    assert result.inlier_fractions == pytest.approx((1, 1, 1))
    assert result.temporal_range_m == pytest.approx(.002)
    assert result.frame_count == 3


@pytest.mark.parametrize("failure,code", [("fraction", "INVALID_DEPTH"), ("mad", "INCONSISTENT_DEPTH"),
                                        ("temporal", "INCONSISTENT_DEPTH"), ("stale", "STALE_FRAME"),
                                        ("few", "INSUFFICIENT_DEPTH_FRAMES"), ("id", "MARKER_ID_MISMATCH"),
                                        ("shape", "DEPTH_RGB_SIZE_MISMATCH")])
def test_depth_fusion_rejects_bad_quality_preserving_lock(failure, code):
    tracker = MarkerTracker("DICT_4X4_50", locked_id=7)
    frames = [frame(1), frame(2), frame(3)]
    if failure == "fraction":
        frames[1].depth_m[:] = np.nan
    elif failure == "mad":
        _, cols = np.indices(frames[1].depth_m.shape)
        frames[1].depth_m[:] = .37 + (cols % 7) * .01
    elif failure == "temporal":
        frames[2].depth_m[:] = .43
    elif failure == "stale":
        frames[2] = frames[1]
    elif failure == "few":
        frames.pop()
    elif failure == "id":
        frames[2] = frame(3, ids=(8,))
    else:
        frames[1] = replace(frames[1], depth_m=np.ones((4, 4)))
    with pytest.raises(ArmError) as error:
        tracker.fuse_depth(frames, quality(), settled_at=10.)
    assert error.value.code == code
    assert tracker.marker_id == 7


def test_rgb_only_start_and_capture_never_request_depth(monkeypatch):
    from arm import camera
    intr = SimpleNamespace(fx=100., fy=100., ppx=160., ppy=100., coeffs=[0.] * 5, model="distortion.none")
    color = SimpleNamespace(profile=SimpleNamespace(as_video_stream_profile=lambda: SimpleNamespace(intrinsics=intr)),
                            get_frame_number=lambda: 1, get_timestamp=lambda: 999980.,
                            get_frame_timestamp_domain=lambda: "global", get_data=lambda: image(7))
    pair = SimpleNamespace(get_color_frame=lambda: color,
                           get_depth_frame=lambda: pytest.fail("depth queried"))
    device = SimpleNamespace(get_info=lambda _: "Intel RealSense D435", query_sensors=lambda: [])
    streams = []
    cfg = SimpleNamespace(enable_device=lambda serial: None,
                          enable_stream=lambda *args: streams.append(args),
                          resolve=lambda _: SimpleNamespace(get_device=lambda: device))
    pipe = SimpleNamespace(start=lambda _: object(), stop=lambda: None, wait_for_frames=lambda _: pair)
    rs = SimpleNamespace(pipeline=lambda: pipe, config=lambda: cfg, pipeline_wrapper=lambda _: None,
                         stream=SimpleNamespace(color="color", depth="depth"),
                         format=SimpleNamespace(rgb8="rgb8", z16="z16"),
                         camera_info=SimpleNamespace(name="name"),
                         timestamp_domain=SimpleNamespace(global_time="global"))
    monkeypatch.setattr(camera, "time", lambda: 1000.)
    monkeypatch.setattr(camera, "monotonic", lambda: 40.)
    cam = camera.D435("device", rs, width=320, height=200)
    cam.start(rgb_only=True)
    assert [args[0] for args in streams] == ["color"]
    sample = camera.FreshFrames(cam).capture_rgb(39.9)
    assert sample.rgb.shape == (200, 320, 3)
    assert not hasattr(sample, "depth_m")
    assert MarkerTracker("DICT_4X4_50", clock=lambda: 40., wall_clock=lambda: 1000.).detect(sample).marker_id == 7
    with pytest.raises(ArmError, match="STALE_FRAME"):
        cam.capture_rgb(1.)
    color.get_frame_number = lambda: 2
    color.get_timestamp = lambda: 999970.
    with pytest.raises(ArmError, match="STALE_FRAME"):
        cam.capture_rgb(1.)
    cam.stop()


@pytest.mark.parametrize("option", [
    {"minimum_frames": 1}, {"valid_fraction": float("nan")},
    {"maximum_m": .1}, {"roi_radius_px": -1}, {"minimum_pixels": 1000},
    {"max_mad_m": -1}, {"max_temporal_range_m": float("inf")},
    {"edge_margin_px": 0}, {"edge_margin_px": float("nan")},
    {"inlier_radius_m": 0}, {"minimum_inlier_fraction": 0},
    {"minimum_inlier_fraction": 1.01},
])
def test_fusion_options_reject_invalid_thresholds(option):
    with pytest.raises(ArmError, match="INVALID_DEPTH_FUSION_OPTIONS"):
        quality(**option)


def test_fusion_rejects_missing_depth():
    frames = [frame(1), frame(2), SimpleNamespace(rgb=image(7), number=3,
              timestamp_s=100.09, captured_monotonic=10.09)]
    with pytest.raises(ArmError, match="DEPTH_UNAVAILABLE"):
        MarkerTracker("DICT_4X4_50", locked_id=7).fuse_depth(frames, quality(), settled_at=10.)


def test_fresh_rgb_rejects_invalid_settled_barrier():
    from arm.camera import FreshFrames, ReplayCamera
    with pytest.raises(ArmError, match="STALE_FRAME"):
        FreshFrames(ReplayCamera([frame(1)])).capture_rgb(float("nan"))


def test_fusion_requires_prelocked_id_even_with_specified_selection():
    tracker = MarkerTracker("DICT_4X4_50", "specified_id", 7)
    with pytest.raises(ArmError, match="MARKER_ID_REQUIRED"):
        tracker.fuse_depth([frame(1), frame(2), frame(3)], quality(), settled_at=10.)
    assert tracker.marker_id is None


def test_roi_margin_rejects_pixels_near_edge_and_accepts_interior():
    frames = [frame(1), frame(2), frame(3)]
    tracker = MarkerTracker("DICT_4X4_50", locked_id=7)
    with pytest.raises(ArmError, match="INVALID_DEPTH_ROI"):
        tracker.fuse_depth(frames, quality(roi_radius_px=38, edge_margin_px=5), settled_at=10.)
    fresh = [frame(4), frame(5), frame(6)]
    assert tracker.fuse_depth(fresh, quality(roi_radius_px=30, edge_margin_px=5), settled_at=10.).depth_m == pytest.approx(.4)


def test_stable_bimodal_depth_rejected_and_logged(caplog):
    import logging
    tracker = MarkerTracker("DICT_4X4_50", locked_id=7)
    frames = [frame(n) for n in (1, 2, 3)]
    for sample in frames:
        sample.depth_m[97:104, 67:74] = np.array([.4] * 25 + [.5] * 24).reshape(7, 7)
    with caplog.at_level(logging.INFO, logger="arm.perception"):
        with pytest.raises(ArmError, match="INCONSISTENT_DEPTH"):
            tracker.fuse_depth(frames, quality(), settled_at=10.)
    assert "inlier_fraction" in caplog.text
    assert "0.510" in caplog.text


@pytest.mark.parametrize("barrier", [float("nan"), float("inf"), 10.03, 10.04])
def test_fusion_rejects_invalid_or_not_settled_barrier(barrier):
    with pytest.raises(ArmError, match="STALE_FRAME"):
        MarkerTracker("DICT_4X4_50", locked_id=7).fuse_depth(
            [frame(1), frame(2), frame(3)], quality(), settled_at=barrier)


def test_fusion_rejects_reused_or_overlapping_batches():
    tracker = MarkerTracker("DICT_4X4_50", locked_id=7)
    tracker.fuse_depth([frame(1), frame(2), frame(3)], quality(), settled_at=10.)
    with pytest.raises(ArmError, match="STALE_FRAME"):
        tracker.fuse_depth([frame(1), frame(2), frame(3)], quality(), settled_at=10.)
    with pytest.raises(ArmError, match="STALE_FRAME"):
        tracker.fuse_depth([frame(3), frame(4), frame(5)], quality(), settled_at=10.)
    assert tracker.fuse_depth([frame(4), frame(5), frame(6)], quality(), settled_at=10.).frame_count == 3


def test_rejected_batch_advances_watermark_for_each_consumed_frame():
    tracker = MarkerTracker("DICT_4X4_50", locked_id=7)
    bad = frame(2)
    bad.depth_m[:] = np.nan
    with pytest.raises(ArmError, match="INVALID_DEPTH"):
        tracker.fuse_depth([frame(1), bad, frame(3)], quality(), settled_at=10.)
    with pytest.raises(ArmError, match="STALE_FRAME"):
        tracker.fuse_depth([frame(2), frame(3), frame(4)], quality(), settled_at=10.)
    assert tracker.fuse_depth([frame(3), frame(4), frame(5)], quality(), settled_at=10.).frame_count == 3


def test_detect_rgb_advances_shared_watermark_before_fusion():
    tracker = MarkerTracker("DICT_4X4_50")
    assert tracker.detect(rgb_frame(10)).marker_id == 7
    with pytest.raises(ArmError, match="STALE_FRAME"):
        tracker.fuse_depth([frame(1), frame(2), frame(3)], quality(), settled_at=10.)
    assert tracker.fuse_depth([frame(11), frame(12), frame(13)], quality(), settled_at=10.).frame_count == 3


def test_fusion_watermark_also_applies_to_subsequent_rgb_detection():
    tracker = MarkerTracker("DICT_4X4_50", locked_id=7)
    tracker.fuse_depth([frame(1), frame(2), frame(3)], quality(), settled_at=10.)
    with pytest.raises(ArmError, match="STALE_FRAME"):
        tracker.detect(rgb_frame(3))
    assert tracker.detect(rgb_frame(4)).marker_id == 7


def test_failed_rgb_detection_consumes_frame_and_missing_metadata_is_rejected():
    tracker = MarkerTracker("DICT_4X4_50", locked_id=7)
    with pytest.raises(ArmError, match="MARKER_ID_MISMATCH"):
        tracker.detect(rgb_frame(10, ids=(8,)))
    with pytest.raises(ArmError, match="STALE_FRAME"):
        tracker.fuse_depth([frame(10), frame(11), frame(12)], quality(), settled_at=10.)
    with pytest.raises(ArmError, match="STALE_FRAME"):
        tracker.detect(SimpleNamespace(rgb=image(7)))


@pytest.mark.parametrize("dtype", [np.bool_, np.int16, np.uint16, np.complex64, object, "U8"])
def test_fusion_rejects_non_float_depth_with_specific_code(dtype):
    sample = replace(frame(1), depth_m=np.full((200, 320), .4, dtype=dtype))
    with pytest.raises(ArmError) as error:
        MarkerTracker("DICT_4X4_50", locked_id=7).fuse_depth([sample], quality(), settled_at=10.)
    assert error.value.code == "INVALID_DEPTH"


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_fusion_accepts_real_float_depth(dtype):
    frames = [replace(frame(n), depth_m=frame(n).depth_m.astype(dtype)) for n in (1, 2, 3)]
    result = MarkerTracker("DICT_4X4_50", locked_id=7).fuse_depth(frames, quality(), settled_at=10.)
    assert result.depth_m == pytest.approx(.4)


@pytest.mark.parametrize("name", ["minimum_m", "maximum_m", "roi_radius_px", "minimum_pixels",
                                 "valid_fraction", "max_mad_m", "max_temporal_range_m", "minimum_frames",
                                 "edge_margin_px", "inlier_radius_m", "minimum_inlier_fraction", "maximum_frames"])
@pytest.mark.parametrize("value", [True, np.bool_(False)])
def test_fusion_thresholds_reject_boolean_values(name, value):
    with pytest.raises(ArmError) as error:
        quality(**{name: value})
    assert error.value.code == "INVALID_DEPTH_FUSION_OPTIONS"


@pytest.mark.parametrize("number", [-1, 1.5, 1.0, True, np.bool_(False), float("nan")])
def test_detect_rejects_invalid_frame_number_without_advancing_watermark(number):
    tracker = MarkerTracker("DICT_4X4_50", clock=lambda: 11.)
    sample = rgb_frame(2)
    sample.number = number
    with pytest.raises(ArmError) as error:
        tracker.detect(sample)
    assert error.value.code == "STALE_FRAME"
    assert tracker.detect(rgb_frame(1)).marker_id == 7


def test_missing_rgb_and_malformed_depth_return_arm_error():
    tracker = MarkerTracker("DICT_4X4_50", locked_id=7)
    missing = SimpleNamespace(number=1, timestamp_s=100.03, captured_monotonic=10.03)
    with pytest.raises(ArmError) as error:
        tracker.detect(missing)
    assert error.value.code == "INVALID_RGB_FRAME"
    malformed = replace(frame(2), depth_m=[[1.], [1., 2.]])
    with pytest.raises(ArmError) as error:
        tracker.fuse_depth([malformed], quality(), settled_at=10.)
    assert error.value.code == "INVALID_DEPTH"


def test_legacy_depth_check_rejects_missing_and_invalid_depth():
    from types import SimpleNamespace
    tracker = MarkerTracker("DICT_4X4_50", locked_id=7)
    limits = SimpleNamespace(minimum_m=.2, maximum_m=.8, minimum_pixels=3, valid_fraction=.5)
    for depth, code in [(None, "DEPTH_UNAVAILABLE"), (np.ones((200, 320), dtype=bool), "INVALID_DEPTH")]:
        with pytest.raises(ArmError) as error:
            tracker.depth(SimpleNamespace(rgb=image(7), depth_m=depth), limits)
        assert error.value.code == code


def test_fusion_rejects_oversized_iterable_with_bounded_reads():
    yielded = []
    def frames():
        for number in range(1, 7):
            yielded.append(number)
            if number == 5:
                pytest.fail("read past the maximum plus one")
            yield frame(number)
    tracker = MarkerTracker("DICT_4X4_50", locked_id=7)
    with pytest.raises(ArmError) as error:
        tracker.fuse_depth(frames(), quality(maximum_frames=3), settled_at=10.)
    assert error.value.code == "TOO_MANY_DEPTH_FRAMES"
    assert yielded == [1, 2, 3, 4]
    assert tracker.fuse_depth([frame(4), frame(5), frame(6)], quality(maximum_frames=3), settled_at=10.).frame_count == 3


@pytest.mark.parametrize("maximum", [2, 1001, -1, 3.5, float("inf")])
def test_fusion_rejects_unbounded_or_incompatible_maximum(maximum):
    with pytest.raises(ArmError) as error:
        quality(maximum_frames=maximum)
    assert error.value.code == "INVALID_DEPTH_FUSION_OPTIONS"


@pytest.mark.parametrize("barrier", [True, np.bool_(False)])
def test_boolean_settled_barrier_is_rejected(barrier):
    with pytest.raises(ArmError) as error:
        MarkerTracker("DICT_4X4_50", locked_id=7).fuse_depth([frame(1)], quality(), settled_at=barrier)
    assert error.value.code == "STALE_FRAME"


@pytest.mark.parametrize("field", ["timestamp_s", "captured_monotonic"])
@pytest.mark.parametrize("value", [True, float("nan"), float("inf"), "10"])
def test_invalid_frame_times_do_not_advance_watermark(field, value):
    tracker = MarkerTracker("DICT_4X4_50", clock=lambda: 11.)
    sample = rgb_frame(2)
    setattr(sample, field, value)
    with pytest.raises(ArmError) as error:
        tracker.detect(sample)
    assert error.value.code == "STALE_FRAME"
    assert tracker.detect(rgb_frame(1)).marker_id == 7


def test_reasonable_dropped_frames_and_different_frame_rates_are_accepted():
    tracker = MarkerTracker("DICT_4X4_50", clock=lambda: 20., wall_clock=lambda: 110.)
    tracker.detect(rgb_frame(1))
    skipped = replace(frame(1), number=121, timestamp_s=101.03, captured_monotonic=11.03)
    assert tracker.detect(skipped).marker_id == 7
    slower = replace(frame(1), number=151, timestamp_s=103.03, captured_monotonic=13.03)
    assert tracker.detect(slower).marker_id == 7


def test_long_running_stream_with_large_initial_frame_number_is_accepted():
    tracker = MarkerTracker("DICT_4X4_50")
    first = rgb_frame(1)
    first.number = 1_000_000_000_000
    assert tracker.detect(first).marker_id == 7
    batch = [replace(frame(n), number=first.number + n - 1) for n in (2, 3, 4)]
    assert tracker.fuse_depth(batch, quality(), settled_at=10.).frame_count == 3


def test_large_frame_gaps_are_accepted_without_rebuilding_watermark():
    tracker = MarkerTracker("DICT_4X4_50")
    tracker.detect(rgb_frame(1))
    jumped = rgb_frame(2)
    jumped.number = 1_000_000_000
    assert tracker.detect(jumped).marker_id == 7
    with pytest.raises(ArmError) as error:
        tracker.detect(rgb_frame(3))
    assert error.value.code == "STALE_FRAME"
    next_frame = rgb_frame(4)
    next_frame.number = jumped.number + 1
    assert tracker.detect(next_frame).marker_id == 7


def test_wall_clock_offset_change_is_not_reinterpreted_by_tracker():
    clocks = {"monotonic": 20., "wall": 110.}
    tracker = MarkerTracker("DICT_4X4_50", clock=lambda: clocks["monotonic"],
                            wall_clock=lambda: clocks["wall"])
    tracker.detect(rgb_frame(1))
    clocks["wall"] += 5.
    shifted = rgb_frame(2)
    shifted.timestamp_s += 5.
    assert tracker.detect(shifted).marker_id == 7
    next_frame = rgb_frame(3)
    next_frame.timestamp_s += 5.
    assert tracker.detect(next_frame).marker_id == 7


def test_tracker_does_not_read_compatibility_clocks():
    def unavailable_clock():
        pytest.fail("the tracker must not consult current clocks")
    tracker = MarkerTracker("DICT_4X4_50", clock=unavailable_clock, wall_clock=unavailable_clock)
    assert tracker.detect(rgb_frame(1)).marker_id == 7
    assert tracker.fuse_depth([frame(2), frame(3), frame(4)], quality(), settled_at=10.).frame_count == 3
