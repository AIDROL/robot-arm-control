"""Calibrated tag geometry and duplicate rejection, without device access."""
import json
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

import overhead_locator as hik


@pytest.fixture
def camera():
    transform = np.diag([1., -1., -1., 1.])
    transform[2, 3] = 600.
    return hik.OverheadCalibration(
        np.array([[800., 0., 670.], [0., 800., 506.], [0., 0., 1.]]),
        np.zeros(5), (1341, 1012), transform)


def locator(camera, size=60.):
    return hik.OverheadMarker(camera, 'DICT_4X4_50', 1, 200., marker_size_mm=size)


def image(*widths):
    frame = np.full((1012, 1341, 3), 255, np.uint8)
    for x, width in zip((240, 960), widths):
        tag = cv2.aruco.generateImageMarker(hik.marker_dictionary('DICT_4X4_50'), 1, width)
        frame[330:330+width, x:x+width] = tag[..., None]
    return frame


def test_same_id_small_side_code_cannot_replace_top_tag(camera):
    # Z=200 with this calibration gives 2 px/mm for horizontal tags.
    target = locator(camera)
    frame = image(30, 120)
    _, ids, _ = target.detector.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    assert ids.ravel().tolist() == [1, 1]
    selected = target.measure(frame)
    np.testing.assert_allclose(np.mean(selected['corners_px'],axis=0), [1019.5, 389.5], atol=.5)
    assert target.measure(image(30)) is None
    assert locator(camera, 30.).measure(image(60)) is not None


@pytest.mark.parametrize('size', [60., None])
def test_duplicate_top_tags_stop_and_preserve_evidence(camera, monkeypatch, tmp_path, size):
    frame = image(120,120)
    monkeypatch.setattr(hik, 'capture_overhead', lambda *_: iter([(frame, 70000, 13)]))
    with pytest.raises(ValueError, match='多个 ID 1'):
        hik.locate_many([locator(camera, size)], 0, [70000], tmp_path)
    assert not (tmp_path/'overhead.json').exists()
    record = json.loads((tmp_path/'capture-error.json').read_text())
    assert record['exposure_us'] == 70000 and record['frame_id'] == 13
    np.testing.assert_array_equal(cv2.imread(str(tmp_path/'overhead-failed.png')), frame)


def test_rejected_side_code_does_not_consume_pending_id(camera):
    target = locator(camera)
    frame = image(30,120)
    small = np.float32([[[240,330],[269,330],[269,359],[240,359]]])
    top = np.float32([[[960,330],[1079,330],[1079,449],[960,449]]])
    target.detector = Mock()
    target.detector.detectMarkers.side_effect = [
        ([small], np.array([[1]]), []), ([top], np.array([[1]]), [])]
    measured = target.measure(frame)
    assert target.detector.detectMarkers.call_count == 2
    assert np.mean(measured['corners_px'],axis=0)[0] > 960.


def test_top_tag_must_be_square_on_the_calibrated_plane(camera):
    target = locator(camera)
    assert target.top_tag(np.array([[20,20],[140,20],[140,140],[20,140]],float))
    assert not target.top_tag(np.array([[20,20],[140,20],[200,125],[80,125]],float))
    assert not target.top_tag(np.array([[20,20],[30,20],[30,46],[20,46]],float))
    assert not target.top_tag(np.array([[20,20],[100,20],[100,100],[20,100]],float))


def test_exposures_cannot_mix_two_tag_locations_or_orientations():
    from id1_task import check_exposure_consistency
    settings = dict(scene_match_xy_mm=4., scene_match_yaw_deg=3.)
    frames = [dict(exposure_us=us, xy_mm=[350., -444.], yaw_deg=yaw)
              for us, yaw in [(50000,179.), (70000,-179.), (30000,180.)]]
    observations = {1: dict(frames=frames)}
    check_exposure_consistency(observations, settings)
    for changes in (dict(xy_mm=[430.,258.]), dict(yaw_deg=174.), dict(yaw_deg=float('nan'))):
        bad = [frames[0], dict(frames[1], **changes), frames[2]]
        with pytest.raises(ValueError, match='ID 01 多曝光'):
            check_exposure_consistency({1: dict(frames=bad)}, settings)
