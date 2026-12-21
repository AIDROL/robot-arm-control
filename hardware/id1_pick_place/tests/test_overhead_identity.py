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


def test_removed_cube_never_required_but_unexpected_top_tag_stops(camera):
    absent = hik.OverheadMarker(camera, 'DICT_4X4_50', 4, 200., marker_size_mm=60.)
    frame = image(120)
    assert set(hik.measure_markers([locator(camera)], frame, excluded=(absent,))) == {1}
    frame[330:450, 960:1080] = cv2.aruco.generateImageMarker(hik.marker_dictionary('DICT_4X4_50'), 4, 120)[..., None]
    with pytest.raises(ValueError, match='ID04'):
        hik.measure_markers([locator(camera)], frame, excluded=(absent,))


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


def exposure_series(camera, monkeypatch, out, planes, *, size=60.):
    target = hik.OverheadMarker(camera, 'DICT_4X4_50', 22, 200., marker_size_mm=size)
    frame = np.zeros((1012, 1341, 3), np.uint8)
    us = [50000, 70000, 30000][:len(planes)]
    monkeypatch.setattr(hik, 'capture_overhead', lambda *_: iter((frame, t, i) for i,t in enumerate(us)))
    def read(*args):
        points = next(data)
        center = points.mean(axis=0)
        axis = points[:2].mean(axis=0) - center
        px = camera.project(np.c_[points, np.full(4, 200.)])
        return {22: dict(xy_mm=center.tolist(), yaw_deg=float(np.degrees(np.arctan2(axis[1], axis[0]))),
                         corners_px=px.tolist())}
    data = iter(planes)
    monkeypatch.setattr(hik, 'measure_markers', read)
    return hik.locate_many([target], 0, us, out)


def test_id22_two_bad_fourth_corners_do_not_outvote_the_sound_frame(camera, monkeypatch, tmp_path):
    from id1_task import check_exposure_consistency
    # Measured plane coordinates from 20261215T121751899565Z, rounded to 0.01 mm.
    planes = np.array([[[88.96,-387.85],[145.91,-393.48],[139.93,-455.04],[74.83,-449.28]],
                       [[88.91,-387.84],[145.90,-393.46],[139.92,-455.05],[82.01,-451.08]],
                       [[88.93,-387.84],[145.90,-393.49],[139.94,-455.03],[74.66,-449.23]]])
    result = exposure_series(camera, monkeypatch, tmp_path, planes)
    check_exposure_consistency(result, dict(scene_match_xy_mm=4., scene_match_yaw_deg=3.))
    row = result[22]
    np.testing.assert_allclose(row['xy_mm'], [114.43,-421.44], atol=.03)
    assert row['yaw_deg'] == pytest.approx(84.45, abs=.05)
    assert [f.get('excluded_corner') for f in row['frames']] == [3, None, 3]
    assert row['frames'][0]['raw_yaw_deg'] == pytest.approx(80.71, abs=.02)
    assert json.loads((tmp_path/'overhead.json').read_text())['22'] == row


@pytest.mark.parametrize('corner', range(4))
def test_each_index_can_be_excluded_independently(camera, monkeypatch, tmp_path, corner):
    good = np.array([[-30.,30.],[30.,30.],[30.,-30.],[-30.,-30.]])
    bad = good.copy()
    bad[corner,0] += 8.
    row = exposure_series(camera, monkeypatch, tmp_path, [bad,good,good])[22]
    assert row['frames'][0]['excluded_corner'] == corner
    np.testing.assert_allclose(row['frames'][0]['xy_mm'], [0.,0.], atol=1e-6)
    assert row['frames'][0]['yaw_deg'] == pytest.approx(90.)


@pytest.mark.parametrize('case', ['two_frames', 'no_size', 'two_bad', 'translation', 'rotation', 'unstable',
                                  'no_witness', 'intermediate_error'])
def test_no_single_corner_recovery_on_ambiguous_evidence(camera, monkeypatch, tmp_path, case):
    from id1_task import check_exposure_consistency
    good = np.array([[-30.,30.],[30.,30.],[30.,-30.],[-30.,-30.]])
    bad = good.copy()
    bad[3,0] -= 10.
    if case == 'two_bad':
        bad[2,0] -= 9.
    if case == 'unstable':
        bad[0,0] += 1.5
    if case == 'translation':
        bad = good + [7., 0.]
    if case == 'rotation':
        bad = good @ np.array([[.8,.6],[-.6,.8]])
    frames = [bad,good] if case == 'two_frames' else [bad,good,good]
    if case in ('no_witness', 'intermediate_error'):
        other = good.copy()
        other[3,0] += 6. if case == 'no_witness' else 3.
        frames = [bad,other,bad if case == 'no_witness' else good]
    result = exposure_series(camera, monkeypatch, tmp_path, frames, size=None if case=='no_size' else 60.)
    assert not any('excluded_corner' in f for f in result[22]['frames'])
    with pytest.raises(ValueError, match='ID 22 多曝光'):
        check_exposure_consistency(result, dict(scene_match_xy_mm=4., scene_match_yaw_deg=3.))


def test_exposure_rejection_does_not_look_like_camera_crash(camera, monkeypatch, tmp_path, capsys):
    import id1_task as task
    out = tmp_path/'snapshot'
    monkeypatch.setattr(task, 'LOCAL', tmp_path)
    (tmp_path/'hardware-tcp172.yaml').write_text('vision: {marker_dictionary: DICT_4X4_50}\n')
    job = Mock(marker_id=22, marker_size_mm=60., marker_dictionary='DICT_4X4_50')
    job.overhead.marker_plane_z_mm = 200.
    monkeypatch.setattr(task.OverheadCalibration, 'load', lambda *_: camera)
    monkeypatch.setattr(task, 'locate_many', lambda *_: {22: dict(frames=[
        dict(xy_mm=[0.,0.], yaw_deg=angle, exposure_us=t) for t,angle in [(50000,0.),(70000,5.)]])})
    def child(*args, **kwargs):
        with pytest.raises(ValueError, match='多曝光') as err:
            task.capture_initial_positions([job], out=out, problem={
                'workflow':dict(scene_match_xy_mm=4.,scene_match_yaw_deg=3.)})
        return Mock(returncode=1, stdout=f'任务停止：{err.value}')
    monkeypatch.setattr(task.subprocess, 'run', child)
    with pytest.raises(RuntimeError, match='ID 22 多曝光.*5.00°.*capture-error.json'):
        task.isolated_snapshot(tmp_path/'problem.json', out)
    assert '任务停止' not in capsys.readouterr().out
    assert json.loads((out/'capture-error.json').read_text())['stage'] == 'exposure_consistency'
