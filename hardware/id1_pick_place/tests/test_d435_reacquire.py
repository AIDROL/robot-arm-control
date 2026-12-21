"""Real ArUco decoding on synthetic, timestamped observations. No devices."""
import json
from dataclasses import replace

import cv2
import numpy as np
import pytest

from arm.config import offline_config
from arm.geometry import ArmError
from arm.offline import replay
from arm.pick_place import PickPlace


def locked_camera(misses=()):
    cfg = offline_config()
    cfg = cfg.model_copy(update={'vision': cfg.vision.model_copy(
        update={'marker_selection': 'specified_id', 'marker_id': 22})})
    arm, camera = replay(cfg)
    events = []
    flow = PickPlace(cfg, arm, camera, events.append)
    sample = arm.read_tcp_pose(), arm.clock()
    flow.observe_rgb(sample)
    acquire = camera.capture
    numbers = []

    def capture(timeout):
        frame = acquire(timeout)
        numbers.append(frame.number)
        if len(numbers) in misses:
            return replace(frame, rgb=np.full_like(frame.rgb, 255))
        return frame

    camera.capture_rgb = acquire
    camera.capture = capture
    return flow, sample, numbers, events


@pytest.mark.parametrize('misses', [(), (1,), (3,), (5,), (1, 2, 3, 4, 5, 6), (4, 8, 12)])
def test_relocks_only_after_five_fresh_consecutive_frames(misses):
    flow, sample, numbers, events = locked_camera(misses)
    obs, quality = flow.measure_center(sample, flow.config.tcp_from_camera)
    assert obs.marker_id == flow.tracker.marker_id == 22
    assert quality.frame_count == 5
    assert len(numbers) == max(misses, default=0) + 5
    assert events[-1]['event'] == 'sample'
    assert events[-1]['frame_numbers'] == numbers[-5:]
    retries = [e for e in events if e['event'] == 'retry']
    assert [e['frame_number'] for e in retries] == [numbers[i-1] for i in misses]
    assert not flow.arm.sdk.commands


def test_persistent_loss_is_bounded_and_retains_last_bad_frame():
    flow, sample, numbers, events = locked_camera(range(1, 500))
    with pytest.raises(ArmError, match='MARKER_NOT_DETECTED') as failure:
        flow.measure_center(sample, flow.config.tcp_from_camera)
    assert 6 < len(numbers) <= 20
    assert failure.value.missed_frame.number == numbers[-1]
    assert events[-1]['event'] == 'reacquire_failed'
    assert not any(e['event'] == 'sample' for e in events)
    assert not flow.arm.sdk.commands


def test_recovery_deadline_also_bounds_individual_captures():
    flow, sample, numbers, events = locked_camera((1,))
    camera = flow.frames.camera
    capture = camera.capture
    timeouts = []

    def slow(timeout):
        if numbers:
            timeouts.append(timeout)
            flow.arm.pause(min(.9, timeout))
            if timeout <= .9:
                raise ArmError('CAMERA_TIMEOUT')
        return capture(timeout)

    camera.capture = slow
    start = flow.arm.clock()
    with pytest.raises(ArmError, match='CAMERA_TIMEOUT'):
        flow.measure_center(sample, flow.config.tcp_from_camera)
    assert flow.arm.clock() - start <= 3.05
    assert 0 < timeouts[-1] < .9
    assert not flow.arm.sdk.commands
    assert not any(e['event'] == 'sample' for e in events)


@pytest.mark.parametrize('fault', ['MARKER_ID_MISMATCH', 'MARKER_AMBIGUOUS',
                                   'MOTION_NOT_SETTLED', 'JOB_CANCELED', 'SDK_ERROR'])
def test_no_recovery_through_identity_pose_or_system_fault(fault):
    flow, sample, numbers, events = locked_camera((1,))
    camera = flow.frames.camera
    acquire = camera.capture

    def capture(timeout):
        if numbers:
            if fault == 'MARKER_ID_MISMATCH':
                camera.marker_id = 21
            elif fault == 'MOTION_NOT_SETTLED':
                sample[0][0, 3] += .02
            elif fault == 'MARKER_AMBIGUOUS':
                frame = acquire(timeout)
                frame.rgb[:] = np.minimum(frame.rgb, np.roll(frame.rgb, 160, axis=1))
                return frame
            elif fault == 'SDK_ERROR':
                raise ArmError('SDK_ERROR')
        return acquire(timeout)

    camera.capture = capture
    if fault == 'JOB_CANCELED':
        flow.canceled = lambda: any(e['event'] == 'retry' for e in events)
    with pytest.raises(ArmError, match=fault):
        flow.measure_center(sample, flow.config.tcp_from_camera)
    assert len(numbers) <= 2
    assert flow.tracker.marker_id == 22
    assert not any(e['event'] == 'sample' for e in events)
    assert not flow.arm.sdk.commands


def test_single_attempt_still_hands_off_to_alignment():
    flow, sample, numbers, events = locked_camera((1,))
    with pytest.raises(ArmError, match='MARKER_NOT_DETECTED'):
        flow.measure_center(sample, flow.config.tcp_from_camera, attempts=1)
    assert not events
    assert not flow.arm.sdk.commands


def test_recovered_window_must_still_match_alignment():
    flow, sample, numbers, events = locked_camera((1,))
    _, detection = flow.observe_rgb(sample)
    camera = flow.frames.camera
    acquire = camera.capture

    def shifted(timeout):
        frame = acquire(timeout)
        return replace(frame, rgb=np.roll(frame.rgb, 12, axis=1))

    camera.capture = shifted
    with pytest.raises(ArmError, match='MARKER_UNSTABLE'):
        flow.measure_center(sample, flow.config.tcp_from_camera, aligned_center=detection.center_px)
    assert not any(e['event'] == 'sample' for e in events)
    assert not flow.arm.sdk.commands


def test_robot_fault_between_samples_prevents_retry():
    flow, sample, numbers, events = locked_camera((1,))
    flow.arm.supervised = True
    flow.arm.sdk.get_state = lambda: (0, 4)
    with pytest.raises(ArmError, match='ROBOT_STATE_UNSAFE'):
        flow.measure_center(sample, flow.config.tcp_from_camera)
    assert len(numbers) == 1 and not flow.arm.sdk.commands


def test_retries_do_not_reset_depth_failures_or_reuse_stale_frames():
    flow, sample, numbers, events = locked_camera((1, 3, 5))
    camera = flow.frames.camera
    acquire = camera.capture

    def invalid(timeout):
        frame = acquire(timeout)
        if len(numbers) == 2:
            return replace(frame, number=frame.number-1)
        if len(numbers) % 2 == 0:
            return replace(frame, depth_m=np.full_like(frame.depth_m, np.nan))
        return frame

    camera.capture = invalid
    with pytest.raises(ArmError, match='INVALID_DEPTH'):
        flow.measure_center(sample, flow.config.tcp_from_camera)
    assert len(numbers) == 6
    assert events[1]['error_code'] == 'STALE_FRAME'
    assert not any(e['event'] == 'sample' for e in events)
    assert not flow.arm.sdk.commands


@pytest.mark.parametrize('save_ok', [True, False])
def test_cli_reports_persistent_loss_and_never_descends(monkeypatch, tmp_path, save_ok):
    from arm import cli, offline

    def no_depth_tag(cfg):
        arm, camera = replay(cfg)
        acquire = camera.capture
        camera.capture_rgb = acquire

        def blank(timeout):
            frame = acquire(timeout)
            frame.rgb[:] = [100, 125, 200]
            return frame

        camera.capture = blank
        return arm, camera

    monkeypatch.setattr(offline, 'replay', no_depth_tag)
    if not save_ok:
        monkeypatch.setattr(cv2, 'imwrite', lambda *args: False)
    assert cli.main(['self-test', '--logs', str(tmp_path)]) == 1
    run, = tmp_path.iterdir()
    result = json.loads((run / 'result.json').read_text())
    rows = [json.loads(line) for line in (run / 'events.jsonl').read_text().splitlines()]
    assert result['error_code'] == 'MARKER_NOT_DETECTED'
    assert result['object_gripped'] is False
    assert result['stop_confirmed']
    assert not any(row['stage'] in ('grasp_clearance', 'grasp_approach', 'close') for row in rows)
    failed, = [e for e in rows if e.get('event') == 'reacquire_failed']
    assert result['marker_misses'] == failed['marker_misses']
    assert result['missed_frame_number'] == failed['missed_frame_number']
    if save_ok:
        image = cv2.imread(str(run / result['missed_frame_file']))
        assert image[0, 0].tolist() == [200, 125, 100]
    else:
        assert 'missed_frame_file' not in result
        assert result['missed_frame_save_error']
