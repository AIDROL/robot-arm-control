"""Offline regressions adapted from Platform test_arm.py at 527c381."""
from dataclasses import replace

import numpy as np
import pytest


def run_workflow(*, held=True, allow_negative_release=True):
    from arm.config import offline_config
    from arm.offline import replay
    from arm.pick_place import PickPlace

    config = offline_config()
    arm, camera = replay(config, held=held)
    events = []
    return PickPlace(config, arm, camera, events.append,
                     allow_negative_release=allow_negative_release), events


def test_verified_trial_precedes_transfer_and_completes_mock_placement():
    flow, events = run_workflow()
    result = flow.pick_place()
    assert result["motion_completed"] and result["grasp_verified"]
    assert result["placement_confirmed"] is False
    assert "actual_xy_error_mm" not in result
    stages = [row["stage"] for row in events if row["event"] == "ended"]
    assert stages.index("trial_lift") < stages.index("transfer")
    assert stages.index("release") < stages.index("retreat")


def test_failed_trial_never_transfers():
    from arm.geometry import ArmError

    flow, events = run_workflow(held=False)
    with pytest.raises(ArmError, match="TRIAL_LIFT_UNVERIFIED"):
        flow.pick_place()
    assert not any(row["stage"] == "transfer" for row in events)
    assert not flow.grasp_verified


def test_negative_release_permission_is_checked_before_any_write():
    from arm.geometry import ArmError

    flow, _ = run_workflow(allow_negative_release=False)
    with pytest.raises(ArmError, match="NEGATIVE_RELEASE"):
        flow.pick_place()
    assert not flow.arm.activated


def test_alignment_uses_fresh_frames_and_capped_corrections():
    flow, events = run_workflow()
    flow.align_test()
    rows = [row for row in events if row["stage"] == "align_rgb" and row["event"] == "sample"]
    assert rows and np.linalg.norm(rows[-1]['pixel_error_uv']) <= flow.config.vision.pixel_tolerance
    assert not flow.arm.sdk.gripper_enabled


def test_split_place_uses_actual_pick_z_and_current_state():
    from arm.geometry import ArmError
    from arm.pick_place import PickPlace, PickRecord

    cap, _ = run_workflow()
    cap.config = cap.config.model_copy(update={'trial_lift': cap.config.trial.model_copy(update={'verification_mode': 'rgbd'})})
    record = PickRecord.from_dict(cap.pick_test().to_dict())
    assert not cap.motion_completed and cap.grasp_verified
    place_events = []
    place = PickPlace(cap.config, cap.arm, cap.frames.camera, place_events.append,
                      allow_negative_release=True)

    bad_record = replace(record, raised_tcp=record.raised_tcp.copy())
    bad_record.raised_tcp[0, 3] += .1
    with pytest.raises(ArmError, match="PICK_RECORD_TCP_MISMATCH"):
        place.validate_pick_record(bad_record)

    place.validate_pick_record(record)
    result = place.place_test(record)
    assert result["motion_completed"]
    release = next(row for row in place_events if row["stage"] == "release_height" and row["event"] == "ended")
    assert release["target_tcp_m"][2][3] == pytest.approx(record.pick_tcp[2, 3] + place.config.placement.offset_m)


def test_cancellation_before_first_write():
    from arm.geometry import ArmError

    flow, _ = run_workflow()
    flow.canceled = lambda: True
    with pytest.raises(ArmError, match="JOB_CANCELED"):
        flow.pick_place()
    assert not flow.arm.activated


def test_release_descent_uses_only_z_from_latest_prelower_actual_pose():
    flow, events = run_workflow()
    sdk = flow.arm.sdk

    def emit(event):
        events.append(event)
        if event["stage"] == "lower" and event["event"] == "ended":
            sdk.pose[0] += .5  # tolerated lateral position feedback error in mm

    flow.emit = emit
    flow.pick_place()
    lower = next(row for row in events if row["stage"] == "lower" and row["event"] == "ended")
    release = next(row for row in events if row["stage"] == "release_height" and row["event"] == "ended")
    assert release["target_tcp_m"][0][3] == pytest.approx(lower["target_tcp_m"][0][3] + .0005)


def test_invalid_trial_depth_never_transfers():
    from arm.geometry import ArmError

    flow, events = run_workflow()
    flow.config = flow.config.model_copy(update={'trial_lift': flow.config.trial.model_copy(update={'verification_mode': 'rgbd'})})
    camera = flow.frames.camera
    capture = camera.capture

    def invalid_after_close(timeout):
        frame = capture(timeout)
        if flow.arm.sdk.tcp_from_marker is not None:
            return replace(frame, depth_m=np.full_like(frame.depth_m, np.nan))
        return frame

    camera.capture = invalid_after_close
    with pytest.raises(ArmError, match="TRIAL_LIFT_UNVERIFIED.*INVALID_DEPTH"):
        flow.pick_place()
    assert not any(row["stage"] == "transfer" for row in events)
    assert not flow.grasp_verified


def test_observation_without_marker_honors_alignment_deadline():
    from arm.geometry import ArmError

    flow, events = run_workflow()
    camera = flow.frames.camera
    capture = camera.capture
    camera.capture = lambda timeout: replace(
        capture(timeout), rgb=np.full((camera.height, camera.width, 3), 255, np.uint8)
    )
    flow.config = flow.config.model_copy(update={
        "vision": flow.config.vision.model_copy(update={"alignment_timeout_s": .4})
    })
    with pytest.raises(ArmError, match="ALIGNMENT_TIMEOUT.*MARKER_NOT_DETECTED"):
        flow.align_test()
    assert flow.arm.clock() < 2
    assert not any(row["stage"] == "align_correction" for row in events)
