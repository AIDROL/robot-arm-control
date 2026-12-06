import json
from pathlib import Path
import numpy as np
import pytest
import yaml


def test_dry_run_uses_supplied_calibration_and_hardware(tmp_path):
    from arm.cli import main
    from arm.config import offline_config
    cfg = offline_config()
    hardware = cfg.model_dump(exclude={"task", "calibration"}, mode="json")
    hardware["gripper"]["tcp_to_pinch_mm"] = 161.0
    task = cfg.task.model_dump(mode="json")
    calibration = cfg.calibration.model_dump(mode="json")
    for name, value in (("task", task), ("hardware", hardware), ("calibration", calibration)):
        (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump(value))
    logs = tmp_path / "logs"
    main(["dry-run", "--task", str(tmp_path / "task.yaml"), "--hardware", str(tmp_path / "hardware.yaml"),
          "--calibration", str(tmp_path / "calibration.yaml"), "--logs", str(logs)])
    saved = json.loads(next(logs.glob("*/config.json")).read_text())
    assert saved["gripper"]["tcp_to_pinch_mm"] == 161.0
    assert saved["calibration"]["calibration_id"] == "synthetic-v1"


def test_trial_rejects_lateral_slip():
    from arm.geometry import ArmError
    from arm.config import offline_config
    from arm.offline import replay
    from arm.pick_place import PickPlace

    cfg = offline_config()
    cfg = cfg.model_copy(update={'trial_lift': cfg.trial.model_copy(update={'verification_mode': 'rgbd'})})
    arm, camera = replay(cfg)
    original = arm.sdk.set_position

    def slip(*pose, **kwargs):
        result = original(*pose, **kwargs)
        if arm.sdk.tcp_from_marker is not None:
            arm.sdk.tcp_from_marker[0, 3] += .012
        return result

    arm.sdk.set_position = slip
    flow = PickPlace(cfg, arm, camera, lambda event: None, allow_negative_release=True)
    with pytest.raises(ArmError, match="TRIAL_LIFT_(SLIP|UNVERIFIED)"):
        flow.pick_place()
    assert not flow.grasp_verified


def test_carried_envelope_blocks_table():
    from arm.config import offline_config
    from arm.geometry import ArmError, transform
    from arm.safety import check_pose

    cfg = offline_config()
    pose = transform(translation=[.3, .2, .25])
    cfg = cfg.model_copy(update={"motion": cfg.motion.model_copy(update={
        "tool_envelope_offset_mm": (0., 0., 0.), "tool_envelope_radius_mm": 30.,
        "carried_envelope_offset_mm": (0., 0., -240.), "carried_envelope_radius_mm": 30.,
    })})
    check_pose(pose, cfg)
    with pytest.raises(ArmError, match="(OBJECT|CARRIED).*TABLE"):
        check_pose(pose, cfg, carrying=True)


def test_pick_place_allows_an_omitted_carried_envelope():
    from arm.config import offline_config
    from arm.offline import replay
    from arm.pick_place import PickPlace

    cfg = offline_config()
    cfg = cfg.model_copy(update={'motion': cfg.motion.model_copy(update={
        'carried_envelope_radius_mm': None, 'carried_envelope_offset_mm': None,
    })})
    arm, camera = replay(cfg)
    flow = PickPlace(cfg, arm, camera, lambda event: None, allow_negative_release=True)
    assert flow.pick_place()['motion_completed']


def test_observation_distance_is_used():
    from types import SimpleNamespace
    from arm.alignment import rgb_correction
    from arm.config import offline_config
    from arm.offline import replay
    from arm.pick_place import PickPlace

    cfg = offline_config()
    vision = cfg.vision.model_copy(update={"observation_distance_mm": 100.})
    cfg = cfg.model_copy(update={"vision": vision})
    arm, camera = replay(cfg)
    flow = PickPlace(cfg, arm, camera, lambda event: None)
    # Nominal camera depth scales the Jacobian; it need not equal actual range.
    flow.align_test()
    frame = SimpleNamespace(k=np.array([[600.,0,320],[0,600.,240],[0,0,1.]]),
                            distortion=(), distortion_model='none')
    camera_pose = np.diag([1.,-1.,-1.,1.])
    near = rgb_correction(frame, [380,240], camera_pose, cfg.vision.observation_m)
    far = rgb_correction(frame, [380,240], camera_pose, .35)
    np.testing.assert_allclose(far, 3.5*near, rtol=1e-6, atol=1e-9)


def test_payload_switches_before_trial_and_after_release():
    from arm.config import offline_config
    from arm.offline import replay
    from arm.pick_place import PickPlace

    config = offline_config()
    arm, camera = replay(config)
    PickPlace(config, arm, camera, lambda event: None, allow_negative_release=True).pick_place()
    commands = arm.sdk.commands
    loads = [(i, command[1]) for i, command in enumerate(commands) if command[0] == "set_tcp_load"]
    closes = [i for i, command in enumerate(commands) if command[0] == "set_gripper_g2_position"
              and command[1] == config.gripper.close_mm]
    assert len(loads) == 2 and loads[0][1] == 1.2 and loads[1][1] == 1.0
    assert closes[0] < loads[0][0] < loads[1][0]


def test_visual_render_and_save_synthetic_frame(tmp_path):
    from arm.config import offline_config
    from arm.offline import replay
    from arm.perception import MarkerTracker
    from arm.visual_debug import render, save_frame

    config = offline_config()
    arm, camera = replay(config)
    frame = camera.capture(1.)
    tracker = MarkerTracker(config.vision.marker_dictionary)
    observation = tracker.estimate(frame, arm.read_tcp_pose() @ config.tcp_from_camera, None, config.vision)
    rgb, depth, metadata = render(frame, observation, config)
    save_frame(tmp_path, frame, rgb, depth, metadata)
    assert len(list(tmp_path.glob("*"))) == 5
    assert metadata["marker_id"] == 7 and "target_tcp_m" in metadata
    np.testing.assert_equal(np.load(next(tmp_path.glob("*-depth-m.npy"))), frame.depth_m)


def test_dry_run_missing_config_cannot_use_synthetic_fallback(tmp_path):
    from arm.cli import main

    assert main(["dry-run", "--hardware", str(tmp_path / "missing.yaml"), "--logs", str(tmp_path / "logs")]) == 1
    result = json.loads(next((tmp_path / "logs").glob("*/result.json")).read_text())
    assert result["status"] == "failed"
    assert not result["motion_completed"]


def test_payload_failure_does_not_start_trial():
    from arm.config import offline_config
    from arm.offline import replay
    from arm.pick_place import PickPlace
    from arm.geometry import ArmError

    config = offline_config()
    arm, camera = replay(config)
    arm.sdk.set_tcp_load = lambda *args, **kwargs: -1
    flow = PickPlace(config, arm, camera, lambda event: None, allow_negative_release=True)
    with pytest.raises(ArmError, match="SDK_ERROR"):
        flow.pick_place()
    assert not flow.grasp_verified
    assert len([x for x in arm.sdk.commands if x[0] == "set_tcp_load"]) == 0


def test_yaw_slip_stops_transfer():
    from scipy.spatial.transform import Rotation
    from arm.geometry import ArmError
    from arm.config import offline_config
    from arm.offline import replay
    from arm.pick_place import PickPlace

    config = offline_config()
    config = config.model_copy(update={'trial_lift': config.trial.model_copy(update={'verification_mode': 'rgbd'})})
    arm, camera = replay(config)
    original = arm.sdk.set_position
    events = []

    def rotate(*pose, **kwargs):
        result = original(*pose, **kwargs)
        if arm.sdk.tcp_from_marker is not None:
            arm.sdk.tcp_from_marker[:3, :3] = (
                Rotation.from_euler("z", .3).as_matrix() @ arm.sdk.tcp_from_marker[:3, :3]
            )
        return result

    arm.sdk.set_position = rotate
    flow = PickPlace(config, arm, camera, events.append, allow_negative_release=True)
    with pytest.raises(ArmError, match="TRIAL_LIFT_(SLIP|UNVERIFIED)"):
        flow.pick_place()
    assert not any(e.get("stage") == "transfer" for e in events)
