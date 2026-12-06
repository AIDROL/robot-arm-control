from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

import id1_task
from arm.cli import main as engine_entry
from arm.config import offline_config
from arm.offline import OfflineClock, OfflineSDK
from arm.xarm import XArm


@pytest.fixture(scope="module")
def synthetic_site(tmp_path_factory):
    root = tmp_path_factory.mktemp("id1-site")
    local, site = root / "local", root / "site"
    local.mkdir()
    site.mkdir()
    data = offline_config().model_dump(mode="json")
    data["robot"]["ip"] = "192.0.2.10"
    data["motion"]["speed_mm_s"] = 100.
    data["motion"]["approach_speed_mm_s"] = 30.
    data["calibration"]["calibration_source"] = "measured"
    id1_task.save_yaml(local / "task-tcp172.yaml", data.pop("task"))
    id1_task.save_yaml(local / "calibration-tcp172.yaml", data.pop("calibration"))
    id1_task.save_yaml(local / "hardware-tcp172.yaml", data)
    intrinsics = site / "hik_intrinsics.npz"
    np.savez(intrinsics, K=np.diag([800., 800., 1.]), D=np.zeros(5), image_size=[640, 480])
    (site / "hik_camera_to_base.json").write_text(json.dumps({
        "source_intrinsics_sha256": sha256(intrinsics.read_bytes()).hexdigest(),
        "T_base_from_camera_mm": np.diag([1., -1., -1., 1.]).tolist(),
        "z_reference_mm": {"optical_table": 0.},
    }))
    return local, site


@pytest.fixture(autouse=True)
def use_synthetic_site(monkeypatch, synthetic_site):
    local, site = synthetic_site
    monkeypatch.setattr(id1_task, "LOCAL", local)
    monkeypatch.setattr(id1_task, "SITE", site)
    monkeypatch.setattr(id1_task, "CALIBRATION", local / "calibration-tcp172.yaml")


@pytest.mark.parametrize(
    ("ceiling", "transfer_speed", "expected_error"),
    [
        (None, 70., None),
        (None, 280., "平移速度上限"),
        (280., 280., None),
        (301., 280., "speed_mm_s"),
    ],
)
def test_prepare_enforces_task_speed_ceiling(tmp_path, ceiling, transfer_speed, expected_error):
    data = yaml.safe_load((id1_task.ROOT / "task-id1.yaml").read_text())
    data.pop("motion_speed_limit_mm_s", None)
    if ceiling is not None:
        data["motion_speed_limit_mm_s"] = ceiling
    data["profile"].update(coarse_mm_s=50., fine_mm_s=20., transfer_mm_s=transfer_speed, lift_mm_s=70.)
    data["wrist_speed_deg_s"] = 28.6
    job = id1_task.Job.model_validate(data)

    if expected_error:
        with pytest.raises(ValueError, match=expected_error):
            id1_task.prepare(job, job.source.manual_xy, tmp_path)
        return

    cfg, _, _ = id1_task.prepare(job, job.source.manual_xy, tmp_path)
    assert cfg.motion.speed_mm_s == (100. if ceiling is None else ceiling)
    assert cfg.motion.pregrasp_profiles.conservative.transfer_mm_s == transfer_speed


@pytest.mark.parametrize("state, ready, step_by_step, preview", [
    (5, False, False, True), (2, True, False, False), (2, True, True, False), (2, True, False, True),
])
def test_run_checks_settled_controller_before_localization(monkeypatch, tmp_path, state, ready, step_by_step, preview):
    job = Path(id1_task.__file__).resolve().parent / "task-id1.yaml"
    clock = OfflineClock()
    sdk = OfflineSDK(offline_config(), np.eye(4), False)
    sdk.state = state

    def connect(cfg):
        return XArm(sdk, cfg, clock=clock, pause=clock.advance)

    camera = Mock(return_value={"marker_id": 1, "xy_mm": [440.16, -204.77], "yaw_deg": 19.53, "frames": [{}]})
    engine = Mock(spec=engine_entry, return_value=0)
    monkeypatch.setattr(id1_task, "controller_lock", lambda ip: nullcontext(), raising=False)
    monkeypatch.setattr(XArm, "connect", staticmethod(connect))
    monkeypatch.setattr(id1_task, "ROOT", tmp_path)
    monkeypatch.setattr(id1_task, "locate", camera)
    monkeypatch.setattr("arm.cli.main", engine)
    hik_source = Mock(return_value=nullcontext())
    publisher = Mock(return_value=nullcontext())
    monkeypatch.setattr(id1_task, "hik_preview_source", hik_source)
    monkeypatch.setattr("arm.preview.publish", publisher)
    args = ["id1_task.py", "run", "--task", str(job)]
    if step_by_step:
        args.append("--step-by-step")
    if preview:
        args.append("--preview")
    monkeypatch.setattr(sys, "argv", args)

    assert id1_task.main() == (0 if ready else 1)
    report = json.loads(next(tmp_path.glob("logs/*/controller_status.json")).read_text())
    assert report["state"] == state
    assert report["ready"] is ready
    assert camera.called is ready
    assert engine.called is ready
    assert hik_source.called is (ready and preview)
    assert publisher.called is (ready and preview)
    assert not sdk.commands
    if ready:
        assert ("--confirm-grasp-only" in engine.call_args.args[0]) == (not step_by_step)
        assert ("--preview-dir" in engine.call_args.args[0]) == preview
        if preview:
            assert publisher.call_args.args[:2] == (next(tmp_path.glob("logs/*-run")) / "preview", "hik")
    else:
        assert report["error_code"] == "ROBOT_STATE_UNSAFE"


@pytest.mark.parametrize("camera", ["hik", "d435"])
def test_view_command_uses_preview_without_connecting_devices(monkeypatch, tmp_path, camera):
    viewer = Mock(return_value=0)
    monkeypatch.setattr(id1_task, "ROOT", tmp_path)
    monkeypatch.setattr("arm.preview.view", viewer)
    monkeypatch.setattr(sys, "argv", ["id1_task.py", f"view-{camera}"])

    assert id1_task.main() == 0
    viewer.assert_called_once_with(tmp_path / "logs", camera)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "state, queued, enabled, faults, responds_to_reset, expected_writes, ready",
    [
        (5, 0, [1]*7, [0, 0], True, [("set_state", 0)], True),
        (5, 0, [1]*7, [0, 0], False, [("set_state", 0)], False),
        (4, 0, [1]*7, [0, 0], True, [], False),
        (3, 0, [1]*7, [0, 0], True, [], False),
        (5, 1, [1]*7, [0, 0], True, [], False),
        (5, 0, [0]+[1]*6, [0, 0], True, [], False),
        (5, 0, [1]*7, [2, 0], True, [], False),
    ],
)
def test_explicit_recovery_applies_only_to_guarded_mode_changed(
    monkeypatch, tmp_path, state, queued, enabled, faults, responds_to_reset, expected_writes, ready
):
    clock = OfflineClock()
    config = offline_config()
    sdk = OfflineSDK(config, np.eye(4), False)
    sdk.state = state
    sdk.motor_enable_states = enabled
    sdk.get_cmdnum = lambda: (0, queued)
    sdk.get_err_warn_code = lambda: (0, faults)
    arm = XArm(sdk, config, clock=clock)
    original_set_state = sdk.set_state

    def update_report():
        arm.report_time = clock()
        arm.report = {"state": sdk.state}

    def pause(seconds):
        clock.advance(seconds)
        update_report()

    def set_state(value):
        status = original_set_state(value)
        sdk.state = 2 if responds_to_reset else 5
        update_report()
        return status

    arm.pause = pause
    sdk.set_state = set_state
    update_report()
    monkeypatch.setattr(XArm, "connect", staticmethod(lambda _: arm))
    monkeypatch.setattr(id1_task, "controller_lock", lambda _: nullcontext())

    assert id1_task.check_controller(config, tmp_path, recover_ready=True) is ready
    assert sdk.commands == expected_writes
    result = json.loads((tmp_path / "controller_status.json").read_text())
    assert result["state"] == (2 if ready else state)
    assert result["set_state_0_sent"] is bool(expected_writes)


def test_run_passes_explicit_recovery_flag(monkeypatch, tmp_path):
    task = Path(id1_task.__file__).resolve().parent / "task-id1.yaml"
    check = Mock(return_value=False)
    monkeypatch.setattr(id1_task, "ROOT", tmp_path)
    monkeypatch.setattr(id1_task, "check_controller", check)
    monkeypatch.setattr(sys, "argv", ["id1_task.py", "run", "--task", str(task), "--recover-ready"])
    assert id1_task.main() == 1
    assert check.call_args.kwargs == {"recover_ready": True}


def test_status_rejects_write_option_before_connecting(monkeypatch):
    check = Mock()
    monkeypatch.setattr(id1_task, "check_controller", check)
    monkeypatch.setattr(sys, "argv", ["id1_task.py", "status", "--recover-ready"])
    with pytest.raises(SystemExit) as error:
        id1_task.main()
    assert error.value.code == 2
    check.assert_not_called()


@pytest.mark.parametrize("previous,terminal,reply,expected", [
    ("canceled", True, "READY", True),
    ("move_not_confirmed", True, "READY", True),
    ("camera_depth_timeout", True, "READY", True),
    ("camera_timeout_untraced", True, "READY", False),
    ("camera_timeout_while_grasping", True, "READY", False),
    ("canceled", True, "", False),
    ("canceled", False, "READY", False),
    ("holding", True, "READY", False),
    ("unknown", True, "READY", False),
])
def test_ready_command_recovers_only_acknowledged_software_stop(
    monkeypatch, tmp_path, previous, terminal, reply, expected
):
    config = offline_config()
    clock = OfflineClock()
    sdk = OfflineSDK(config, np.eye(4), False)
    sdk.state = 4
    sdk.motor_enable_states = [1] * 7
    arm = XArm(sdk, config, clock=clock)
    original_set_state = sdk.set_state

    def update_report():
        arm.report_time = clock()
        arm.report = {"state": sdk.state}

    def pause(seconds):
        clock.advance(seconds)
        update_report()

    def set_state(value):
        status = original_set_state(value)
        sdk.state = 2
        update_report()
        return status

    arm.pause = pause
    sdk.set_state = set_state
    update_report()
    previous_log = tmp_path / "logs/20261205T120001000000Z-run/arm/20261205T120002Z-test"
    if previous != "unknown":
        previous_log.mkdir(parents=True)
        cause = "JOB_CANCELED"
        if previous == "move_not_confirmed":
            cause = "MOTION_UNAUTHORIZED"
        elif previous.startswith("camera_"):
            cause = "CAMERA_TIMEOUT"
        (previous_log / "result.json").write_text(json.dumps({
            "mode": "hardware", "error_code": cause,
            "stop_confirmed": True, "object_gripped": previous == "holding",
        }))
        (previous_log / "config.json").write_text(json.dumps({"robot": {"ip": "192.0.2.10"}}))
        if previous in {"camera_depth_timeout", "camera_timeout_while_grasping"}:
            events = [{"stage": "depth_measurement", "event": "retry", "error_code": "CAMERA_TIMEOUT"}]
            if previous == "camera_timeout_while_grasping":
                events.append({"stage": "grasp_approach", "event": "started"})
            (previous_log / "events.jsonl").write_text("\n".join(map(json.dumps, events)) + "\n")
    camera = Mock()
    engine = Mock()
    monkeypatch.setattr(XArm, "connect", staticmethod(lambda _: arm))
    monkeypatch.setattr(id1_task, "controller_lock", lambda _: nullcontext())
    monkeypatch.setattr(id1_task, "ROOT", tmp_path)
    monkeypatch.setattr(id1_task, "locate", camera)
    monkeypatch.setattr("arm.cli.main", engine)
    monkeypatch.setattr(sys, "argv", ["id1_task.py", "ready"])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: terminal)
    monkeypatch.setattr("builtins.input", lambda _: reply)

    assert id1_task.main() == (0 if expected else 1)
    assert sdk.commands == ([("set_state", 0)] if expected else [])
    camera.assert_not_called()
    engine.assert_not_called()


def test_ready_command_does_not_write_when_already_ready(monkeypatch, tmp_path):
    config = offline_config()
    clock = OfflineClock()
    sdk = OfflineSDK(config, np.eye(4), False)
    arm = XArm(sdk, config, clock=clock, pause=clock.advance)
    monkeypatch.setattr(XArm, "connect", staticmethod(lambda _: arm))
    monkeypatch.setattr(id1_task, "controller_lock", lambda _: nullcontext())
    monkeypatch.setattr(id1_task, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["id1_task.py", "ready"])
    terminal_prompt = Mock(side_effect=AssertionError)
    monkeypatch.setattr("builtins.input", terminal_prompt)

    assert id1_task.main() == 0
    assert not sdk.commands
    terminal_prompt.assert_not_called()
