"""Editable, supervised xArm/Hik/D435 pick-and-place task entry point."""

import argparse
from datetime import datetime, timezone
import json
from math import radians
from pathlib import Path
import sys
from typing import Literal

import numpy as np
from pydantic import Field
import yaml

from arm.config import PregraspProfile, Settings, Target, Task, XY, load_config
from arm.geometry import ArmError, rotation_error
from arm.safety import controller_lock
from arm.xarm import XArm
from overhead_locator import OverheadCalibration, OverheadMarker, hik_preview_source, locate

ROOT = Path(__file__).resolve().parent
SITE = ROOT / "config/site"
LOCAL = ROOT / "config/local"
CALIBRATION = LOCAL / "calibration-tcp172.yaml"


class Source(Settings):
    mode: Literal["hik", "manual"]
    manual_xy: XY


class Overhead(Settings):
    camera_index: int = Field(ge=0)
    exposures_us: tuple[float, ...] = Field(min_length=1)
    marker_plane_z_mm: float
    base_mounting_height_mm: float


class Job(Settings):
    marker_id: int = Field(ge=0)
    source: Source
    target: Target
    grasp_yaw_adjustment_deg: float
    profile: PregraspProfile
    motion_speed_limit_mm_s: float | None = Field(None, gt=0)
    combine_observation_motion: bool = False
    clearance_transit_mm_s: float | None = Field(None, gt=0)
    release_speed_mm_s: float
    wrist_speed_deg_s: float
    wrist_acceleration_deg_s2: float | None = Field(None, gt=0)
    overhead: Overhead


def save_yaml(path, data):
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


def prepare(job, source, out):
    hardware = yaml.safe_load((LOCAL / "hardware-tcp172.yaml").read_text(encoding="utf-8"))
    hardware["vision"].update(marker_selection="specified_id", marker_id=job.marker_id)
    hardware["grasp"]["yaw_adjustment_deg"] = job.grasp_yaw_adjustment_deg
    hardware["motion"].update(
        pregrasp_profile="conservative",
        combine_observation_motion=job.combine_observation_motion,
        clearance_transit_mm_s=job.clearance_transit_mm_s,
        release_speed_mm_s=job.release_speed_mm_s,
        max_joint_speed_rad_s=radians(job.wrist_speed_deg_s),
    )
    if job.motion_speed_limit_mm_s is not None:
        hardware["motion"]["speed_mm_s"] = job.motion_speed_limit_mm_s
    if job.wrist_acceleration_deg_s2 is not None:
        hardware["motion"]["joint_acceleration_rad_s2"] = radians(job.wrist_acceleration_deg_s2)
    hardware["motion"].setdefault("pregrasp_profiles", {})["conservative"] = job.profile.model_dump()
    task = Task(source=source, target=job.target)
    task_path, hardware_path = out / "task.yaml", out / "hardware.yaml"
    save_yaml(task_path, task.model_dump(mode="json"))
    save_yaml(hardware_path, hardware)
    cfg = load_config(task_path, hardware_path, CALIBRATION)
    cfg.verify_measured_calibration()
    if job.target.yaw_deg is None:
        raise ValueError("监督放置需要 target.yaw_deg")
    if cfg.trial.verification_mode != "manual":
        raise ValueError("此任务使用现场人工确认试提，请保持 manual")
    motion, profile = cfg.motion, job.profile
    if max(profile.observation_mm_s, profile.approach_mm_s, profile.trial_mm_s, profile.lift_mm_s,
           profile.coarse_mm_s, profile.fine_mm_s, profile.transfer_mm_s) > motion.speed_mm_s:
        raise ValueError("任务阶段速度超过现场配置的平移速度上限")
    if max(profile.approach_mm_s, profile.trial_mm_s) > motion.approach_speed_mm_s:
        raise ValueError("下降或试提速度超过现场配置上限")
    if max(profile.approach_acceleration_mm_s2, profile.lift_acceleration_mm_s2,
           profile.alignment_acceleration_mm_s2, profile.transfer_acceleration_mm_s2) > motion.acceleration_mm_s2:
        raise ValueError("任务阶段加速度超过现场配置上限")
    return cfg, task_path, hardware_path


def controller_snapshot(arm):
    return {
        "state": arm._call("get_state"),
        "report_state": (arm.report or {}).get("state"),
        "mode": arm.sdk.mode,
        "faults": list(arm._call("get_err_warn_code")),
        "queued_commands": arm._call("get_cmdnum"),
    }


def restore_standby(arm, report, *, expected_state):
    """Send a single state reset after the agreed idle and setup checks."""
    def require_recoverable(snapshot):
        if arm.report_time is None or arm.clock() - arm.report_time > .5:
            raise ArmError("ROBOT_REPORT_STALE")
        if (snapshot["state"] != expected_state or snapshot["report_state"] != expected_state
                or snapshot["mode"] != 0
                or snapshot["faults"] != [0, 0] or snapshot["queued_commands"] != 0
                or arm.sdk.axis != 7 or arm.sdk.is_simulation_robot is not False
                or list(arm.sdk.motor_enable_states[:7]) != [1] * 7):
            raise ArmError("RECOVERY_PRECONDITIONS_CHANGED", "状态、模式、故障、队列或使能反馈不符合恢复条件")

    require_recoverable(report)
    start_pose = arm.read_tcp_pose()
    start_joints = arm.read_joint_angles()
    arm.pause(.25)
    end_pose = arm.read_tcp_pose()
    end_joints = arm.read_joint_angles()
    if (np.linalg.norm(end_pose[:3, 3] - start_pose[:3, 3]) > .0001
            or rotation_error(start_pose, end_pose) > .0005
            or np.max(np.abs(end_joints - start_joints)) > .0005):
        raise ArmError("ROBOT_NOT_IDLE", "复核期间位姿发生变化")
    arm._check_configured_setup()
    current = controller_snapshot(arm)
    report.update(current)
    require_recoverable(current)
    report["set_state_0_attempted"] = True
    arm._call("set_state", 0)
    report["set_state_0_sent"] = True
    for _ in range(11):
        current = controller_snapshot(arm)
        report.update(current)
        if (current["mode"] != 0 or current["faults"] != [0, 0] or current["queued_commands"] != 0
                or current["state"] not in (0, 2, expected_state)):
            raise ArmError("RECOVERY_PRECONDITIONS_CHANGED", "恢复期间控制器状态或命令队列发生变化")
        if current["state"] == current["report_state"] == 2:
            return
        arm.pause(.1)
    raise ArmError("READY_NOT_CONFIRMED", "控制器没有报告 Ready")


def confirm_software_stop(controller_ip):
    latest = max((ROOT / "logs").glob("*-run/arm/*/result.json"), default=None)
    if latest is None:
        raise ArmError("SOFTWARE_STOP_UNVERIFIED", "找不到上一次实机运行记录，请在 Studio 核对停止原因")
    result = json.loads(latest.read_text(encoding="utf-8"))
    config = json.loads(latest.with_name("config.json").read_text(encoding="utf-8"))
    if (config.get("robot", {}).get("ip") != str(controller_ip)
            or result.get("mode") != "hardware"
            or result.get("stop_confirmed") is not True or result.get("object_gripped") is not False):
        raise ArmError("SOFTWARE_STOP_UNVERIFIED", "上次记录无法确认是未夹持时的程序停止，请在 Studio 处理")
    cause = result.get("error_code")
    known_stop = cause in {"JOB_CANCELED", "MOTION_UNAUTHORIZED"}
    events = latest.with_name("events.jsonl")
    if cause == "CAMERA_TIMEOUT" and events.is_file():
        rows = [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()]
        known_stop = any(row.get("stage") == "depth_measurement" and row.get("event") == "retry"
                         and row.get("error_code") == "CAMERA_TIMEOUT" for row in rows)
        known_stop = known_stop and not any(
            row.get("stage") in {"grasp_clearance", "grasp_approach", "close"} for row in rows
        )
    if not known_stop:
        raise ArmError("SOFTWARE_STOP_UNVERIFIED", f"上次停止原因未获验证（{cause}），请在 Studio 处理")
    if not sys.stdin.isatty():
        raise ArmError("STOP_CONFIRMATION_REQUIRED", "请在现场终端运行 ready 并确认")
    print(f"上次程序退出并确认停止（{cause}）：{latest}", flush=True)
    try:
        confirmation = input("确认现场无人、未夹持工件、急停和保护停止均已解除。只恢复 Ready 请输入 READY：")
    except EOFError as exc:
        raise ArmError("STOP_CONFIRMATION_REQUIRED", "未收到现场确认") from exc
    if confirmation.strip() != "READY":
        raise ArmError("STOP_CONFIRMATION_REQUIRED", "未收到现场确认")
    return str(latest)


def check_controller(cfg, out, *, recover_ready=False, recover_stop=False):
    """Verify that the engine can read a settled pose before opening cameras."""
    with controller_lock(cfg.robot_ip):
        arm = XArm.connect(cfg)
        try:
            report = controller_snapshot(arm)
            report.update(initial_state=report["state"], set_state_0_sent=False)
            try:
                if recover_ready and report["state"] == 5:
                    restore_standby(arm, report, expected_state=5)
                elif recover_stop and report["state"] == 4:
                    report["confirmed_software_stop_log"] = confirm_software_stop(cfg.robot_ip)
                    report.update(controller_snapshot(arm))
                    if report["state"] == 4:
                        restore_standby(arm, report, expected_state=4)
                arm.read_settled_pose()
            except ArmError as error:
                report.update(ready=False, error_code=error.code, error=str(error))
            else:
                report["ready"] = True
        finally:
            arm.disconnect()
    (out / "controller_status.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)
    if not report["ready"] and report["state"] in (4, 5):
        print("请在 xArm Studio 核对当前控制器并恢复 Ready（状态反馈 2），再运行 ./run-id1 status。", flush=True)
    return report["ready"]


def main():
    parser = argparse.ArgumentParser(description="海康粗定位、D435 精定位和 xArm 监督抓放")
    parser.add_argument("command", choices=("check", "status", "ready", "locate", "run", "view-hik", "view-d435"),
                        help="view-hik 和 view-d435 分别打开顶部和腕部相机预览")
    parser.add_argument("--task", type=Path, default=ROOT / "task-id1.yaml", help="可编辑任务 YAML")
    parser.add_argument("--recover-ready", action="store_true",
                        help="仅在现场确认安全后用于 run，允许满足条件时从状态 5 恢复 Ready 一次")
    parser.add_argument("--step-by-step", action="store_true", help="在 run 中使用逐段人工确认")
    parser.add_argument("--preview", action="store_true", help="在 run 中发布两路相机预览")
    args = parser.parse_args()
    if args.recover_ready and args.command != "run":
        parser.error("--recover-ready 仅用于 run")
    if args.step_by_step and args.command != "run":
        parser.error("--step-by-step 仅用于 run")
    if args.preview and args.command != "run":
        parser.error("--preview 仅用于 run")
    try:
        if args.command in ("view-hik", "view-d435"):
            from arm.preview import view
            return view(ROOT / "logs", args.command.removeprefix("view-"))
        out = ROOT / "logs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + args.command)
        out.mkdir(parents=True, mode=0o700)
        print(f"本次记录：{out}", flush=True)
        if args.command in ("status", "ready"):
            cfg = load_config(LOCAL / "task-tcp172.yaml", LOCAL / "hardware-tcp172.yaml", CALIBRATION)
            recover = args.command == "ready"
            return 0 if check_controller(cfg, out, recover_ready=recover, recover_stop=recover) else 1
        task_source = args.task.resolve()
        job = Job.model_validate(yaml.safe_load(task_source.read_text(encoding="utf-8")))
        if any(exposure <= 0 for exposure in job.overhead.exposures_us):
            raise ValueError("海康曝光必须为正数")
        save_yaml(out / "job.yaml", job.model_dump(mode="json"))
        # Validate the motion parameters before opening the cameras or connecting to the arm.
        cfg, task_path, hardware_path = prepare(job, job.source.manual_xy, out)
        overhead = OverheadCalibration.load(SITE, job.overhead.base_mounting_height_mm)
        locator = OverheadMarker(overhead, cfg.vision.marker_dictionary, job.marker_id, job.overhead.marker_plane_z_mm)
        if args.command == "check":
            print("离线配置检查通过。", flush=True)
            print(f"取料方式：{job.source.mode}；放料目标：{job.target.model_dump()}", flush=True)
            return 0
        if args.command == "run":
            if not (cfg.safety.arm_motion_enabled and cfg.safety.gripper_motion_enabled):
                raise ValueError("现场实机配置未授权机械臂或夹爪运动")
            if not check_controller(cfg, out, recover_ready=args.recover_ready):
                return 1
        if args.command == "locate" or job.source.mode == "hik":
            observed = locate(locator, job.overhead.camera_index, job.overhead.exposures_us, out)
            xy = np.asarray(observed["xy_mm"])
            delta = xy - job.target.xy_m * 1000
            yaw_delta = (observed["yaw_deg"] - job.target.yaw_deg + 180) % 360 - 180
            print(json.dumps({"id": job.marker_id, "overhead_xy_mm": xy.round(2).tolist(),
                "yaw_deg": round(observed["yaw_deg"],2), "xy_delta_to_target_mm": delta.round(2).tolist(),
                "yaw_delta_to_target_deg": round(yaw_delta,2), "frames": len(observed["frames"])}, ensure_ascii=False), flush=True)
            if args.command == "locate":
                return 0
            cfg, task_path, hardware_path = prepare(job, XY(x_mm=xy[0], y_mm=xy[1]), out)
        print(f"本轮取料 XY（mm）：{(cfg.task.source_xy_m * 1000).tolist()}。到观察位后才用 D435 识别并精定位。", flush=True)
        from arm.cli import main as run_arm
        engine_args = ["pick-place", "--hardware", str(hardware_path), "--task", str(task_path),
                       "--calibration", str(CALIBRATION), "--logs", str(out / "arm"),
                       "--profile", "conservative", "--supervised", "--authorize-arm", "--authorize-gripper"]
        if not args.step_by_step:
            engine_args.append("--confirm-grasp-only")
        if args.preview:
            from arm.preview import publish
            directory = out / "preview"
            engine_args.extend(["--preview-dir", str(directory)])
            with publish(directory, "hik", hik_preview_source(job.overhead.camera_index, job.overhead.exposures_us[0]),
                         interval=.2):
                return run_arm(engine_args)
        return run_arm(engine_args)
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        print(f"任务停止：{error}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
