"""Editable, supervised xArm/Hik/D435 pick-and-place task entry point."""

import argparse
from contextvars import ContextVar
from datetime import datetime, timezone
from itertools import combinations
import json
from math import radians
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np
from pydantic import Field
import yaml

from arm.config import Motion, PregraspProfile, Settings, Target, Task, Vec3, XY, load_config
from arm.geometry import ArmError, OBSERVATION_TCP_Z_M, checked_transform, rotation_error
from arm.m02 import (EMPTY_SWEEP_WEIGHT_MM_PER_RAD, max_empty_sweep_rad, pending_pickups,
                     pickup_reach_warnings, ranked_orders, require_mzi_pickup_margin, validate_order)
from arm.pick_place import PICK_VERTICAL_LEG_M, PickPlace, bound_pick_steps
from arm.problem import (HARDWARE_PROBLEM, assembly_order, fixed_markers, follows_constraints,
                         order_constraints, scene_marker_ids, spare_markers)
from arm.safety import cancellation_signal, controller_lock
from arm.transfer import kinematic_rejection
from arm.xarm import XArm, preview_mode
from arm.joint_trace import CURRENT as UNIFIED_TRACE, session_lock
from bench_handoff import check_scene, verified_routes, write_json
from overhead_locator import OverheadCalibration, OverheadMarker, capture_overhead, hik_preview_source, locate, locate_many

ROOT = Path(__file__).resolve().parent
SITE = ROOT / "config/site"
LOCAL = ROOT / "config/local"
CALIBRATION = LOCAL / "calibration-tcp172.yaml"
SESSION_HARDWARE = ContextVar("session_hardware", default=None)
SESSION_MZI_KEEP_PLACED = ContextVar("session_mzi_keep_placed", default=None)
# Explicit USB MZI right-side trio only. These are target residuals, never
# tolerances for camera repeatability, approach accuracy or scene movement.
MZI_RIGHT_LIMITS = {1: (5., 3.), 4: (10., 4.), 22: (5., 3.)}
MICHELSON_PROBLEM = ROOT.parents[1] / "configs/probe/michelson.json"


class Source(Settings):
    mode: Literal["hik", "manual"]
    manual_xy: XY


class Overhead(Settings):
    camera_index: int = Field(ge=0)
    exposures_us: tuple[float, ...] = Field(min_length=1)
    marker_plane_z_mm: float
    base_mounting_height_mm: float


class PartGrasp(Settings):
    marker_to_pinch_mm: Vec3
    open_mm: int = Field(ge=0, le=84)
    close_mm: int = Field(ge=0, le=84)
    held_mm: tuple[float, float] | None = None
    speed_mm_s: int | None = Field(None, ge=15, le=225)
    force: int | None = Field(None, ge=1, le=100)


class Job(Settings):
    marker_id: int = Field(ge=0)
    marker_dictionary: str | None = None
    marker_size_mm: float | None = Field(None, gt=0)
    source: Source
    target: Target
    grasp_yaw_adjustment_deg: float
    part_grasp: PartGrasp | None = None
    profile: PregraspProfile
    motion_speed_limit_mm_s: float | None = Field(None, gt=0)
    adaptive_observation: bool = False
    combine_observation_motion: bool = False
    combine_transfer_motion: bool = False
    clearance_transit_mm_s: float | None = Field(None, gt=0)
    release_speed_mm_s: float
    wrist_speed_deg_s: float
    wrist_acceleration_deg_s2: float | None = Field(None, gt=0)
    overhead: Overhead


def use_splitter_05(problem, tasks, reference, *, no_id04=False):
    """Derive the replacement from the verified C02 export. Leave both physical tag planes intact."""
    path = tasks / 'task-id04.json'
    job = Job.model_validate_json(path.read_text(encoding='utf-8'))
    cube = problem['markers']['4']
    spare = problem['spare_marker']
    old_z, new_z = job.overhead.marker_plane_z_mm, spare['base_z_mm']
    if (job.marker_id != 4 or cube['role'] != 'splitter' or spare['marker_id'] != 5
            or job.source.mode != 'hik' or job.marker_size_mm != 60. or job.target.model_dump() != cube['target']
            or job.part_grasp is None or job.part_grasp.marker_to_pinch_mm != (0., 0., -40.)
            or job.grasp_yaw_adjustment_deg != cube['grasp_yaw_adjustment_deg']
            or reference['4']['marker_id'] != 4 or reference['5']['marker_id'] != 5
            or reference['4']['base_z_mm'] != old_z or reference['5']['base_z_mm'] != new_z
            or not np.isfinite([old_z, new_z]).all() or min(old_z, new_z) <= 0.):
        raise ValueError('ID04/05 分光器任务、目标或顶标高度与 C02 基准不符')
    replacement = job.model_copy(update={
        'marker_id': 5, 'overhead': job.overhead.model_copy(update={'marker_plane_z_mm': new_z})})
    with (tasks / 'task-id05.json').open('x', encoding='utf-8') as output:
        output.write(replacement.model_dump_json(indent=2))
    # Only the temporary jobs are changed. The reference always stays keyed by physical ID.
    path.unlink()
    markers = dict(problem['markers'])
    markers.pop('4')
    markers['5'] = dict(cube, base_size_mm=[80, 80],
                        height_above_table_mm=new_z + job.overhead.base_mounting_height_mm)
    result = dict(problem, markers=markers, assembly_order=[5 if i == 4 else i for i in problem['assembly_order']],
                  spare_marker=dict(marker_id=4, base_z_mm=old_z, marker_size_mm=job.marker_size_mm))
    if no_id04:
        # Explicit operator selection only. A missing tag never changes the inventory.
        result['removed_marker'] = result.pop('spare_marker')
    return result


# Set only by the reviewed USB six-part entry, scoped to this batch's files.
SESSION_MZI_FAST_Z = ContextVar("session_mzi_fast_z", default=None)
SESSION_MZI_FAST_EMPTY = ContextVar("session_mzi_fast_empty", default=None)
SESSION_SIM_CONTROL = ContextVar("session_sim_control", default=None)
SESSION_MZI_CRUISE = ContextVar("session_mzi_cruise", default=False)
SESSION_MZI_SPEED_160 = ContextVar("session_mzi_speed_160", default=False)
SESSION_MZI_SPEED_100 = ContextVar("session_mzi_speed_100", default=False)
SESSION_MZI_SPEED_200 = ContextVar("session_mzi_speed_200", default=False)
SESSION_MZI_SPEED_ADAPTIVE = ContextVar("session_mzi_speed_adaptive", default=False)
SESSION_MZI_SPEED_300 = ContextVar("session_mzi_speed_300", default=False)


def _six_fast_z_selected(args):
    session = SESSION_MZI_FAST_Z.get()
    return (session is not None and SESSION_HARDWARE.get() is not None
            and args.command == 'run' and args.direct and args.batch_auto
            and args.measured_pickups and args.adaptive_m02 and not args.splitter_05
            and args.problem == session[0] and args.scene_reference is not None
            and args.scene_reference.resolve() == session[1])


def fast_z_job(job, *, mzi_six=False):
    """Change only high vertical travel, before planning or any rate fallback."""
    if job.marker_id == 2:
        # Keep the screen at its demonstrated loaded rate.
        return job
    profile = job.profile
    supported = (1, 4, 5, 21, 22) if mzi_six else (1, 4, 21, 22)
    if (job.marker_id not in supported or not job.adaptive_observation
            or job.motion_speed_limit_mm_s != 40. or job.clearance_transit_mm_s != 20.
            or profile.grasp_clearance_mm_s != 20. or profile.lift_mm_s != 20.
            or profile.retreat_mm_s != 40. or profile.lift_acceleration_mm_s2 != 30.
            or max(job.release_speed_mm_s, profile.trial_mm_s, profile.approach_mm_s) > 5.):
        raise ValueError("升降提速档与当前任务参数不匹配")
    return job.model_copy(update={
        'clearance_transit_mm_s': 30.,
        'profile': profile.model_copy(update={'grasp_clearance_mm_s': 30., 'lift_mm_s': 30.}),
    })


def scaled_profile(profile, factor):
    speeds = {name: value * factor for name, value in profile.model_dump().items()
              if name.endswith('_mm_s') and value is not None}
    return profile.model_copy(update=speeds)


def apply_validated_rate(job, factor):
    if factor == 1.:
        return job
    transit = job.clearance_transit_mm_s
    return job.model_copy(update={
        'profile': scaled_profile(job.profile, factor),
        'clearance_transit_mm_s': None if transit is None else transit * factor,
        'wrist_speed_deg_s': job.wrist_speed_deg_s * factor,
    })


def save_yaml(path, data):
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


def prepare(job, source, out):
    # The separate USB six-part entry may supply a frozen, reviewed site profile.
    profile = SESSION_HARDWARE.get()
    hardware = yaml.safe_load(profile if profile is not None else
                              (LOCAL / "hardware-tcp172.yaml").read_text(encoding="utf-8"))
    fast_empty = SESSION_MZI_FAST_EMPTY.get() is not None
    if fast_empty:
        site = Motion.model_validate(hardware['motion'])
        rate = job.profile.observation_mm_s / 40.
        if (profile is None or site.speed_mm_s is None or site.speed_mm_s < 50.
                or site.max_joint_speed_rad_s < radians(14.) or site.transfer_tcp_z_mm != 400.
                or not job.adaptive_observation or not job.combine_observation_motion
                or not job.combine_transfer_motion or job.motion_speed_limit_mm_s != 40.
                or rate not in (1., .5) or job.wrist_speed_deg_s != 10. * rate
                or job.profile.transfer_mm_s != 40. * rate or job.profile.retreat_mm_s != 40. * rate
                or job.profile.transfer_acceleration_mm_s2 != 30.):
            raise ValueError('空爪提速档与本轮任务或现场限速不匹配')
    hardware['motion']['mzi_fast_empty'] = fast_empty
    hardware['motion']['mzi_sim_control'] = SESSION_SIM_CONTROL.get() is not None
    hardware['motion']['mzi_cruise'] = hardware['motion']['mzi_sim_control'] and SESSION_MZI_CRUISE.get()
    hardware['motion']['mzi_unified'] = (UNIFIED_TRACE.get() is not None and hardware['motion']['mzi_cruise'])
    if profile is not None:
        # The 2026-12-14 ID04 failure entered J2=-116.79° before J7 jumped.
        # Keep about 2° inside the nominal -2.059 rad model bound.
        hardware['motion']['ik_j2_floor_deg'] = max(-116., hardware['motion'].get('ik_j2_floor_deg') or -116.)
        hardware['motion']['mzi_remote_review'] = job.marker_id in (4, 21, 22)
        hardware['motion']['mzi_pickup_margin'] = True
    hardware["vision"].update(marker_selection="specified_id", marker_id=job.marker_id)
    for field in ('marker_dictionary', 'marker_size_mm'):
        value = getattr(job, field)
        if value is not None:
            hardware['vision'][field] = value
    hardware["grasp"]["yaw_adjustment_deg"] = job.grasp_yaw_adjustment_deg
    if job.part_grasp is not None:
        grip = job.part_grasp
        if grip.open_mm <= grip.close_mm:
            raise ValueError("夹爪张开位置必须大于闭合位置")
        hardware["grasp"]["marker_to_pinch_mm"] = grip.marker_to_pinch_mm
        hardware["gripper"].update(open_mm=grip.open_mm, close_mm=grip.close_mm, held_mm=grip.held_mm)
        for field in ('speed_mm_s', 'force'):
            value = getattr(grip, field)
            if value is not None:
                hardware['gripper'][field] = value
    hardware["motion"].update(
        pregrasp_profile="conservative",
        adaptive_observation=job.adaptive_observation,
        combine_observation_motion=job.combine_observation_motion,
        combine_transfer_motion=job.combine_transfer_motion,
        clearance_transit_mm_s=job.clearance_transit_mm_s,
        release_speed_mm_s=job.release_speed_mm_s,
        max_joint_speed_rad_s=radians(job.wrist_speed_deg_s),
    )
    if job.motion_speed_limit_mm_s is not None:
        hardware["motion"]["speed_mm_s"] = job.motion_speed_limit_mm_s
    if job.wrist_acceleration_deg_s2 is not None:
        hardware["motion"]["joint_acceleration_rad_s2"] = radians(job.wrist_acceleration_deg_s2)
    hardware["motion"].setdefault("pregrasp_profiles", {})["conservative"] = job.profile.model_dump()
    speed_100 = SESSION_MZI_SPEED_100.get()
    speed_200 = SESSION_MZI_SPEED_200.get()
    speed_adaptive = SESSION_MZI_SPEED_ADAPTIVE.get()
    speed_300 = SESSION_MZI_SPEED_300.get()
    if speed_300 and (speed_adaptive or speed_200 or speed_100 or SESSION_MZI_SPEED_160.get()):
        raise ValueError('300/100 与其他速度档不能叠加')
    if speed_adaptive and (speed_200 or speed_100 or SESSION_MZI_SPEED_160.get()):
        raise ValueError('逐段选速与其他速度档不能叠加')
    if SESSION_MZI_SPEED_160.get() or speed_100 or speed_200 or speed_adaptive or speed_300:
        if speed_200 and (speed_100 or SESSION_MZI_SPEED_160.get()):
            raise ValueError('200/80 与其他高位速度档不能叠加')
        if speed_100 and SESSION_MZI_SPEED_160.get():
            raise ValueError('100/50 与 160/45 不能叠加')
        if profile is None or not hardware['motion']['mzi_unified'] or job.marker_id not in (1,2,4,5,21,22):
            raise ValueError('高位提速需要已确认的六件统一档')
        from arm.joint_trace import CURRENT
        native = getattr(CURRENT.get(),'native',False) is True
        if (speed_200 or speed_adaptive or speed_300) and (not native or getattr(CURRENT.get(), 'native_scope', None) != 'six'):
            raise ValueError('300/100 仅供原生六件入口使用' if speed_300 else '200/80 仅供原生六件入口使用')
        hardware['motion'] = Motion.model_validate(hardware['motion']).high_speed_profile(
            native=native, speed_100=speed_100, speed_200=speed_200, speed_adaptive=speed_adaptive,
            speed_300=speed_300).model_dump()
    task = Task(source=source, target=job.target)
    task_path, hardware_path = out / "task.yaml", out / "hardware.yaml"
    save_yaml(task_path, task.model_dump(mode="json"))
    save_yaml(hardware_path, hardware)
    cfg = load_config(task_path, hardware_path, CALIBRATION)
    cfg.verify_measured_calibration()
    if (cfg.gripper.verified_max_force is not None and cfg.gripper.force is not None
            and cfg.gripper.force > cfg.gripper.verified_max_force):
        raise ValueError('任务夹持力超过现场验证上限')
    if job.target.yaw_deg is None:
        raise ValueError("监督放置需要 target.yaw_deg")
    if cfg.trial.verification_mode != "manual":
        raise ValueError("此任务使用现场人工确认试提，请保持 manual")
    motion, profile = cfg.motion, job.profile
    if max(profile.observation_mm_s, profile.approach_mm_s, profile.trial_mm_s, profile.lift_mm_s,
           profile.coarse_mm_s, profile.fine_mm_s, profile.transfer_mm_s, profile.retreat_mm_s or 0.) > motion.speed_mm_s:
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
    with (session_lock(cfg.robot_ip) if UNIFIED_TRACE.get() else controller_lock(cfg.robot_ip)):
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
                arm._idle(ready=True)
                arm.read_settled_pose()
                report["controller_ready"] = True
                report["setup"] = arm.read_controller_setup()
                arm._check_configured_setup()
            except ArmError as error:
                report.setdefault("controller_ready", False)
                report.update(ready=False, error_code=error.code, error=str(error))
            else:
                report["ready"] = True
        finally:
            arm.disconnect()
    (out / "controller_status.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)
    if not report["ready"] and report["state"] == 5 and not recover_ready:
        print("状态 5 MODE_CHANGED。请核实配置变更、机械臂静止、夹爪空载且现场安全。"
              "可在 hardware/id1_pick_place 目录执行 ./run-id1 ready，随后 ./run-id1 status 复核。", flush=True)
    elif not report["ready"] and report["state"] in (4, 5):
        print("请在 xArm Studio 核对当前控制器并恢复 Ready（状态反馈 2），再运行 ./run-id1 status。", flush=True)
    return report["ready"]


def log_directory(command):
    out = ROOT / "logs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + command)
    out.mkdir(parents=True, mode=0o700)
    print(f"本次记录：{out}", flush=True)
    return out


def plan_michelson(*options, problem=MICHELSON_PROBLEM):
    from bench_profiles import export
    direct_targets = json.loads(problem.read_text(encoding="utf-8")).get("schema_version") == HARDWARE_PROBLEM
    if not direct_targets:
        packaged = export(problem, options)
        if packaged is not None:
            return packaged
    repo = ROOT.parents[1]
    python = (sys.executable if direct_targets
              else os.environ.get("ROBOT_ARM_SIM_PYTHON") or str(repo / ".venv/bin/python"))
    planner = [python, "-m", "scripts.plan_michelson_hardware", "--problem", str(problem.resolve()), *options]
    env = {name: value for name, value in os.environ.items() if name != "PYTHONPATH"}
    result = subprocess.run(planner, cwd=repo, env=env, capture_output=True, text=True)
    if result.returncode:
        raise ValueError(result.stderr.strip().splitlines()[-1] if result.stderr.strip() else "实验布局生成失败")
    return result.stdout


def mark_michelson(image_path, problem):
    import cv2
    from layout_overlay import render_layout

    report = json.loads(plan_michelson(problem=problem))
    direct_targets = report.get("frame") == "xarm_base"
    if direct_targets and any("target" not in row for row in report["components"].values()):
        raise ValueError("请先填写全部基座坐标目标位姿")
    camera = json.loads(problem.read_text(encoding="utf-8"))["overhead"]
    calibration = OverheadCalibration.load(SITE, camera["base_mounting_height_mm"])
    if image_path is None:
        images = capture_overhead(camera["camera_index"], camera["exposures_us"][:1])
        try:
            image, _, _ = next(images)
        except StopIteration as error:
            raise ValueError("顶部海康没有返回图像") from error
        finally:
            images.close()
    else:
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"无法读取海康图像 {image_path}")
    out = log_directory("layout")
    annotated = render_layout(image, calibration, report, -camera["base_mounting_height_mm"])
    path = out / ("hardware-targets.png" if direct_targets else "michelson-targets.png")
    if not cv2.imwrite(str(path), annotated):
        raise OSError(f"无法保存目标图 {path}")
    (out / "layout.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(path, flush=True)
    return 0


def isolated_snapshot(problem_path, out=None, *, splitter_05=False, no_id04=False):
    """Keep the Hik USB event thread out of the long-running controller process."""
    if out is None:
        out = ROOT / 'logs' / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-snapshot")
    if out.exists():
        raise ValueError('海康采图必须使用新目录')
    child = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), 'locate',
                            '--problem', str(problem_path), '--snapshot-dir', str(out),
                            *(['--splitter-05'] if splitter_05 else []),
                            *(['--no-id04'] if no_id04 else [])],
                           timeout=45, stdout=subprocess.PIPE, text=True)
    # Propagate a normal localization rejection once. A nonzero process
    # exit can never authorize use of an already-written overhead.json.
    output = child.stdout if isinstance(child.stdout, str) else ''
    if child.returncode == 1:
        record = out / 'capture-error.json'
        if record.is_file():
            detail = json.loads(record.read_text(encoding='utf-8'))['error']
            raise RuntimeError(f'{detail}。诊断记录 {record}')
        if '任务停止：' in output:
            raise RuntimeError(output.rsplit('任务停止：', 1)[1].strip())
    if output:
        print(output, end='', flush=True)
    if child.returncode:
        raise RuntimeError(f'海康采图进程异常结束，退出码 {child.returncode}')
    path = out / 'overhead.json'
    return {int(k): dict(v, initial_snapshot=str(path)) for k, v in json.loads(path.read_text()).items()}


def capture_initial_positions(jobs, *, problem=None, out=None):
    first = jobs[0].overhead
    if any((job.overhead.camera_index, job.overhead.exposures_us, job.overhead.base_mounting_height_mm)
           != (first.camera_index, first.exposures_us, first.base_mounting_height_mm) for job in jobs):
        raise ValueError("同一轮装配任务必须使用同一套海康采图参数")
    hardware = yaml.safe_load((LOCAL / "hardware-tcp172.yaml").read_text(encoding="utf-8"))
    default_dictionary = hardware["vision"]["marker_dictionary"]
    calibration = OverheadCalibration.load(SITE, first.base_mounting_height_mm)
    locators = tuple(OverheadMarker(calibration, job.marker_dictionary or default_dictionary,
                                   job.marker_id, job.overhead.marker_plane_z_mm, marker_size_mm=job.marker_size_mm)
                     for job in jobs)
    fixed = fixed_markers(problem) if problem else []
    spare = spare_markers(problem) if problem else []
    stationary = [*fixed, *spare]
    locators += tuple(OverheadMarker(calibration, jobs[0].marker_dictionary or default_dictionary,
                                    spec["marker_id"], spec["base_z_mm"], marker_size_mm=spec.get("marker_size_mm"))
                      for spec in stationary)
    if out is None:
        out = log_directory("snapshot")
    else:
        out.mkdir(parents=True, mode=0o700)
        print(f"本次记录：{out}", flush=True)
    options = {}
    if problem and 'removed_marker' in problem:
        absent = problem['removed_marker']
        options['excluded'] = (OverheadMarker(calibration, jobs[0].marker_dictionary or default_dictionary,
                                              absent['marker_id'], absent['base_z_mm'],
                                              marker_size_mm=absent['marker_size_mm']),)
    observations = locate_many(locators, first.camera_index, first.exposures_us, out, **options)
    if problem and "workflow" in problem:
        try:
            check_exposure_consistency(observations, problem["workflow"])
        except ValueError as error:
            write_json(out / 'capture-error.json', dict(error=str(error), stage='exposure_consistency',
                                                        measurements='overhead.json', preview='overhead.jpg'))
            raise
    for marker_id, row in observations.items():
        repaired = [f for f in row['frames'] if 'excluded_corner' in f]
        if repaired:
            print(f"海康 ID {marker_id:02d} 的 {len(repaired)} 帧按三个稳定角定位，"
                  f"原角点及修正记录见 {out / 'overhead.json'}", flush=True)
    for spec in stationary:
        marker_id = spec["marker_id"]
        if marker_id not in observations:
            if marker_id == 4 and problem.get("spare_marker") is spec:
                raise ValueError('顶部海康未识别到 ID 04。若已移出工作区，可用 --no-id04 启动五标模式')
            raise ValueError(f"顶部海康未识别到 ID {marker_id:02d}")
    if fixed:
        check_scene({"workflow": problem["workflow"], "assembly_order": [spec["marker_id"] for spec in fixed]},
                    {str(spec["marker_id"]): spec for spec in fixed}, observations)
    for observed in observations.values():
        observed["initial_snapshot"] = str(out / "overhead.json")
    return observations


def check_exposure_consistency(observations, workflow):
    """A median must not combine different tags seen at different exposures."""
    for marker_id, row in observations.items():
        for a, b in combinations(row["frames"], 2):
            distance = np.linalg.norm(np.subtract(a["xy_mm"], b["xy_mm"]))
            turn = abs((a["yaw_deg"] - b["yaw_deg"] + 180.) % 360. - 180.)
            if not (distance <= workflow["scene_match_xy_mm"] and turn <= workflow["scene_match_yaw_deg"]):
                if a['exposure_us'] is None or b['exposure_us'] is None:
                    message = f"网络帧 {a['frame_id']} 和 {b['frame_id']} 定位不一致，相差 "
                else:
                    message = (f"多曝光定位不一致，{a['exposure_us']:g} 和 "
                               f"{b['exposure_us']:g} µs 相差 ")
                raise ValueError(f"海康 ID {marker_id:02d} {message}"
                                 f"{distance:.2f} mm、{turn:.2f}°，请检查同号标签和遮挡")


def print_observation(job, observed):
    xy = np.asarray(observed["xy_mm"])
    delta = xy - job.target.xy_m * 1000
    yaw_delta = (observed["yaw_deg"] - job.target.yaw_deg + 180) % 360 - 180
    print(json.dumps({"id": job.marker_id, "overhead_xy_mm": xy.round(2).tolist(),
        "yaw_deg": round(observed["yaw_deg"], 2), "xy_delta_to_target_mm": delta.round(2).tolist(),
        "yaw_delta_to_target_deg": round(yaw_delta, 2), "frames": len(observed["frames"])}, ensure_ascii=False), flush=True)
    return XY(x_mm=xy[0], y_mm=xy[1])


def validate_route(cfg, tool, route):
    if (cfg.calibration.calibration_id != tool["calibration_id"]
            or not np.allclose(cfg.tcp_from_camera, tool["T_tcp_from_camera"], atol=1e-8, rtol=0)
            or not np.allclose(cfg.robot.tcp_offset_mm_deg, [0., 0., tool["tcp_offset_mm"], 0., 0., 0.])
            or cfg.gripper.tcp_to_pinch_mm != 0. or cfg.placement.offset_m != 0.
            or cfg.motion.retreat_clearance_mm != tool["retreat_clearance_mm"]):
        raise ValueError("当前实机工具、手眼或放置配置与 Isaac 模型不一致")
    for name, height in (("observation_tcp_m", OBSERVATION_TCP_Z_M),
                         ("lift_tcp_m", cfg.motion.transfer_height_m),
                         ("transfer_tcp_m", cfg.motion.transfer_height_m)):
        tcp = checked_transform(route[name])
        if (height is None or abs(tcp[2, 3] - height) > .0001
                or not np.allclose(tcp[:3, 2], [0., 0., -1.], atol=1e-5, rtol=0)):
            raise ValueError(f"Isaac {name} 与实机净空高度或工具方向不一致")


def preplan_batch(jobs, observations, *, recover_ready=False, speed_scale=1., routes=None, tool=None,
                  measured=False, m02_scene=None, per_item=False, direct=False, first_id05=False):
    if type(direct) is not bool or (direct and not per_item) or (first_id05 and not direct):
        raise ArmError('INVALID_BATCH_PREVIEW')
    if per_item and (m02_scene is None or not measured or recover_ready or routes is not None):
        raise ArmError('INVALID_BATCH_PREVIEW')
    batch_mode = 'direct' if direct else 'per_item' if per_item else 'full_preview'
    out = log_directory('batch-plan')
    configs = []
    for job in jobs:
        job_dir = out / f'id{job.marker_id:02d}'
        job_dir.mkdir()
        x, y = observations[job.marker_id]['xy_mm']
        config = prepare(job, XY(x_mm=x, y_mm=y), job_dir)[0]
        if routes is not None:
            validate_route(config, tool, routes[job.marker_id])
        configs.append(config)
    cfg = configs[0]
    if recover_ready and not check_controller(cfg, out, recover_ready=True):
        raise ArmError('ROBOT_STATE_UNSAFE')
    warning_phase = 'connection'
    try:
        with cancellation_signal() as canceled, (session_lock(cfg.robot_ip) if UNIFIED_TRACE.get() else controller_lock(cfg.robot_ip)):
            arm = XArm.connect(cfg)
            try:
                arm.supervised = True
                arm.chain_canceled = canceled
                # Remote static lookups use the initial joints, not the virtual
                # chain. Keep seeded IK/FK and all live TCP checks.
                arm.diagnose_remote_tcp = not measured
                def record_preview(event):
                    if event.get('event') == 'controller_preview_checked' and 'step_count' in event:
                        completed = event['step_index'] + 1
                        if completed % 10 == 0 or (completed % 5 == 0 and event['check_seconds'] >= 2.):
                            print(f"控制器预检 {completed}/{event['step_count']}，{event['stage']} "
                                  f"用时 {event['check_seconds']:.2f} 秒。", flush=True)
                    if event.get('event') in ('controller_preview_started', 'controller_preview_failed',
                                              'controller_preview_finished', 'direct_batch_started', 'direct_batch_planned',
                                              'controller_preview_checked', 'batch_preview_replan',
                                              'controller_preview_entry_recheck', 'ik_branch_change', 'ik_seed_refinement',
                                              'ik_reference_retry', 'ik_redundant_solution', 'ik_sample_rejected',
                                              'ik_j2_margin', 'static_veto_ik_diagnostic'):
                        with (out / 'controller-preview.jsonl').open('a', encoding='utf-8') as log:
                            log.write(json.dumps(event, allow_nan=False) + '\n')
                arm.emit = record_preview
                warning_phase = 'initial_status'
                arm._idle(ready=True)
                warning_phase = 'stationary_checks'
                arm._check_configured_setup()
                start, _ = arm.read_settled_pose()
                gripper = arm.gripper_status()
                if gripper['state'] != 'stopped' or gripper['fault']:
                    raise ArmError('GRIPPER_NOT_RELEASED', f"state={gripper['state']}, fault={gripper['fault']}")
                warning_phase = 'batch_planning'
                if m02_scene is not None:
                    report, selections = plan_m02_orders(arm, start, configs, observations, canceled,
                                                          speed_scale, *m02_scene, per_item=per_item, direct=direct,
                                                          first_id05=first_id05)
                else:
                    report, selections = check_batch_routes(arm, start, configs, observations, canceled,
                                                            speed_scale=speed_scale, routes=routes)
            finally:
                arm.disconnect()
    except ArmError as error:
        failure = {'status': 'failed', 'batch_mode': batch_mode, 'error_code': error.code, 'error': str(error)}
        # A missing last_query only describes one polling interval. Record
        # the call site that actually observed W14, without retrying or clearing.
        if getattr(error, 'controller_faults', None) in ([0, 14], (0, 14)):
            note = {
                'connection': '批次规划连接期间读到 W14。',
                'initial_status': '批次连接后首次读取状态即有 W14，本轮尚未开始路线规划。',
                'stationary_checks': '首次状态检查通过，随后在静止或工具检查期间读到 W14。',
                'batch_planning': '首次状态检查通过，随后在批次规划期间读到 W14。',
            }[warning_phase]
            error.args = (f'{error}。{note}请保留 Studio 告警记录并核对原因，勿反复启动。',)
            failure.update(error=str(error), warning_phase=warning_phase, controller_faults=[0, 14],
                           observed_at_utc=datetime.now(timezone.utc).isoformat(),
                           sim_control=bool(getattr(getattr(cfg, 'motion', None), 'mzi_sim_control', False)))
        if hasattr(error, 'preview_failure'):
            failure['preview_failure'] = error.preview_failure
        (out / 'plan.json').write_text(json.dumps(failure, ensure_ascii=False) + '\n', encoding='utf-8')
        raise
    report['batch_mode'] = batch_mode
    timing = report.get('sim_control')
    if isinstance(timing,dict) and 'native_count' in timing:
        print(f"方案 A 预计 {timing['native_count']} 条完整运动指令，实测对准和绕行可能改变条数。",flush=True)
    if isinstance(timing,dict) and 'independent_ramps_s' in timing:
        print(f"连续参考 {timing['total_reference_s']:.1f} s，按 {timing['joint_commands']} 条指令逐点加减速估算"
              f" {timing['independent_ramps_s']:.1f} s。未计降速重试、试算、相机与夹爪。", flush=True)
    (out / 'plan.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    warnings = sum(row["static_tcp_limits"] for row in report["segments"])
    if warnings:
        print(f"后续路径有 {warnings} 个采样从初始姿态静态查询报限位。实机逐段重检，限位即停。", flush=True)
    if direct:
        print(f"整轮 {len(report['segments'])} 段运动学和首件起始 {report['entry_tcp_steps']} 段 TCP 限位检查通过。"
              f"直接模式未发送 check-only。{out / 'plan.json'}", flush=True)
    elif per_item:
        print(f"本轮首条路径控制器预检用时 "
              f"{sum(s['check_seconds'] for s in report['segments'][:report['controller_steps']]):.1f} 秒。", flush=True)
        print(f"整轮 {len(report['segments'])} 段运动学通过，控制器已检查起始路径 "
              f"{report['controller_steps']} 段。后续按件实测规划。{out / 'plan.json'}", flush=True)
    else:
        print(f'整轮路线已通过控制器预检。{out / "plan.json"}', flush=True)
    return selections


def _planning_only(arm):
    return (arm.authorize is None and arm.gripper_authorize is None
            and arm.supervised and not arm.diagnose_remote_tcp and arm.chain_canceled is not None
            and not (arm.initialized or arm.activated or arm.gripper_activated or arm.carrying))


def plan_m02_orders(arm, start, configs, observations, canceled, speed_scale, problem, scene, *,
                    per_item=False, direct=False, first_id05=False):
    """Choose one path policy before START, including for measured execution."""
    args = arm, start, configs, observations, canceled, speed_scale, problem, scene
    if (direct and not per_item) or (first_id05 and not direct):
        raise ArmError('INVALID_BATCH_PREVIEW')
    if per_item:
        if not _planning_only(arm):
            raise ArmError('INVALID_BATCH_PREVIEW')
        # A short observation is not a latency probe for the later descent.
        # On ID21 a 2.9665 s entry left a 209 mm descent unsplit and the
        # following approach returned 255. Bound long legs from the outset.
        arm.continuous_paths = True
        print(f'整批规划，下降和抬升每 {1000 * PICK_VERTICAL_LEG_M:g} mm 内设检查点。'
              '普通直线连续执行，大幅转动时可能在中途停稳一次。', flush=True)
        seed = arm.read_joint_angles()
        report, selections = _search_orders(*args, per_item=True, short_legs=True, direct=direct,
                                            first_id05=first_id05)
        arm._check_start(start, seed)
        report['continuous_paths'] = True
        return report, selections

    # The standalone full preview can still compare the original route
    # against a different, bounded route on a read-only connection.
    watch = _planning_only(arm)
    if watch:
        seed = arm.read_joint_angles()
    try:
        return _search_orders(*args, watch_latency=watch)
    except ArmError as error:
        if not watch or not _planning_only(arm):
            raise
        failed_prefix = getattr(error, 'failed_batch_prefix', None)
        if error.code == 'BATCH_PREVIEW_SLOW':
            reason = str(error)
        elif failed_prefix:
            record = error.preview_failure
            reason = f"{record['segment']} 预检 {record['check_seconds']:.4f} 秒后返回 255"
        else:
            raise
        if canceled():
            raise ArmError('JOB_CANCELED') from error
        arm._check_start(start, seed)
        grip = arm.gripper_status()
        gripper = configs[0].gripper
        if (grip['state'] != 'stopped' or grip['fault']
                or grip['position_mm'] < gripper.open_mm - gripper.tolerance_mm):
            raise ArmError('BATCH_REPLAN_UNSAFE', '无法确认夹爪已停止且张开，已取消重新规划') from error
        arm._check_start(start, seed)
        print(f'{reason}。切换短分段，从实测起点重新规划。', flush=True)
        arm._event('batch_preview_replan', reason=reason, short_legs=True)
    report, selections = _search_orders(*args, short_legs=True, failed_prefix=failed_prefix)
    arm._check_start(start, seed)
    report['replan_reason'] = reason
    return report, selections


def _search_orders(arm, start, configs, observations, canceled, speed_scale, problem, scene,
                   *, watch_latency=False, short_legs=False, failed_prefix=None, per_item=False, direct=False,
                   first_id05=False):
    by_id = {cfg.vision.marker_id: cfg for cfg in configs}
    if first_id05 and not (direct and per_item and 5 in by_id
                           and problem.get('removed_marker', {}).get('marker_id') == 4):
        raise ArmError('INVALID_BATCH_PREVIEW', '从 ID05 开始需要五标直接模式，且 ID05 必须在待搬运清单中')
    unified_flags = [getattr(getattr(c,'motion',None),'mzi_unified',False) is True for c in configs]
    if any(unified_flags) and not all(unified_flags):
        raise ArmError('UNIFIED_CONFIG_MISMATCH')
    returning = all(unified_flags)
    route = {'photo_return':True} if returning else {}
    candidates = ranked_orders(problem, scene, start, pending=list(by_id), **route)
    if first_id05:
        candidates = [row for row in candidates if row[1][0] == 5]
        if not candidates:
            raise ArmError('BATCH_NO_VALID_ROUTE', '当前台面没有可从 ID05 开始的顺序，请核对目标区占位')
    # A short chord can still sweep across the base. Keep every feasible order,
    # preserve its actual travel estimate and let the normal preview decide.
    sweeps = {}
    if len(candidates) > 1:
        sweeps = {order: max_empty_sweep_rad(problem, scene, start, order, **route) for _, order in candidates}
        candidates.sort(key=lambda row: row[0] + EMPTY_SWEEP_WEIGHT_MM_PER_RAD * sweeps[row[1]])
    rejected = []
    rejected_prefixes = {}
    flags = [getattr(getattr(c, 'motion', None), 'mzi_sim_control', False) for c in configs]
    sim_mode = any(flags)
    if sim_mode and not (direct and per_item and short_legs and SESSION_SIM_CONTROL.get() is not None
                         and all(flags)):
        raise ArmError('INVALID_BATCH_PREVIEW', '关节试验档仅支持本次已核对的直接批次')
    for distance, order in candidates:
        if canceled():
            raise ArmError('JOB_CANCELED')
        sweep = f'，最大空爪方位差约 {np.degrees(sweeps[order]):.1f}°' if sweeps else ''
        destination = '返回拍照位' if returning else '−Y 返回'
        print(f'预检顺序 {" → ".join(f"{i:02d}" for i in order)}，估计空爪平移 {distance:.0f} mm{sweep}，含{destination}。', flush=True)
        try:
            if sim_mode:
                from arm.sim_batch import review_batch
                flows = [PickPlace(by_id[i], arm, None, lambda _: None, canceled, short_legs=True)
                         for i in order]
                report, selections = review_batch(arm, flows, observations, start, canceled, rejected_prefixes,
                                                  scene=scene, problem=problem)
            else:
                report, selections = check_batch_routes(
                    arm, start, [by_id[i] for i in order], observations, canceled,
                    speed_scale=speed_scale, park=True, rejected_prefixes=rejected_prefixes,
                    watch_latency=watch_latency, short_legs=short_legs, failed_prefix=failed_prefix,
                    per_item=per_item, direct=direct)
        except ArmError as error:
            if error.code != 'BATCH_NO_VALID_ROUTE':
                raise
            rejected.append(dict(order=order, reason=str(error)))
            print('该顺序未通过预检，继续筛选其他顺序。', flush=True)
            continue
        if list(selections) != list(order):
            raise ValueError('预检输出与候选顺序不符')
        report.update(assembly_order=order, feasible_table_orders=len(candidates),
                      estimated_empty_xy_mm=distance, rejected_orders=rejected)
        if sweeps:
            report.update(estimated_max_empty_sweep_deg=float(np.degrees(sweeps[order])),
                          empty_sweep_weight_mm_per_rad=EMPTY_SWEEP_WEIGHT_MM_PER_RAD)
        return report, selections
    scope = '从 ID05 开始的' if first_id05 else ''
    raise ArmError('BATCH_NO_VALID_ROUTE', f"{scope}全部 {len(candidates)} 种顺序未通过，{rejected[-1]['reason']}")


def _preview_entry_and_kinematics(arm, steps, count, *, direct):
    """Read-only planning only. No nominal check substitutes for a measured motion preview."""
    if not _planning_only(arm) or type(count) is not int or not 0 < count <= len(steps):
        raise ArmError('INVALID_BATCH_PREVIEW')
    if direct:
        print(f'直接模式正在检查整轮 {len(steps)} 段运动学和起始 {count} 段 TCP 限位，不发送 check-only。', flush=True)
        full = arm.plan_direct_batch(steps, entry_count=count)
    else:
        print(f'正在检查整轮 {len(steps)} 段的运动学，通过后对起始 {count} 段执行控制器预检。', flush=True)
        full = arm.preview_cartesian_chain(steps, firmware_prefix_count=count)
    if not full or len(full) != len(steps):
        raise ArmError('CONTROLLER_PREVIEW_INCOMPLETE')
    return full


def preview_candidate(arm, steps, rejected, *, watch_latency=False, failed_prefix=None, entry_count=None,
                      direct=False):
    """Skip only identical rejected IK prefixes within this order search.

    No successes or firmware responses are reused. Per-item mode checks full
    kinematics plus the initial route. Each live chain is checked separately.
    """
    if type(direct) is not bool or (direct and entry_count is None):
        raise ArmError('INVALID_BATCH_PREVIEW')
    if entry_count is not None and (watch_latency or failed_prefix or not _planning_only(arm)):
        raise ArmError('INVALID_BATCH_PREVIEW')
    keys = tuple((label, pose.tobytes(), speed, acc) for label, pose, speed, acc in steps)
    if failed_prefix and keys[:len(failed_prefix)] == failed_prefix:
        raise ArmError('BATCH_PREVIEW_UNCHANGED', '短分段无法改变预检失败的路径，已停止')
    for length, entries in rejected.items():
        previous = entries.get(keys[:length])
        if previous is not None:
            message, kind = previous
            error = ArmError('CONTROLLER_PREVIEW_REJECTED', message)
            error.cached_kinematic_cause = kind
            error.step_index = length-1
            raise error
    count = len(steps) if entry_count is None else entry_count
    try:
        if entry_count is not None:
            return _preview_entry_and_kinematics(arm, steps, count, direct=direct)
        if watch_latency:
            # Recent healthy batches stayed below 1 s. Both degraded batches
            # took over 4 s on leg one and reached the 8 s failure by leg 14.
            return arm.preview_cartesian_chain(steps, slow_after_s=3.)
        return arm.preview_cartesian_chain(steps)
    except ArmError as error:
        record = getattr(error, 'preview_failure', {})
        index = record.get('step_index')
        # Only the observed delayed check-only response is eligible for a
        # different batch. Never replay the failed virtual segment in isolation.
        if (watch_latency and error.code == 'SDK_ERROR' and getattr(error, 'vendor_method', None) == 'set_position'
                and error.vendor_code == 1 and record.get('vendor_code') == 1 and record.get('check_result') == 255
                and 7.9 <= record.get('check_seconds', 0.) <= 8.5
                and type(index) is int and 0 <= index < count and steps[index][0] == record.get('segment')
                and record.get('only_check_type') == preview_mode(index, count)):
            error.failed_batch_prefix = keys[:index+1]
        kind = kinematic_rejection(error)
        index = getattr(error, 'step_index', None)
        if kind and type(index) is int and 0 <= index < len(steps):
            length = index + 1
            rejected.setdefault(length, {})[keys[:length]] = str(error), kind
        raise


def _nominal_transfer_alternatives(flow, cycle):
    """Replace only the carried transfer. The live planner will remeasure and solve anew."""
    if not flow.config.motion.combine_transfer_motion:
        return
    indices = [i for i, step in enumerate(cycle) if step[0] == 'transfer']
    if not indices:
        return
    first, stop = indices[0], indices[-1] + 1
    if first == 0 or cycle[first - 1][0] != 'lift' or len(indices) != stop - first:
        raise ArmError('INVALID_BATCH_PREVIEW')
    lift = cycle[first - 1][1]
    speed, acc = cycle[first][2:]
    nominal = [step[1] for step in cycle[first:stop]]
    for style, travel in flow._transfer_options(lift, nominal[-1], nominal).items():
        if style == 'sync':
            continue
        if not travel or not np.array_equal(travel[-1], nominal[-1]):
            raise ArmError('INVALID_BATCH_PREVIEW')
        alternate = [('transfer', p, speed, acc) for p in travel]
        yield style, [*cycle[:first], *alternate, *cycle[stop:]]


def mzi_staged_entry(direct):
    # This context exists only inside the reviewed USB six-part run.
    return direct is True and SESSION_HARDWARE.get() is not None


def _entry_midpoint(arm, flow, path, style, error):
    """Rebuild the first empty approach only. A nominal suffix is never sent."""
    if (not flow._needs_coarse_pickup_check() or not flow.can_stage_view(path, style, error)
            or not hasattr(error, 'view_seed') or not hasattr(error, 'view_sample')):
        return None
    arm._require_batch_planner()
    grip = arm.gripper_status()
    if (grip['state'] != 'stopped' or grip['fault'] or not
            abs(grip['position_mm'] - flow.config.gripper.open_mm) <= flow.config.gripper.tolerance_mm):
        raise ArmError('GRIPPER_NOT_RELEASED')
    outcome = arm._diagnose_view_veto(error.view_sample, error.view_seed, error.step_index, error.failed_sample)
    if outcome != 'continuous':
        return None
    prefix, tail = flow.empty_view_legs(path[0], path[-1])
    return [*prefix, *tail], len(prefix) - 1


def check_batch_routes(arm, start, configs, observations, canceled, *, speed_scale=1., routes=None, park=False,
                       rejected_prefixes=None, watch_latency=False, short_legs=False, failed_prefix=None,
                       per_item=False, direct=False):
    if direct and not (per_item and park and short_legs and routes is None):
        raise ArmError('INVALID_BATCH_PREVIEW')
    flows = [PickPlace(cfg, arm, None, lambda _: None, canceled, short_legs=short_legs,
                      planned_route=routes[cfg.vision.marker_id] if routes is not None else None)
             for cfg in configs]
    choices = dict.fromkeys(observations, 0)
    rate_indices = dict.fromkeys(observations, 0)
    rate_scales = [1., *(rate / speed_scale for rate in (2., 1.) if rate < speed_scale)]
    checked_first_paths = set()
    staged_entries = {}
    observation_options = {}
    adaptive_transfer = per_item and short_legs and routes is None
    alternatives, selected_transfers = {}, {}
    if rejected_prefixes is None:
        rejected_prefixes = {}
    last_error = None
    while not canceled():
        pose = start
        steps, owners, rows, selections = [], [], [], {}
        for flow in flows:
            marker_id = flow.config.vision.marker_id
            info = observations[marker_id]
            xyz = np.asarray([*info['xy_mm'], info['base_z_mm']]) / 1000.
            # Alternatives share the same photo. Rebuild the camera detours
            # only when a different predecessor changes the starting pose.
            key = marker_id, pose.tobytes()
            if key not in observation_options:
                observation_options[key] = tuple(zip(*flow._observation_options(pose, xyz[:2])))
            options, styles = observation_options[key]
            grasp_options = 2 if flow.config.grasp.symmetric_180 else 1
            path_index, flip = divmod(choices[marker_id], grasp_options)
            # Per-item preview checks the first segment from measured joints
            # in the same sampled IK/FK pass as the rest of the nominal route.
            if flow is flows[0] and not per_item:
                while path_index < len(options) and path_index not in checked_first_paths:
                    if canceled():
                        raise ArmError('JOB_CANCELED')
                    try:
                        path = options[path_index]
                        # The full observation and pregrasp follow in the batch
                        # chain. Only the first leg starts at these actual joints.
                        chained = (arm.supervised and arm.chain_canceled is not None and
                                   not arm.diagnose_remote_tcp and len(path) > 1)
                        checks = ([(False, path[:2])] if chained else flow._observation_checks(
                            path, xyz[:2], check_pickup=flow._needs_coarse_pickup_check()))
                        for pickup, waypoints in checks:
                            arm.check_path(waypoints)
                    except ArmError as error:
                        if (error.code not in {'TCP_LIMIT', 'JOINT_LIMIT', 'IK_BRANCH_CHANGE'}
                                and not flow._observation_ik_rejected(error)):
                            raise
                        arm._idle(ready=True)
                        stage = 'coarse pickup' if pickup else 'observation'
                        last_error = ArmError('LIVE_PATH_REJECTED', f'ID {marker_id:02d} {stage}: {error}')
                        path_index += 1
                        flip = 0
                        choices[marker_id] = path_index * grasp_options
                    else:
                        checked_first_paths.add(path_index)
            if path_index >= len(options):
                raise ArmError('BATCH_NO_VALID_ROUTE', f'ID {marker_id:02d}; {last_error}') from last_error
            observation_path = options[path_index]
            if flow is flows[0]:
                entry_index = path_index
                entry_style = styles[path_index]
                entry_path, midpoint_count = staged_entries.get(entry_index, (observation_path, None))
                observation_path = entry_path
            yaw, flipped, cycle = flow.nominal_cycle(pose, xyz, radians(info['yaw_deg']),
                                                     observation_path=observation_path, alternate_grasp=bool(flip))
            if marker_id in selected_transfers:
                _, cycle = selected_transfers[marker_id]
            elif adaptive_transfer:
                # Lazy: a successful nominal plan creates no additional route or SDK checks.
                alternatives[marker_id] = _nominal_transfer_alternatives(flow, cycle)
            rate_scale = rate_scales[rate_indices[marker_id]]
            cycle = [(label, tcp, speed if label == 'release_height' else speed * rate_scale, acc)
                     for label, tcp, speed, acc in cycle]
            # The exported job scales the entry caps together with nominal rates.
            # Use the same profile for the split points and for the final park.
            motion = flow.config.motion
            if park and rate_scale != 1.:
                key = motion.pregrasp_profile
                profiles = motion.pregrasp_profiles
                updated = profiles.model_copy(update={key: scaled_profile(getattr(profiles, key), rate_scale)})
                motion = motion.model_copy(update={'pregrasp_profiles': updated})
            cycle = bound_pick_steps(pose, cycle, motion, measured_entry=park)
            if direct:
                arm.check_direct_rates(cycle, motion)
            owners.extend([marker_id] * len(cycle))
            steps.extend((f'ID {marker_id:02d} {label}', tcp, speed, acc) for label, tcp, speed, acc in cycle)
            rows.append({'marker_id': marker_id, 'source_xyz_mm': (xyz * 1000.).tolist(),
                         'source_yaw_deg': info['yaw_deg'], 'route_choice': choices[marker_id],
                         'observation_style': styles[path_index],
                         'grasp_flipped': flipped, 'speed_scale': speed_scale * rate_scale,
                         'steps': [{'stage': label, 'tcp_m': tcp.tolist(), 'speed_mm_s': 1000. * speed}
                                   for label, tcp, speed, _ in cycle]})
            if motion.mzi_fast_empty:
                rows[-1]['empty_j7_deg_s'] = round(float(np.degrees(motion.empty_j7_rad_s)) * rate_scale, 6)
            if marker_id in selected_transfers:
                rows[-1]['nominal_transfer_style'] = selected_transfers[marker_id][0]
            selections[marker_id] = (yaw, flipped, rate_scale)
            if park:
                selections[marker_id] += (styles[path_index],)
                if short_legs:
                    selections[marker_id] += (True,)
            pose = cycle[-1][1]
        if park:
            parking = [(name, tcp, speed * rate_scale, acc)
                       for name, tcp, speed, acc in flows[-1].park_steps(pose)]
            parking = bound_pick_steps(pose, parking, motion, measured_entry=True)
            if direct:
                arm.check_direct_rates(parking, motion)
            steps.extend(parking)
            # The last grasp determines the retreat posture and the return path.
            owners.extend([marker_id] * len(parking))
        count = len(steps)
        if per_item:
            # Include every corner and turn of the first observation path.
            # At an already reached camera pose, check the first nominal leg.
            first = f'ID {configs[0].vision.marker_id:02d} observation'
            count = max(1, next((i for i, step in enumerate(steps) if step[0] != first), len(steps)))
            if midpoint_count is not None:
                if (not mzi_staged_entry(direct) or not 0 < midpoint_count < count
                        or len(entry_path) != count + 1 or any(
                            not np.array_equal(steps[i][1], p) for i, p in enumerate(entry_path[1:]))):
                    raise ArmError('INVALID_BATCH_PREVIEW')
                count = midpoint_count
        try:
            diagnostics = preview_candidate(arm, steps, rejected_prefixes,
                                            watch_latency=watch_latency, failed_prefix=failed_prefix,
                                            entry_count=count if per_item else None, direct=direct)
        except ArmError as error:
            index = getattr(error, 'step_index', None)
            sampled_limit = (per_item and error.code == 'TCP_LIMIT'
                             and type(index) is int and 0 <= index < (count if direct else 1)
                             and getattr(error, 'failed_sample', 0) > 0)
            if error.code != 'CONTROLLER_PREVIEW_REJECTED' and not sampled_limit:
                raise
            if type(index) is not int or not 0 <= index < len(steps):
                raise
            last_error = error
            arm._idle(ready=True)
            marker_id = owners[index]
            failed_stage = steps[index][0].rsplit(' ', 1)[-1]
            if (sampled_limit and mzi_staged_entry(direct) and midpoint_count is None
                    and failed_stage == 'observation' and marker_id == configs[0].vision.marker_id):
                staged = _entry_midpoint(arm, flows[0], entry_path, entry_style, error)
                if staged is not None:
                    staged_entries[entry_index] = staged
                    selected_transfers.clear()
                    # Replan every sample, including the entire suffix, from measured joints.
                    continue
            if adaptive_transfer and failed_stage == 'transfer':
                if kinematic_rejection(error):
                    alternate = next(alternatives[marker_id], None)
                    if alternate is not None:
                        selected_transfers[marker_id] = alternate
                        continue
                elif getattr(error, 'check_result', None) not in (21, 24):
                    raise
            # Any new grasp or observation can change the starting posture of
            # this and all later parts. Never reuse a route for that old pose.
            for changed in dict.fromkeys(owners[index:]):
                selected_transfers.pop(changed, None)
            # Changing the grasp flip cannot repair an identical camera leg.
            # Retain both choices for every stage that depends on the flip.
            if (per_item and failed_stage in ('observation', 'pregrasp_transfer')
                    and getattr(error, 'check_result', None) != 24):
                failed_cfg = next(c for c in configs if c.vision.marker_id == marker_id)
                n = 2 if failed_cfg.grasp.symmetric_180 else 1
                choices[marker_id] = (choices[marker_id] // n + 1) * n
            elif (getattr(error, 'check_result', None) == 24 and rate_indices[marker_id] < len(rate_scales) - 1
                    and not steps[error.step_index][0].endswith('release_height')):
                rate_indices[marker_id] += 1
                rate = speed_scale * rate_scales[rate_indices[marker_id]]
                print(f'ID {marker_id:02d} 自动调整为 {rate:g} 倍档，正在重新预检整条路径。', flush=True)
            else:
                choices[marker_id] += 1
        else:
            if canceled():
                break
            firmware_count = 0 if direct else count
            if watch_latency or short_legs or per_item:
                if (not diagnostics or len(diagnostics) != len(steps)
                        or any(row.get('step_index') != i or row.get('stage') != steps[i][0]
                               or row.get('only_check_type') != (preview_mode(i, firmware_count)
                                                                 if i < firmware_count else None)
                               or (direct and i < count and row.get('static_tcp_queried') is not True)
                               for i, row in enumerate(diagnostics))):
                    raise ArmError('CONTROLLER_PREVIEW_INCOMPLETE')
            report = {'status': 'checked', 'scope': 'nominal Hik poses, xArm controller preview',
                      'segments': diagnostics, 'initial_tcp_m': start.tolist(), 'parts': rows,
                      'initial_snapshot': next(iter(observations.values())).get('initial_snapshot')}
            if short_legs:
                report['short_legs'] = True
            if direct:
                report.update(status='kinematics_checked', controller_steps=0, entry_tcp_steps=count,
                              scope='full nominal IK/FK, entry TCP limits, no controller check-only')
                if midpoint_count is not None:
                    point = entry_path[midpoint_count]
                    report['empty_entry_midpoint_mm'] = np.round(point[:3, 3]*1000., 3).tolist()
                    print(f"首件空爪中点 {report['empty_entry_midpoint_mm']} mm。全程运动学已核对，"
                          "后半程必须从中点实测关节再查 TCP 限位。", flush=True)
            elif per_item:
                report.update(status='entry_checked', controller_steps=count,
                              scope='full nominal IK/FK, initial controller preview, measured checks per item')
            if park:
                report['park'] = [dict(tcp_m=tcp.tolist(), speed_mm_s=speed * 1000.)
                                  for _, tcp, speed, _ in parking]
            return report, selections
    raise ArmError('JOB_CANCELED')


def scene_ids(problem):
    return set(scene_marker_ids(problem))


def check_debug_scene(problem, reference, observations):
    """Keep the overhead scene gate when no simulation routes are supplied."""
    expected = scene_ids(problem)
    if set(observations) != expected or set(reference) != {str(k) for k in expected}:
        missing = sorted(expected.difference(observations))
        detail = "，海康未识别 " + "、".join(f"ID {k:02d}" for k in missing) if missing else ""
        raise ValueError(f"复拍清单与现场基准不一致{detail}")
    exposures = sorted(problem["overhead"]["exposures_us"])
    if not exposures:
        raise ValueError("缺少曝光配置")
    for marker_id, row in observations.items():
        frames = row["frames"]
        if os.environ.get("MZI_HIK_URL"):
            if (len(frames) != len(exposures) or any(f["exposure_us"] is not None for f in frames)
                    or sorted(f["frame_id"] for f in frames) != list(range(1, len(exposures) + 1))):
                raise ValueError(f"ID {marker_id:02d} 未取得全部网络采样帧")
        elif sorted(frame["exposure_us"] for frame in frames) != exposures:
            raise ValueError(f"ID {marker_id:02d} 未取得全部曝光帧")
    return check_scene(problem, reference, observations)


def measured_pickups(baseline, observations, pending):
    """Pin selected XY/yaw to this scan. Retain known marker IDs and heights."""
    result = dict(baseline)
    for marker_id in pending:
        key = str(marker_id)
        if key not in baseline or marker_id not in observations:
            raise ValueError(f'缺少 ID {marker_id:02d} 的取料基准或观测')
        row = observations[marker_id]
        result[key] = dict(baseline[key], xy_mm=list(row['xy_mm']), yaw_deg=row['yaw_deg'],
                           frames=row['frames'])
    return result


def resume_scene(problem, baseline, completed):
    """Never use a success log alone as evidence that a part is at its target."""
    order = problem["assembly_order"]
    if completed is None:
        return order, baseline
    if completed not in order[:-1]:
        raise ValueError("续跑必须指定已完成的最后一件，且仍有剩余工件")
    split = order.index(completed) + 1
    return order[split:], target_reference(problem, baseline, order[:split])


def target_reference(problem, baseline, completed):
    expected = dict(baseline)
    for marker_id in completed:
        key = str(marker_id)
        target = problem["markers"][key]["target"]
        expected[key] = dict(baseline[key], xy_mm=[target["x_mm"], target["y_mm"]],
                             yaw_deg=target["yaw_deg"])
    return expected


def mzi_keep_limits(ids):
    return MZI_RIGHT_LIMITS.copy() if set(ids) == set(MZI_RIGHT_LIMITS) else {}


def check_right_targets(problem, scan, limits):
    """Compare only retained targets with their individual limits. Never edit the scene."""
    reference = {str(i): row for i, row in scan.items()}
    check_debug_scene(problem, reference, scan)
    expected = target_reference(problem, reference, limits)
    differences = {}
    for marker, (xy, yaw) in limits.items():
        one = dict(assembly_order=[marker], workflow=dict(scene_match_xy_mm=xy, scene_match_yaw_deg=yaw))
        differences.update(check_scene(one, expected, scan))
    return differences


def validate_direct_pickup(selection):
    """Direct dispatch needs the full adaptive plan for this pickup."""
    if not isinstance(selection, tuple) or len(selection) != 5:
        raise ValueError("直接执行缺少本轮分段规划")
    yaw, flipped, rate, style, short_legs = selection
    if (short_legs is not True or not isinstance(style, str) or not style.strip()
            or type(flipped) is not bool or not np.isfinite(yaw)
            or not np.isfinite(rate) or not 0. < rate <= 1.):
        raise ValueError("直接执行需要通过预检的观察角度、路径样式、速度和短分段")


def confirm_debug_start(*, automatic=False, direct=False):
    # The first hardware initialization opens G2 before the first TCP move.
    if not sys.stdin.isatty():
        raise ArmError("MOTION_UNAUTHORIZED", "实机调试需要现场交互终端")
    action = ("复拍后将自动抓放本轮剩余工件，包括自动试提、搬运和松爪。请全程现场监督。"
              if automatic else "复拍并初始化夹爪，后续按提示逐段确认。")
    if direct and getattr(UNIFIED_TRACE.get(), 'native', False) is True:
        action = '沿用首拍执行原生 MoveJ / MoveL。首拍后若有人员进入或现场变化，回车取消。'
    elif direct and SESSION_SIM_CONTROL.get() is not None:
        if UNIFIED_TRACE.get() is not None:
            action = '沿用首拍，直接开始实机抓放。若首拍后人员进入或器件、线缆有变动，必须回车取消。'
        print('当前为实机七轴路点试验。启动前完成模型与运动学筛查。每段根据实测状态重新计算，'
              '控制器逐点试算通过再发令。若持件途中触发保护，任务会停止，请现场核对夹持和线缆。', flush=True)
    elif direct:
        print("本轮使用直接执行模式，必须启用自碰撞保护。保留实测运动学检查和试提，"
              "启动不发 check-only。执行时符合条件的远端搬运或下降静态限位可能触发整链 check-only。"
              "远端搬运复核时会分段停稳并逐段核对。"
              "控制器可能在实际运动或持件时才拒绝指令，"
              "届时任务会停止，请在现场核对夹持状态。", flush=True)
    result = "运动学和首件起始路径 TCP 限位检查通过。" if direct else "预检已通过。"
    print(result + "未运行物理仿真。确认夹爪空载、激光关闭、人员退出、线缆及全程净空，"
          "并确认可随时急停。输入 START 后" + action, flush=True)
    if sys.stdin.readline().strip() != "START":
        raise ArmError("MOTION_UNAUTHORIZED", "未确认现场条件")


def run_michelson(args):
    """Scan the selected parts together before dispatching any supervised motion."""
    problem = json.loads(args.problem.read_text(encoding='utf-8'))
    parts = args.part or assembly_order(problem)
    adaptive = getattr(args, "adaptive_m02", False)
    direct_targets = problem.get("schema_version") == HARDWARE_PROBLEM
    direct = args.direct
    if mzi_staged_entry(direct):
        args.staged_view = True
    fast_six = args.fast_z and _six_fast_z_selected(args)
    empty_session = SESSION_MZI_FAST_EMPTY.get()
    sim_session = SESSION_SIM_CONTROL.get()
    if sim_session is not None and (empty_session is not None or args.fast_z):
        raise ValueError('关节轨迹模式不能叠加提速')
    if empty_session is not None or sim_session is not None:
        path, planes, reviewed = empty_session or sim_session
        if not (SESSION_HARDWARE.get() is not None and args.command == 'run' and direct and adaptive
                and args.measured_pickups and args.batch_auto and args.smooth and args.transit_only
                and args.speed_scale == 2. and not args.splitter_05 and not args.part
                and args.problem.resolve() == path and args.scene_reference is not None
                and args.scene_reference.resolve() == planes and direct_targets and problem == reviewed
                and problem.get('camera_source') == 'usb' and set(parts) == {1, 2, 4, 5, 21, 22}
                and set(scene_marker_ids(problem)) == set(parts)
                and problem.get('registration_status') == 'confirmed'
                and problem.get('camera_crosscheck_verified') is True):
            raise ValueError('空爪提速仅适用于本次现场验收的 USB MZI 六件直接模式'
                             if empty_session else '关节轨迹模式仅适用于本次现场验收的 USB MZI 六件直接模式')
    if fast_six and (problem != SESSION_MZI_FAST_Z.get()[2] or not direct_targets
                     or problem.get('camera_source') != 'usb' or set(parts) != {1, 2, 4, 5, 21, 22}
                     or set(scene_marker_ids(problem)) != set(parts)
                     or problem.get('registration_status') != 'confirmed'
                     or problem.get('camera_crosscheck_verified') is not True):
        raise ValueError('六件升降提速只适用于本轮现场验收的 USB MZI 完整批次')
    if direct_targets and args.simulation_handoff is not None:
        raise ValueError("直接硬件目标不支持仿真交接")
    if not adaptive and args.command in ("plan", "run"):
        constraints = order_constraints(problem)
        if (constraints and args.part) or not follows_constraints(parts, constraints):
            raise ValueError("装配清单无法满足顺序约束，请使用整批自适应排序")
    splitter = 5 if args.splitter_05 else 4
    scan_options = {'splitter_05': True} if args.splitter_05 else {}
    if args.no_id04:
        scan_options['no_id04'] = True

    with TemporaryDirectory(prefix="michelson-jobs-") as temporary:
        tasks = Path(temporary) / "jobs"
        options = ["--write-tasks", str(tasks), "--speed-scale", str(args.speed_scale)]
        if args.smooth:
            options.append("--smooth")
        if args.transit_only:
            options.append("--transit-only")
        for part in args.part or ():
            options.extend(["--part", str(part)])
        plan_michelson(*options, problem=args.problem)

        if args.fast_z:
            # The checked, planned and dispatched job must be identical. Edit
            # only this batch's temporary exports, never the signed-off inputs.
            for part in parts:
                path = tasks / f'task-id{part:02d}.json'
                job = Job.model_validate_json(path.read_text(encoding='utf-8'))
                if job.marker_id != part:
                    raise ValueError('升降提速档任务与器件 ID 不匹配')
                path.write_text(fast_z_job(job, mzi_six=fast_six).model_dump_json(indent=2), encoding='utf-8')
            splitters = '04、05' if fast_six else f'{splitter:02d}'
            print(f'升降提速档。ID01、{splitters}、21、22 的净空下降、试提后抬升和上段下放请求 30 mm/s，'
                  'ID02 保持 20 mm/s。近台接近、试提和落台仍为 5 mm/s。', flush=True)

        if args.splitter_05:
            reference = json.loads(args.problem.with_name('reference.json').read_text(encoding='utf-8'))
            problem = use_splitter_05(problem, tasks, reference, no_id04=args.no_id04)
            parts = problem['assembly_order']
            inventory = 'ID04 已移走，仅检查五标' if args.no_id04 else 'ID04 原位保留'
            print(f'C02 本轮使用 ID05 分光立方体，{inventory}。ID05 按 D435 实测顶标下方 40 mm 夹取。', flush=True)
        print("在场器件清单 " + "、".join(f"{part:02d}" for part in parts), flush=True)
        jobs = [["--task", str(tasks / f"task-id{part:02d}.json")] for part in parts]
        for job in jobs:
            code = main(["check", *job])
            if code:
                return code
        if args.command == "check":
            return 0

        selected = [Job.model_validate_json(Path(path).read_text(encoding="utf-8")) for _, path in jobs]
        snapshot_options = {"out": args.snapshot_dir} if getattr(args, "snapshot_dir", None) else {}
        handoff = getattr(args, "simulation_handoff", None)
        initial, routes = verified_routes(handoff, args.problem) if handoff is not None else (None, None)
        if direct_targets or fixed_markers(problem) or spare_markers(problem) or "removed_marker" in problem:
            snapshot_options["problem"] = problem
        trace = UNIFIED_TRACE.get()
        if trace is not None:
            from mzi_photo import move_to_photo, snapshot, before_pick
            if (not sim_session or not SESSION_MZI_CRUISE.get() or args.preview
                    or args.command!='run' or args.recover_ready or SESSION_MZI_KEEP_PLACED.get()):
                raise ArmError('UNIFIED_CONFIG_MISMATCH')
            move_to_photo(trace,selected[0])
            observations = snapshot(trace,args.problem)
        else:
            observations = (isolated_snapshot(args.problem, args.snapshot_dir, **scan_options) if args.measured_pickups
                            else capture_initial_positions(selected, **snapshot_options))
        keep_session = SESSION_MZI_KEEP_PLACED.get()
        right_limits = mzi_keep_limits(keep_session[3]) if keep_session else {}

        def check_kept(scan, phase):
            if keep_session is None:
                return {}
            path, planes, reviewed, ids = keep_session
            if not (SESSION_HARDWARE.get() is not None and args.command == 'run' and direct
                    and args.batch_auto and adaptive and args.measured_pickups and direct_targets
                    and args.problem.resolve() == path and args.scene_reference is not None
                    and args.scene_reference.resolve() == planes and problem == reviewed
                    and problem.get('camera_source') == 'usb' and set(ids) <= set(assembly_order(problem))
                    and 0 < problem['workflow']['scene_match_xy_mm'] <= 4.
                    and 0 < problem['workflow']['scene_match_yaw_deg'] <= 3.):
                raise ValueError('保留已放置器件仅适用于本次验收的 USB MZI 批次和原目标容差')
            missing = sorted(set(ids).difference(scan))
            if missing:
                raise ValueError(f"{phase}未看到保留器件 " + "、".join(f"ID{i:02d}" for i in missing))
            # Compare protected tags with the actual targets, not the previous scan.
            # The ordinary pending and occupancy checks still cover every marker.
            try:
                if right_limits:
                    return check_right_targets(problem, scan, right_limits)
                expected = target_reference(problem, {str(i): row for i, row in scan.items()}, ids)
                check_debug_scene(problem, expected, scan)
                return {}
            except ValueError as exc:
                raise ValueError(f'{phase}保留器件未通过目标核对，本轮停止。{exc}') from exc

        only21 = getattr(trace, 'native_scope', None) == '21'
        stationary_ids = [i for i in parts if i != 21] if only21 else []
        kept_offsets = check_kept(observations, '初扫')
        if direct and set(observations) != scene_ids(problem):
            raise ValueError(f"直接执行需要完整识别本轮标记 {sorted(scene_ids(problem))}，实际识别 {sorted(observations)}")
        for job in selected:
            if job.marker_id in observations:
                print_observation(job, observations[job.marker_id])
        missing = [f"{part:02d}" for part in parts if part not in observations]
        if missing:
            raise ValueError(f"顶部海康初扫缺少 ID {', '.join(missing)}，请检查标签是否完整可见")
        if args.command == "locate":
            return 0
        route_options = {}
        reference = getattr(args, "scene_reference", None)
        if reference is not None:
            baseline = json.loads(reference.read_text(encoding="utf-8"))
            if args.no_id04:
                del baseline['4']
            pending, baseline = resume_scene(problem, baseline, args.resume_after)
            if args.measured_pickups:
                if adaptive:
                    # An explicit resume still requires the completed prefix at its targets.
                    # Skipped parts remain obstacles and must pass both later scans.
                    # A failed retained-target check aborts above. Never turn a
                    # protected marker into a corrective re-grasp.
                    pending = pending_pickups(problem, observations,
                                              pending=[i for i in pending if i not in right_limits and i not in stationary_ids])
                    if keep_session is not None and set(keep_session[3]).intersection(pending):
                        raise ValueError('保留器件仍在待搬运清单中，本轮停止')
                    placed = [i for i in parts if i not in pending and i not in stationary_ids]
                    baseline = target_reference(problem, baseline, placed)
                # Pin spare parts to this scan while retaining their reference tag planes.
                spare_ids = [spec["marker_id"] for spec in spare_markers(problem)] if adaptive else []
                # Preserve actual XY/yaw for all three retained obstacles, including
                # in START and final drift checks at the original 4 mm / 3 degrees.
                baseline = measured_pickups(baseline, observations, [*pending, *spare_ids, *right_limits, *stationary_ids])
                route_options['measured'] = True
                if adaptive:
                    for spare_id in spare_ids:
                        print(f"备用 ID{spare_id:02d} 本轮占位 XY {np.round(observations[spare_id]['xy_mm'], 2).tolist()} mm，保留原位。", flush=True)
                    route_options['m02_scene'] = (problem, observations)
                    if args.command == 'run' and args.batch_auto:
                        route_options['per_item'] = True
                        if direct:
                            route_options['direct'] = True
                            if args.first_id05:
                                route_options['first_id05'] = True
                                print("本轮仅检查以 ID05 开始的可行顺序。", flush=True)
                            print("直接执行模式。启动前检查整轮运动学和首件起始路径 TCP 限位，不发送 check-only。", flush=True)
                        else:
                            print("启动前检查整轮运动学和首件观察路径。其余控制器预检按件进行，"
                                  "后续工件未通过时，已摆放的工件留在原位。", flush=True)
            difference = check_debug_scene(problem, baseline, observations)
            if right_limits:
                write_json(Path(observations[parts[0]]['initial_snapshot']).with_name('kept-targets.json'),
                           dict(limits_xy_mm_yaw_deg=right_limits, target_errors=kept_offsets))
            if args.measured_pickups:
                write_json(Path(observations[parts[0]]["initial_snapshot"]).with_name("pickup-reference.json"), baseline)
            write_json(Path(observations[parts[0]]["initial_snapshot"]).with_name("scene-match.json"), difference)
            if adaptive:
                if placed:
                    print("已到位，跳过 " + "、".join(f"ID{i:02d}" for i in placed), flush=True)
                if args.first_id05 and 5 not in pending:
                    raise ValueError('ID05 已在目标容差内，本轮未启动。请去掉 --first-id05 再规划其他待办工件')
                if not pending:
                    output = Path(observations[parts[0]]['initial_snapshot']).with_name('target-match.json')
                    difference.update(kept_offsets)
                    write_json(output, difference)
                    print(f"本轮指定器件均在目标容差内，无需运动。{len(difference)} 个标记复核结果 {output}", flush=True)
                    return 0
                if 2 in pending:
                    screen = next(job for job in selected if job.marker_id == 2)
                    if screen.part_grasp is not None:
                        depth = -screen.part_grasp.marker_to_pinch_mm[2]
                        print(f"ID02 将按 D435 实测顶标下方 {depth:g} mm 夹取，请核对光屏夹持面和试提净空。", flush=True)
        if routes is not None:
            difference = check_scene(problem, initial, observations)
            write_json(Path(next(iter(observations.values()))["initial_snapshot"]).with_name("scene-match.json"),
                       difference)
            route_options.update(routes=routes, tool=problem["simulation_tool"])
        # Keep completed markers in both scene checks, never in the motion jobs.
        if reference is not None:
            parts = pending
            print("本轮待搬运 " + " → ".join(f"{part:02d}" for part in parts), flush=True)
        dispatch = [(spec.marker_id, job, spec) for job, spec in zip(jobs, selected)
                    if spec.marker_id in parts]
        if [item[0] for item in dispatch] != parts:
            raise ValueError("取放任务与预检清单不匹配")
        pickup_observations = {part: observations[part] for part in parts}
        if adaptive and direct and SESSION_HARDWARE.get() is not None:
            require_mzi_pickup_margin(pickup_observations, '海康初扫')
        elif adaptive:
            for note in pickup_reach_warnings(pickup_observations):
                print(note, flush=True)
        planned_poses = (preplan_batch([item[2] for item in dispatch], pickup_observations, recover_ready=args.recover_ready,
                                      speed_scale=args.speed_scale, **route_options)
                        if args.continuous or args.step_by_step or args.batch_auto or args.command == "plan" else {})
        if adaptive:
            parts = list(planned_poses)
            validate_order(problem, observations, parts, pending=pending)
            if args.first_id05 and (not parts or parts[0] != 5):
                raise ValueError('预检顺序未以 ID05 开始，本轮未启动')
            by_id = {row[0]: row for row in dispatch}
            dispatch = [by_id[i] for i in parts]
            print("本轮顺序 " + " → ".join(f"ID{i:02d}" for i in parts)
                  + (" → 空爪返回首拍拍照位 → 海康末拍" if trace else " → 空爪返回基座 −Y 待机位 → 海康复拍"), flush=True)
        if args.command == "plan":
            return 0

        if reference is not None:
            if set(planned_poses) != set(parts):
                raise ValueError("预检未覆盖全部待搬运工件")
            if adaptive and args.batch_auto:
                splitters = "、".join(f"ID{i:02d}" for i in parts if i in (4, 5))
                if SESSION_HARDWARE.get() is not None and direct:
                    print("MZI 的 04、05、21、22 可在空爪时比较两种对称夹法。"
                          "远端限位有争议时会做整链复核，并在横移分段点停稳再检查。"
                          "请确认两种腕部朝向的相机及线缆净空。", flush=True)
                print("空爪可能从不同角度观察同一顶标。持件搬运可能调整转动时机，或在原高度向外绕行最多 40 mm。", flush=True)
                if splitters:
                    print(f"{splitters} 会在下降前筛选两种对称夹法。分光器大角度搬运可能反向转动，累计最多 195°。"
                          "请核对空爪、腕部相机及持件的转动和平移净空。", flush=True)
            if direct:
                for selection in planned_poses.values():
                    validate_direct_pickup(selection)
                if args.staged_view:
                    print("空爪跨台备选已启用。整条观察路径被拒时，可能在 400 mm 高度的中点停稳复查。"
                          "后半程未通过即空爪停机。", flush=True)
                confirm_debug_start(automatic=True, direct=True)
            else:
                confirm_debug_start(automatic=args.batch_auto)
            if trace is not None:
                before_pick(trace)
                fresh = observations
            else:
                fresh = (isolated_snapshot(args.problem, **scan_options) if args.measured_pickups
                         else capture_initial_positions(selected, problem=problem))
            check_kept(fresh, 'START 后复拍')
            check_debug_scene(problem, baseline, fresh)
            if trace is None:
                delta = check_debug_scene(problem, {str(k): v for k, v in observations.items()}, fresh)
                write_json(Path(fresh[parts[0]]["initial_snapshot"]).with_name("scene-match.json"), delta)
            if adaptive:
                candidates = [i for i in assembly_order(problem) if i not in right_limits and i not in stationary_ids]
                if pending_pickups(problem, fresh, pending=candidates) != pending:
                    raise ValueError("复拍后待搬运清单改变，请重新规划")
                if direct and SESSION_HARDWARE.get() is not None:
                    require_mzi_pickup_margin({i: fresh[i] for i in pending}, 'START 后海康复拍')
                validate_order(problem, fresh, parts, pending=pending)
            observations = fresh

        for part, job, _ in dispatch:
            if trace is not None:
                trace.guard()
                trace.marker, trace.phase = part,'item_start'
                trace.push('item_start')
            print(f"装配 ID {part:02d}", flush=True)
            command = ["run", *job]
            if not (args.continuous or args.batch_auto):
                command.append("--step-by-step")
            if args.preview:
                command.append("--preview")
            if args.recover_ready:
                command.append("--recover-ready")
            options = {"planned_route": routes[part]} if routes is not None else {}
            if args.batch_auto:
                options["batch_auto_once"] = True
                if direct:
                    options["batch_direct"] = True
                    if args.staged_view:
                        options["batch_staged_view"] = True
                if adaptive and part == parts[-1]:
                    options["park_after"] = True
            code = main(command, initial_observation=observations[part], planned_pickup=planned_poses.get(part),
                        **options)
            if code:
                print(f"ID {part:02d} 任务中止，请先核对现场和放置状态。", flush=True)
                return code
        if adaptive:
            print("本轮动作和空爪返回已完成，正在复拍。", flush=True)
            try:
                final = snapshot(trace,args.problem,final=True) if trace else isolated_snapshot(args.problem, **scan_options)
                expected = target_reference(problem, baseline, parts)
                delta = check_debug_scene(problem, expected, final)
                if right_limits:
                    # The strict check above measures drift from the initial scan.
                    # Report the true remaining error from design, not zero drift.
                    delta.update(check_kept(final, '末次复拍'))
                output = Path(final[parts[0]]['initial_snapshot']).with_name('target-match.json')
                write_json(output, delta)
                print(f'{len(delta)} 个标记复核通过，位置与角度偏差见 {output}', flush=True)
            except (KeyError, OSError, ValueError, TypeError, RuntimeError, subprocess.TimeoutExpired) as error:
                print(f'已完成抓放和返回，末次复拍未通过，请核对现场，勿直接重跑。{error}', flush=True)
                return 3
    return 0


def main(argv=None, *, initial_observation=None, planned_pickup=None, planned_route=None,
         batch_auto_once=False, batch_direct=False, batch_staged_view=False, park_after=False):
    parser = argparse.ArgumentParser(description="海康粗定位、D435 精定位和 xArm 监督抓放")
    parser.add_argument("command", choices=("check", "status", "ready", "locate", "layout", "plan", "crosscheck", "run", "view-hik", "view-d435"),
                        help="layout 标注海康桌面目标，crosscheck 只读比较两台相机")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--task", type=Path, help="显式选用单件任务 YAML 或 JSON")
    selection.add_argument("--part", type=int, action="append",
                           help="选择装配 ID，可重复指定不同 ID")
    parser.add_argument("--recover-ready", action="store_true",
                        help="仅在现场确认安全后用于 run，允许满足条件时从状态 5 恢复 Ready 一次")
    confirmation = parser.add_mutually_exclusive_group()
    confirmation.add_argument("--step-by-step", action="store_true", help="在 run 中使用逐段人工确认")
    confirmation.add_argument("--batch-auto", action="store_true", help="仅限有场景基准的监督整批任务，一次确认后自动试提和抓放")
    parser.add_argument("--direct", action="store_true", help="直接执行，ID05 远端搬运或下降静态限位时启用整链复核")
    parser.add_argument("--resume-after", type=int, help="核对已完成的工件在目标位，仅取放剩余工件")
    parser.add_argument("--measured-pickups", action="store_true", help="本轮实测待抓工件的 XY 和朝向，保留固定件和已完成件约束")
    confirmation.add_argument("--continuous", action="store_true", help="连续摆放，每件只在抓取前确认一次")
    parser.add_argument("--preview", action="store_true", help="在 run 中发布两路相机预览")
    parser.add_argument("--transit-only", action="store_true", help="倍率仅作用于观察、搬运和空爪撤离")
    parser.add_argument("--fast-z", action="store_true", help="C02/M02 或 USB MZI 六件直接模式，仅将光屏以外的上段升降调至 30 mm/s")
    parser.add_argument("--speed-scale", type=float, help="Michelson 运动速度倍率（1 到 3，默认 1）")
    parser.add_argument("--smooth", action="store_true", help="Michelson 在观察和搬运净空段同步平移转向，并加快下降上段")
    parser.add_argument("--image", type=Path, help="layout 使用已有的完整海康图像")
    parser.add_argument("--problem", type=Path, help="使用指定的实验配置 JSON")
    parser.add_argument("--snapshot-dir", type=Path, help="将本轮海康初扫存到指定新目录")
    parser.add_argument("--simulation-handoff", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--adaptive-m02", action="store_true", help="按本轮在场标记位置自动排序并在完成后返回 −Y")
    parser.add_argument("--splitter-05", action="store_true", help="仅本轮 C02 使用同型 ID05 分光器，ID04 保持原位")
    parser.add_argument("--no-id04", action="store_true", help="仅本轮 C02，ID04 已移出工作区，使用 ID05 和五标复核")
    parser.add_argument("--staged-view", action="store_true", help="五标直接模式可选空爪观察中点复查")
    parser.add_argument("--first-id05", action="store_true", help="五标直接模式仅接受从待搬运 ID05 开始的顺序")
    parser.add_argument("--scene-reference", type=Path, help="用现场基准做整批复拍核对，保留控制器预检")
    args = parser.parse_args(argv)
    if args.first_id05 and not (args.direct and args.no_id04):
        parser.error("--first-id05 仅用于 C02 五标直接模式")
    if args.staged_view and not (args.direct and args.no_id04):
        parser.error("--staged-view 仅用于 C02 五标直接模式")
    if batch_staged_view and not batch_direct:
        parser.error("空爪中点复查需要已确认的直接模式批次")
    if args.problem is not None and (args.task is not None or args.command not in {'check', 'locate', 'plan', 'run', 'layout'}):
        parser.error('--problem 仅用于 check、locate、plan、run 或 layout，不能与 --task 一起使用')
    args.problem = (args.problem or MICHELSON_PROBLEM).resolve()
    if args.no_id04:
        args.splitter_05 = True
    if args.splitter_05 and not (
            args.problem == SITE / 'profiles' / 'C02' / 'problem.json'
            and args.task is None and args.part is None and args.simulation_handoff is None
            and args.resume_after is None and (args.command in ('check', 'locate')
                or (args.command in ('plan', 'run') and args.adaptive_m02
                    and args.scene_reference == args.problem.with_name('reference.json')))):
        parser.error('--splitter-05 和 --no-id04 只适用于 run-c02 的整批任务、定位或离线检查')
    if args.fast_z and not (
            (args.problem in (SITE / 'profiles' / name / 'problem.json' for name in ('C02', 'M02'))
             or _six_fast_z_selected(args))
            and args.command in ('check', 'plan', 'run') and args.task is None and not args.part
            and args.speed_scale == 2. and args.smooth and args.transit_only
            and args.resume_after is None and args.simulation_handoff is None
            and (args.command == 'check' or args.adaptive_m02)):
        parser.error('--fast-z 只适用于 run-c02、run-m02 或已验收的 run-mzi-six direct 完整批次')
    if args.recover_ready and args.command != "run":
        parser.error("--recover-ready 仅用于 run")
    if args.step_by_step and args.command != "run":
        parser.error("--step-by-step 仅用于 run")
    if args.continuous and (args.command != "run" or args.task is not None):
        parser.error("--continuous 仅用于 Michelson run")
    if args.snapshot_dir is not None and (args.task is not None or args.command not in ("locate", "plan", "run")):
        parser.error("--snapshot-dir 仅用于 Michelson locate、plan 或 run")
    if args.batch_auto and (args.command != "run" or args.scene_reference is None):
        parser.error("--batch-auto 需要 run 和 --scene-reference")
    if args.direct and not (args.command == "run" and args.batch_auto and args.adaptive_m02
                            and args.measured_pickups and args.resume_after is None):
        parser.error("--direct 仅支持实测在场标记的 --adaptive-m02 整批 run --batch-auto，不支持续跑")
    if args.resume_after is not None and args.scene_reference is None:
        parser.error("--resume-after 必须核对场景基准")
    if args.adaptive_m02 and (not args.measured_pickups
                              or not args.smooth or (args.command != 'plan' and not args.batch_auto)):
        parser.error('--adaptive-m02 需要实测在场标记的 --smooth plan 或 run --batch-auto')
    if args.measured_pickups and args.scene_reference is None:
        parser.error("--measured-pickups 必须核对固定件和本轮场景")
    if args.scene_reference is not None and (
        args.task is not None or args.part is not None or args.simulation_handoff is not None
        or args.recover_ready or (args.command != "plan" and not (args.command == "run" and (args.step_by_step or args.batch_auto)))
    ):
        parser.error("--scene-reference 仅用于整批 plan 或现场启动的整批 run，不能自动恢复或混用仿真路点")
    if args.simulation_handoff is not None and (
        args.task is not None or args.part is not None or not args.smooth
        or (args.command != "plan" and (args.command != "run" or not (args.continuous or args.step_by_step)))
    ):
        parser.error("--simulation-handoff 需要整批 --smooth plan，或带现场确认的整批 --smooth run")
    if args.preview and args.command != "run":
        parser.error("--preview 仅用于 run")
    if args.image is not None and args.command != "layout":
        parser.error("--image 仅用于 layout")
    if args.transit_only and (args.speed_scale is None or args.simulation_handoff is not None):
        parser.error("--transit-only 需指定 --speed-scale，不能与仿真交接混用")
    if args.speed_scale is not None and (args.task is not None or args.command not in ("check", "plan", "run")
                                         or not 1. <= args.speed_scale <= 3.):
        parser.error("--speed-scale 仅用于 Michelson check、plan 或 run，范围 1 到 3")
    if args.smooth and (args.task is not None or args.command not in ("check", "plan", "run")):
        parser.error("--smooth 仅用于 Michelson check、plan 或 run")
    if args.task is not None and args.command == 'plan':
        parser.error("plan 使用 Michelson 布局")
    if args.speed_scale is None:
        args.speed_scale = 1.
    if args.part is not None and args.command not in ("check", "locate", "plan", "run"):
        parser.error("--part 仅用于 check、locate、plan 或 run")
    if args.part and len(set(args.part)) != len(args.part):
        parser.error("--part 不能重复同一 ID")
    try:
        if batch_direct:
            # Only the in-process dispatch after START and a matching rescan
            # may select this policy. It is never an engine command line flag.
            if (args.command != 'run' or args.task is None or not batch_auto_once
                    or initial_observation is None or args.step_by_step or args.recover_ready
                    or planned_route is not None):
                raise ValueError("直接执行缺少已确认的自动批次和本轮复拍")
            validate_direct_pickup(planned_pickup)
        if args.command == "layout":
            if args.task is not None:
                parser.error("layout 使用 Michelson 布局")
            return mark_michelson(args.image, args.problem)
        if args.command == "crosscheck":
            from crosscheck_cameras import main as crosscheck
            return crosscheck()
        if args.command in ("view-hik", "view-d435"):
            from arm.preview import view
            return view(ROOT / "logs", args.command.removeprefix("view-"))
        if args.task is None and args.command in ("check", "locate", "plan", "run"):
            return run_michelson(args)
        out = log_directory(args.command)
        if args.command in ("status", "ready"):
            cfg = load_config(LOCAL / "task-tcp172.yaml", LOCAL / "hardware-tcp172.yaml", CALIBRATION)
            recover = args.command == "ready"
            return 0 if check_controller(cfg, out, recover_ready=recover, recover_stop=recover) else 1
        task_source = args.task.resolve()
        job = Job.model_validate(yaml.safe_load(task_source.read_text(encoding="utf-8")))
        if batch_direct and (job.source.mode != 'hik' or not job.adaptive_observation
                             or initial_observation['marker_id'] != job.marker_id):
            raise ValueError("直接执行需要本轮海康复拍与自适应任务匹配")
        if planned_pickup is not None:
            yaw, flipped, rate, *styles = planned_pickup
            job = apply_validated_rate(job, rate)
        if any(exposure <= 0 for exposure in job.overhead.exposures_us):
            raise ValueError("海康曝光必须为正数")
        save_yaml(out / "job.yaml", job.model_dump(mode="json"))
        # Validate the motion parameters before opening the cameras or connecting to the arm.
        cfg, task_path, hardware_path = prepare(job, job.source.manual_xy, out)
        overhead = OverheadCalibration.load(SITE, job.overhead.base_mounting_height_mm)
        locator = OverheadMarker(overhead, cfg.vision.marker_dictionary, job.marker_id,
                                 job.overhead.marker_plane_z_mm, marker_size_mm=job.marker_size_mm)
        if args.command == "check":
            print("离线配置检查通过。", flush=True)
            print(f"取料方式：{job.source.mode}；放料目标：{job.target.model_dump()}", flush=True)
            if job.adaptive_observation:
                print("观察位根据本轮海康取料坐标和当前机械臂位姿规划。", flush=True)
            if job.combine_observation_motion:
                print("观察路径：竖直抬至净空高度后，同步平移和转向。", flush=True)
            if job.combine_transfer_motion:
                print("试提并抬至搬运高度后，优先同步平移和转向。", flush=True)
            if job.clearance_transit_mm_s is not None:
                print(f"取料上段 {cfg.motion.grasp_clearance_m_s * 1000:g} mm/s，放置上段 {job.clearance_transit_mm_s:g} mm/s，末段净空 {cfg.motion.pregrasp_clearance_mm:g} mm。", flush=True)
            return 0
        if args.command == "run":
            if not (cfg.safety.arm_motion_enabled and cfg.safety.gripper_motion_enabled):
                raise ValueError("现场实机配置未授权机械臂或夹爪运动")
            if not check_controller(cfg, out, recover_ready=args.recover_ready):
                return 1
        if args.command == "locate" or job.source.mode == "hik":
            if initial_observation is None:
                observed = locate(locator, job.overhead.camera_index, job.overhead.exposures_us, out)
                source_xy = print_observation(job, observed)
            else:
                if initial_observation["marker_id"] != job.marker_id:
                    raise ValueError("初扫记录 ID 与任务不符")
                (out / "overhead.json").write_text(json.dumps(initial_observation, indent=2) + "\n", encoding="utf-8")
                x, y = initial_observation["xy_mm"]
                source_xy = XY(x_mm=x, y_mm=y)
            if args.command == "locate":
                return 0
            cfg, task_path, hardware_path = prepare(job, source_xy, out)
        print(f"本轮取料 XY（mm）：{(cfg.task.source_xy_m * 1000).tolist()}。到观察位后才用 D435 识别并精定位。", flush=True)
        from arm.cli import main as run_arm
        engine_args = ["pick-place", "--hardware", str(hardware_path), "--task", str(task_path),
                       "--calibration", str(CALIBRATION), "--logs", str(out / "arm"),
                       "--profile", "conservative", "--supervised", "--authorize-arm", "--authorize-gripper"]
        if batch_auto_once:
            if planned_pickup is None or initial_observation is None or args.step_by_step:
                raise ValueError("自动执行缺少已预检的取料信息")
            engine_args.append("--auto-once")
            if park_after:
                engine_args.append("--park-negative-y")
        elif not args.step_by_step:
            engine_args.append("--confirm-grasp-only")
        if planned_pickup is not None:
            engine_args.extend((f"--planned-observation-yaw={yaw}", f"--planned-grasp-flip={int(flipped)}"))
            if styles:
                engine_args.append(f"--planned-observation-style={styles[0]}")
            if len(styles) > 1 and styles[1] is True:
                engine_args.append('--planned-short-legs')
        if planned_route is not None:
            engine_args.append(f"--planned-route={json.dumps(planned_route)}")
        engine_options = {"direct": True} if batch_direct else {}
        if batch_staged_view:
            engine_options["staged_view"] = True
        if args.preview:
            from arm.preview import isolated_hik_preview, publish
            directory = out / "preview"
            engine_args.extend(["--preview-dir", str(directory)])
            camera = job.overhead.camera_index, job.overhead.exposures_us[0]
            publisher = (isolated_hik_preview(directory, *camera) if batch_auto_once else
                         publish(directory, "hik", hik_preview_source(*camera), interval=.2))
            with publisher:
                return run_arm(engine_args, **engine_options)
        return run_arm(engine_args, **engine_options)
    except (ImportError, KeyError, OSError, TypeError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"任务停止：{error}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
