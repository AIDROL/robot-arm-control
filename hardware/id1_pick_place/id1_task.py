"""Editable, supervised xArm/Hik/D435 pick-and-place task entry point."""

import argparse
from datetime import datetime, timezone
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

from arm.config import PregraspProfile, Settings, Target, Task, Vec3, XY, load_config
from arm.geometry import ArmError, OBSERVATION_TCP_Z_M, checked_transform, rotation_error
from arm.pick_place import PickPlace
from arm.safety import cancellation_signal, controller_lock
from arm.xarm import XArm
from bench_handoff import check_scene, verified_routes, write_json
from overhead_locator import OverheadCalibration, OverheadMarker, capture_overhead, hik_preview_source, locate, locate_many

ROOT = Path(__file__).resolve().parent
SITE = ROOT / "config/site"
LOCAL = ROOT / "config/local"
CALIBRATION = LOCAL / "calibration-tcp172.yaml"
MICHELSON_PROBLEM = ROOT.parents[1] / "configs/problems/michelson.json"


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


def apply_validated_rate(job, factor):
    if factor == 1.:
        return job
    speeds = {name: value * factor for name, value in job.profile.model_dump().items()
              if name.endswith('_mm_s')}
    transit = job.clearance_transit_mm_s
    return job.model_copy(update={
        'profile': job.profile.model_copy(update=speeds),
        'clearance_transit_mm_s': None if transit is None else transit * factor,
        'wrist_speed_deg_s': job.wrist_speed_deg_s * factor,
    })


def save_yaml(path, data):
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


def prepare(job, source, out):
    hardware = yaml.safe_load((LOCAL / "hardware-tcp172.yaml").read_text(encoding="utf-8"))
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


def log_directory(command):
    out = ROOT / "logs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + command)
    out.mkdir(parents=True, mode=0o700)
    print(f"本次记录：{out}", flush=True)
    return out


def plan_michelson(*options, problem=MICHELSON_PROBLEM):
    repo = ROOT.parents[1]
    sim_python = os.environ.get("ROBOT_ARM_SIM_PYTHON") or str(repo / ".venv/bin/python")
    planner = [sim_python, "-m", "scripts.plan_michelson_hardware", "--problem", str(problem.resolve()), *options]
    env = {name: value for name, value in os.environ.items() if name != "PYTHONPATH"}
    result = subprocess.run(planner, cwd=repo, env=env, capture_output=True, text=True)
    if result.returncode:
        raise ValueError(result.stderr.strip().splitlines()[-1] if result.stderr.strip() else "Michelson 布局生成失败")
    return result.stdout


def mark_michelson(image_path, problem):
    import cv2
    from layout_overlay import render_layout

    report = json.loads(plan_michelson(problem=problem))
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
    path = out / "michelson-targets.png"
    if not cv2.imwrite(str(path), annotated):
        raise OSError(f"无法保存目标图 {path}")
    (out / "layout.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(path, flush=True)
    return 0


def capture_initial_positions(jobs, *, out=None):
    first = jobs[0].overhead
    if any((job.overhead.camera_index, job.overhead.exposures_us, job.overhead.base_mounting_height_mm)
           != (first.camera_index, first.exposures_us, first.base_mounting_height_mm) for job in jobs):
        raise ValueError("同一轮 Michelson 任务必须使用同一套海康采图参数")
    hardware = yaml.safe_load((LOCAL / "hardware-tcp172.yaml").read_text(encoding="utf-8"))
    default_dictionary = hardware["vision"]["marker_dictionary"]
    calibration = OverheadCalibration.load(SITE, first.base_mounting_height_mm)
    locators = tuple(OverheadMarker(calibration, job.marker_dictionary or default_dictionary,
                                   job.marker_id, job.overhead.marker_plane_z_mm)
                     for job in jobs)
    if out is None:
        out = log_directory("snapshot")
    else:
        out.mkdir(parents=True, mode=0o700)
        print(f"本次记录：{out}", flush=True)
    observations = locate_many(locators, first.camera_index, first.exposures_us, out)
    for observed in observations.values():
        observed["initial_snapshot"] = str(out / "overhead.json")
    return observations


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


def preplan_batch(jobs, observations, *, recover_ready=False, speed_scale=1., routes=None, tool=None):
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
    try:
        with cancellation_signal() as canceled, controller_lock(cfg.robot_ip):
            arm = XArm.connect(cfg)
            try:
                arm.supervised = True
                start, _ = arm.read_settled_pose()
                gripper = arm.gripper_status()
                if gripper['state'] != 'stopped' or gripper['fault']:
                    raise ArmError('GRIPPER_NOT_RELEASED', f"state={gripper['state']}, fault={gripper['fault']}")
                report, selections = check_batch_routes(arm, start, configs, observations, canceled,
                                                        speed_scale=speed_scale, routes=routes)
            finally:
                arm.disconnect()
    except ArmError as error:
        (out / 'plan.json').write_text(json.dumps({'status': 'failed', 'error_code': error.code,
                                                   'error': str(error)}, ensure_ascii=False) + '\n', encoding='utf-8')
        raise
    (out / 'plan.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'整轮路线已通过控制器预检。{out / "plan.json"}', flush=True)
    return selections


def check_batch_routes(arm, start, configs, observations, canceled, *, speed_scale=1., routes=None):
    flows = [PickPlace(cfg, arm, None, lambda _: None, canceled,
                      planned_route=routes[cfg.vision.marker_id] if routes is not None else None)
             for cfg in configs]
    choices = dict.fromkeys(observations, 0)
    rate_indices = dict.fromkeys(observations, 0)
    rate_scales = [1., *(rate / speed_scale for rate in (2., 1.) if rate < speed_scale)]
    checked_first_paths = set()
    last_error = None
    while not canceled():
        pose = start
        steps, owners, rows, selections = [], [], [], {}
        for flow in flows:
            marker_id = flow.config.vision.marker_id
            info = observations[marker_id]
            xyz = np.asarray([*info['xy_mm'], info['base_z_mm']]) / 1000.
            options = list(flow._observation_paths(pose, xyz[:2]))
            grasp_options = 2 if flow.config.grasp.symmetric_180 else 1
            path_index, flip = divmod(choices[marker_id], grasp_options)
            # Only the first cycle starts from the measured controller state.
            # Check the same samples that the actual observation move will check.
            if flow is flows[0]:
                while path_index < len(options) and path_index not in checked_first_paths:
                    if canceled():
                        raise ArmError('JOB_CANCELED')
                    try:
                        for pickup, waypoints in flow._observation_checks(
                            options[path_index], xyz[:2], check_pickup=flow._needs_coarse_pickup_check()
                        ):
                            arm.check_path(waypoints)
                    except ArmError as error:
                        if error.code not in {'TCP_LIMIT', 'JOINT_LIMIT'} and not flow._observation_ik_rejected(error):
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
            yaw, flipped, cycle = flow.nominal_cycle(pose, xyz, radians(info['yaw_deg']),
                                                     observation_path=options[path_index], alternate_grasp=bool(flip))
            rate_scale = rate_scales[rate_indices[marker_id]]
            cycle = [(label, tcp, speed if label == 'release_height' else speed * rate_scale, acc)
                     for label, tcp, speed, acc in cycle]
            owners.extend([marker_id] * len(cycle))
            steps.extend((f'ID {marker_id:02d} {label}', tcp, speed, acc) for label, tcp, speed, acc in cycle)
            rows.append({'marker_id': marker_id, 'source_xyz_mm': (xyz * 1000.).tolist(),
                         'source_yaw_deg': info['yaw_deg'], 'route_choice': choices[marker_id],
                         'grasp_flipped': flipped, 'speed_scale': speed_scale * rate_scale,
                         'steps': [{'stage': label, 'tcp_m': tcp.tolist(), 'speed_mm_s': 1000. * speed}
                                   for label, tcp, speed, _ in cycle]})
            selections[marker_id] = (yaw, flipped, rate_scale)
            pose = cycle[-1][1]
        try:
            arm.preview_cartesian_chain(steps)
        except ArmError as error:
            if error.code != 'CONTROLLER_PREVIEW_REJECTED':
                raise
            last_error = error
            arm._idle(ready=True)
            marker_id = owners[error.step_index]
            if getattr(error, 'check_result', None) == 24 and rate_indices[marker_id] < len(rate_scales) - 1:
                rate_indices[marker_id] += 1
                rate = speed_scale * rate_scales[rate_indices[marker_id]]
                print(f'ID {marker_id:02d} 该段速度超限，按 {rate:g} 倍档重新预检。', flush=True)
            else:
                choices[marker_id] += 1
        else:
            if canceled():
                break
            return {'status': 'checked', 'scope': 'nominal Hik poses, xArm controller preview', 'initial_tcp_m': start.tolist(),
                    'initial_snapshot': next(iter(observations.values())).get('initial_snapshot'), 'parts': rows}, selections
    raise ArmError('JOB_CANCELED')


def run_michelson(args):
    """Scan the selected parts together before dispatching any supervised motion."""
    problem = json.loads(args.problem.read_text(encoding='utf-8'))
    parts = args.part or problem['assembly_order']
    if not parts or any(type(part) is not int for part in parts):
        raise ValueError('assembly_order 必须是非空的整数 ID 列表')
    print("Michelson 任务顺序 " + " → ".join(f"{part:02d}" for part in parts), flush=True)

    with TemporaryDirectory(prefix="michelson-jobs-") as temporary:
        tasks = Path(temporary) / "jobs"
        options = ["--write-tasks", str(tasks), "--speed-scale", str(args.speed_scale)]
        if args.smooth:
            options.append("--smooth")
        for part in args.part or ():
            options.extend(["--part", str(part)])
        plan_michelson(*options, problem=args.problem)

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
        observations = capture_initial_positions(selected, **snapshot_options)
        for job in selected:
            if job.marker_id in observations:
                print_observation(job, observations[job.marker_id])
        missing = [f"{part:02d}" for part in parts if part not in observations]
        if missing:
            raise ValueError(f"顶部海康初扫缺少 ID {', '.join(missing)}，请检查标签是否完整可见")
        if args.command == "locate":
            return 0
        route_options = {}
        if routes is not None:
            difference = check_scene(problem, initial, observations)
            write_json(Path(next(iter(observations.values()))["initial_snapshot"]).with_name("scene-match.json"),
                       difference)
            route_options.update(routes=routes, tool=problem["simulation_tool"])
        planned_poses = (preplan_batch(selected, observations, recover_ready=args.recover_ready,
                                      speed_scale=args.speed_scale, **route_options)
                        if args.continuous or args.command == "plan" else {})
        if args.command == "plan":
            return 0

        for part, job in zip(parts, jobs):
            print(f"Michelson ID {part:02d}", flush=True)
            command = ["run", *job]
            if not args.continuous:
                command.append("--step-by-step")
            if args.preview:
                command.append("--preview")
            if args.recover_ready:
                command.append("--recover-ready")
            options = {"planned_route": routes[part]} if routes is not None else {}
            code = main(command, initial_observation=observations[part], planned_pickup=planned_poses.get(part),
                        **options)
            if code:
                print(f"ID {part:02d} 任务中止", flush=True)
                return code
    return 0


def main(argv=None, *, initial_observation=None, planned_pickup=None, planned_route=None):
    parser = argparse.ArgumentParser(description="海康粗定位、D435 精定位和 xArm 监督抓放")
    parser.add_argument("command", choices=("check", "status", "ready", "locate", "layout", "plan", "crosscheck", "run", "view-hik", "view-d435"),
                        help="layout 标注海康桌面目标，crosscheck 只读比较两台相机")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--task", type=Path, help="显式选用单件任务 YAML 或 JSON")
    selection.add_argument("--part", type=int, action="append",
                           help="选择 Michelson ID，可重复指定不同 ID")
    parser.add_argument("--recover-ready", action="store_true",
                        help="仅在现场确认安全后用于 run，允许满足条件时从状态 5 恢复 Ready 一次")
    confirmation = parser.add_mutually_exclusive_group()
    confirmation.add_argument("--step-by-step", action="store_true", help="在 run 中使用逐段人工确认")
    confirmation.add_argument("--continuous", action="store_true", help="连续摆放，每件只在抓取前确认一次")
    parser.add_argument("--preview", action="store_true", help="在 run 中发布两路相机预览")
    parser.add_argument("--speed-scale", type=float, help="Michelson 运动速度倍率（1 到 3，默认 1）")
    parser.add_argument("--smooth", action="store_true", help="Michelson 在观察和搬运净空段同步平移转向，并加快下降上段")
    parser.add_argument("--image", type=Path, help="layout 使用已有的完整海康图像")
    parser.add_argument("--problem", type=Path, help="使用指定的 Michelson problem JSON")
    parser.add_argument("--snapshot-dir", type=Path, help="将本轮海康初扫存到指定新目录")
    parser.add_argument("--simulation-handoff", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.problem is not None and (args.task is not None or args.command not in {'check', 'locate', 'plan', 'run', 'layout'}):
        parser.error('--problem 仅用于 Michelson check、locate、plan、run 或 layout')
    args.problem = (args.problem or MICHELSON_PROBLEM).resolve()
    if args.recover_ready and args.command != "run":
        parser.error("--recover-ready 仅用于 run")
    if args.step_by_step and args.command != "run":
        parser.error("--step-by-step 仅用于 run")
    if args.continuous and (args.command != "run" or args.task is not None):
        parser.error("--continuous 仅用于 Michelson run")
    if args.snapshot_dir is not None and (args.task is not None or args.command not in ("locate", "run")):
        parser.error("--snapshot-dir 仅用于 Michelson locate 或 run")
    if args.simulation_handoff is not None and (not args.continuous or not args.smooth or args.part is not None):
        parser.error("--simulation-handoff 需要完整的 --continuous --smooth 任务")
    if args.preview and args.command != "run":
        parser.error("--preview 仅用于 run")
    if args.image is not None and args.command != "layout":
        parser.error("--image 仅用于 layout")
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
        if planned_pickup is not None:
            yaw, flipped, rate = planned_pickup
            job = apply_validated_rate(job, rate)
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
            if job.adaptive_observation:
                print("观察位根据本轮海康取料坐标和当前机械臂位姿规划。", flush=True)
            if job.combine_observation_motion:
                print("观察路径：竖直抬至净空高度后，同步平移和转向。", flush=True)
            if job.combine_transfer_motion:
                print("搬运路径：试提并抬至搬运高度后，同步平移和转向。", flush=True)
            if job.clearance_transit_mm_s is not None:
                print(f"下降上段：{job.clearance_transit_mm_s:g} mm/s；末段净空：{cfg.motion.pregrasp_clearance_mm:g} mm。", flush=True)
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
        if not args.step_by_step:
            engine_args.append("--confirm-grasp-only")
        if planned_pickup is not None:
            engine_args.extend((f"--planned-observation-yaw={yaw}", f"--planned-grasp-flip={int(flipped)}"))
        if planned_route is not None:
            engine_args.append(f"--planned-route={json.dumps(planned_route)}")
        if args.preview:
            from arm.preview import publish
            directory = out / "preview"
            engine_args.extend(["--preview-dir", str(directory)])
            with publish(directory, "hik", hik_preview_source(job.overhead.camera_index, job.overhead.exposures_us[0]),
                         interval=.2):
                return run_arm(engine_args)
        return run_arm(engine_args)
    except (ImportError, KeyError, OSError, TypeError, ValueError, RuntimeError) as error:
        print(f"任务停止：{error}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
