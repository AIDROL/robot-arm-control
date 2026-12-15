"""Command-line entry point and per-run records."""
import argparse
from contextlib import ExitStack, nullcontext
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import select
import time
import uuid

import numpy as np

from . import PLATFORM_COMMIT
from .camera import D435
from .config import load_config, offline_config
from .geometry import ArmError, translated
from .pick_place import PickPlace
from .safety import cancellation_signal, controller_lock, require_authorization
from .xarm import XArm

COMMANDS = ("self-test", "inspect-calibration", "diagnose", "read-pose", "camera-test", "motion-test", "gripper-test",
            "gripper-status-test", "approach-test", "vision-test", "candidate-vision-test", "align-test", "pregrasp-test", "pick-test", "place-test",
            "pick-place", "dry-run")


def wait_for_grasp_confirmation(canceled):
    fd = sys.stdin.fileno()
    line = bytearray()
    while not canceled():
        if not select.select([fd], [], [], .1)[0]:
            continue
        # Avoid buffering later lines past select, including a GRASP pasted after a blank line.
        chunk = os.read(fd, 1)
        if not chunk:
            return 'input_closed'
        if chunk != b'\n':
            line.extend(chunk)
            continue
        command = line.strip()
        if command:
            return 'approved' if command == b'GRASP' else 'unexpected_input'
        line.clear()
        print('收到空行，仍在等待。在当前终端输入 GRASP 后按回车。', flush=True)
    return 'canceled'


def serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)



def diagnose(config):
    """Report each device independently, including incomplete settings."""
    report = {
        "configuration": {
            "robot_ip_configured": bool(config.robot_ip),
            "camera_serial_configured": bool(config.camera.serial),
            "calibration_matrix_imported": config.calibration.normalized_matrix() is not None,
            "calibration_status": config.calibration.calibration_status,
            "tcp_to_pinch_verified": config.gripper.tcp_to_pinch_verified,
            "measured_calibration_verified": (
                config.calibration.calibration_status == "verified"
                and config.calibration.calibration_source == "measured"
                and config.calibration.normalized_matrix() is not None
                and config.calibration.controller_tcp_offset_mm_deg == config.robot.tcp_offset_mm_deg
            ),
            "arm_motion_enabled": config.safety.arm_motion_enabled,
            "gripper_motion_enabled": config.safety.gripper_motion_enabled,
        }
    }
    if config.robot_ip:
        try:
            with controller_lock(config.robot_ip):
                arm = XArm.connect(config)
                try:
                    report["robot"] = {"tcp_pose_m": arm.read_tcp_pose(),
                                       "joint_angles_rad": arm.read_joint_angles(),
                                       "controller_setup": arm.read_controller_setup()}
                    try:
                        report["gripper"] = {"position_mm": arm.read_gripper_position()}
                    except Exception as error:
                        report["gripper"] = {"error": str(error)}
                finally:
                    arm.disconnect()
        except Exception as error:
            report["robot"] = {"error": str(error)}
    else:
        report["robot"] = {"error": "ROBOT_IP_REQUIRED"}
    if config.camera.serial:
        camera = None
        try:
            camera = D435(config.camera.serial, width=config.camera.width,
                          height=config.camera.height, fps=config.camera.fps)
            camera.start()
            frame = camera.capture(2)
            report["camera"] = {"serial": config.camera.serial, "intrinsics": frame.k,
                                "valid_depth_fraction": float(np.isfinite(frame.depth_m).mean())}
        except Exception as error:
            report["camera"] = {"error": str(error)}
        finally:
            if camera is not None:
                camera.stop()
    else:
        report["camera"] = {"error": "CAMERA_SERIAL_REQUIRED"}
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="AIDROL ARM hardware commissioning")
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--task", type=Path)
    parser.add_argument("--hardware", type=Path, default=Path("config/hardware.yaml"))
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--logs", type=Path, default=Path("logs"))
    parser.add_argument("--authorize-arm", action="store_true")
    parser.add_argument("--authorize-gripper", action="store_true")
    parser.add_argument("--supervised", action="store_true", help="使用现场监督模式和控制器限位与 IK 检查")
    confirmation = parser.add_mutually_exclusive_group()
    confirmation.add_argument("--auto-once", action="store_true", help="本次路径净空已核对，执行一轮抓放而不等待输入")
    confirmation.add_argument("--confirm-grasp-only", action="store_true", help="只在下降闭爪前确认一次")
    parser.add_argument("--profile", choices=("conservative", "fast", "candidate"), default=None,
                        help="本次运行的速度档位；未指定时使用 motion.pregrasp_profile")
    parser.add_argument("--g2-enable-probe", action="store_true", help="记录夹爪使能与三秒保持期间的 G2 状态和电流")
    parser.add_argument("--gripper-object", action="store_true", help="夹持测试时检查实际物体的 G2 夹持状态")
    parser.add_argument("--authorize-negative-release", action="store_true")
    parser.add_argument("--pick-run-id")
    parser.add_argument("--visualize", action="store_true", help="show live RGB/depth; s saves and q exits")
    parser.add_argument("--preview-dir", type=Path, help="publish the pick-place D435 color preview here")
    parser.add_argument("--save-frame", action="store_true", help="save RGB-D frame in the run directory")
    parser.add_argument("--follow", action="store_true", help="stream read-pose until interrupted")
    parser.add_argument("--planned-observation-yaw", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--planned-observation-style", help=argparse.SUPPRESS)
    parser.add_argument("--planned-short-legs", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--planned-grasp-flip", type=int, choices=(0, 1), help=argparse.SUPPRESS)
    parser.add_argument("--park-negative-y", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--planned-route", type=json.loads, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    automatic_trial = args.auto_once or args.confirm_grasp_only
    if args.planned_observation_yaw is not None and (
        not math.isfinite(args.planned_observation_yaw) or not args.supervised or args.command != 'pick-place'
    ):
        parser.error('--planned-observation-yaw requires supervised pick-place and a finite yaw')
    if args.park_negative_y and (not args.auto_once or args.planned_observation_yaw is None):
        parser.error('自动返回仅适用于已预检的自动批次末件')
    if args.planned_observation_style is not None and args.planned_observation_yaw is None:
        parser.error('缺少预检观察角度')
    if args.planned_short_legs and (not args.auto_once or not args.planned_observation_style
                                    or args.planned_route is not None):
        parser.error('短分段仅适用于自适应预检通过的自动批次')
    if args.planned_route is not None and args.planned_observation_yaw is None:
        parser.error('--planned-route requires supervised pick-place with a batch preview')
    if automatic_trial and (args.command != 'pick-place' or not args.supervised):
        parser.error('--auto-once 和 --confirm-grasp-only 仅适用于 pick-place --supervised')
    if args.preview_dir is not None and args.command != "pick-place":
        parser.error("--preview-dir 仅用于 pick-place")
    if args.supervised and args.command not in {'gripper-test', 'approach-test', 'pick-test', 'pick-place'}:
        parser.error('--supervised 仅适用于 gripper-test、approach-test、pick-test 和 pick-place')
    if args.gripper_object and args.command != 'gripper-test':
        parser.error('--gripper-object 仅适用于 gripper-test')

    if args.g2_enable_probe and not (args.command == 'gripper-test' and args.gripper_object and args.supervised):
        parser.error('--g2-enable-probe 需要 gripper-test --supervised --gripper-object')

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:10]
    directory = args.logs / run_id
    directory.mkdir(parents=True, mode=0o700)
    result = {"run_id": run_id, "command": args.command, "platform_commit": PLATFORM_COMMIT,
              "mode": "offline" if args.command in {"dry-run", "self-test", "inspect-calibration"} else "hardware",
              "motion_completed": False, "grasp_verified": False, "placement_confirmed": False}
    if args.confirm_grasp_only:
        result["confirmation_mode"] = "grasp_only"
    if args.planned_short_legs:
        result["short_legs"] = True
        result["continuous_paths"] = True
    arm = None
    flow = None
    stop_state = {}
    def emit(event):
        with (directory / "events.jsonl").open("a", encoding="utf-8") as output:
            output.write(json.dumps(event, default=serializable, allow_nan=False) + "\n")
            output.flush()
        kind = event.get('event')
        # Keep the raw attempts in events.jsonl. A terminal rejection still goes
        # into the failed result with the original SDK code and preview detail.
        if kind == 'controller_preview_started':
            title = {'grasp_clearance': '抓前整条路径预检', 'grasp_approach': '抓前整条路径预检',
                     'lift': '试提后搬运路径复核', 'observation_move': '观察路径预检',
                     'park': '返回路径预检'}.get(event['first_segment'])
            if title:
                print(f"{title}，共 {event['step_count']} 段。", flush=True)
        elif kind == 'controller_preview_checked' and event['check_seconds'] >= 2.:
            print(f"控制器预检 {event['step_index'] + 1}/{event['step_count']}，"
                  f"{event['stage']} 用时 {event['check_seconds']:.2f} 秒。", flush=True)
        elif kind == 'controller_preview_finished' and event['controller_steps'] > 1:
            print(f"本组运动学检查 {event['kinematics_seconds']:.1f} 秒，"
                  f"控制器预检 {event['check_seconds']:.1f} 秒，"
                  f"其中 {event['through_points']} 个中间点按连续直线检查。", flush=True)
        elif kind == 'controller_preview_speed_retry':
            print(f"{event['stage']} 调整到 {event['retry_speed_mm_s']:g} mm/s，重新预检中。", flush=True)
        elif kind == 'controller_preview_slow':
            print(f"抓前路径预检通过，{event['segment']} 响应较慢，用时 {event['check_seconds']:.2f} 秒。"
                  "试提后将从实测位置复核搬运路径。", flush=True)
        elif (kind == 'controller_preview_failed' and
              (event.get('vendor_code'), event.get('check_result')) != (1, 24)
              or kind == 'j7_selected' and args.supervised and cfg.grasp.symmetric_180):
            print(json.dumps(event, default=serializable, ensure_ascii=False), flush=True)

    try:
        repo = Path(__file__).resolve().parent.parent
        git = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True)
        result["git_commit"] = git.stdout.strip() if git.returncode == 0 else None
        if git.returncode == 0:
            status = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"],
                                    capture_output=True, text=True)
            result["git_dirty"] = bool(status.stdout.strip()) if status.returncode == 0 else None
        if args.command == "self-test":
            cfg = offline_config()
        else:
            cfg = load_config(args.task or Path("config/task.yaml"), args.hardware, args.calibration)
        if args.profile is not None:
            cfg = cfg.model_copy(update={"motion": cfg.motion.model_copy(update={"pregrasp_profile": args.profile})})
        (directory / "config.json").write_text(cfg.model_dump_json(indent=2), encoding="utf-8")
        if args.command == "inspect-calibration":
            matrix = cfg.candidate_tcp_from_camera
            result.update(status="ok", calibration={
                "id": cfg.calibration.calibration_id,
                "status": cfg.calibration.calibration_status,
                "source": cfg.calibration.calibration_source,
                "measured_calibration_verified": cfg.calibration.calibration_source == "measured" and cfg.calibration.calibration_status == "verified",
                "controller_tcp_offset_mm_deg": cfg.robot.tcp_offset_mm_deg,
                "tcp_to_pinch_mm": cfg.gripper.tcp_to_pinch_mm,
                "T_tcp_from_camera": matrix,
            })
            (directory / "result.json").write_text(json.dumps(result, default=serializable, indent=2, allow_nan=False), encoding="utf-8")
            print(json.dumps(result, default=serializable, ensure_ascii=False))
            return 0
        arm_needed = args.command in {"motion-test", "align-test", "pregrasp-test", "approach-test", "pick-test", "place-test", "pick-place"}
        grip_needed = args.command in {"gripper-test", "approach-test", "pick-test", "place-test", "pick-place"}
        if args.command not in {"dry-run", "self-test"}:
            if arm_needed:
                require_authorization(cfg.safety.arm_motion_enabled, args.authorize_arm)
            if grip_needed:
                require_authorization(cfg.safety.gripper_motion_enabled, args.authorize_gripper)
            if arm_needed and not cfg.gripper.tcp_to_pinch_verified:
                raise ArmError("TCP_TO_PINCH_UNVERIFIED")
            if arm_needed and not (cfg.safety.paths_verified and cfg.safety.stop_and_watchdog_verified):
                raise ArmError("SAFETY_VERIFICATION_REQUIRED")
            if args.command in {"vision-test", "align-test", "pregrasp-test", "approach-test", "pick-test", "place-test", "pick-place"}:
                cfg.verify_measured_calibration()
            if args.command == "candidate-vision-test":
                if args.visualize or args.save_frame:
                    raise ArmError("CANDIDATE_VISUALIZATION_UNAVAILABLE")
                if cfg.calibration.calibration_source != "measured":
                    raise ArmError("HAND_EYE_UNAVAILABLE", "measured candidate required")
                cfg.candidate_tcp_from_camera
                result["candidate_only"] = True
                result["absolute_accuracy_verified"] = False
            if args.command == "gripper-test" and cfg.gripper.test_mode == "force_fixture" and not cfg.safety.gripper_fixture_verified:
                raise ArmError("GRIPPER_FIXTURE_UNVERIFIED")
            if args.command in {"place-test", "pick-place"} and cfg.placement.offset_m < 0 and (
                not cfg.safety.negative_release_offset_verified or not args.authorize_negative_release
            ):
                raise ArmError("NEGATIVE_RELEASE_UNAUTHORIZED")
            if args.command in {"place-test", "pick-place"} and cfg.placement.offset_m < 0 and (
                cfg.motion.contact_allowance_m < abs(cfg.placement.offset_m)
            ):
                raise ArmError("NEGATIVE_RELEASE_ALLOWANCE")
        if args.command == "diagnose":
            result["diagnostics"] = diagnose(cfg)
        with ExitStack() as stack:
            canceled = stack.enter_context(cancellation_signal())
            if args.command in {"dry-run", "self-test"}:
                from .offline import replay
                arm, camera = replay(cfg)
            else:
                if args.command in {"read-pose", "motion-test", "gripper-test", "gripper-status-test", "vision-test", "candidate-vision-test",
                                    "align-test", "pregrasp-test", "approach-test", "pick-test", "place-test", "pick-place"}:
                    if not cfg.robot_ip:
                        raise ArmError("ROBOT_IP_REQUIRED")
                    stack.enter_context(controller_lock(cfg.robot_ip))
                    arm = XArm.connect(
                        cfg,
                        authorize=lambda: require_authorization(cfg.safety.arm_motion_enabled, args.authorize_arm, canceled=canceled),
                        gripper_authorize=lambda: require_authorization(cfg.safety.gripper_motion_enabled, args.authorize_gripper, canceled=canceled),
                    )
                    arm.supervised = args.supervised
                    arm.continuous_paths = args.planned_short_legs
                    if args.planned_observation_yaw is not None:
                        arm.chain_canceled = canceled
                        arm.diagnose_remote_tcp = False
                    arm.supervised_pick_test = (args.supervised and args.command in {"pick-test", "pick-place"}
                                                and cfg.trial.verification_mode == "manual")
                    stack.callback(arm.disconnect)
                camera = None
                if args.command in {"camera-test", "vision-test", "candidate-vision-test", "align-test", "pregrasp-test", "approach-test",
                                    "pick-test", "place-test", "pick-place"}:
                    camera = D435(cfg.camera.serial, width=cfg.camera.width, height=cfg.camera.height, fps=cfg.camera.fps)
                    camera.start()
                    stack.callback(camera.stop)
                    if args.command == "pick-place":
                        try:
                            camera.capture(cfg.vision.frame_timeout_s)
                        except ArmError as error:
                            if error.code not in {"CAMERA_TIMEOUT", "STALE_FRAME"}:
                                raise
                            if canceled():
                                raise ArmError("JOB_CANCELED") from error
                            emit({"stage": "camera_startup", "event": "retry", "error_code": error.code})
                            camera.stop()
                            camera.start()
                            camera.capture(cfg.vision.frame_timeout_s)
                        if args.preview_dir is not None:
                            from .preview import publish
                            stack.enter_context(publish(args.preview_dir, "d435", nullcontext(camera.preview_rgb),
                                                        rgb=True))
            if arm is not None:
                arm.emit = emit
                def stop_on_exception():
                    if sys.exc_info()[0] is not None and (
                        getattr(arm, "activated", False) or getattr(arm, "gripper_activated", False)
                    ):
                        try:
                            stop_state["stop_confirmed"] = bool(arm.stop())
                        except Exception as error:
                            stop_state.update(stop_confirmed=False, stop_error=str(error))
                stack.callback(stop_on_exception)
            if (args.command in {'gripper-test', 'approach-test'} and args.supervised
                    and cfg.gripper.verified_max_force is None):
                arm._idle()
                expected = f'FORCE {cfg.gripper.force}'
                action = '本次仅张开夹爪' if args.command == 'approach-test' else '确认测试物体与夹爪'
                print(f'夹持力命令尚未验收，{action}，同意执行请输入 {expected}：', flush=True)
                while not canceled():
                    if select.select([sys.stdin], [], [], .1)[0]:
                        if sys.stdin.readline().strip() == expected:
                            arm.supervised_force_authorized = True
                        break
                if not arm.supervised_force_authorized or canceled():
                    raise ArmError('GRIPPER_FORCE_UNVERIFIED')
            if args.command == "diagnose":
                pass
            elif args.command == "read-pose":
                result["tcp_pose_m"] = arm.read_tcp_pose()
                result["joint_angles_rad"] = arm.read_joint_angles()
                while args.follow and not canceled():
                    sample = {"tcp_pose_m": arm.read_tcp_pose(), "joint_angles_rad": arm.read_joint_angles()}
                    emit({"stage": "read-pose", **sample})
                    print(json.dumps(sample, default=serializable), flush=True)
                    time.sleep(.2)
            elif args.command == "camera-test":
                frame = camera.capture(2)
                result["camera"] = {"intrinsics": frame.k, "distortion": frame.distortion,
                                    "valid_depth_fraction": float(np.isfinite(frame.depth_m).mean())}
            elif args.command == "motion-test":
                if cfg.motion.motion_test_delta_m is None:
                    raise ArmError("MOTION_TEST_DELTA_REQUIRED")
                arm.initialize_motion()
                goal = translated(arm.read_tcp_pose(), cfg.motion.motion_test_delta_m)
                arm.move_pose(goal, cfg.motion.speed_m_s)
                result["motion_completed"] = True
            elif args.command == "gripper-test":
                def sample_g2(stage, **details):
                    if not args.g2_enable_probe:
                        return
                    if canceled():
                        raise ArmError('CANCELED')
                    row = {'stage': 'g2_enable_probe', 'event': stage, **details, **arm.g2_probe_sample()}
                    emit(row)
                    print(json.dumps(row, ensure_ascii=False), flush=True)
                    if row['fault']:
                        raise ArmError('GRIPPER_FEEDBACK_INVALID', f"fault={row['fault']}")

                sample_g2('before_enable')
                arm.initialize_gripper()
                sample_g2('after_enable')
                arm.open_gripper()
                sample_g2('open')
                arm.grip_position(cfg.gripper.close_mm)
                closed_at = arm.clock()
                sample_g2('close', elapsed_s=0.)
                if args.g2_enable_probe:
                    while arm.clock() - closed_at < 3.:
                        if canceled():
                            raise ArmError('CANCELED')
                        arm.pause(min(.25, max(0., closed_at + 3. - arm.clock())))
                        if arm.clock() - closed_at < 3.:
                            sample_g2('hold', elapsed_s=arm.clock() - closed_at)
                    sample_g2('held_3s', elapsed_s=arm.clock() - closed_at)
                position = arm.read_gripper_position()
                mode = 'object' if args.gripper_object else cfg.gripper.test_mode
                if mode == "object":
                    arm.check_held()
                elif mode == "empty" and abs(position - cfg.gripper.close_mm) > cfg.gripper.tolerance_mm:
                    raise ArmError("GRIPPER_EMPTY_CLOSE_FAILED")
                result["gripper_mm"] = position
                result["gripper_test_mode"] = mode
                result["force_command"] = cfg.gripper.force
            elif args.command == "gripper-status-test":
                result["gripper"] = arm.gripper_status()
            else:
                def confirm_lift():
                    print('确认物体已离开台面后输入 CONFIRM LIFTED：', flush=True)
                    while not canceled():
                        if select.select([sys.stdin], [], [], .1)[0]:
                            return sys.stdin.readline().strip() == 'CONFIRM LIFTED'
                    return False
                def confirm_motion(stage, start, goal):
                    path = flow._stage_paths.get(stage, [start, goal])
                    if args.auto_once or (args.confirm_grasp_only and stage != 'grasp_approach'):
                        emit({'stage': stage, 'event': 'auto_once_motion' if args.auto_once else 'automatic_motion',
                              'planned_tcp_m': [pose.tolist() for pose in path]})
                        return not canceled()
                    print(json.dumps({'stage': stage, 'planned_tcp_m': [pose.tolist() for pose in path]},
                                     ensure_ascii=False), flush=True)
                    if args.confirm_grasp_only:
                        print('确认夹指对准工件、下降及后续搬运路线有净空后，输入 GRASP。'
                              '试提检查通过后将自动放置。', flush=True)
                        response = wait_for_grasp_confirmation(canceled)
                        if canceled():
                            response = 'canceled'
                        approved = response == 'approved'
                        emit({'stage': stage, 'event': 'grasp_confirmation', 'approved': approved, 'input_status': response})
                        if approved:
                            actual, _ = arm.read_settled_pose()
                            if not flow._pose_matches(start, actual):
                                raise ArmError('START_POSE_CHANGED', 'TCP moved during grasp confirmation')
                        elif response == 'unexpected_input':
                            print('收到的确认内容与 GRASP 不匹配，本次抓取已取消。', flush=True)
                        elif response == 'input_closed':
                            print('终端输入已关闭，未收到完整的 GRASP 确认。', flush=True)
                        return approved
                    if stage == 'align':
                        print('该阶段后续 RGB 修正会自动执行，请持续监督。', flush=True)
                    if stage == 'release':
                        print('松爪前确认底座已平稳落台，无悬空、偏斜或线缆牵拉。确认后输入 MOVE 松爪。', flush=True)
                    elif stage == 'trial_lift_motion' and arm.supervised_pick_test:
                        print('确认工件持续夹紧且试提路径有净空后输入 MOVE：', flush=True)
                    else:
                        print('确认实际路径和净空后输入 MOVE：', flush=True)
                    while not canceled():
                        if select.select([sys.stdin], [], [], .1)[0]:
                            line = sys.stdin.readline()
                            if not line:
                                return False
                            if line.strip():
                                return line.strip() == 'MOVE'
                    return False
                flow = PickPlace(cfg, arm, camera, emit, canceled,
                                 allow_negative_release=args.authorize_negative_release or args.command in {"dry-run", "self-test"},
                                 confirm_lift=confirm_lift if args.command not in {"dry-run", "self-test"} else arm.confirm_lift,
                                 confirm_motion=confirm_motion if args.supervised else None,
                                 auto_once=automatic_trial, planned_observation_yaw=args.planned_observation_yaw,
                                 short_legs=args.planned_short_legs,
                                 planned_observation_style=args.planned_observation_style,
                                 planned_grasp_flip=args.planned_grasp_flip, planned_route=args.planned_route)
                if args.command == "vision-test" and (args.visualize or args.save_frame):
                    from .visual_debug import render, save_frame
                    import cv2
                    saved_first = False
                    while True:
                        sample = arm.read_settled_pose()
                        details = {}
                        frame = flow._observe(sample, cfg.vision.frame_timeout_s, details)
                        try:
                            obs = flow.tracker.estimate(frame, sample[0] @ cfg.tcp_from_camera, None, cfg.vision)
                            error = None
                        except ArmError as failure:
                            if not args.visualize:
                                raise
                            obs, error = None, failure.code
                        rgb, depth, metadata = render(frame, obs, cfg)
                        if error:
                            cv2.putText(rgb, error, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 255), 2)
                            metadata["vision_error"] = error
                        emit({"stage": "vision-test", **details, **metadata})
                        if args.save_frame and not saved_first:
                            save_frame(directory, frame, rgb, depth, metadata)
                            saved_first = True
                        if not args.visualize or canceled():
                            break
                        cv2.imshow("AIDROL RGB", rgb)
                        cv2.imshow("AIDROL depth", depth)
                        key = cv2.waitKey(1) & 0xff
                        if key == ord("s"):
                            save_frame(directory, frame, rgb, depth, metadata)
                        if key in (ord("q"), 27):
                            break
                    if args.visualize:
                        cv2.destroyAllWindows()
                elif args.command == "candidate-vision-test":
                    observation = flow.candidate_vision_test()
                    result["marker_id"] = observation.marker_id
                    result["marker_pose_base_m"] = observation.pose
                    result["marker_depth_m"] = observation.depth_m
                elif args.command == "place-test":
                    from .continuation import load_pick_record, claim_pick_record
                    if not args.pick_run_id:
                        raise ArmError("PICK_RUN_ID_REQUIRED")
                    flow.check_placement_permission()
                    saved = load_pick_record(args.logs, args.pick_run_id, cfg)
                    flow.validate_pick_record(saved.record)
                    claim_pick_record(args.logs, args.pick_run_id, cfg, saved)
                    result.update(flow.place_test(saved.record))
                elif args.command in {"pick-place", "dry-run", "self-test"}:
                    if args.confirm_grasp_only:
                        print('机械臂将自动到观察位、对准并转腕，到工件上方后暂停等待 GRASP。', flush=True)
                    result.update(flow.pick_place())
                    if args.park_negative_y:
                        result['park_completed'] = False
                        result.update(flow.park_after_release())
                else:
                    value = getattr(flow, args.command.replace("-", "_"))()
                    if args.command == "pick-test":
                        from .continuation import save_pick_record
                        save_pick_record(directory, run_id, cfg, value)
                        result.update(value.to_dict(), object_gripped=flow.object_gripped,
                                      lift_completed=flow.lift_completed, object_lifted=flow.object_lifted,
                                      grasp_verified=flow.grasp_verified,
                                      verification_method='operator_confirmation' if cfg.trial.verification_mode == 'manual' else 'rgbd')
                    elif args.command == 'approach-test':
                        result.update(value, motion_completed=True)
                    elif value is not None:
                        emit({"stage": args.command, "event": "result", "value": str(value)})
            result["status"] = "ok"
    except (Exception, KeyboardInterrupt) as error:
        result.update(status="failed", error_code=getattr(error, "code", type(error).__name__), error=str(error))
        result.update(stop_state)
        if hasattr(error, 'preview_failure'):
            result["preview_failure"] = error.preview_failure
        if flow is not None:
            result.update(grasp_verified=flow.grasp_verified, motion_completed=flow.motion_completed,
                          object_gripped=flow.object_gripped, lift_completed=flow.lift_completed, object_lifted=flow.object_lifted)
            preview = result.get('preview_failure') or {}
            if flow.object_gripped:
                result['operator_warning'] = (
                    '夹爪可能仍在夹持工件，未确认放置。请勿直接复位、重跑或松爪，按现场持件停机流程处理。')
            elif preview.get('check_result') == 255:
                result['operator_warning'] = (
                    f"控制器预检 {preview['segment']} 用时 {preview['check_seconds']:.3f} 秒后返回 255，"
                    "未执行该段。请核对现场和停机状态。")
            if 'operator_warning' in result and 'measured_chain_start_xyz_mm' in preview:
                measured_z = preview['measured_chain_start_xyz_mm'][2]
                target_z = preview['xyz_mm'][2]
                result['operator_warning'] += (
                    f'本次预检开始时实测 TCP Z 为 {measured_z:.2f} mm，'
                    f'报错中的 Z={target_z:.2f} mm 为预检目标。')
    if automatic_trial:
        result.update(verification_method='g2_hold_after_trial_lift',
                      lift_completed=bool(flow and flow.lift_completed), object_lifted=False)
    if args.auto_once:
        result["operator_confirmation_skipped"] = True
    (directory / "result.json").write_text(json.dumps(result, default=serializable, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, default=serializable, ensure_ascii=False))
    if 'operator_warning' in result:
        print(result['operator_warning'], file=sys.stderr, flush=True)
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
