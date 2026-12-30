"""MZI bench entry point and screen operations for supervised experiments."""
import argparse
from contextlib import ExitStack, closing, contextmanager
from copy import deepcopy
from itertools import combinations
import json
from math import dist
from os import environ
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

import id1_task as bench
from arm.bench_layout import require_mzi_layout
from arm.camera import FreshFrames
from arm.config import load_config
from arm.geometry import ArmError, checked_transform, rotation_error
from arm.m02 import GAP_MM, pickup_reach_warnings
from arm.network_camera import configured_d435, hik_frames
from arm.problem import base_radius, scene_inventory
from arm.safety import cancellation_signal, controller_lock, require_authorization
from arm.xarm import XArm
from overhead_locator import OverheadCalibration, OverheadMarker, locate_many, hik_preview_source

PROBLEM = bench.ROOT.parents[1] / 'configs/probe/mzi.json'
SETTINGS = bench.LOCAL / 'mzi-d435-intrinsics.json'
TEACH = bench.SITE / 'mzi-observation'
IDS = {1, 2, 4, 5, 21, 22}


def read_problem(path):
    problem = json.loads(path.read_text())
    if set(scene_inventory(problem)) != IDS or set(problem['assembly_order']) != IDS:
        raise ValueError('MZI 需要六个可搬运顶标')
    if problem['markers']['2']['target'] != problem['screen_positions']['near']:
        raise ValueError('初始装配时 ID02 必须以 Near 为目标')
    return problem


def configure_cameras(problem):
    source = problem.get("camera_source", "network")
    if source == "usb":
        for key in ("MZI_HIK_URL", "MZI_D435_URL", "MZI_D435_INTRINSICS"):
            environ.pop(key, None)
        return
    if source != "network":
        raise ValueError(f"未知相机来源 {source}")
    environ.update(MZI_HIK_URL=problem['network']['hik_url'],
                   MZI_D435_URL=problem['network']['d435_url'], MZI_D435_INTRINSICS=str(SETTINGS))


def target_xy(target):
    return [target['x_mm'], target['y_mm']]


def inside(observation, target, workflow):
    turn = abs((observation['yaw_deg'] - target['yaw_deg'] + 180.) % 360. - 180.)
    return (dist(observation['xy_mm'], target_xy(target)) <= workflow['scene_match_xy_mm']
            and turn <= workflow['scene_match_yaw_deg'])


def single_screen_problem(problem, destination):
    result = deepcopy(problem)
    mount = result['overhead']['base_mounting_height_mm']
    result['fixed_markers'] = [
        dict(marker_id=int(key), xy_mm=target_xy(spec['target']), yaw_deg=spec['target']['yaw_deg'],
             base_z_mm=spec['height_above_table_mm'] - mount, marker_size_mm=spec['marker_size_mm'],
             base_size_mm=spec['base_size_mm'])
        for key, spec in result['markers'].items() if key != '2'
    ]
    result['assembly_order'] = [2]
    result['markers'] = {'2': result['markers']['2']}
    result['markers']['2']['target'] = result['screen_positions'][destination]
    return result


def check_configuration(problem):
    issues = []
    radii = {}
    for key, spec in problem['markers'].items():
        try:
            radii[int(key)] = base_radius(int(key), spec)
        except ValueError as error:
            issues.append(str(error))
    for position in ('near', 'far'):
        targets = {int(k): v['target'] for k, v in problem['markers'].items()}
        targets[2] = problem['screen_positions'][position]
        for marker, target in targets.items():
            x, y = target_xy(target)
            radius = radii.get(marker, 0.)
            limits = problem['workspace_mm']
            if not (limits['x'][0] <= x - radius <= x + radius <= limits['x'][1]
                    and limits['y'][0] <= y - radius <= y + radius <= limits['y'][1]):
                issues.append(f'{position} ID{marker:02d} 占位超出工作区')
        for a, b in combinations(radii, 2):
            if dist(target_xy(targets[a]), target_xy(targets[b])) < radii[a] + radii[b] + GAP_MM:
                issues.append(f'{position} ID{a:02d} 与 ID{b:02d} 目标间距不足')
        if set(radii) == IDS:
            try:
                require_mzi_layout(problem, {i: target_xy(t) for i, t in targets.items()},
                                   radii, gap_mm=GAP_MM)
            except ValueError as error:
                issues.append(f'{position} {error}')
    if problem['registration_status'] != 'confirmed':
        issues.append('实机布局基准尚未确认')
    if problem['camera_crosscheck_verified'] is not True:
        issues.append('相机交叉验证尚未通过')
    return list(dict.fromkeys(issues))


def config():
    return load_config(bench.LOCAL / 'task-tcp172.yaml', bench.LOCAL / 'hardware-tcp172.yaml',
                       bench.CALIBRATION)


def wrist_camera(cfg):
    return configured_d435(cfg.camera.serial, width=cfg.camera.width, height=cfg.camera.height,
                           fps=cfg.camera.fps)


def report_layout(problem, rows):
    """Read-only diagnostics. Partial scans cannot establish target acceptance."""
    workflow = problem['workflow']
    print(f"默认目标容差为 XY ≤ {workflow['scene_match_xy_mm']:g} mm、偏航 ≤ "
          f"{workflow['scene_match_yaw_deg']:g}°。以下偏差按实测减目标计算，单件读数仅供参考。")
    pending = {}
    for marker in sorted(IDS):
        if marker not in rows:
            print(f"ID{marker:02d} 未识别")
            continue
        row = rows[marker]
        goal = problem['markers'][str(marker)]['target']
        dx, dy = np.subtract(row['xy_mm'], target_xy(goal))
        yaw = (row['yaw_deg'] - goal['yaw_deg'] + 180.) % 360. - 180.
        matched = inside(row, goal, workflow)
        if not matched:
            pending[marker] = row
        retention = ''
        if marker in bench.MZI_RIGHT_LIMITS:
            xy_limit, yaw_limit = bench.MZI_RIGHT_LIMITS[marker]
            accepted = dist(row['xy_mm'], target_xy(goal)) <= xy_limit and abs(yaw) <= yaw_limit
            retention = (f"　--keep-placed 01 04 22 下{'可原位保留' if accepted else '超出保留范围'}"
                         f"（{xy_limit:g} mm / {yaw_limit:g}°）")
        print(f"ID{marker:02d} {'容差内' if matched else '未到位'}　"
              f"XY 差 {dist(row['xy_mm'], target_xy(goal)):.2f} mm"
              f"（ΔX {dx:+.2f}、ΔY {dy:+.2f}），偏航差 {yaw:+.2f}°{retention}")
    for note in pickup_reach_warnings(pending):
        print("取料余量不足，本轮不能直接启动。", note)


def scan(problem, out, *, report_targets=False):
    overhead = problem['overhead']
    mount = overhead['base_mounting_height_mm']
    calibration = OverheadCalibration.load(bench.SITE, mount)
    inventory = scene_inventory(problem)
    locators = [OverheadMarker(calibration, problem['marker_dictionary'], marker,
                               spec['height_above_table_mm'] - mount if 'target' in spec else spec['base_z_mm'],
                               marker_size_mm=spec['marker_size_mm']) for marker, spec in inventory.items()]
    rows = locate_many(locators, overhead['camera_index'], overhead['exposures_us'], out, keep_full=True)
    reference = {str(marker): row for marker, row in rows.items()}
    if report_targets:
        print('海康原始测量', out / 'overhead.json')
        report_layout(problem, rows)
    bench.check_debug_scene(problem, reference, rows)
    bench.check_exposure_consistency(rows, problem['workflow'])
    from mzi_survey import render
    path = out / 'hik-100000.png'
    photo = cv2.imread(str(path if path.exists() else out / 'overhead-full.jpg'))
    render(out, photo, rows, problem, calibration)
    print('实拍叠图', out / 'mzi-layout.png')
    print('等比例平面图', out / 'mzi-plan-view.png')
    for marker, row in rows.items():
        print(f"ID{marker:02d} XY={np.round(row['xy_mm'], 2).tolist()} yaw={row['yaw_deg']:.2f}")
    return rows


def run_batch(problem, out, *, execute, screen=None):
    issues = check_configuration(problem)
    if issues:
        raise ValueError('、'.join(issues))
    rows = scan(problem, out)
    task = problem
    if screen:
        task = single_screen_problem(problem, screen)
        for fixed in task['fixed_markers']:
            target = problem['markers'][str(fixed['marker_id'])]['target']
            if not inside(rows[fixed['marker_id']], target, problem['workflow']):
                raise ValueError(f"ID{fixed['marker_id']:02d} 未在装配目标处")
        if inside(rows[2], problem['screen_positions'][screen], problem['workflow']):
            print(f'光屏已在 {screen}')
            return 0
        origin = 'near' if screen == 'far' else 'far'
        if not inside(rows[2], problem['screen_positions'][origin], problem['workflow']):
            raise ValueError('光屏不在 Near 或 Far 的容差内')
    path = out / 'mzi-problem.json'
    reference = out / 'reference.json'
    bench.write_json(path, task)
    bench.write_json(reference, {str(k): v for k, v in rows.items()})
    args = ['run' if execute else 'plan', '--problem', str(path), '--adaptive-m02',
            '--smooth', '--measured-pickups', '--scene-reference', str(reference)]
    if execute:
        args.append('--batch-auto')
    return bench.main(args)


def calibration_identity(cfg, problem):
    import hashlib
    return {'tcp': cfg.robot.tcp_offset_mm_deg, 'hand_eye': cfg.verify_measured_calibration().tolist(),
            'overview': hashlib.sha256((bench.SITE / 'hik_camera_to_base.json').read_bytes()).hexdigest(),
            'intrinsics': hashlib.sha256(SETTINGS.read_bytes()).hexdigest(),
            'target': problem['screen_positions']}


def save_rgb(out, frame, pose, joints, screen, cfg):
    image = out / 'screen.png'
    if not cv2.imwrite(str(image), cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(f'无法保存 {image}')
    result = dict(image=str(image), frame_id=frame.number, timestamp_s=frame.timestamp_s,
                  screen=screen, tcp=pose.tolist(), tcp_xyz_mm=(pose[:3, 3] * 1000).tolist(),
                  tcp_rpy_deg=Rotation.from_matrix(pose[:3, :3]).as_euler('xyz', degrees=True).tolist(),
                  joints_rad=np.asarray(joints).tolist(), camera_serial=cfg.camera.serial,
                  image_size=list(frame.rgb.shape[1::-1]), K=frame.k.tolist(),
                  distortion=frame.distortion, distortion_model=frame.distortion_model)
    bench.write_json(out / 'screen.json', result)
    return result


def capture_screen_rgb(camera, arm, cfg, screen, out):
    pose, settled = arm.read_settled_pose()
    joints = arm.read_joint_angles()
    frame = FreshFrames(camera).capture_rgb(settled, timeout=3.)
    after, _ = arm.read_settled_pose()
    if np.linalg.norm(after[:3, 3] - pose[:3, 3]) > .0005 or rotation_error(after, pose) > .005:
        raise ArmError('STALE_FRAME', 'RGB 采集期间机械臂姿态发生变化')
    return save_rgb(out, frame, pose, joints, screen, cfg)


@contextmanager
def connect_arm(cfg, authorize=None):
    with controller_lock(cfg.robot_ip):
        arm = XArm.connect(cfg, authorize=authorize)
        try:
            arm.supervised = True
            arm._check_configured_setup()
            yield arm
        finally:
            arm.disconnect()


def teach_screen(problem, screen, out):
    rows = scan(problem, out)
    if not inside(rows[2], problem['screen_positions'][screen], problem['workflow']):
        raise ValueError(f'光屏未位于 {screen}')
    cfg = config()
    with ExitStack() as stack:
        arm = stack.enter_context(connect_arm(cfg))
        camera = wrist_camera(cfg)
        camera.start(rgb_only=True)
        stack.callback(camera.stop)
        result = capture_screen_rgb(camera, arm, cfg, screen, out)
    result.update(calibration=calibration_identity(cfg, problem), screen_tag=rows[2])
    TEACH.mkdir(parents=True, exist_ok=True)
    bench.write_json(TEACH / f'{screen}.json', result)
    return result


def observe_screen(problem, screen, out, *, preview=False):
    taught = TEACH / f'{screen}.json'
    if not taught.is_file():
        raise ValueError(f'{screen} 尚未示教')
    issues = check_configuration(problem)
    if issues:
        raise ValueError('、'.join(issues))
    cfg = config()
    record = json.loads(taught.read_text())
    if record['calibration'] != calibration_identity(cfg, problem):
        raise ValueError('配置或标定已变更，请重新示教')
    rows = scan(problem, out)
    for key, item in problem['markers'].items():
        target = problem['screen_positions'][screen] if key == '2' else item['target']
        if not inside(rows[int(key)], target, problem['workflow']):
            raise ValueError(f'ID{int(key):02d} 未在本轮观察布局的目标位置')
    goal = checked_transform(np.array(record['tcp']))
    with ExitStack() as stack:
        canceled = stack.enter_context(cancellation_signal())
        allowed = False
        arm = stack.enter_context(connect_arm(cfg, lambda: require_authorization(
            cfg.safety.arm_motion_enabled, allowed, canceled=canceled)))
        arm.chain_canceled = canceled
        arm.diagnose_remote_tcp = False
        start, _ = arm.read_settled_pose()
        if abs(arm.read_gripper_position() - cfg.gripper.open_mm) > cfg.gripper.tolerance_mm:
            raise ValueError('请先确认夹爪为空且已张开')
        lift, approach = start.copy(), goal.copy()
        lift[2, 3] = approach[2, 3] = max(start[2, 3], goal[2, 3], cfg.motion.transfer_height_m)
        path = (start, lift, approach, goal)
        arm.check_path(path)
        bench.write_json(out / 'observation-path.json', [p.tolist() for p in path])
        camera = wrist_camera(cfg)
        camera.start(rgb_only=True)
        stack.callback(camera.stop)
        camera.capture_rgb(3.)
        if input('确认夹爪为空，检查光屏、相机、线缆及观察路径净空，输入 START ').strip() != 'START':
            raise ValueError('已取消观察移动')
        bench.check_debug_scene(problem, {str(k): v for k, v in rows.items()},
                                scan(problem, bench.log_directory('mzi-observe-confirm')))
        allowed = True
        arm.initialize_motion()
        arm.check_path(path)
        for previous, pose in zip(path, path[1:]):
            if not np.allclose(previous, pose, atol=1e-7, rtol=0):
                arm.move_pose(pose, min(.015, cfg.motion.speed_m_s), expected_start=previous)
        result = capture_screen_rgb(camera, arm, cfg, screen, out)
        if preview:
            view_rgb(camera, canceled=canceled)
        return result


def move_screen(problem, destination, out):
    return run_batch(problem, out, execute=True, screen=destination)


def view_rgb(camera, *, canceled=lambda: False):
    try:
        while not canceled():
            frame = camera.capture_rgb(3.)
            cv2.imshow('MZI D435', cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR))
            if cv2.waitKey(1) & 255 in (ord('q'), 27):
                return
    finally:
        cv2.destroyAllWindows()


def diagnostics(problem, command, out, *, preview=False):
    from time import monotonic
    usb = problem.get("camera_source") == "usb"
    if usb and command == "view-hik":
        cfg = problem["overhead"]
        try:
            with hik_preview_source(cfg["camera_index"], cfg["exposures_us"][0]) as fetch:
                while True:
                    image = fetch()
                    if image is None:
                        raise RuntimeError("海康取图超时")
                    cv2.imshow("MZI Hik", cv2.resize(image, (1000, 754)))
                    if cv2.waitKey(1) & 255 in (ord("q"), 27):
                        return
        finally:
            cv2.destroyAllWindows()
    if command == 'view-hik':
        with closing(hik_frames(problem['network']['hik_url'])) as frames:
            for image in frames:
                cv2.imshow('MZI Hik', cv2.resize(image, (1000, 754)))
                if cv2.waitKey(1) & 255 in (ord('q'), 27):
                    return
    cfg = config()
    camera = wrist_camera(cfg)
    started = monotonic()
    camera.start(rgb_only=command == 'view-d435')
    try:
        if usb:
            from time import sleep
            sleep(1.)  # Wait for RealSense clock and exposure.
        if command == 'view-d435':
            return view_rgb(camera)
        if usb:
            status = dict(source="usb", serial=cfg.camera.serial)
        else:
            from arm.network_camera import open_camera
            with open_camera(problem['network']['d435_url'] + 'status') as response:
                status = json.load(response)
        capture = FreshFrames(camera)
        if usb:
            frame = capture.capture(started, timeout=3.)
        else:
            frame = capture.capture(monotonic(), timeout=3.)
        paired = 1
        attempts = 1
        if command == 'check-rgbd':
            attempts = 5
            for _ in range(attempts - 1):
                try:
                    frame = camera.capture(1.)
                    paired += 1
                except ArmError as error:
                    if error.code != 'CAMERA_TIMEOUT':
                        raise
        depth = frame.depth_m
        valid = depth[np.isfinite(depth)]
        y, x = np.array(depth.shape) // 2
        region = depth[y - 10:y + 11, x - 10:x + 11]
        center = depth[y, x]
        info = dict(server=status, frame_id=frame.number, timestamp_s=frame.timestamp_s,
                    paired_frames=paired, requested_frames=attempts,
                    valid_fraction=float(np.isfinite(depth).mean()),
                    center_m=float(center) if np.isfinite(center) else None,
                    center_region_m=float(np.nanmedian(region)) if np.isfinite(region).any() else None,
                    median_m=float(np.median(valid)) if valid.size else None)
        if usb:
            expected = json.loads(SETTINGS.read_text())
            if (str(cfg.camera.serial) != expected["serial"]
                    or list(frame.rgb.shape[1::-1]) != expected["image_size"]
                    or not np.allclose(frame.k, expected["matrix"], atol=.01, rtol=0)
                    or not np.allclose(frame.distortion, expected["distortion"], atol=1e-6)
                    or str(frame.distortion_model).split(".")[-1] != expected["model"].split(".")[-1]):
                raise ValueError("D435 实机彩色内参与现场记录不一致")
            info.update(depth_id=camera.last_depth, depth_scale=camera.scale,
                        pair_delta_ms=abs(camera.last_depth_timestamp - frame.timestamp_s) * 1000,
                        K=frame.k.tolist(), image_size=list(frame.rgb.shape[1::-1]))
        bench.write_json(out / "rgbd.json", info)
        print(info)
        if not cv2.imwrite(str(out / 'rgb.png'), cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)):
            raise OSError('D435 彩色图保存失败')
        np.save(out / 'depth_m.npy', depth)
        if not valid.size or paired != attempts:
            raise ValueError(f'有效深度像素 {valid.size}，配对帧 {paired}/{attempts}')
        if command == 'check-rgbd' and preview:
            colored = cv2.applyColorMap(np.nan_to_num(depth * 127.5).clip(0, 255).astype(np.uint8),
                                        cv2.COLORMAP_TURBO)
            colored[~np.isfinite(depth)] = 0
            cv2.imshow('MZI RGB + depth', np.hstack((cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR), colored)))
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        if command == 'status':
            from overhead_locator import capture_overhead
            hik = problem["overhead"]
            with closing(capture_overhead(hik["camera_index"], hik["exposures_us"][:1])) as frames:
                image = next(frames, (None,))[0]
                if image is None:
                    raise RuntimeError("海康取图超时")
                print("Hik", image.shape[1::-1], "仅检查相机，未连接机械臂")
    finally:
        camera.stop()


def main(argv=None):
    parser = argparse.ArgumentParser(description='MZI 纯视觉调试，status 仅检查相机，不连接机械臂')
    parser.add_argument('command', choices=('check', 'status', 'view-hik', 'view-d435',
                                             'check-rgbd', 'locate', 'layout'))
    parser.add_argument('--problem', type=Path, default=PROBLEM)
    parser.add_argument('--image', type=Path, help='layout 使用已有海康全分辨率图，仅叠加台面目标')
    parser.add_argument('--preview', action='store_true', help='显示 RGB-D 诊断图')
    args = parser.parse_args(argv)
    if args.preview and args.command != 'check-rgbd':
        parser.error('--preview 仅用于 check-rgbd')
    if args.image is not None and args.command != 'layout':
        parser.error('--image 仅用于 layout')
    try:
        problem = read_problem(args.problem)
        configure_cameras(problem)
        if args.command == 'check':
            cfg = config()
            calibration_identity(cfg, problem)
            intr = json.loads(SETTINGS.read_text())
            if (str(cfg.camera.serial) != intr["serial"]
                    or [cfg.camera.width, cfg.camera.height] != intr["image_size"]):
                raise ValueError("D435 内参文件设备号或分辨率不匹配")
            OverheadCalibration.load(bench.SITE, problem['overhead']['base_mounting_height_mm'])
            print(bench.plan_michelson(problem=args.problem))
            issues = check_configuration(problem)
            for issue in issues:
                print('待核对', issue)
            return int(bool(issues))
        if args.image is not None:
            return bench.mark_michelson(args.image, args.problem)
        out = bench.log_directory(f'mzi-{args.command}')
        if args.command in ('locate','layout'):
            scan(problem, out, report_targets=args.command == 'layout' and problem.get('camera_source') == 'usb')
        else:
            return diagnostics(problem, args.command, out, preview=args.preview)
    except (OSError, ValueError, RuntimeError, KeyError, ArmError, subprocess.TimeoutExpired) as error:
        print(f'MZI 停止。{error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
