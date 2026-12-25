"""USB MZI: historical replay or one supervised, six-part Michelson direct run."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys

import cv2
import numpy as np

import id1_task as bench
import mzi
from arm.config import load_config
from arm.geometry import ArmError
from arm.problem import scene_inventory
from overhead_locator import OverheadCalibration, OverheadMarker, correct_single_corner, measure_markers, summarize

PROBLEM = mzi.PROBLEM.with_name('mzi-left-screen.json')
ROOT = bench.ROOT
LOGS = ROOT / 'logs'
HISTORY = LOGS / '20261222T043635430453Z-05-observe'
STATUS = LOGS / '20261222T044821668075Z-05-corrected-static' / 'status.json'
ARTIFACTS = ROOT.parents[2]
BOARD = ARTIFACTS / 'hik-registration-20261222/candidate-20261222/static-validation-3-positions.json'
HARDWARE = ARTIFACTS / 'mzi-handoff-20261222/robot-arm-control/hardware/id1_pick_place/config/local/hardware-tcp172.yaml'
PENDING = bench.SITE / 'ik-restore-pending.json'


def read(path):
    return json.loads(path.read_text())


def hardware_profile():
    """Reuse the installed supervised profile only for this entry, without enabling any flags."""
    profile = HARDWARE.read_text()
    cfg = load_config(bench.LOCAL / 'task-tcp172.yaml', HARDWARE, bench.CALIBRATION)
    if profile != HARDWARE.read_text() or cfg.model_dump(exclude={'safety'}) != mzi.config().model_dump(exclude={'safety'}):
        raise ValueError('现场机械臂配置与 USB 设备、TCP 或运动参数不匹配')
    safety = cfg.safety
    if not (safety.arm_motion_enabled and safety.gripper_motion_enabled and safety.paths_verified
            and safety.stop_and_watchdog_verified and cfg.robot.unloaded.verified and cfg.robot.loaded.verified):
        raise ValueError('缺少现场运动、夹爪、路径、负载或停止保护授权')
    cfg.verify_measured_calibration()
    return profile


def evidence(problem):
    board = read(BOARD)
    for name in ('hik_intrinsics.npz', 'hik_camera_to_base.json'):
        if sha256((bench.SITE / name).read_bytes()).hexdigest() != board['candidate_sha256'][name]:
            raise ValueError('海康标定与三位置棋盘验证记录不匹配')
    cfg = mzi.config()
    cfg.verify_measured_calibration()
    intr = read(mzi.SETTINGS)
    if (intr['serial'] != str(cfg.camera.serial) or intr['image_size'] != [cfg.camera.width, cfg.camera.height]
            or problem['camera_source'] != 'usb' or problem['overhead']['base_mounting_height_mm'] != 8):
        raise ValueError('USB 设备、标定或基座安装高度不一致')
    if PENDING.exists():
        raise ValueError(f'上次 IK 参数恢复尚未确认，请先核对 {PENDING}')
    obs = read(HISTORY / 'observation-result.json')
    pair = read(LOGS / '20261222T040507904947Z-static-pair/crosscheck.json')
    errors = [obs['xy_gap_same_z_mm'], pair['xy_error_same_wrist_z_mm']]
    if (obs['id'] != 5 or pair['tag'] != 5 or obs['n_fused'] != 5 or obs['n_rgbd'] != 25
            or not all(0 <= v <= cfg.vision.coarse_limit_mm for v in errors)):
        raise ValueError('缺少有效的 05 顶标粗定位交叉验证')
    return dict(calibration=mzi.calibration_identity(cfg, problem), camera_hashes=board['candidate_sha256'],
                board_relative_rms_mm=board['pooled_192_corners']['candidate']['rms_mm'],
                id05_xy_differences_mm=errors, scope='仅作海康粗定位，D435 每件重新对中测深')


def site_review(problem, out, *, speed_160=False, native=False, speed_100=False, speed_200=False, speed_adaptive=False, speed_300=False):
    if speed_300 and (speed_100 or speed_160 or speed_200 or speed_adaptive or not native):
        raise ValueError('300/100 仅供独立的方案 A 原生六件批次使用')
    if ((speed_200 or speed_adaptive) and
            (speed_100 or speed_160 or not native or (speed_200 and speed_adaptive))):
        raise ValueError('200/80 仅供独立的方案 A 原生六件批次使用')
    if speed_100 and (speed_160 or not native):
        raise ValueError('100/50 仅供独立的方案 A 原生批次使用')
    data = evidence(problem)
    print(f"历史 05 同高度双相机 XY 差 {np.round(data['id05_xy_differences_mm'], 2)} mm。"
          "棋盘验证只覆盖相对几何，不能证明绝对抓取精度。")
    print("仅在现场已独立核对 Base 基准、相机与安装位置未变、认可两相机粗定位结果、"
          "确认光屏底座在顶标中心半径 75 mm 内，且 01 拖线及两块分光器朝向均已核对后继续。")
    confirmation = 'VERIFIED'
    if speed_100 or speed_200 or speed_adaptive or speed_300:
        if speed_300:
            rate = '300/100/200/40/20'
            print('本批在 Z400 高位横移和独立转腕采用 300 mm/s、100°/s 上限，包含持件横移。'
                  '空爪高位横移加速度上限 150 mm/s²，持件高位横移 60 mm/s²。')
        elif speed_200 or speed_adaptive:
            rate = '200/80/100/10' if speed_adaptive else '200/80'
            print('本批在 Z400 高位横移和独立转腕采用 200 mm/s、80°/s 上限，包含持件横移。'
                  '空爪高位横移加速度上限 150 mm/s²，持件高位横移 60 mm/s²。')
        else:
            rate = '100/50'
            print('本批仅在 Z400 高位横移和独立转腕采用 100 mm/s、50°/s 上限，包含持件横移。'
                  '高位横移加速度上限 30 mm/s²。')
        if speed_300:
            print('空爪下降至抓取上方、试提通过后的持件上升及持件下降按段选速，最高 200 mm/s，'
                  '加速度上限 30 mm/s²。抓取前最后 40 mm 最高 40 mm/s、20 mm/s²。'
                  '试提及最终落台最高 20 mm/s。试提后停稳验抓，通过后才搬运。首拍回位和回撤沿用原速。'
                  '请单独核实抓取接近、试提、持件制动和落台接触已在该档完成验收。')
        elif speed_adaptive:
            print('空爪下降至抓取上方、试提通过后的持件上升及持件下降按段选速，最高 100 mm/s，'
                  '加速度上限 30 mm/s²。抓取前最后 40 mm 上限 10 mm/s。'
                  '首拍回位、试提、最终落台和回撤沿用原速。')
        else:
            print('首拍回位及近台沿用原速。')
        print('关节加速度上限 0.5 rad/s²。'
              '仅在现场已独立验收该档的载荷、制动距离、跟随误差及腕部线缆净空后继续。未经验证请回车退出。')
        print('启动时核对空爪和控制器。符合条件时仅清理残留 W14 或将状态 5 恢复到待机。'
              '空爪抓取上方可能使用七轴联动弧线，核对肘部及腕线扫掠空间。')
        if native:
            print('六件启动前请确认 G2 空载、指间无物。PHOTO 后可自动把已张开且超过 77 mm 的空爪调到 75 mm，再回首拍位。')
        confirmation = f'VERIFIED {rate}'
    if speed_160:
        print('本批改用 Z400 高位 160 mm/s、关节 45°/s，包含持件平移。超过基础配置的 100 mm/s。'
              '仅在现场已独立验收此速度下的载荷、制动距离、跟随误差和线缆净空后继续。未经验证请回车退出。')
        confirmation = 'VERIFIED 160/45'
        if native:
            print('原生高速档的空爪高位横移加速度为 90 mm/s²。仅在该加速度也已完成现场验收时继续。')
            confirmation = 'VERIFIED 160/45/90'
    if input(f"上述条件均已实际验收请输入 {confirmation}，否则回车退出：").strip() != confirmation:
        raise ValueError('本轮未验收，不启动')
    task = deepcopy(problem)
    task.update(registration_status='confirmed', camera_crosscheck_verified=True)
    issues = mzi.check_configuration(task)
    if issues:
        raise ValueError('、'.join(issues))
    bench.write_json(out / 'site-review.json', dict(data, operator_verified=True, speed_160=speed_160,
                     speed_100=speed_100, speed_200=speed_200, speed_adaptive=speed_adaptive, speed_300=speed_300,
                     native_fast_empty=bool(native and speed_160),
                     profile=str(HARDWARE), problem_sha256=sha256(PROBLEM.read_bytes()).hexdigest()))
    return task


def direct(problem, *, fast_z=False, fast_empty=False, keep_placed=(), sim_control=False, unified=False,
           speed_160=False, native_scope=None, speed_100=False, speed_200=False, speed_adaptive=False, speed_300=False):
    if speed_300 and (speed_100 or speed_160 or speed_200 or speed_adaptive or native_scope != 'six' or not unified):
        raise ValueError('300/100 仅供独立的方案 A 原生六件批次使用')
    if ((speed_200 or speed_adaptive) and
            (speed_100 or speed_160 or native_scope != 'six' or not unified or (speed_200 and speed_adaptive))):
        raise ValueError('200/80 仅供独立的方案 A 原生六件批次使用')
    if speed_100 and (speed_160 or native_scope is None or not unified):
        raise ValueError('100/50 仅供独立的方案 A 原生批次使用')
    if native_scope is not None and (native_scope not in ('21','six') or not unified):
        raise ValueError('方案 A 仅接受 21 或 six 的监督批次')
    if speed_160 and not unified:
        raise ValueError('--speed-160 需要 --unified')
    keep_placed = tuple(keep_placed)
    if (len(set(keep_placed)) != len(keep_placed)
            or any(type(i) is not int or i not in mzi.IDS for i in keep_placed)):
        raise ValueError('请为 --keep-placed 指定不重复的 MZI 器件编号')
    if not sys.stdin.isatty():
        raise ValueError('需要现场交互终端')
    if unified and (not sim_control or not bench.SESSION_MZI_CRUISE.get() or keep_placed or fast_z or fast_empty):
        raise ValueError('统一控制档仅允许六件完整批次，不可叠加提速或保留参数')
    profile = hardware_profile()
    out = bench.log_directory('mzi-autoarm' if native_scope else 'mzi-six-direct')
    if native_scope:
        print('方案 A 实机。' + ('只搬 ID21，另五件保持原位。' if native_scope=='21' else '处理六件，跳过已到位器件。')
              + '空爪高位走弧线，校核范围 Z399–435 mm，工具倾角最多 5°。持件用直线段。请核对镜架、载荷、线缆及整段扫掠净空。',flush=True)
    elif sim_control:
        if fast_empty or fast_z:
            raise ValueError('关节轨迹调试使用原始限速，请移除提速参数')
        print('关节轨迹试验模式。整批按实测起点规划，每段执行前复算并用控制器核对七轴路点。'
              '现场 START 后将实际抓放所有待搬器件。请先核对空爪全程、载荷和线缆净空。', flush=True)
    if fast_empty:
        print('空爪提速试验档。高位平移和净空上升最高 50 mm/s，抓前独立 J7 最高 14°/s。'
              '持件、近台、松爪后首段撤离和加速度均沿用原档。请核对空爪和腕部线缆。', flush=True)
    task = site_review(problem, out, native=bool(native_scope), speed_160=speed_160,
                       speed_100=speed_100, speed_200=speed_200, speed_adaptive=speed_adaptive, speed_300=speed_300)
    mzi.configure_cameras(task)
    # These are nominal tag planes, never pickup coordinates. The engine obtains
    # all pickup XY/yaw from its own fresh six-tag scan and checks again after START.
    reference = {}
    for i, part in scene_inventory(task).items():
        goal = part['target']
        reference[str(i)] = dict(marker_id=i, xy_mm=mzi.target_xy(goal), yaw_deg=goal['yaw_deg'],
                                 base_z_mm=part['height_above_table_mm']-task['overhead']['base_mounting_height_mm'])
    path, planes = out/'problem.json', out/'target-reference.json'
    bench.write_json(path, task)
    bench.write_json(planes, reference)
    if keep_placed:
        labels = '、'.join(f'ID{i:02d}' for i in keep_placed)
        limits = bench.mzi_keep_limits(keep_placed)
        if limits:
            summary = '，'.join(f'ID{i:02d} ≤ {xy:g} mm / {yaw:g}°' for i, (xy, yaw) in limits.items())
            print(f'原位保留右侧三件。{summary}。只从 02、05、21 中选择待搬件。'
                  '复拍仍按初扫位置检查 4 mm / 3°，保留件超差即停，不会补抓。', flush=True)
        else:
            print(f'保留 {labels}。初扫和 START 后复拍均须位于目标 4 mm、3° 以内，超差即停止。', flush=True)
    print('已到位的器件自动跳过。01 在右侧，02 在左侧 Near。'
          '海康须完整看到六个顶标。请保持激光关闭并在急停旁监督。', flush=True)
    args = ['run', '--problem', str(path), '--scene-reference', str(planes),
            '--measured-pickups', '--adaptive-m02', '--batch-auto', '--direct',
            '--smooth', '--speed-scale', '2', '--transit-only']
    if fast_z:
        args.append('--fast-z')
    token = bench.SESSION_HARDWARE.set(profile)
    high_token = bench.SESSION_MZI_SPEED_160.set(speed_160)
    rate100_token = bench.SESSION_MZI_SPEED_100.set(speed_100)
    rate200_token = bench.SESSION_MZI_SPEED_200.set(speed_200)
    adaptive_token = bench.SESSION_MZI_SPEED_ADAPTIVE.set(speed_adaptive)
    rate300_token = bench.SESSION_MZI_SPEED_300.set(speed_300)
    sim_token = bench.SESSION_SIM_CONTROL.set((path.resolve(), planes.resolve(), task) if sim_control else None)
    speed_token = bench.SESSION_MZI_FAST_Z.set((path.resolve(), planes.resolve(), task) if fast_z else None)
    empty_token = bench.SESSION_MZI_FAST_EMPTY.set((path.resolve(), planes.resolve(), task) if fast_empty else None)
    keep_token = bench.SESSION_MZI_KEEP_PLACED.set(
        (path.resolve(), planes.resolve(), task, keep_placed) if keep_placed else None)
    try:
        if unified:
            from arm.joint_trace import JointTrace
            from mzi_compare import compare_feedback
            base = mzi.config()
            trace = (JointTrace(out,base.robot_ip,native_scope=native_scope) if native_scope
                     else JointTrace(out,base.robot_ip))
            print('本批次七轴轨迹目录',out,flush=True)
            try:
                with trace.capture(base):
                    return bench.main(args)
            finally:
                if (out/'feedback.jsonl').exists():
                    try:
                        compare_feedback(out)
                    except Exception as error:
                        print('轨迹对比未完成，请保留原始日志。',error,file=sys.stderr)
        return bench.main(args)
    finally:
        bench.SESSION_MZI_KEEP_PLACED.reset(keep_token)
        bench.SESSION_MZI_FAST_EMPTY.reset(empty_token)
        bench.SESSION_MZI_FAST_Z.reset(speed_token)
        bench.SESSION_SIM_CONTROL.reset(sim_token)
        bench.SESSION_MZI_SPEED_300.reset(rate300_token)
        bench.SESSION_MZI_SPEED_ADAPTIVE.reset(adaptive_token)
        bench.SESSION_MZI_SPEED_200.reset(rate200_token)
        bench.SESSION_MZI_SPEED_100.reset(rate100_token)
        bench.SESSION_MZI_SPEED_160.reset(high_token)
        bench.SESSION_HARDWARE.reset(token)


def replay(problem):
    from six_layout import analyze
    from mzi_survey import render
    cal = OverheadCalibration.load(bench.SITE, problem['overhead']['base_mounting_height_mm'])
    locs = [OverheadMarker(cal, problem['marker_dictionary'], i,
                           part['height_above_table_mm']-problem['overhead']['base_mounting_height_mm'],
                           marker_size_mm=part['marker_size_mm']) for i, part in scene_inventory(problem).items()]
    sampled = {i: [] for i in mzi.IDS}
    for index, exposure in enumerate(problem['overhead']['exposures_us']):
        photo = cv2.imread(str(HISTORY / f'hik-{exposure}.png'))
        if photo is None:
            raise ValueError('缺少历史海康原图')
        readings = measure_markers(locs, photo)
        if set(readings) != mzi.IDS:
            raise ValueError('历史海康帧未完整识别六标')
        for i, row in readings.items():
            sampled[i].append(dict(row, exposure_us=exposure, frame_id=index))
    rows = {loc.marker_id: summarize(loc, correct_single_corner(loc, sampled[loc.marker_id])) for loc in locs}
    bench.check_exposure_consistency(rows, problem['workflow'])
    result = analyze(problem, rows, read(STATUS)[-1]['tcp'])
    result.update(history=str(HISTORY), tcp_source=str(STATUS))
    out = bench.log_directory('six-replay')
    bench.write_json(out / 'overhead.json', rows)
    bench.write_json(out / 'six-plan.json', result)
    render(out, photo, rows, problem, cal, historical=True)
    print("历史图像离线候选", result['order'], "先后约束", result['occupancy_precedence'])
    print("不连接设备，不作为本轮取料坐标。", out / 'mzi-plan-view.png')
    return int(result['order'] is None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='action', required=True)
    for name, note in [('check','离线核对现场文件'),('replay','离线重算历史六标布局'),
                       ('layout','仅海康复拍并叠加镜像目标，不连接机械臂'),
                       ('direct','现场六件直接模式，需交互验收和 START')]:
        command = subs.add_parser(name, help=note, allow_abbrev=False)
        if name == 'direct':
            command.add_argument('--speed-160', action='store_true',
                                 help='仅配合 --unified。高位空爪和持件平移上限 160 mm/s，关节 45°/s，需独立现场验收')
            command.add_argument('--unified', action='store_true',
                                 help='实机六件。共享仿真冗余控制、空爪避让、首尾海康、全程七轴记录')
            command.add_argument('--cruise', action='store_true',
                                 help='搭配 --sim-control 使用平滑加减速与匀速段，保留各阶段原上限')
            command.add_argument('--sim-control', action='store_true',
                                 help='现场七轴路点试验档，仍是实机完整抓放，不能叠加提速')
            command.add_argument('--fast-empty', action='store_true',
                                 help='空爪试验档。高位 XYZ 最高 50 mm/s，抓前独立转腕最高 14°/s，持件速度不变')
            command.add_argument('--fast-z', action='store_true',
                                 help='仅将光屏以外五件的上段升降从 20 提至 30 mm/s，试提与近台速度不变')
            command.add_argument('--keep-placed', type=int, choices=sorted(mzi.IDS), nargs='+',
                                 action='extend', metavar='ID',
                                 help='原位保留。仅组合 01 04 22 采用右侧三件目标容差，01/22 为 5 mm 与 3°，'
                                      '04 为 10 mm 与 4°。其他组合仍为 4 mm 与 3°。超差不补抓。')
    offline = subs.add_parser('sim-replay', help='只读历史记录，离线生成并验证六件七轴轨迹，不接设备')
    offline.add_argument('--cruise', action='store_true')
    offline.add_argument('--unified', action='store_true')
    offline.add_argument('--speed-160', action='store_true', help='离线测试统一档高位 160 mm/s、45°/s')
    offline.add_argument('--scene', choices=['1606','1601','1310','1413','1648','1830','1612'], default='1606',
                         help='1413 按右侧三件原位保留重放，其余为六件全程')
    observe_cmd = subs.add_parser('sim-observe', help='监督空爪验证，只到首件高位观察位停稳，不操作夹爪')
    observe_cmd.add_argument('--cruise', action='store_true')
    reader = subs.add_parser('ik-read', help='只读控制器冗余参数，可选历史样点诊断，无运动')
    reader.add_argument('log', type=Path, nargs='?')
    probe = subs.add_parser('ik-test', help='复现一次拒绝的 IK 样点，对比临时权重后恢复。无运动')
    probe.add_argument('log', type=Path, help='controller-preview.jsonl 或 events.jsonl')
    probe.add_argument('--joint', type=int, required=True, choices=range(1, 8))
    args = parser.parse_args(argv)
    unified = getattr(args,'unified',False)
    speed_160 = getattr(args,'speed_160',False)
    if unified and args.action == 'direct':
        args.sim_control = True
    cruise = getattr(args, 'cruise', False) or unified
    token = bench.SESSION_MZI_CRUISE.set(cruise)
    try:
        if cruise and args.action == 'direct' and not args.sim_control:
            raise ValueError('--cruise 需要 --sim-control')
        if speed_160 and not unified:
            raise ValueError('--speed-160 需要 --unified')
        if speed_160:
            print('高位平移上限 160 mm/s，关节上限 45°/s。加速度、近台速度、试提与逐段试算保留。')
        elif cruise:
            print('七轴匀速段参考轨迹，保留原速度、加速度上限及逐段试算。')
        if args.action.startswith('ik-'):
            from mzi_ik import diagnostic
            return diagnostic(args, PENDING)
        if args.action == 'layout':
            return mzi.main(['layout','--problem',str(PROBLEM)])
        problem = mzi.read_problem(PROBLEM)
        if args.action == 'sim-replay':
            from mzi_sim_replay import replay_joint_batch
            return replay_joint_batch(problem, args.scene, cruise=cruise, unified=unified, speed_160=speed_160)
        if args.action == 'sim-observe':
            from mzi_sim_probe import observe
            return observe(problem)
        if args.action == 'replay':
            return replay(problem)
        if args.action == 'check':
            hardware_profile()
            print(json.dumps(evidence(problem), ensure_ascii=False, indent=2))
            issues = mzi.check_configuration(problem)
            for issue in issues:
                print('待现场验收', issue)
            return int(bool(issues))
        kwargs = {'sim_control': True} if args.sim_control else {}
        if unified:
            kwargs['unified'] = True
        if speed_160:
            kwargs['speed_160'] = True
        return direct(problem, fast_z=args.fast_z, fast_empty=args.fast_empty, keep_placed=args.keep_placed or (), **kwargs)
    except (KeyError, ValueError, OSError, RuntimeError, TypeError, EOFError, ImportError, ArmError) as exc:
        print('停止。', exc, file=sys.stderr)
        return 1
    finally:
        bench.SESSION_MZI_CRUISE.reset(token)


if __name__ == '__main__':
    raise SystemExit(main())
