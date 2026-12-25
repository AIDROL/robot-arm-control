"""One supervised USB MZI high-plane observation. No gripper authorization."""
from contextlib import contextmanager
import json
import sys

import numpy as np

import id1_task as bench
import mzi
import mzi_six as six
from arm.geometry import ArmError, OBSERVATION_TCP_Z_M, rotation_error, yaw_of
from arm.m02 import (EMPTY_SWEEP_WEIGHT_MM_PER_RAD, max_empty_sweep_rad, pending_pickups,
                     ranked_orders, require_mzi_pickup_margin, validate_order)
from arm.pick_place import PickPlace
from arm.safety import cancellation_signal, controller_lock, require_authorization
from arm.sim_batch import plan_stroke
from arm.sim_joint import SimJointPlanner
from arm.sim_sequence import rank_item
from arm.strokes import path_radii
from arm.xarm import XArm


def _capture(task, path, directory, initial=None):
    if six.read(path) != task:
        raise ValueError('本轮任务已改变')
    rows = bench.isolated_snapshot(path, directory)
    reference = {str(i): row for i, row in (rows if initial is None else initial).items()}
    bench.check_debug_scene(task, reference, rows)
    bench.check_exposure_consistency(rows, task['workflow'])
    pending = pending_pickups(task, rows)
    if not pending:
        raise ValueError('六件都已到位，没有待观察的首件')
    require_mzi_pickup_margin({i: rows[i] for i in pending}, '海康')
    return rows, pending


def _config(marker, row, profile, path, out):
    job = bench.Job.model_validate_json((out/'jobs'/f'task-id{marker:02d}.json').read_text())
    if job.marker_id != marker or abs(job.overhead.marker_plane_z_mm - row['base_z_mm']) > 1.e-6:
        raise ValueError('首件编号或顶标高度不一致')
    token = bench.SESSION_HARDWARE.set(profile)
    mode = bench.SESSION_SIM_CONTROL.set((path.resolve(), (out/'initial/overhead.json').resolve(), six.read(path)))
    try:
        xy = bench.XY(x_mm=row['xy_mm'][0], y_mm=row['xy_mm'][1])
        cfg, _, _ = bench.prepare(job, xy, out)
    finally:
        bench.SESSION_SIM_CONTROL.reset(mode)
        bench.SESSION_HARDWARE.reset(token)
    motion = cfg.motion
    if not (cfg.safety.arm_motion_enabled and cfg.safety.stop_and_watchdog_verified and cfg.safety.paths_verified
            and motion.mzi_sim_control and not motion.mzi_fast_empty and motion.mzi_pickup_margin
            and motion.adaptive_observation and motion.combine_observation_motion and motion.combine_transfer_motion
            and motion.transfer_tcp_z_mm == 400 and cfg.robot.tcp_offset_mm_deg == (0., 0., 172., 0., 0., 0.)
            and 0. < motion.speed_m_s <= .040 and 0. < motion.max_joint_speed_rad_s <= np.deg2rad(10.)):
        raise ValueError('空爪观察仅允许已验收的 USB TCP172、Z400 原速关节试验档')
    return cfg


def _empty(arm):
    arm._check_chain_cancel()
    arm._check_direct_protection()
    status, grip = arm.gripper_status(), arm.config.gripper
    if (arm.carrying or arm.gripper_activated or arm._gripper_command_pending or arm._at_contact
            or status['state'] != 'stopped' or status['fault']
            or not abs(status['position_mm'] - grip.open_mm) <= grip.tolerance_mm):
        raise ArmError('GRIPPER_NOT_RELEASED',
                       f"开度 {status['position_mm']:.2f} mm，要求 {grip.open_mm:g}±{grip.tolerance_mm:g} mm，"
                       f"状态 {status['state']}，夹爪故障码 {status['fault']}，"
                       f"持件标记 {arm.carrying}，夹爪已操作 {arm.gripper_activated}，"
                       f"指令待确认 {arm._gripper_command_pending}，接触标记 {arm._at_contact}。"
                       "请现场核实空爪已张开并停止")


def _stationary(arm):
    arm._idle(ready=True)
    arm._check_configured_setup()
    pose, _ = arm.read_settled_pose()
    joints = arm.read_joint_angles()
    _empty(arm)
    arm._check_start(pose, joints)
    state = bench.controller_snapshot(arm)
    if (state['state'] != 2 or state['report_state'] != 2 or state['mode'] != 0
            or state['faults'] != [0, 0] or state['queued_commands'] != 0):
        raise ArmError('ROBOT_STATE_UNSAFE', str(state))
    if (abs(pose[2, 3] - OBSERVATION_TCP_Z_M) > .0005
            or np.linalg.norm(pose[:3, 2] - [0., 0., -1.]) > .005):
        raise ArmError('INVALID_OBSERVATION_START', '请核对竖直空爪已在 Z400 净空平面')
    arm.check_workspace(pose)
    arm._joint_limits(joints)
    return pose, joints


@contextmanager
def _connection(cfg, canceled, out, *, authorize=None, trim_only=False):
    # An isolated G2 session has no arm motion authorization.
    if trim_only:
        if authorize is None or not cfg.safety.gripper_motion_enabled:
            raise ArmError('GRIPPER_MOTION_UNAUTHORIZED')
        arm = XArm.connect(cfg, gripper_authorize=authorize)
    else:
        arm = XArm.connect(cfg, authorize=authorize)
    try:
        arm.supervised = arm.continuous_paths = True
        arm.chain_canceled = canceled
        arm.diagnose_remote_tcp = False

        def record(event):
            if event.get('event') == 'command':
                from arm.joint_trace import CURRENT
                trace = CURRENT.get()
                allowed = {'motion_enable','set_mode','set_state','set_servo_angle'}
                if (getattr(trace,'native',False) is True and trace.phase=='entry'
                        and cfg.motion.mzi_unified and not arm.carrying):
                    allowed.add('set_position')
                if trim_only:
                    allowed = set()
                    if (getattr(trace,'native_scope',None)=='six' and trace.phase=='entry' and trace.segment==0
                            and trace.locked and trace.ip==cfg.robot_ip and cfg.motion.mzi_unified
                            and (cfg.motion.mzi_speed_100 or cfg.motion.mzi_speed_200) and not arm.carrying):
                        if (event['method']=='set_gripper_enable' and not event['arguments']
                                and event['options']==dict(enable=True, check_baud=False)):
                            allowed.add('set_gripper_enable')
                        if (event['method']=='set_gripper_g2_position'
                                and event['arguments']==(75,) and cfg.gripper.open_mm==75
                                and event['options']==dict(speed=cfg.gripper.speed_mm_s,
                                    force=cfg.gripper.force, wait=True, timeout=cfg.gripper.timeout_s,
                                    check_baud=False,wait_motion=False)):
                            allowed.add('set_gripper_g2_position')
                if authorize is None or event['method'] not in allowed:
                    raise ArmError('INVALID_OBSERVATION_COMMAND', event['method'])
                authorize()
                if event['method'] in ('motion_enable', 'set_mode', 'set_state'):
                    arm._idle(ready=True)
            with (out/'events.jsonl').open('a', encoding='utf-8') as log:
                log.write(json.dumps(event, allow_nan=False) + '\n')
        arm.emit = record
        yield arm
    except BaseException:
        if arm.activated or arm.gripper_activated:
            try:
                stopped = bool(arm.stop())
            except Exception as exc:
                print(f'停止回读失败，请使用现场急停。{exc}', file=sys.stderr, flush=True)
                stopped = False
            print('已确认控制器锁停。' if stopped else '停止未确认，请使用现场急停，勿靠近。',
                  file=sys.stderr, flush=True)
        raise
    finally:
        arm.disconnect()


def _review(arm, task, rows, start, seed, *, pinned=None):
    cfg = arm.config
    marker = cfg.vision.marker_id
    info = rows[marker]
    # Normalize only micrometre-scale height readback for option generation.
    # All model/controller checks below start at the actual measured pose.
    origin = start.copy()
    origin[2, 3] = OBSERVATION_TCP_Z_M
    flow = PickPlace(cfg, arm, None, arm.emit, arm.chain_canceled, short_legs=True,
                     planned_observation_style=pinned[0] if pinned else None,
                     planned_observation_yaw=pinned[1] if pinned else None)
    if pinned is None:
        choices = rank_item(flow, origin, info, start_j7_rad=seed[6], canceled=arm.chain_canceled)
        if not choices:
            raise ArmError('OBSERVATION_PATH_REJECTED')
        choice = choices[0]
        path, style = choice.path, choice.style
    else:
        style, _, approved = pinned
        path = next(flow._observation_paths(origin, np.array(info['xy_mm']) / 1000.))
        if len(path) != len(approved) or any(
                np.linalg.norm(a[:3, 3] - b[:3, 3]) > .004 or rotation_error(a, b) > .005
                for a, b in zip(path, approved)):
            raise ArmError('OBSERVATION_ROUTE_CHANGED')
    path = [start, *path[1:]]
    if len(path) < 2 or any(abs(p[2, 3] - OBSERVATION_TCP_Z_M) > 1.e-9
                            or np.linalg.norm(p[:3, 2] - [0., 0., -1.]) > .005 for p in path[1:]):
        raise ArmError('INVALID_OBSERVATION_PREVIEW')
    steps = flow._empty_travel_steps('observation_move', path)
    arm.check_direct_rates(steps, cfg.motion)
    through = path_radii(start, steps)
    planner, traces, strokes, via = SimJointPlanner(), [], [], []
    pose, q = start, seed
    for index, (_, goal, speed, acc) in enumerate(steps):
        arm._check_chain_cancel()
        if index in through:
            via.append(goal)
            continue
        line = plan_stroke(planner, q, pose, goal, cfg.motion, speed, acc)
        traces.append((marker, 'observation', line))
        strokes.append((goal, speed, acc, tuple(via)))
        via = []
        q, pose = line.q_end, line.tcp_m[-1]
    from arm.sim_batch import verify
    checked = verify(traces, rows, task, {marker: flow}, arm.chain_canceled)
    if not checked['passed']:
        raise ArmError('INVALID_OBSERVATION_PREVIEW', checked['reason'])
    arm._check_start(start, seed)
    preview = arm.plan_direct_batch(steps, entry_count=len(steps))
    if len(preview) != len(steps) or any(r.get('static_tcp_queried') is not True for r in preview):
        raise ArmError('CONTROLLER_PREVIEW_INCOMPLETE')
    arm._check_start(start, seed)
    _empty(arm)
    return (style, yaw_of(path[-1]), path), strokes


def _move(arm, start, seed, protection, strokes):
    if (not strokes or arm.gripper_authorize is not None or arm.initialized or arm.activated
            or arm.gripper_initialized or arm.direct_planning):
        raise ArmError('INVALID_OBSERVATION_PREVIEW')
    if arm._check_direct_protection() != protection:
        raise ArmError('SELF_COLLISION_CHECK_UNAVAILABLE')
    arm._direct_protection = protection
    _stationary(arm)
    arm._check_start(start, seed)
    arm.initialize_motion()
    arm._check_start(start, seed)
    before = start
    for goal, speed, acc, via in strokes:
        _empty(arm)
        arm.move_pose(goal, speed, acceleration=acc, via=via, expected_start=before,
                      monitor=lambda: _empty(arm))
        actual, joints = _stationary(arm)
        if np.linalg.norm(actual[:3, 3] - goal[:3, 3]) > .0005 or rotation_error(actual, goal) > .005:
            raise ArmError('CONTROLLER_PREVIEW_POSITION_CHANGED')
        before = goal
    return actual, joints


def observe(problem):
    if not sys.stdin.isatty() or problem != mzi.read_problem(six.PROBLEM):
        raise ValueError('只允许现场交互终端和当前 USB MZI 任务')
    profile = six.hardware_profile()
    evidence = six.evidence(problem)
    out = bench.log_directory('mzi-sim-observe')
    print('本次为实机空爪观察，只在 Z400 净空平面运动，保持现有开度，不抓放。', flush=True)
    task = six.site_review(problem, out)
    mzi.configure_cameras(task)
    path = out/'problem.json'
    bench.write_json(path, task)
    bench.plan_michelson('--write-tasks', str(out/'jobs'), '--smooth', '--transit-only',
                         '--speed-scale', '2', problem=path)
    base = mzi.config()
    with controller_lock(base.robot_ip), cancellation_signal() as canceled:
        rows, pending = _capture(task, path, out/'initial')
        with _connection(base, canceled, out) as arm:
            start, seed = _stationary(arm)
            protection = arm._check_direct_protection()
            orders = ranked_orders(task, rows, start, pending=pending)
            _, order = min(orders, key=lambda r: r[0] + EMPTY_SWEEP_WEIGHT_MM_PER_RAD *
                           max_empty_sweep_rad(task, rows, start, r[1]))
            validate_order(task, rows, order, pending=pending)
            marker = order[0]
            cfg = _config(marker, rows[marker], profile, path, out)
            if cfg.robot_ip != base.robot_ip:
                raise ArmError('CONTROLLER_CONFIGURATION_CHANGED')
            arm.config = cfg
            approved, _ = _review(arm, task, rows, start, seed)
            if arm._check_direct_protection() != protection:
                raise ArmError('SELF_COLLISION_CHECK_UNAVAILABLE')
        xyz = [np.round(p[:3, 3] * 1000., 2).tolist() for p in approved[2]]
        print(f'实机空爪到 ID{marker:02d} 观察位，Base XYZ mm {xyz}，'
              f'末端偏航 {np.degrees(approved[1]):.2f}°。到位停稳，不下降抓取、不操作夹爪。', flush=True)
        if canceled():
            raise ArmError('JOB_CANCELED')
        started = input('确认空爪张开、激光关闭、人员退出、全程及腕线净空，在急停旁监督请输入 START：').strip() == 'START'
        if not started:
            raise ArmError('JOB_CANCELED')
        if canceled() or six.hardware_profile() != profile or six.evidence(problem) != evidence:
            raise ArmError('CONTROLLER_CONFIGURATION_CHANGED')
        fresh, remaining = _capture(task, path, out/'rescan', rows)
        if remaining != pending:
            raise ArmError('OBSERVATION_ROUTE_CHANGED')
        validate_order(task, fresh, order, pending=remaining)
        with _connection(cfg, canceled, out) as arm:
            measured, q = _stationary(arm)
            arm._check_start(start, seed)
            if arm._check_direct_protection() != protection:
                raise ArmError('SELF_COLLISION_CHECK_UNAVAILABLE')
            checked, strokes = _review(arm, task, fresh, measured, q, pinned=approved)
        bench.write_json(out/'approved.json', dict(marker_id=marker, style=checked[0],
                         path_tcp_m=[p.tolist() for p in checked[2]], start_joints_rad=q.tolist()))

        def authorize():
            require_authorization(cfg.safety.arm_motion_enabled, started, canceled=canceled)

        authorize()
        with _connection(cfg, canceled, out, authorize=authorize) as arm:
            actual, joints = _move(arm, measured, q, protection, strokes)
            bench.write_json(out/'result.json', dict(status='settled', marker_id=marker,
                             actual_tcp_m=actual.tolist(), joints_rad=joints.tolist()))
    print(f'ID{marker:02d} 空爪观察位已停稳，TCP XYZ mm {np.round(actual[:3, 3]*1000., 2).tolist()}。')
    return 0
