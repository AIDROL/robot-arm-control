"""Isolated xArm7 redundancy experiment. This module has no motion commands."""
import json
import sys

import numpy as np

from arm.geometry import ArmError, checked_transform, rotation_error
from arm.safety import cancellation_signal
from arm.xarm import IK_STEP_RAD, _ik_no_solution, sdk_pose
import id1_task as bench
import mzi


def vector(values):
    if (not isinstance(values, (list, tuple)) or len(values) != 7
            or any(type(v) not in (int, float) or not np.isfinite(v) for v in values)):
        raise ValueError("七轴数据无效")
    return list(map(float, values))


def read_params(arm):
    if arm.sdk.axis != 7 or tuple(arm.sdk.version_number) < (2, 7, 107):
        raise ValueError("需要 xArm7 和固件 2.7.107 或更高版本")
    data = arm._call('get_xarm7_ik_redundancy')
    if not isinstance(data, (tuple, list)) or len(data) != 2:
        raise ValueError("冗余参数返回格式无效")
    ref, coeff = map(vector, data)
    if not all(1 <= v <= 10 for v in coeff):
        raise ValueError(f"冗余权重不在 1 到 10 之间，拒绝写入 {coeff}")
    return dict(jnt_ref=ref, punish_coeff=coeff)


def rejected_sample(path):
    match = None
    legacy = None
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            if (row.get('event') == 'ik_sample_rejected' and row.get('wrist_turn') is False
                    and row.get('reason') in ('JOINT_LIMIT', 'IK_BRANCH_CHANGE', 'NO_SOLUTION')):
                match = row
            elif (row.get('event') == 'ik_branch_change'
                  and row.get('segment', '').endswith(' grasp_approach')):
                legacy = row
    if match is None and legacy is not None:
        return legacy
    if match is None:
        raise ValueError("日志没有可复现的笛卡尔逆解拒绝样点，不修改控制器")
    return match


def reconstruct(arm, row):
    """Older logs lack RPY. Only infer it for a verified vertical approach."""
    if row.get('event') != 'ik_branch_change':
        return row
    q0, q1 = [np.deg2rad(vector(row[k])) for k in ('previous_deg', 'solution_deg')]
    arm._joint_limits(q0)
    arm._joint_limits(q1)
    before, after = arm._forward_pose(q0), arm._forward_pose(q1)
    target = np.asarray(row['xyz_mm'], dtype=float)
    if (target.shape != (3,) or not np.isfinite(target).all()
            or np.linalg.norm(after[:3, 3]*1000-target) > .5
            or np.linalg.norm(before[:2, 3]*1000-target[:2]) > .5
            or not 0 < before[2, 3]*1000-target[2] <= 6
            or rotation_error(before, after) > .005):
        raise ValueError('旧记录与当前控制器 FK 不符，不能还原垂直抓取样点')
    pose = before.copy()
    pose[:3, 3] = target/1000
    return dict(segment=row['segment'], sample=row['sample'], reason='IK_BRANCH_CHANGE',
                tcp_m=pose.tolist(), seed_rad=q0.tolist(), previous_rad=q0.tolist(),
                reconstructed=True)


def solve(arm, row):
    pose = checked_transform(np.array(row['tcp_m'], dtype=float))
    previous = np.asarray(vector(row['previous_rad']))
    seed = np.asarray(vector(row['seed_rad']))
    arm._joint_limits(previous)
    arm._joint_limits(seed)
    try:
        arm.check_workspace(pose)
        q = arm._continuous_ik_angles(previous, arm._seeded_ik(sdk_pose(pose), seed))
        arm._verify_ik_pose(q, pose)
    except ArmError as exc:
        if _ik_no_solution(exc):
            return dict(result='NO_SOLUTION')
        if exc.code in {'JOINT_LIMIT', 'TCP_LIMIT'}:
            return dict(result=exc.code)
        raise
    peak = float(np.max(np.abs(q-previous)))
    return dict(result='continuous' if peak <= IK_STEP_RAD else 'IK_BRANCH_CHANGE',
                peak_step_rad=peak, solution_rad=q.tolist())


def set_checked(arm, params):
    # SDK 1.18.4 concatenates lists and sends their raw values to parameter 7.
    arm._call('set_xarm7_ik_redundancy', list(params['jnt_ref']), list(params['punish_coeff']))
    if read_params(arm) != params:
        raise RuntimeError('IK 参数写入后读回不一致')


def compare(arm, row, joint, pending, *, confirm):
    # Changing solve preferences is global, so exclude any motion-authorized session.
    arm._require_batch_planner()
    start, _ = arm.read_settled_pose()
    joints = arm.read_joint_angles()
    protection = arm._check_direct_protection()

    def guard():
        arm._require_batch_planner()
        arm._check_start(start, joints)
        status = bench.controller_snapshot(arm)
        if (status['state'] != 2 or status['report_state'] != 2 or status['mode'] != 0
                or status['faults'] != [0, 0] or status['queued_commands'] != 0
                or arm._check_direct_protection() != protection
                or abs(arm.read_gripper_position()-arm.config.gripper.open_mm) > arm.config.gripper.tolerance_mm):
            raise ValueError("要求静止、空爪张开、保护不变且控制器已就绪")

    guard()
    original = read_params(arm)
    result = dict(original=original, sample=row, baseline=solve(arm, row), controller_changed=False)
    if result['baseline']['result'] != row['reason']:
        return dict(result, skipped='未复现相同拒绝，不改参数')
    # No guessed angular units or lossy restoration of custom joint references.
    if any(original['jnt_ref']) or not all(v.is_integer() for v in original['punish_coeff']):
        return dict(result, skipped='已有自定义参考角或非整数权重，仅保留诊断')
    weights = original['punish_coeff'].copy()
    if not 1 <= joint <= 7 or weights[joint-1] >= 10:
        raise ValueError('试验轴无可用的增量权重')
    weights[joint-1] += 1.
    candidate = dict(jnt_ref=original['jnt_ref'].copy(), punish_coeff=weights)
    if pending.exists() or not confirm(original, candidate):
        raise ValueError('未允许本次参数试验，或上次参数恢复未确认')
    guard()
    if read_params(arm) != original:
        raise ValueError('控制器参数已变化')
    with pending.open('x') as f:
        json.dump(dict(ip=str(arm.config.robot_ip), original=original, candidate=candidate), f)
    try:
        guard()
        set_checked(arm, candidate)
        guard()
        result.update(candidate=candidate, trial=solve(arm, row))
        guard()
    finally:
        # Do not attempt a write into a moving or faulted controller. If a
        # timeout left the result unknown, the durable marker blocks direct.
        try:
            now = read_params(arm)
            if now != original:
                if now != candidate:
                    raise RuntimeError('其他进程改变了 IK 设置')
                state = bench.controller_snapshot(arm)
                if (state['state'] != 2 or state['report_state'] != 2 or state['queued_commands']
                        or state['faults'] != [0, 0] or state['mode'] != 0):
                    raise RuntimeError('控制器非静止待机状态')
                set_checked(arm, original)
            if read_params(arm) != original:
                raise RuntimeError('未能确认恢复')
        except Exception as exc:
            raise RuntimeError(f'参数状态不确定，请停止实验并核对 {pending}') from exc
        pending.unlink()
    result.update(restored=True, improved=result['trial']['result']=='continuous')
    return result


def diagnostic(args, pending):
    test = args.action == 'ik-test'
    if test and not sys.stdin.isatty():
        raise ValueError('IK 参数试验需在现场交互终端执行')
    row = rejected_sample(args.log) if args.log else None
    cfg = mzi.config()
    with cancellation_signal() as canceled, mzi.connect_arm(cfg) as arm:
        arm.chain_canceled = canceled
        arm.diagnose_remote_tcp = False
        if row is not None:
            arm._idle(ready=True)
            row = reconstruct(arm, row)
        if not test:
            info = dict(params=read_params(arm), state=bench.controller_snapshot(arm))
            if row is not None:
                info.update(sample=row, baseline=solve(arm, row))
            print(json.dumps(info, ensure_ascii=False))
            return 0

        def confirm(before, after):
            print('本次只对比一个历史拒绝点，临时写入全局 IK 偏好并恢复，不发送运动命令。')
            print(before, '→', after)
            return input('确认现场清场、空爪、无其他控制程序且可监督。输入 IKTEST 允许临时写入：').strip() == 'IKTEST'

        result = compare(arm, row, args.joint, pending, confirm=confirm)
    out = bench.log_directory('mzi-ik-compare')
    bench.write_json(out/'comparison.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get('improved') else 1
