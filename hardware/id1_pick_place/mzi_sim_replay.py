"""Reproducible, disconnected six-part validation from fixed historical inputs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np

import id1_task as bench
from arm.geometry import ArmError
from arm.m02 import (ranked_orders, require_mzi_pickup_margin, validate_order,
                      EMPTY_SWEEP_WEIGHT_MM_PER_RAD, max_empty_sweep_rad)
from arm.pick_place import PickPlace
from arm.sim_batch import candidates, verify

LOGS = Path(__file__).resolve().parent / 'logs'
# Recorded in the ID21 rejection. Acceleration bounds were not in that log.
SPEED_LIMIT_1830 = (0.0010000000474974513, 3.1415927410125732)
SCENES = {'1606': '080645521229', '1601': '080115428110', '1310': '051023754399',
          '1413': '061314735334', '1648': '084850332320'}
PHOTO_RUNS = {
    '2109': ('20261225T130901072632Z-mzi-autoarm', '20261225T131050096834Z-run/arm/20261225T131050Z-252fd34ff9'),
    '2018': ('20261225T121800987653Z-mzi-autoarm', '20261225T121858924506Z-run/arm/20261225T121859Z-3bbdaeef84'),
    '1844': ('20261225T104408959004Z-mzi-autoarm', '20261225T104550387181Z-run/arm/20261225T104550Z-98b7c6aab3'),
    '1839': ('20261225T103533498169Z-mzi-autoarm', '20261225T103636731770Z-run/arm/20261225T103636Z-bf57edbe3b'),
    '1836': ('20261225T103533498169Z-mzi-autoarm', '20261225T103636731770Z-run/arm/20261225T103636Z-bf57edbe3b'),
    '1801': ('20261225T100045526972Z-mzi-autoarm', '20261225T100228438475Z-run/arm/20261225T100228Z-cc3d0677d9'),
    '1702': ('20261225T090142045146Z-mzi-autoarm', '20261225T090213283283Z-run/arm/20261225T090213Z-8204216269'),
    '1637': ('20261225T083642033511Z-mzi-six-direct', '20261225T083736689780Z-run/arm/20261225T083736Z-c661bbe52e'),
    '1830': ('20261223T103008949863Z-mzi-six-direct', '20261223T103102401621Z-run/arm/20261223T103103Z-0843595566'),
    '1612': ('20261225T081254882514Z-mzi-six-direct', '20261225T081337443782Z-run/arm/20261225T081337Z-892f6224f0'),
}


def inputs(problem, scene):
    side = 'finish' if scene=='1839' else 'initial'
    snap = (LOGS/PHOTO_RUNS[scene][0]/side/'overhead.json' if scene in PHOTO_RUNS
            else LOGS / f'20261222T{SCENES[scene]}Z-snapshot' / 'overhead.json')
    scan = {int(k): v for k, v in json.loads(snap.read_text()).items()}
    if set(scan) != set(problem['assembly_order']):
        raise ValueError('历史照片必须看全六件')
    pending = list(scan)
    if scene == '1413':
        bench.check_right_targets(problem, scan, bench.mzi_keep_limits((1, 4, 22)))
        pending = [2, 5, 21]
    require_mzi_pickup_margin({i: scan[i] for i in pending}, '历史照片')
    if scene in PHOTO_RUNS:
        from arm.photo_pose import require_photo
        if side=='finish':
            from arm.geometry import transform
            from scipy.spatial.transform import Rotation
            path=snap.parents[1]/'feedback.jsonl'
            row=next(r for r in map(json.loads,reversed(path.read_text().splitlines()))
                     if r['event']=='report' and r['phase']=='hik_finish')
            if (row['state']!=2 or row['queue'] or row['warning'] or row['error']
                    or not np.max(np.abs(row['speed_rad_s']))<.001):
                raise ValueError('末拍没有静止反馈')
            start=transform(Rotation.from_euler('xyz',row['tcp'][3:]).as_matrix(),np.array(row['tcp'][:3])/1000.)
            seed=np.asarray(row['q'])
            require_photo(start,seed)
            return scan,start,seed,dict(snapshot=str(snap),seed_log=str(path),pending=pending,
                seed_description='18:39 actual ID21 finish, paired stationary report',
                photo_tcp_m=start.tolist(),photo_joints_rad=seed.tolist())
        path = LOGS/PHOTO_RUNS[scene][1]/'events.jsonl'
        events = [json.loads(line) for line in path.read_text().splitlines()]
        start = np.array(next(r['planned_tcp_m'][0] for r in events
                              if r['stage']=='preflight' and r['event']=='ended'))
        seed = np.array(next(r['measured_start_joints_rad'] for r in events if r['event']=='direct_path_planned'))
        require_photo(start, seed)
        return scan, start, seed, dict(snapshot=str(snap), seed_log=str(path), pending=pending,
            seed_description=f'{scene} ID21 measured photo departure, before observation motion',
            photo_tcp_m=start.tolist(), photo_joints_rad=seed.tolist())
    if scene == '1648':
        path = LOGS/'20261222T084955035733Z-run/arm/20261222T084955Z-8732811a73/events.jsonl'
        plan = LOGS/'20261222T084852604001Z-batch-plan/plan.json'
        events = map(json.loads, path.read_text().splitlines())
        seed = next(r['measured_start_joints_rad'] for r in events if r['event']=='direct_path_planned')
        return scan, np.array(json.loads(plan.read_text())['initial_tcp_m']), np.array(seed), dict(
            snapshot=str(snap), seed_log=str(path), pending=pending, plan=str(plan),
            seed_description='16:48 batch TCP, 16:49 ID21 initial joints, separate records')
    # The last settled park is a test seed only. Do not claim a simultaneous
    # robot reading for the two later photos.
    at = {'1310': '051026', '1413': '061316'}.get(scene, '061725')
    path, = LOGS.glob(f'20261222T{at}*Z-run/arm/*/events.jsonl')
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if scene in ('1310', '1413'):
        seed = next(r['measured_start_joints_rad'] for r in rows if r['event'] == 'direct_path_planned')
        start = next(r['planned_tcp_m'][0] for r in rows if r['event'] == 'ended' and r['stage'] == 'preflight')
    else:
        final = [r for r in rows if r['stage'] == 'park' and r['event'] == 'ended'][-1]
        start, seed = final['actual_tcp_m'], final['actual_joints_rad']
    return scan, np.array(start), np.array(seed), dict(snapshot=str(snap), seed_log=str(path),
            pending=pending, seed_description={'1310':'13:10 entry', '1413':'14:13 entry'}.get(
                scene, '14:19 park, separate from snapshot'))


def flows_for(problem, scan, *, cruise=False, unified=False, speed_160=False, native=False,
              speed_100=False, speed_200=False, speed_adaptive=False, speed_300=False):
    if speed_300 and (speed_100 or speed_160 or speed_200 or speed_adaptive or not unified or not native):
        raise ValueError('300/100 仅供独立的方案 A 原生批次使用')
    if (speed_200 or speed_adaptive) and (speed_100 or speed_160 or not unified or not native or (speed_200 and speed_adaptive)):
        raise ValueError('200/80 仅供独立的方案 A 原生批次使用')
    if speed_100 and (speed_160 or not unified or not native):
        raise ValueError('100/50 仅供独立的方案 A 原生批次使用')
    # Use the existing exporter and disabled development profile. Confirmation
    # fields only satisfy the exporter for a disposable local model input.
    configs = {}
    with TemporaryDirectory(prefix='mzi-sim-offline-') as tmp:
        tmp = Path(tmp)
        source = tmp/'offline.json'
        source.write_text(json.dumps(dict(problem, registration_status='confirmed', camera_crosscheck_verified=True)))
        jobs = tmp/'jobs'
        bench.plan_michelson('--write-tasks', str(jobs), '--smooth', '--transit-only', '--speed-scale', '2',
                             problem=source)
        for i, info in scan.items():
            job = bench.Job.model_validate_json((jobs / f'task-id{i:02d}.json').read_text())
            dst = tmp/f'id{i}'
            dst.mkdir()
            cfg, _, _ = bench.prepare(job, bench.XY(x_mm=info['xy_mm'][0], y_mm=info['xy_mm'][1]), dst)
            if cfg.safety.arm_motion_enabled or cfg.safety.gripper_motion_enabled or cfg.vision.marker_id != i:
                raise ValueError('离线复算要求开发配置关闭机械臂和夹爪')
            motion = cfg.motion.model_copy(update=dict(mzi_sim_control=True, mzi_pickup_margin=True, mzi_cruise=cruise or unified, mzi_unified=unified,
                mzi_remote_review=i in (4, 21, 22), ik_j2_floor_deg=-116.))
            if speed_160 or speed_100 or speed_200 or speed_adaptive or speed_300:
                motion = motion.high_speed_profile(native=native, speed_100=speed_100, speed_200=speed_200,
                                                   speed_adaptive=speed_adaptive, speed_300=speed_300)
            cfg = cfg.model_copy(update={'motion': motion})
            configs[i] = PickPlace(cfg, SimpleNamespace(supervised=True), None, lambda _: None, short_legs=True)
    return configs


def solve(problem, scan, start, seed, flows, *, pending=None, rate_check=None):
    route = {'photo_return':True} if all(f.config.motion.mzi_unified for f in flows.values()) else {}
    orders = ranked_orders(problem, scan, start, pending=pending, **route)
    orders.sort(key=lambda row: row[0] + EMPTY_SWEEP_WEIGHT_MM_PER_RAD * max_empty_sweep_rad(
        problem, scan, start, row[1], **route))
    rejected = []
    for _, order in orders:
        validate_order(problem, scan, order, pending=pending)
        try:
            for candidate, traces, legs, metrics in candidates([flows[i] for i in order], scan, start, seed,
                                                                lambda: False):
                checked = verify(traces, scan, problem, flows, rate_check=rate_check)
                if not checked['passed']:
                    rejected.append(dict(order=list(order), failure=checked['reason']))
                    continue
                return dict(metrics, order=list(order), checked=checked, rejected=rejected), traces
        except ArmError as exc:
            if exc.code not in ('BATCH_NO_VALID_ROUTE', 'OBSERVATION_REACH_LIMIT'):
                raise
            rejected.append(dict(order=list(order), failure=str(exc)))
    raise ArmError('BATCH_NO_VALID_ROUTE', str(rejected[-3:]))


def replay_joint_batch(problem, scene, *, cruise=False, unified=False, speed_160=False):
    scan, start, seed, source = inputs(problem, scene)
    flows = flows_for(problem, scan, cruise=cruise, unified=unified, speed_160=speed_160)
    source.update(speed_160=speed_160)
    if unified and scene not in PHOTO_RUNS:
        from arm.photo_pose import photo_pose, PHOTO_Q
        start, seed = photo_pose(), PHOTO_Q.copy()
        source.update(seed_description='Rear photo pose, nominal TCP and historical joints. Offline only.',
                      photo_tcp_m=start.tolist(),photo_joints_rad=seed.tolist())
    print('固定历史快照，仅读文件，不连接设备。正在核对待搬件和空爪返回。', flush=True)
    rate_check = None
    if scene == '1830':
        from arm.sim_dispatch import checked_rate
        source.update(joint_speed_limit_rad_s=SPEED_LIMIT_1830, joint_acc_limit_rad_s2=None)
        def rate_check(point):
            checked_rate('joint_speed_limit', point.speed, SPEED_LIMIT_1830)
    report, traces = solve(problem, scan, start, seed, flows, pending=source['pending'], rate_check=rate_check)
    report.update(source=source, status='nominal_kinematics_passed', hardware_authorized=False,
                  limits='No physics, controller, cable, gripper or live camera validation.',
                  stages=[dict(marker=i, stage=s, **t.metrics) for i,s,t in traces])
    report['reference_peak_mm_s'] = 1000. * max(t.metrics['peak_linear_speed_m_s'] for _,_,t in traces)
    report['reference_peak_deg_s'] = float(np.degrees(max(t.metrics['peak_joint_speed_rad_s'] for _,_,t in traces)))
    out = bench.log_directory('sim-replay')
    if unified:
        from mzi_compare import compare_model
        report['comparison'] = compare_model(out,traces)
    np.savez_compressed(out/'reference.npz', q_rad=np.vstack([t.q_rad for _,_,t in traces]),
                        tcp_m=np.vstack([t.tcp_m for _,_,t in traces]),
                        relative_time_s=np.concatenate([t.t_s for _,_,t in traces]),
                        offsets=np.cumsum([0]+[len(t.t_s) for _,_,t in traces]))
    (out/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print('离线通过', ' → '.join(f'{i:02d}' for i in report['order']), '→ park',
          f"共 {report['joint_reference_samples']} 个参考采样，J7 绝对值峰值 {report['peak_abs_j7_deg']:.1f}°，"
          f"模型最小关节余量 {report['min_margin_deg']:.1f}°。")
    print(f"连续运动参考时间 {report['total_reference_s']:.2f} s，TCP 参考峰值 {report['reference_peak_mm_s']:.2f} mm/s，"
          f"单轴峰值 {report['reference_peak_deg_s']:.2f}°/s。")
    print(f"按 {report['checked']['joint_commands']} 条关节指令逐点加减速估算"
          f" {report['checked']['independent_ramps_s']:.2f} s，未计降速重试、试算、相机与夹爪。")
    print('仅验证名义运动学、路点与几何包络，未验证实物。', out/'report.json')
    return 0
