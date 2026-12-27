"""AUTO-Arm style USB pick/place. Replay is file-only. Hardware requires an explicit subcommand."""
import argparse
from collections import Counter
import json
import sys

import numpy as np

import id1_task as bench
import mzi_six as six
from arm.geometry import ArmError
from arm.m02 import (pending_pickups, ranked_orders, validate_order,
                      EMPTY_SWEEP_WEIGHT_MM_PER_RAD, max_empty_sweep_rad)
from arm.photo_pose import require_photo
from arm.sim_batch import candidates
from arm.autoarm import verify_native
from mzi_sim_replay import PHOTO_RUNS, inputs, flows_for


def plan(problem,scan,start,q,flows,pending):
    require_photo(start,q)
    orders = ranked_orders(problem,scan,start,pending=pending,photo_return=True)
    orders.sort(key=lambda pair: pair[0]+EMPTY_SWEEP_WEIGHT_MM_PER_RAD*max_empty_sweep_rad(
        problem,scan,start,pair[1],photo_return=True))
    rejected = []
    for _,order in orders:
        validate_order(problem,scan,order,pending=pending)
        try:
            for item,lines,_,metrics in candidates([flows[i] for i in order],scan,start,q,
                                                   lambda:False,native=True):
                try:
                    checked,native = verify_native(lines,scan,problem,flows)
                except ArmError as exc:
                    if exc.code not in ('NATIVE_CLEARANCE','NATIVE_PHOTO_SWEEP_REJECTED',
                                        'NATIVE_LINEAR_PROFILE','NATIVE_LINEAR_RANK','NATIVE_LINEAR_RATES'):
                        raise
                    rejected.append(dict(order=list(order),reason=str(exc)))
                    continue
                require_photo(native[-1][2].tcp_m[-1],native[-1][2].q_end)
                return dict(checked,order=list(order),parts=metrics['parts'],rejected=rejected),native
        except ArmError as exc:
            if exc.code not in ('BATCH_NO_VALID_ROUTE','OBSERVATION_REACH_LIMIT'):
                raise
            rejected.append(dict(order=list(order),reason=str(exc)))
    raise ArmError('BATCH_NO_VALID_ROUTE',str(rejected[-3:]))


def replay(problem,scene,only21,speed_160,*,plots=True,after21=False,speed_100=False,speed_200=False,speed_adaptive=False,speed_300=False):
    if speed_300 and (only21 or speed_100 or speed_160 or speed_200 or speed_adaptive):
        raise ValueError('300/100 仅供独立的方案 A 六件批次使用')
    if (speed_200 or speed_adaptive) and (only21 or speed_100 or speed_160 or (speed_200 and speed_adaptive)):
        raise ValueError('200/80 仅供独立的方案 A 六件批次使用')
    if speed_100 and speed_160:
        raise ValueError('100/50 与 160/45 不能叠加')
    evidence = six.evidence(problem)
    scan,start,q,source = inputs(problem,scene)
    if after21:
        if only21:
            raise ValueError('--after-21 只适用于 replay six')
        target = problem['markers']['21']['target']
        scan[21] = dict(scan[21],xy_mm=[target['x_mm'],target['y_mm']],yaw_deg=target['yaw_deg'])
        source['synthetic_placement'] = 'ID21 at target, other five from the recorded initial scan'
        print('模拟 ID21 已在目标位。其余五件沿用历史首拍。')
    pending = pending_pickups(problem,scan,pending=[21] if only21 else source['pending'])
    if not pending:
        raise ValueError('历史场景中指定对象已到位')
    flows = flows_for(problem, scan, unified=True, native=True,
                      speed_160=speed_160, speed_100=speed_100, speed_200=speed_200, speed_adaptive=speed_adaptive,
                      speed_300=speed_300)
    result,traces = plan(problem,scan,start,q,flows,pending)
    out = bench.log_directory('autoarm-offline')
    kinds = dict(Counter(r['kind'] for r in result['commands']))
    result.update(source=source,calibration=evidence,hardware_authorized=False,scene=scene,
                  scope='ID21' if only21 else 'all',
                  profile=('300/100/200/40/20' if speed_300 else '200/80/100/10' if speed_adaptive else
                           '200/80' if speed_200 else '160/45' if speed_160 else '100/50' if speed_100 else '40/10'),
                  empty_transit_acceleration_limit_mm_s2=150 if speed_200 or speed_adaptive or speed_300 else 90 if speed_160 else 30,
                  loaded_transit_acceleration_limit_mm_s2=60 if speed_200 or speed_adaptive or speed_300 else 30,
                  summary=kinds,status='offline_envelope_passed',
                  limitations=['Nominal IK and joint sweeps. No live perception, controller or grasp test.',
                               'MoveL joint paths and all command times are estimates.'],
                  reference_s=sum(float(t.t_s[-1]) for _,_,t in traces),
                  min_joint_margin_deg=min(t.metrics['min_joint_margin_deg'] for _,_,t in traces))
    if speed_300:
        result.update(trial_lift_limit_mm_s=20, release_height_limit_mm_s=20)
    if speed_adaptive or speed_300:
        result.update(vertical_limit_mm_s=200 if speed_300 else 100,
                      grasp_approach_limit_mm_s=40 if speed_300 else 10,
                      vertical_stages=['grasp_clearance','lift','lower'])
    offsets = np.cumsum([0]+[len(t.t_s) for _,_,t in traces])
    np.savez_compressed(out/'reference.npz',q_rad=np.vstack([t.q_rad for _,_,t in traces]),
                        tcp_m=np.vstack([t.tcp_m for _,_,t in traces]),
                        relative_time_s=np.concatenate([t.t_s for _,_,t in traces]),offsets=offsets)
    if plots:
        from mzi_compare import compare_model
        from mzi_autoarm_plot import render
        result['comparison'] = compare_model(out,traces)
        render(out,traces,scan,problem)
    (out/'report.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    print('离线几何通过', ' → '.join(f'{i:02d}' for i in result['order']), '→ 返回拍照位')
    print('运动指令',kinds, '模型最小间距 %.2f mm'%result['clearance']['min_clearance_mm'])
    print('离线复算不代表实机净空、控制器接受或抓取成功。',out/'report.json')
    return result,traces


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    subs = parser.add_subparsers(dest='action',required=True)
    for action in ('replay','run'):
        sub = subs.add_parser(action,allow_abbrev=False,help='仅历史回放' if action=='replay' else '现场监督实机抓放')
        sub.add_argument('scope',choices=('21','six'),help='仅搬 ID21 或按整批处理六件')
        rates = sub.add_mutually_exclusive_group()
        rates.add_argument('--speed-100',action='store_true',help='高位上限 100 mm/s、50°/s，高位横移 30 mm/s²，需现场独立验收')
        rates.add_argument('--speed-160',action='store_true',help='高位上限 160 mm/s、45°/s，空爪高位横移 90 mm/s²，需现场独立验收')
        rates.add_argument('--speed-200', action='store_true', help='仅 six 原生档，高位上限 200 mm/s、80°/s，需现场独立验收')
        rates.add_argument('--speed-adaptive', action='store_true',
                           help='仅 six 原生档，高位 200/80，分段升降上限 100 mm/s，抓取接近 10 mm/s，需现场独立验收')
        rates.add_argument('--speed-300', action='store_true',
                           help='仅 six 原生档，高位 300/100、分段升降 200、抓前接近 40、试提及落台 20，需独立现场验收')
        if action=='replay':
            sub.add_argument('--after-21',action='store_true',help='仅回放。模拟 ID21 已放妥后的五件续跑')
            sub.add_argument('--scene',choices=sorted(PHOTO_RUNS),default='1612')
    args = parser.parse_args(argv)
    if args.speed_300 and args.scope!='six':
        parser.error('--speed-300 仅适用于 six')
    if args.speed_adaptive and args.scope!='six':
        parser.error('--speed-adaptive 仅适用于 six')
    if args.speed_200 and args.scope!='six':
        parser.error('--speed-200 仅适用于 six')
    try:
        problem = six.mzi.read_problem(six.PROBLEM)
        if args.action=='replay':
            replay(problem,args.scene,args.scope=='21',args.speed_160,after21=args.after_21,
                   speed_100=args.speed_100,speed_200=args.speed_200,speed_adaptive=args.speed_adaptive,speed_300=args.speed_300)
            return 0
        token = bench.SESSION_MZI_CRUISE.set(True)
        try:
            return six.direct(problem,sim_control=True,unified=True,speed_160=args.speed_160,speed_100=args.speed_100,
                              native_scope=args.scope,speed_200=args.speed_200,speed_adaptive=args.speed_adaptive,speed_300=args.speed_300)
        finally:
            bench.SESSION_MZI_CRUISE.reset(token)
    except (ArmError, ValueError, RuntimeError, TypeError, KeyError, OSError, EOFError, ImportError) as exc:
        print('已中止。',exc,file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
