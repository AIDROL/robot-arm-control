"""Non-executable MZI survey plan. Inputs are saved calibrated Hik frames only."""
from pathlib import Path
from itertools import permutations, combinations
import json
import numpy as np
import yaml
from arm.bench_layout import LayoutBlocked, require_mzi_layout
from arm.m02 import GAP_MM, pickup_reach_warnings
from arm.problem import base_radius, follows_constraints, order_constraints
from library_ik import IK, trial

ROOT=Path(__file__).resolve().parent
IDS=(1,2,4,5,21,22)
FIXED=(1,2)
MOVING=(4,5,21,22)
def inputs(out):
    problem=json.loads((out/'layout-problem.json').read_text())
    frames=json.loads((out/'overhead.json').read_text())
    if set(frames)!=set(map(str,IDS)) or set(problem['assembly_order'])!=set(IDS):
        raise ValueError('需要六件同一时刻的实测位置')
    src={i:np.array([*frames[str(i)]['xy_mm'],frames[str(i)]['yaw_deg']],float) for i in IDS}
    goal={i:np.array([problem['markers'][str(i)]['target'][k] for k in ('x_mm','y_mm','yaw_deg')],float) for i in IDS}
    for i in IDS:
        row=frames[str(i)]
        if not np.isfinite([*src[i],*goal[i],row['base_z_mm']]).all() or row['marker_id']!=i:
            raise ValueError('无效的顶标数据')
        if sorted(f['exposure_us'] for f in row['frames'])!=sorted(problem['overhead']['exposures_us']):
            raise ValueError('需要全部曝光帧')
        if len({f['frame_id'] for f in row['frames']})!=len(row['frames']):
            raise ValueError('曝光帧号重复')
    from id1_task import check_exposure_consistency
    check_exposure_consistency({int(k):v for k,v in frames.items()},problem['workflow'])
    return problem,src,goal

def radii(problem):
    sizes={}
    for i in IDS:
        part=problem['markers'][str(i)]
        sizes[i]=85. if i==2 and part.get('base_size_mm') is None else base_radius(i,part)
    return sizes

def gap(a,b,p):
    d=b-a
    t=np.clip((p-a)@d/max(d@d,1e-9),0,1)
    return np.linalg.norm(a+t*d-p)

def orders(src,goal,r,problem):
    # Disk sweeps on the table, even for the lifted section. Not a 3D clearance check.
    goal={**goal,**{i:src[i] for i in FIXED}}
    require_mzi_layout(problem, {i: goal[i][:2] for i in IDS}, r,
                       sources={i: src[i][:2] for i in IDS}, direct_moves=MOVING, gap_mm=GAP_MM)
    for scene in (src,goal):
        for i,j in combinations(IDS,2):
            if np.linalg.norm(scene[i][:2]-scene[j][:2])<r[i]+r[j]+GAP_MM:return []
    constraints=order_constraints(problem)
    allow={}
    for i in IDS:
        for j in IDS:
            if i==j:continue
            for placed,scene in enumerate((src,goal)):
                allow[i,j,placed]=float(gap(src[i][:2],goal[i][:2],scene[j][:2])-r[i]-r[j])
    ranked=[]
    for seq in permutations(MOVING):
        if not follows_constraints(seq,constraints):continue
        done=set()
        steps=[]
        for i in seq:
            clearance,near=min((allow[i,j,int(j in done)],j) for j in IDS if j!=i)
            if clearance<GAP_MM:break
            steps.append(dict(id=i,gap_mm=clearance,nearest=near))
            done.add(i)
        else:
            empty=sum(np.linalg.norm(goal[i][:2]-src[j][:2]) for i,j in zip(seq,seq[1:]))
            ranked.append(dict(order=seq,empty_xy_mm=float(empty),steps=steps,min_gap_mm=min(s['gap_mm'] for s in steps)))
    return sorted(ranked,key=lambda item:(-item['min_gap_mm'],item['empty_xy_mm']))

def settings():
    hw=yaml.safe_load((ROOT/'config/local/hardware-tcp172.yaml').read_text())
    eye=np.array(yaml.safe_load((ROOT/'config/local/calibration-tcp172.yaml').read_text())['hand_eye']['T_tcp_from_camera'])
    if hw['robot']['tcp_offset_mm_deg']!=[0,0,172,0,0,0] or hw['motion']['transfer_tcp_z_mm']!=400:
        raise ValueError('模型仅适用于 TCP172 和 400 mm 搬运高度')
    return hw,eye

def cycle(solver,i,problem,src,goal,hw,eye,chain=False):
    spec=problem['markers'][str(i)]
    z=spec['height_above_table_mm']-problem['overhead']['base_mounting_height_mm']
    return trial(solver,src[i],goal[i],z,spec,eye,hw,chain=chain)

def proposed(src,problem):
    result={k:v.copy() for k,v in src.items()}
    result[21][1]=-165.
    return result

def analyze(problem,src,goal):
    hw,eye=settings()
    r=radii(problem)
    solver=IK(.172)
    blocked = None
    try:
        sequences=orders(src,goal,r,problem)
    except LayoutBlocked as error:
        sequences=[]
        blocked=str(error)
    single={i:cycle(solver,i,problem,src,goal,hw,eye) for i in MOVING}
    warnings=pickup_reach_warnings({i:dict(xy_mm=v[:2]) for i,v in src.items() if i in MOVING})
    result=dict(source_xy_yaw={k:v.tolist() for k,v in src.items()},standalone_ik=single,
                reach_advisories=warnings,planar_candidates=len(sequences),candidate=None,
                layout_rejection=blocked,
                best_planar_gap_mm=sequences[0]['min_gap_mm'] if sequences else None)
    if not warnings and all(t['found'] for t in single.values()):
        for seq in sequences:
            checks=[]
            for i in seq['order']:
                test=cycle(solver,i,problem,src,goal,hw,eye,bool(checks))
                if not test['found']:break
                checks.append(dict(id=i,**test))
            else:
                result['candidate']=dict(**seq,ik=checks)
                break
    return result


def fixed_obstacle_problem(problem, src, order):
    """Use the existing hardware task schema. Only measured dimensions belong here."""
    from copy import deepcopy
    from arm.problem import scene_inventory
    if not order or len(set(order))!=len(order) or not set(order)<=set(MOVING):
        raise ValueError('01、02 固定，只能选择 04、05、21、22')
    result=deepcopy(problem)
    result['description']='Offline only. Laser and screen remain at measured positions. No optical signoff.'
    result['assembly_order']=list(order)
    result['order_constraints']=[list(edge) for edge in zip(order,order[1:])]
    result['fixed_markers']=[]
    for i in IDS:
        if i in order:
            continue
        part=result['markers'].pop(str(i))
        result['fixed_markers'].append(dict(marker_id=i,xy_mm=src[i][:2].tolist(),yaw_deg=float(src[i][2]),
            marker_size_mm=part['marker_size_mm'],base_size_mm=part['base_size_mm'],
            base_z_mm=part['height_above_table_mm']-problem['overhead']['base_mounting_height_mm']))
    result.pop('screen_positions',None)
    result['registration_status']='unconfirmed'
    result['camera_crosscheck_verified']=False
    if set(scene_inventory(result))!=set(IDS):
        raise ValueError('清单校验失败')
    return result

def main():
    import argparse
    cli=argparse.ArgumentParser(description='四件单侧取料区，01、02 固定，离线检查，不连接控制器、不输出运动指令')
    cli.add_argument('snapshot',type=Path)
    args=cli.parse_args()
    out=args.snapshot.resolve()
    problem,src,goal=inputs(out)
    recommendation=proposed(src,problem)
    measured=analyze(problem,src,goal)
    alternative=analyze(problem,recommendation,goal)
    result=dict(fixed_ids=list(FIXED),moving_ids=list(MOVING),scope='Offline only. Bench, gantry and nominal beam corridors from tag XY. No live start, park, contact, cable or optical alignment validation. Never dispatch.',
                hardware_authorized=False,screen_radius_assumed_mm=85 if problem['markers']['2'].get('base_size_mm') is None else None,
                target_xy_yaw={k:v.tolist() for k,v in goal.items() if k in MOVING},measured=measured,proposed=alternative)
    result['draft_problem']=fixed_obstacle_problem(problem,src,measured['candidate']['order']) if measured['candidate'] else None
    (out/'library-plan.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))
    print('当前姿态的取料提示',measured['reach_advisories'])
    for name,data in [('实测',measured),('21 调整（非实测）',alternative)]:
        if data['layout_rejection']:
            print(name, data['layout_rejection'])
        print(name,'平面候选',data['planar_candidates'],'连续 IK',data['candidate']['order'] if data['candidate'] else '未通过')
    print('仅限离线检查，不能据此执行。')
    return 0 if measured['candidate'] else 1

if __name__=='__main__':
    raise SystemExit(main())
