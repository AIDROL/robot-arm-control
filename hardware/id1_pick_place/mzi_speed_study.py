"""Disconnected timing study for the 16:48 ID21 batch. No hardware entry or command output."""
import json
from pathlib import Path

import numpy as np

import mzi_sim_replay as sim
import mzi_six as six
from arm.sim_batch import candidates, verify
from arm.sim_joint import SimJointPlanner
from arm.sim_cruise import cruise, compare_ramps


def run():
    logs = Path(__file__).resolve().parent/'logs'
    source = logs/'20261222T084852604001Z-batch-plan'
    p = json.loads((source/'plan.json').read_text())
    scan = logs/'20261222T084850332320Z-snapshot/overhead.json'
    scene = {int(i):r for i,r in json.loads(scan.read_text()).items()}
    log = logs/'20261222T084955035733Z-run/arm/20261222T084955Z-8732811a73/events.jsonl'
    events = [json.loads(l) for l in log.read_text().splitlines()]
    seed = np.array(next(e['measured_start_joints_rad'] for e in events if e['event']=='direct_path_planned'))
    start = np.array(p['initial_tcp_m'])
    prob = six.read(six.PROBLEM)
    flows = sim.flows_for(prob,scene)
    _, traces, _, metrics = next(candidates([flows[i] for i in p['assembly_order']],scene,start,seed,lambda:False))
    if abs(metrics['total_reference_s'] - p['sim_control']['total_reference_s']) > .01:
        raise ValueError('Historical plan mismatch')
    planner = SimJointPlanner()
    rows, retimed = [], []
    for i,stage,line in traces:
        motion = flows[i].config.motion
        m = line.metrics
        candidate = compare_ramps(planner,line,motion)
        retimed.append((i,stage,candidate))
        # The 230 mm/s scenario is nominal MuJoCo timing only. No command compilation.
        other = line
        if stage in ('observation','pregrasp_transfer','transfer','park') and np.min(line.reference_m[:,2,3]) >= .399:
            other = planner.plan(line.q_rad[0],line.reference_m[-1],measured_start=line.reference_m[0],
                                 dt_s=.01,mode=m['mode'],speed_m_s=.230,
                                 linear_acc_m_s2=m['acceleration_m_s2'],
                                 joint_speed_rad_s=motion.max_joint_speed_rad_s,
                                 joint_acc_rad_s2=motion.joint_acceleration_rad_s2)
        rows.append(dict(marker=i,stage=stage,original_s=float(line.t_s[-1]),
                         studio_linear_cap_only_s=float(other.t_s[-1]),
                         studio_linear_peak_mm_s=other.metrics['peak_linear_speed_m_s']*1000.,
                         cruise_original_limits_s=float(candidate.t_s[-1]),
                         cruise_peak_mm_s=candidate.metrics['peak_linear_speed_m_s']*1000.,
                         cruise_peak_joint_deg_s=float(np.degrees(candidate.metrics['peak_joint_speed_rad_s']))))
    checks = verify(retimed,scene,prob,flows)
    if not checks['passed']:
        raise ValueError(checks['reason'])
    summary = {key:round(sum(r[key] for r in rows),2) for key in
               ('original_s','studio_linear_cap_only_s','cruise_original_limits_s')}
    summary.update(peak_studio_case_mm_s=max(r['studio_linear_peak_mm_s'] for r in rows),
                   peak_cruise_case_mm_s=max(r['cruise_peak_mm_s'] for r in rows),
                   peak_cruise_case_joint_deg_s=max(r['cruise_peak_joint_deg_s'] for r in rows),
                   cruise_chord_error_mm=checks['max_chord_error_mm'],
                   cruise_clearance_mm=checks['clearance']['min_clearance_mm'])
    return dict(hardware_authorized=False, summary=summary, source=source.name,
                scope='Offline nominal reference only. Excludes controller acceptance, hardware timing, cameras, grip and holds.',
                order=p['assembly_order'], strokes=rows)


if __name__=='__main__':
    print(json.dumps(run(),indent=2,allow_nan=False))
