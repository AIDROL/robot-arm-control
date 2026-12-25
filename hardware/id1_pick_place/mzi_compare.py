"""Disconnected model replay and alignment of timestamped feedback to the same reference."""
import json
from pathlib import Path
import numpy as np
import mujoco as mj
from arm.sim_joint import SimJointPlanner


def replay(model, t, q):
    """Gravity-compensated MuJoCo bare-arm actuators, initialized at rest once per stroke."""
    data = mj.MjData(model)
    data.qpos[:] = q[0]
    data.ctrl[:] = q[0]
    mj.mj_forward(model,data)
    result = np.empty_like(q)
    result[0] = q[0]
    dt = float(model.opt.timestep)
    n = round(.01/dt)
    if not (n and abs(dt*n-.01)<1e-10 and np.allclose(np.diff(t),.01)):
        raise ValueError('reference must use the 100 Hz planning grid')
    for k in range(1,len(t)):
        increment = (q[k]-q[k-1])/n
        for j in range(n):
            data.ctrl[:] = q[k-1] + (j+1)*increment
            data.qfrc_applied[:] = data.qfrc_bias
            mj.mj_step(model,data)
        result[k] = data.qpos
    if not np.isfinite(result).all() or abs(data.time-t[-1]) > 1e-6 or any(w.number for w in data.warning):
        raise ValueError('MuJoCo replay failed')
    return result


def errors(a,b):
    e = np.rad2deg(a-b)
    return dict(rms_deg=np.sqrt(np.mean(e**2,axis=0)).tolist(),
                peak_deg=np.max(abs(e),axis=0).tolist(),
                end_deg=e[-1].tolist())


def plot(out, rows, live):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(13,10),dpi=130)
    FigureCanvasAgg(fig)
    ax = fig.subplots(7,1,sharex=True)
    colors = ['#183e64','#e38028','#14826f']
    labels = ['Joint reference','MuJoCo bare arm','SDK feedback']
    for number,(offset,series) in enumerate(rows):
        for j,(t,q) in enumerate(series):
            for i,a in enumerate(ax):
                a.plot(t+offset,np.degrees(q[:,i]),color=colors[j],lw=1.2 if j==0 else .9,
                       ls='--' if j==1 else '-',label=labels[j] if number==0 else None)
    for i,a in enumerate(ax):
        a.set_ylabel(f'J{i+1} (deg)')
        a.grid(alpha=.2)
    ax[0].legend(loc='lower center',bbox_to_anchor=(.5,1.03),ncol=3,frameon=False)
    ax[-1].set_xlabel('Host time since first command (s)' if live else 'Reference motion time (s)')
    fig.suptitle('Measured feedback and reference by stroke' if live else
                 'Offline joint tracking | no hardware data',fontsize=16)
    fig.subplots_adjust(hspace=.19,top=.90,left=.09,right=.98,bottom=.06)
    fig.savefig(out/'joint-comparison.png')


def save(out, report):
    (out/'joint-comparison.json').write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    print('七轴轨迹对比',out/'joint-comparison.json',flush=True)


def compare_model(out,traces):
    model = SimJointPlanner().model
    rows, sims, strokes = [],[],[]
    offset = 0.
    for i,stage,line in traces:
        t,q = line.t_s,line.q_rad
        sim = replay(model,t,q)
        rows.append((offset,[(t,q),(t,sim)]))
        strokes.append(dict(marker=i,phase=stage,simulation_vs_reference=errors(sim,q)))
        sims.append(sim)
        offset += t[-1]
    q = np.vstack([line.q_rad for _,_,line in traces])
    actual = np.vstack(sims)
    summary = dict(source='offline_mujoco_nohand',hardware_feedback=False,
                   assumption='gravity compensated, reset at each stroke, no G2/load/cables or firmware timing',
                   strokes=len(strokes),samples=len(q),simulation_vs_reference=errors(actual,q))
    np.savez_compressed(out/'simulation.npz',q_rad=actual,
                        offsets=np.cumsum([0]+list(map(len,sims))))
    save(out,dict(summary,details=strokes))
    plot(out,rows,False)
    return summary


def interpolate(t,q,x):
    return np.column_stack([np.interp(x,t,col) for col in q.T])


def incomplete_stroke(folder, item, events):
    """Describe recorded progress only. Acknowledged commands can still be queued."""
    prepared = next((e for e in events if e['event']=='prepared'), {})
    requests = [e for e in events if e['event']=='request']
    first = requests[0] if requests else prepared
    item.update(marker=first.get('marker'),phase=first.get('phase'),
                planned_commands=prepared.get('count'),speed_scale=prepared.get('speed_scale'),
                requested_commands=len(requests),acked_commands=sum(e['event']=='ack' for e in events),
                feedback_samples=0)
    path = folder / f"stroke-{item['segment']:04d}.npz"
    if path.is_file():
        with np.load(path) as ref:
            if 't_s' in ref and len(ref['t_s']):
                item['reference_s'] = float(ref['t_s'][-1])
            if 'commands_rad' in ref:
                item['planned_commands'] = len(ref['commands_rad'])
            if 'reference_m' in ref and len(ref['reference_m']):
                # JointTrace stores a plan anchored at the measured start.
                start,goal = 1000.*ref['reference_m'][[0,-1],:3,3]
                item.update(start_mm=start.tolist(),goal_mm=goal.tolist(),
                            target_distance_mm=float(np.linalg.norm(goal-start)))
    if not requests:
        return
    origin = first['t']
    reports = [e for e in events if e['event']=='report' and e['t']>=origin]
    if not reports:
        return
    item.update(feedback_samples=len(reports),elapsed_to_last_report_s=reports[-1]['t']-origin)
    for name,row in zip(('last_report','prior_report'),reversed(reports)):
        item[name] = {key:row.get(key) for key in ('state','queue','error','warning')}
    t = np.array([row['t']-origin for row in reports])
    item['max_report_gap_s'] = float(np.diff(np.r_[0.,t]).max())
    # Never bridge a missing, duplicate or stale report to estimate speed.
    xyz = np.full((len(t),3),np.nan)
    for i,row in enumerate(reports):
        tcp = row.get('tcp')
        if isinstance(tcp,list) and len(tcp)>=3 and all(isinstance(v,(int,float)) for v in tcp[:3]):
            xyz[i] = tcp[:3]
    valid = np.flatnonzero(np.isfinite(xyz).all(axis=1))
    if not len(valid):
        return
    final = xyz[valid[-1]]
    item.update(first_feedback_mm=xyz[valid[0]].tolist(),last_feedback_mm=final.tolist(),
                last_tcp_elapsed_s=float(t[valid[-1]]))
    if 'goal_mm' in item:
        item['remaining_mm'] = float(np.linalg.norm(goal-final))
        item['displacement_mm'] = float(np.linalg.norm(final-start))
        delta = goal-start
        if delta@delta > 1.e-12:
            item['progress_fraction'] = float((final-start)@delta/(delta@delta))
    dt = np.diff(t)
    steps = np.linalg.norm(np.diff(xyz,axis=0),axis=1)
    good = (dt>0.) & (dt<=.5) & np.isfinite(steps)
    if good.any():
        item['sampled_tcp_s'] = float(dt[good].sum())
        item['peak_sampled_tcp_mm_s'] = float(np.max(steps[good]/dt[good]))
        item['mean_sampled_tcp_mm_s'] = float(steps[good].sum()/dt[good].sum())


def compare_feedback(out, *, destination=None):
    """Never interpolate a missing hardware stroke. Keep time and progress errors separate."""
    out = Path(out)
    dest = out if destination is None else Path(destination)
    dest.mkdir(parents=True,exist_ok=True)
    model = SimJointPlanner().model
    groups = {}
    times = []
    for line in (out/'feedback.jsonl').open():
        event = json.loads(line)
        if event['event']=='report':
            times.append(event['t'])
        groups.setdefault(event['segment'],[]).append(event)
    details,rows = [],[]
    epoch = None
    for k,events in sorted(groups.items()):
        if not k:
            continue
        begin = next((x for x in events if x['event']=='request'),None)
        end = next((x for x in events if x['event']=='settled'),None)
        item = dict(segment=k,status='incomplete')
        details.append(item)
        if not begin or not end:
            continue
        origin = begin['t']
        if epoch is None:
            epoch=origin
        feedback=[x for x in events if x['event']=='report' and origin<=x['t']<=end['t']]
        item.update(marker=begin['marker'],phase=begin['phase'],feedback_samples=len(feedback))
        if len(feedback)<2:
            continue
        measured = np.array([x['q'] for x in feedback])
        t = np.array([x['t']-origin for x in feedback])
        duration = end['t']-origin
        gaps=np.diff(np.r_[0,t,duration])
        item['max_report_gap_s']=float(gaps.max())
        if gaps.min()<0 or gaps.max()>.5 or duration<=0:
            item['status']='feedback_gap'
            continue
        with np.load(out/f'stroke-{k:04d}.npz') as ref:
            grid,q = ref['t_s'],ref['q_rad']
            if 'native' in ref:
                item['native'] = str(ref['native'])
                count = 1
            else:
                count = len(ref['commands_rad'])
            if sum(e['event']=='ack' for e in events)!=count:
                continue
        sim = replay(model,grid,q)
        speed_rows = [x.get('speed_rad_s') for x in feedback]
        velocities = np.array([row if row is not None else [np.nan]*7 for row in speed_rows])
        if np.isfinite(velocities).all():
            item['measured_peak_deg_s'] = np.degrees(np.abs(velocities).max(axis=0)).tolist()
        np.savez_compressed(dest/f'comparison-{k:04d}.npz',reference_t_s=grid,reference_rad=q,
                            model_rad=sim,feedback_t_s=t,feedback_rad=measured,feedback_speed_rad_s=velocities)
        # Compare at actual report times. Hold the reference endpoint after the
        # planned duration. Explicitly label the separate duration-normalized metric.
        item.update(status='compared',reference_s=float(grid[-1]),actual_s=duration,
                    measured_vs_reference=errors(measured,interpolate(grid,q,t)),
                    measured_vs_model=errors(measured,interpolate(grid,sim,t)),
                    normalized_time_vs_reference=errors(measured,interpolate(grid,q,t*grid[-1]/duration)),
                    settled_error_deg=np.degrees(np.array(end['actual_q'])-q[-1]).tolist())
        rows.append((origin-epoch,[(grid,q),(grid,sim),(t,measured)]))
    for item in details:
        if item['status']=='incomplete':
            incomplete_stroke(out,item,groups[item['segment']])
    save(dest,dict(source='SDK rich reports, radians, monotonic host receipt time',samples=len(times),
                  max_session_gap_s=float(np.diff(times).max()) if len(times)>1 else None,
                  compared=len(rows),strokes=details))
    if rows:
        plot(dest,rows,True)
