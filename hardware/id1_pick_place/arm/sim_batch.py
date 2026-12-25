"""Joint planning shared by the offline replay and supervised USB batch.

Only the trajectory at the measured start of each stroke may be executed.
Candidate planning here performs no I/O to cameras, robot, gripper or network.
"""
import numpy as np

from .geometry import ArmError, rotation_error
from .model_gap import require_model_agreement
from .pick_place import bound_pick_steps
from .sim_joint import SimJointPlanner, SimPlanError
from .sim_sequence import rank_sequences
from .strokes import path_radii
from .photo_pose import PHOTO_Q, is_photo, require_photo


ADAPTIVE_VERTICAL = frozenset({'grasp_clearance', 'lift', 'lower'})


def validate_vertical(stage, start, goal, motion, speed, acc):
    # Use the same measured-pose tolerances as the entry checks. A diagonal,
    # turning stroke or reversed descent may not use the vertical envelope.
    dz = goal[2, 3] - start[2, 3]
    if not (stage in ADAPTIVE_VERTICAL and motion.mzi_speed_200
            and motion.mzi_speed_adaptive and motion.mzi_unified
            and 0 < speed <= (.200 if motion.mzi_speed_300 else .100) and 0 < acc <= .030
            and np.linalg.norm(goal[:2, 3]-start[:2, 3]) <= min(.001, motion.position_tolerance_m)
            and rotation_error(start, goal) <= min(.01, motion.rotation_tolerance_rad)
            and (dz > 0 if stage == 'lift' else dz < 0)):
        raise ArmError('INVALID_ADAPTIVE_VERTICAL', stage)


def plan_stroke(planner, q, start, goal, motion, speed, acc, *, wrist=False, stage=None):
    adaptive = getattr(motion, 'mzi_speed_adaptive', False) and stage in ADAPTIVE_VERTICAL
    if adaptive:
        validate_vertical(stage, start, goal, motion, speed, acc)
        if wrist:
            raise ArmError('INVALID_ADAPTIVE_VERTICAL', stage)
        # The geometry and its conservative branch seed are independent of
        # the final timed ramp. Keep the original low-axis ceiling.
        requested = speed
        speed = min(.040, speed)
    joint_limit = motion.max_joint_speed_rad_s
    if motion.high_transit:
        # The camera entry, vertical moves, alignment, contact and trial lift
        # retain their original rates, including the original joint ceiling.
        if speed > .040:
            if not (motion.at_transit_height(start, goal) and
                    (wrist or np.linalg.norm(start[:2,3] - goal[:2,3]) > .001)):
                raise ArmError('SPEED_LIMIT', '提速仅允许 Z400 水平搬运或独立转腕')
        else:
            joint_limit = min(joint_limit, np.deg2rad(10.))
    vertical = (np.linalg.norm(start[:2, 3] - goal[:2, 3]) < 1.e-6
                and rotation_error(start, goal) < 1.e-5)
    unified = motion.mzi_unified
    returning = unified and not wrist and is_photo(goal)
    options = dict(shared_home=PHOTO_Q, photo_return=returning) if unified else {}
    line = planner.plan(q, goal, measured_start=start, dt_s=.01, **options,
                        mode='wrist' if wrist else 'vertical' if vertical else 'cartesian',
                        speed_m_s=min(speed, motion.speed_m_s), linear_acc_m_s2=min(acc, motion.acceleration_m_s2),
                        joint_speed_rad_s=joint_limit,
                        joint_acc_rad_s2=motion.joint_acceleration_rad_s2)
    line.metrics.update(speed_m_s=float(speed), acceleration_m_s2=float(acc),
                        joint_limit_rad_s=float(joint_limit))
    if unified:
        if not motion.mzi_cruise or not motion.mzi_sim_control:
            raise ArmError('INVALID_SIM_RATES')
        line.metrics.update(control='isaac_dls_nullspace', home_rad=PHOTO_Q.tolist())
        if returning:
            require_photo(line.tcp_m[-1], line.q_end)
    if motion.mzi_cruise:
        if (not motion.mzi_sim_control or motion.mzi_fast_empty or
                not (0 < speed <= motion.speed_m_s and 0 < acc <= motion.acceleration_m_s2)):
            raise ArmError('INVALID_SIM_RATES')
        from .sim_cruise import compare_ramps
        original = float(line.t_s[-1])
        line = compare_ramps(planner, line, motion)
        line.metrics.update(original_duration_s=original,
                            timing='cruise' if 'ramp_fraction' in line.metrics else 'quintic')
    if adaptive:
        line.metrics['vertical_request_m_s'] = requested
    return line


def sample_plan(planner, candidate, configs, start, seed, canceled, *, native=False):
    pose, q = start.copy(), seed.copy()
    groups = [(c.marker_id, c.cycle) for c in candidate.choices]
    if candidate.parking:
        groups.append((groups[-1][0], candidate.parking))
    traces, legs = [], []
    for marker, group in groups:
        motion = configs[marker].motion
        steps = bound_pick_steps(pose, group, motion, measured_entry=True)
        through = path_radii(pose, steps)
        for j, (stage, goal, speed, acc) in enumerate(steps):
            if canceled():
                raise ArmError('JOB_CANCELED')
            legs.append((marker, stage, goal, speed, acc))
            # rotate_j7 issues one turn from the measured pose. Keep the
            # intermediate angles for IK review, not as physical stop points.
            if (native and stage == 'pregrasp_rotation' and j+1 < len(steps)
                    and steps[j+1][0] == stage):
                continue
            if j in through:
                continue
            try:
                line = plan_stroke(planner, q, pose, goal, motion, speed, acc,
                                   wrist=stage == 'pregrasp_rotation', stage=stage)
            except SimPlanError as error:
                error.details.update(marker_id=marker, stage=stage)
                raise
            q, pose = line.q_end, line.tcp_m[-1]
            traces.append((marker, stage, line))
    return traces, legs


def candidates(flows, observations, start, seed, canceled, *, count=8, native=False):
    planner = SimJointPlanner()
    configs = {flow.config.vision.marker_id: flow.config for flow in flows}
    alternatives = rank_sequences(flows, start, observations, start_j7_rad=seed[6],
                                  park=True, beam_width=16, limit=count, canceled=canceled)
    if native and is_photo(start) and observations[flows[0].config.vision.marker_id]['xy_mm'][0] < 0.:
        # Starting from the rear after ID21 was placed: a straight diagonal
        # across the base may fold link 4 into the destination row. Keep a
        # second beam for the existing Y-first bypass so pruning by distance
        # cannot discard every candidate with the alternative elbow posture.
        try:
            bypass = rank_sequences(flows,start,observations,start_j7_rad=seed[6],
                                    park=True,beam_width=16,limit=count,canceled=canceled,
                                    first_style='current/y-first/1')
        except ArmError as exc:
            if exc.code != 'BATCH_NO_VALID_ROUTE':
                raise
            bypass = []
        alternatives = bypass + [p for p in alternatives if not bypass or
                                 p.choices[0].style != 'current/y-first/1']
    if native and len(flows) == 1:
        # For a single part favour direct views with the shortest empty entry.
        def entry_length(item):
            path = item.choices[0].path
            return sum(np.linalg.norm(a[:3,3]-b[:3,3]) for a,b in zip(path,path[1:]))
        alternatives.sort(key=entry_length)
    failures = []
    for item in alternatives:
        try:
            traces, legs = sample_plan(planner, item, configs, start, seed, canceled, native=native)
        except ArmError as error:
            if not native or error.code != 'PHOTO_POSTURE_MISMATCH':
                raise
            failures.append(dict(code=error.code))
            continue
        except SimPlanError as error:
            failures.append(dict(code=error.code, **error.details))
            continue
        j7 = np.degrees(np.concatenate([t.q_rad[:, 6] for _, _, t in traces]))
        parts = [dict(marker_id=c.marker_id, grasp_flipped=c.flipped,
                      observation_style=c.style, observation_deg=float(np.degrees(c.yaw_rad)),
                      route_choice=c.route_choice, **c.diagnostics) for c in item.choices]
        metrics = dict(parts=parts, nominal_segments=len(legs), strokes=len(traces),
                       cruise_strokes=sum('ramp_fraction' in t.metrics for _, _, t in traces),
                       quintic_reference_s=sum(t.metrics.get('original_duration_s', t.t_s[-1]) for _, _, t in traces),
                       joint_reference_samples=len(j7), total_reference_s=sum(t.t_s[-1] for _, _, t in traces),
                       min_margin_deg=min(t.metrics['min_joint_margin_deg'] for _, _, t in traces),
                       peak_abs_j7_deg=float(abs(j7).max()), final_j7_deg=float(j7[-1]),
                       total_travel_j7_deg=float(np.abs(np.diff(j7)).sum()),
                       score=item.score, heuristic=item.diagnostics, rejected_model_candidates=failures.copy())
        yield item, traces, legs, metrics
    if len(failures) == len(alternatives):
        raise ArmError('BATCH_NO_VALID_ROUTE', f'关节参考轨迹不可行 {failures[:2]}')


def verify(traces, scan, problem, flows, canceled=lambda: False, *, rate_check=None):
    from .sim_clearance import screen_clearance
    from .sim_dispatch import compile_stroke, command_durations
    planner = SimJointPlanner()
    clearance = screen_clearance(((i, s, t.tcp_m, t.q_rad) for i,s,t in traces), scan, problem, planner=planner)
    if not clearance['passed']:
        return dict(passed=False, reason=str(clearance['violations'][:2]))
    points = 0
    gap = 0.
    rates = []
    timing = []
    for i, s, t in traces:
        if canceled():
            raise ArmError('JOB_CANCELED')
        motion = flows[i].config.motion
        # The nominal replay has no controller. Check each planned joint chord
        # against the model FK, with the same fixed registration as its reference.
        def fk(q):
            return t.alignment @ planner.fk(q)
        try:
            result = compile_stroke(planner, t, motion, fk=fk, wrist=s=='pregrasp_rotation')
        except (ArmError, SimPlanError) as exc:
            return dict(passed=False, reason=f'ID{i} {s} {exc}')
        if rate_check is not None:
            for index, point in enumerate(result):
                try:
                    rate_check(point)
                except ArmError as exc:
                    raise ArmError(exc.code, f'ID{i:02d} {s} point={index+1}, {exc}') from exc
        points += len(result)
        timing.append(dict(marker=i, stage=s, commands=len(result),
                           independent_ramps_s=float(command_durations(t.q_rad[0],result).sum()) if result else 0.))
        rates.extend((p.speed, p.acceleration) for p in result)
        gap = max(gap, max((p.chord_error_mm for p in result), default=0.))
    if not rates:
        return dict(passed=False, reason='无有效运动路点')
    return dict(passed=True, clearance=clearance, joint_commands=points, max_chord_error_mm=gap,
                independent_ramps_s=sum(d['independent_ramps_s'] for d in timing), command_timing=timing,
                minimum_command_rates=np.min(rates, axis=0).tolist(),
                peak_command_rates=np.max(rates, axis=0).tolist())


def review_batch(arm, flows, observations, start, canceled, rejected_prefixes, *, scene, problem):
    """Validate the selected branch with the existing independent controller gate."""
    from id1_task import preview_candidate
    from .sim_dispatch import _rate_limits
    by_id = {f.config.vision.marker_id: f for f in flows}

    from .joint_trace import CURRENT
    native = getattr(CURRENT.get(), 'native', False) is True
    if native:
        forecast_model = SimJointPlanner()
        from .native_linear import check_profile
        check_profile(arm)
    seed = arm.read_joint_angles()
    rejected = []
    options = dict(native=True) if native else {}
    for item, traces, legs, metrics in candidates(flows, observations, start, seed, canceled, **options):
        if native:
            from .autoarm import verify_native
            try:
                checked, actual = verify_native(traces, scene, problem, by_id, canceled, sdk=arm.sdk)
            except ArmError as exc:
                if exc.code not in ('NATIVE_CLEARANCE', 'NATIVE_PHOTO_SWEEP_REJECTED',
                                    'NATIVE_LINEAR_PROFILE','NATIVE_LINEAR_RANK','NATIVE_LINEAR_RATES',
                                    'MODEL_FORECAST_MISMATCH'):
                    raise
                rejected.append(str(exc))
                continue
            metrics.update(native=checked['commands'], native_count=checked['command_count'],
                           ideal_motion_s=checked['ideal_motion_s'],
                           total_reference_s=sum(t.t_s[-1] for _,_,t in actual))
        else:
            checked = verify(traces, scene, problem, by_id, canceled,
                             rate_check=lambda point: _rate_limits(arm.sdk, point))
            if not checked['passed']:
                rejected.append(checked['reason'])
                continue
            for key in ('joint_commands', 'independent_ramps_s', 'command_timing', 'max_chord_error_mm',
                        'minimum_command_rates', 'peak_command_rates'):
                metrics[key] = checked[key]
        check = checked['clearance']
        steps = [(f'ID {i:02d} {s}' if s != 'park' else 'park', goal, v, a)
                 for i, s, goal, v, a in legs]
        for flow in flows:
            arm.check_direct_rates([(s, pose, v, acc) for i, s, pose, v, acc in legs
                                     if i == flow.config.vision.marker_id], flow.config.motion)
        entry = max(1, next((k for k, (_, stage, *_rest) in enumerate(legs)
                             if stage != 'observation'), len(legs)))
        arm._check_start(start, seed)
        try:
            rows = preview_candidate(arm, steps, rejected_prefixes, entry_count=entry, direct=True)
            if native:
                # The time-weighted MoveL prediction and the ordinary SDK IK
                # sweep may use different elbows. Check both before START.
                for marker, stage, stroke in actual:
                    arm._check_chain_cancel()
                    arm._idle(ready=True)
                    predicted = stroke.q_end
                    require_model_agreement(forecast_model, predicted, arm._forward_pose(predicted),
                                            f'ID {marker:02d} {stage} predicted endpoint')
                arm._check_start(start, seed)
        except ArmError as error:
            if error.code not in ('CONTROLLER_PREVIEW_REJECTED', 'TCP_LIMIT', 'JOINT_LIMIT', 'IK_BRANCH_CHANGE',
                                  'MODEL_FORECAST_MISMATCH'):
                raise
            arm._check_start(start, seed)
            rejected.append(str(error))
            continue
        if (len(rows) != len(steps) or any(row.get('step_index') != k or row['stage'] != steps[k][0]
                or (k < entry and row.get('static_tcp_queried') is not True) for k, row in enumerate(rows))):
            raise ArmError('CONTROLLER_PREVIEW_INCOMPLETE')
        selections = {c.marker_id: (c.yaw_rad, c.flipped, 1., c.style, True) for c in item.choices}
        report = dict(status='kinematics_checked', scope='measured start, nominal joint and SDK checks only',
                      controller_steps=0, entry_tcp_steps=entry, initial_tcp_m=start.tolist(), segments=rows,
                      initial_snapshot=next(iter(observations.values())).get('initial_snapshot'),
                      short_legs=True, sim_control=metrics, parts=metrics['parts'], clearance=check,
                      rejected_sim_plans=rejected)
        return report, selections
    raise ArmError('BATCH_NO_VALID_ROUTE', f'关节方案均未通过 {rejected[-2:]}')
