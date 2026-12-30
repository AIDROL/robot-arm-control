"""Offline ordering of nominal cycles for subsequent continuous IK/FK checks.

For a downward tool, azimuth motion of the arm adds to the wrist angle and
world yaw subtracts from it. This planar estimate deliberately stays unwrapped
across parts. It is a ranking heuristic, never evidence of reachability.
"""
from dataclasses import dataclass, replace
from math import atan2, degrees, hypot, isfinite, radians

import numpy as np

from .geometry import ArmError, checked_transform, wrap_yaw, yaw_of
from .m02 import GAP_MM, require_mzi_pickup_margin
from .sim_clearance import tool_fixture_gap


@dataclass(frozen=True)
class CycleChoice:
    marker_id: int
    path: list
    style: str
    yaw_rad: float
    flipped: bool
    cycle: list
    route_choice: int
    diagnostics: dict


@dataclass(frozen=True)
class SequencePlan:
    choices: tuple[CycleChoice, ...]
    parking: list
    score: float
    diagnostics: dict


def _winding_cost(peak):
    # Soft costs in degree equivalents. Avoid the edge even when the nominal
    # endpoint is still inside +/-360. No joint safety check is replaced.
    return max(peak - 240., 0.) ** 2 / 20. + 20. * max(peak - 330., 0.)


def ranked_flips(current, pick_tcp, preferred, *, start_j7_rad):
    """Rank both *already permitted* symmetric grasps from the actual view.

    Call only for a symmetric part. The caller still checks each candidate.
    Preserve the batch choice on ties or when the change saves very little.
    """
    start = degrees(start_j7_rad)
    if not isfinite(start):
        raise ArmError('INVALID_JOINT_ANGLES')
    delta = yaw_of(checked_transform(current)) - yaw_of(checked_transform(pick_tcp))

    def cost(flipped):
        turn = degrees(wrap_yaw(delta + (np.pi if flipped else 0.)))
        return abs(turn) + _winding_cost(abs(start + turn)) + 12. * (flipped != bool(preferred))

    return sorted((False, True), key=cost)


@dataclass(frozen=True)
class _Trace:
    end: float
    low: float
    high: float
    travel: float
    turn: float
    cost: float


def _trace(start, steps):
    """Measure a geometry once, then apply it to different incoming windings."""
    previous = start
    yaw = yaw_of(start)
    offset = low = high = travel = distance = yaw_travel = turn = 0.
    for stage, tcp, _, _ in steps:
        next_yaw = yaw_of(tcp)
        x, y = previous[:2, 3]
        u, v = tcp[:2, 3]
        bearing = atan2(x*v - y*u, x*u + y*v) if (x or y) and (u or v) else 0.
        yaw_delta = degrees(wrap_yaw(next_yaw - yaw))
        change = degrees(bearing) - yaw_delta
        offset += change
        low, high = min(low, offset), max(high, offset)
        travel += abs(change)
        yaw_travel += abs(yaw_delta)
        distance += hypot(u - x, v - y)
        if stage == 'pregrasp_rotation':
            # Sum all subdivided legs, so splitting a 160 degree turn into
            # several short commands does not hide its total wrist travel.
            turn += abs(change)
        previous, yaw = tcp, next_yaw
    cost = travel + .35 * yaw_travel + 100. * distance + .5 * turn + 3. * max(0., turn - 90.)
    return _Trace(offset, low, high, travel, turn, cost)


def _options(flow, start, info, canceled):
    marker_id = flow.config.vision.marker_id
    xyz = np.asarray([*info['xy_mm'], info['base_z_mm']], dtype=float) / 1000.
    yaw = radians(info['yaw_deg'])
    if xyz.shape != (3,) or not np.isfinite(xyz).all() or not isfinite(yaw):
        raise ArmError('INVALID_PICKUP_POSITION')
    if flow.config.motion.mzi_pickup_margin:
        require_mzi_pickup_margin({marker_id: info}, 'offline sequence')
    count = 2 if flow.config.grasp.symmetric_180 else 1
    for index, (path, style) in enumerate(flow._observation_options(start, xyz[:2])):
        if canceled and canceled():
            raise ArmError('JOB_CANCELED')
        for alternate in range(count):
            view, flipped, cycle = flow.nominal_cycle(start, xyz, yaw, observation_path=path,
                                                       alternate_grasp=bool(alternate))
            # Drop blocked views before beam-width pruning. The final FK
            # screen separately inspects the actual arm and loaded trajectory.
            if _blocked(start, cycle):
                continue
            choice = CycleChoice(marker_id, path, style, float(view), bool(flipped), cycle,
                                 index * count + alternate, {})
            yield choice, _trace(start, cycle)


def _blocked(start, steps):
    path = np.stack([start, *(step[1] for step in steps)])
    gap, _ = tool_fixture_gap(path)
    return gap < GAP_MM


def _extend(plan, trace, *, choice=None, parking=None):
    diag = plan.diagnostics
    start = diag['estimated_end_j7_deg']
    end = start + trace.end
    peak = max(abs(start + trace.low), abs(start + trace.high))
    score = plan.score + trace.cost + _winding_cost(peak)
    choices = plan.choices
    if choice is not None:
        local = dict(estimated_start_j7_deg=start, estimated_end_j7_deg=end,
                     estimated_peak_abs_j7_deg=peak, estimated_pregrasp_turn_deg=trace.turn,
                     estimated_travel_j7_deg=trace.travel)
        choices += (replace(choice, diagnostics=local),)
    return SequencePlan(choices, parking if parking is not None else [], score, dict(
        estimated_start_j7_deg=diag['estimated_start_j7_deg'], estimated_end_j7_deg=end,
        estimated_peak_abs_j7_deg=max(peak, diag['estimated_peak_abs_j7_deg']),
        estimated_travel_j7_deg=diag['estimated_travel_j7_deg'] + trace.travel,
        estimated_peak_pregrasp_turn_deg=max(trace.turn, diag['estimated_peak_pregrasp_turn_deg']),
        includes_park=parking is not None, ik_verified=False))


def _prune(plans, width):
    # Keep alternative flip sequences and winding branches alive, even if
    # several observation styles produce nearly identical local costs.
    ordered = sorted(plans, key=lambda p: p.score)
    unique, rest, seen = [], [], set()
    for plan in ordered:
        key = tuple(c.flipped for c in plan.choices), round(plan.diagnostics['estimated_end_j7_deg'] / 30.)
        if key in seen:
            rest.append(plan)
        else:
            seen.add(key)
            unique.append(plan)
        if len(unique) == width:
            break
    return sorted((unique + rest)[:width], key=lambda p: p.score)


def rank_sequences(flows, start, observations, *, start_j7_rad, park=True, beam_width=16,
                   limit=6, canceled=None, first_style=None):
    """Return sorted alternatives in the supplied part order, without device I/O.

    Observations use the batch planner's mm/degree schema. Cycle and parking
    steps are the original nominal steps, before speed limits or subdivision
    by the caller. A new invocation starts a new search, including its caches.
    """
    flows = tuple(flows)
    start = checked_transform(start)
    first = degrees(start_j7_rad)
    if not flows or not isfinite(first) or min(beam_width, limit) < 1:
        raise ArmError('INVALID_BATCH_PREVIEW')
    beam = [SequencePlan((), [], 0., dict(estimated_start_j7_deg=first, estimated_end_j7_deg=first,
                                         estimated_peak_abs_j7_deg=abs(first), estimated_travel_j7_deg=0.,
                                         estimated_peak_pregrasp_turn_deg=0.))]
    for i, flow in enumerate(flows):
        marker_id = flow.config.vision.marker_id
        last = i == len(flows) - 1
        cache, park_cache, expanded = {}, {}, []
        for prefix in beam:
            if canceled and canceled():
                raise ArmError('JOB_CANCELED')
            pose = prefix.choices[-1].cycle[-1][1] if prefix.choices else start
            key = pose.tobytes()
            if key not in cache:
                try:
                    cache[key] = list(_options(flow, pose, observations[marker_id], canceled))
                except ArmError as error:
                    if error.code != 'OBSERVATION_REACH_LIMIT':
                        raise
                    # A different predecessor may leave another path to the
                    # same view. The generator already rejects invalid detours.
                    cache[key] = []
            for choice, trace in cache[key]:
                if i == 0 and first_style is not None and choice.style != first_style:
                    continue
                plan = _extend(prefix, trace, choice=choice)
                if last and park:
                    end = choice.cycle[-1][1]
                    endpoint = end.tobytes()
                    if endpoint not in park_cache:
                        steps = flow.park_steps(end)
                        park_cache[endpoint] = None if _blocked(end, steps) else (steps, _trace(end, steps))
                    if park_cache[endpoint] is None:
                        continue
                    steps, tail = park_cache[endpoint]
                    plan = _extend(plan, tail, parking=steps)
                expanded.append(plan)
        if not expanded:
            raise ArmError('BATCH_NO_VALID_ROUTE', f'ID {marker_id:02d}')
        beam = _prune(expanded, min(limit, beam_width) if last else beam_width)
    return beam


def rank_item(flow, start, observation, *, start_j7_rad, limit=6, canceled=None):
    """Rebuild one part from a fresh pose and observation, without a park leg."""
    plans = rank_sequences([flow], start, {flow.config.vision.marker_id: observation},
                           start_j7_rad=start_j7_rad, park=False, beam_width=limit,
                           limit=limit, canceled=canceled)
    return [plan.choices[0] for plan in plans]
