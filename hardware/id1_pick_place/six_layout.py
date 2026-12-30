"""Rank a saved six-tag MZI scene. Never connects to a camera or controller."""
import argparse
from itertools import combinations
import json
from math import dist, degrees
from pathlib import Path

import numpy as np

from arm.bench_layout import require_mzi_layout
from arm import bench_geometry, mzi_optics
from arm.geometry import ArmError, checked_transform
from arm.m02 import (EMPTY_SWEEP_WEIGHT_MM_PER_RAD, GAP_MM, max_empty_sweep_rad,
                     park_pose, pending_pickups, pickup_reach_warnings, ranked_orders)
from arm.problem import HARDWARE_PROBLEM, base_radius, scene_inventory

ROOT = Path(__file__).resolve().parent
IDS = {1, 2, 4, 5, 21, 22}


def _geometry(problem, rows):
    inventory = scene_inventory(problem)
    if (problem.get("schema_version") != HARDWARE_PROBLEM or set(inventory) != IDS
            or set(problem["assembly_order"]) != IDS or set(rows) != IDS):
        raise ValueError("需要完整的 01、02、04、05、21、22 六个可搬运顶标和同场景实测数据")
    if inventory[2]["target"] != problem["screen_positions"]["near"]:
        raise ValueError("ID02 装配目标必须为 Near")
    radii = {i: base_radius(i, spec) for i, spec in inventory.items()}
    targets = {i: spec["target"] for i, spec in inventory.items()}
    points = {}
    for i, target in targets.items():
        row = rows[i]
        xy = [target["x_mm"], target["y_mm"]]
        if (row.get("marker_id", i) != i or len(row["xy_mm"]) != 2 or not np.isfinite(
                [*xy, target["yaw_deg"], *row["xy_mm"], row["yaw_deg"],
                 inventory[i]["height_above_table_mm"]]).all()):
            raise ValueError(f"ID{i:02d} 的标记或坐标无效")
        for axis, value in zip(("x", "y"), xy):
            lo, hi = problem["workspace_mm"][axis]
            if not lo <= value - radii[i] <= value + radii[i] <= hi:
                raise ValueError(f"ID{i:02d} 目标包络超出工作区")
        points[i] = xy
    for i, j in combinations(sorted(IDS), 2):
        if dist(points[i], points[j]) < radii[i] + radii[j] + GAP_MM:
            raise ValueError(f"ID{i:02d} 与 ID{j:02d} 目标间距不足")
    return targets, points, radii


def _nominal(order, problem, rows, targets, start):
    # Import the model only when there are pickups. Geometric validation has no
    # dependency on MuJoCo, and dimensions always come from the supplied problem.
    from library_ik import IK, height, sample, trial
    from library_plan import settings

    hw, eye = settings()
    solver = IK(.172)
    steps = []
    result = dict(order=list(order), found=False, steps=steps)
    if not solver.follow([start, start]):
        return dict(result, failed_at="start", reason="起始 TCP 无可用模型解，需核对记录和实际关节")
    for i in order:
        part = problem["markers"][str(i)]
        xyz = np.array([*rows[i]["xy_mm"], rows[i]["yaw_deg"]])
        goal = np.array([targets[i][k] for k in ("x_mm", "y_mm", "yaw_deg")])
        z = part["height_above_table_mm"] - problem["overhead"]["base_mounting_height_mm"]
        prior = solver.endpoint.copy(), solver.last.copy()
        choices = []
        for flip in (False, True):
            # trial searches default then symmetric grip. Adding 180 degrees
            # merely reverses that search order. Drop duplicate fallback results.
            spec = dict(part, grasp_yaw_adjustment_deg=part["grasp_yaw_adjustment_deg"] + 180 * flip)
            solver.endpoint, solver.last = prior
            test = trial(solver, xyz, goal, z, spec, eye, hw, chain=True)
            if test["found"] and not test["flip"]:
                choices.append((dict(test, flip=flip), solver.endpoint, solver.last))
        if not choices:
            return dict(result, failed_at=i, reason=f"ID{i:02d} 两种夹法均未找到连续模型解，需复查取料位及前件转场")
        selected, solver.endpoint, solver.last = max(
            choices, key=lambda candidate: candidate[0]["min_joint_margin_deg"])
        steps.append(dict(id=i, selected_flip=selected["flip"], choices=[c[0] for c in choices]))
    lift = hw["motion"]["transfer_tcp_z_mm"] / 1000.
    parking = solver.follow(list(sample([solver.endpoint, height(solver.endpoint, lift), park_pose()])),
                            solver.last)
    if not parking:
        return dict(result, failed_at="park", reason="末件至待机位缺少连续模型解")
    return dict(result, found=True, park=parking)


def analyze(problem, rows, start, *, optical=False):
    """Use int-keyed observations and T_base_from_tcp (metres) for offline ranking."""
    start = checked_transform(start)
    if optical:
        protocol = mzi_optics.load_protocol()
        problem, optical_plan = mzi_optics.plan(problem, protocol, usb=True)
    targets, points, radii = _geometry(problem, rows)
    pending = pending_pickups(problem, rows)
    sources = {i: row['xy_mm'] for i, row in rows.items()}
    final = {i: points[i] if i in pending else sources[i] for i in IDS}
    beam = None
    if optical:
        # A tag inside the motion deadband may still miss the optical aperture.
        # Check the predicted final poses, retaining measurements for skipped items.
        poses = {i: [*final[i], (targets[i] if i in pending else rows[i])['yaw_deg']] for i in IDS}
        centers = mzi_optics.centers_for(protocol['parts'], poses)
        mzi_optics.check_protocol(protocol, poses, centers)
        optical_plan['predicted_trace'] = mzi_optics.trace(protocol['parts'], poses, centers)
        beam = {i: c + [0., 0., bench_geometry.TABLE_Z_MM] for i, c in centers.items()}
    require_mzi_layout(problem, final, radii, sources=sources, direct_moves=pending, gap_mm=GAP_MM,
                       optical_centers=beam)
    candidates = ranked_orders(problem, rows, start, pending=pending)
    ranked = []
    for travel, seq in candidates:
        sweep = max_empty_sweep_rad(problem, rows, start, seq)
        ranked.append((travel + EMPTY_SWEEP_WEIGHT_MM_PER_RAD * sweep, seq, travel, degrees(sweep)))
    ranked.sort()
    dependencies = [(j, i) for i in pending for j in pending if i != j
                    and dist(points[i], rows[j]["xy_mm"]) < radii[i] + radii[j] + GAP_MM]
    report = dict(
        hardware_authorized=False,
        scope="离线检查台面、支架、顶标间预期光路和名义 IK。未验证实际光轴、实机关节、线缆、手眼或试提。",
        order=None, pending=pending, skipped=sorted(IDS.difference(pending)), targets=targets,
        occupancy_precedence=dependencies, candidate_count=len(ranked) if pending else 0,
        reach_warnings=pickup_reach_warnings({i: rows[i] for i in pending}),
        loaded_xy_mm={i: dist(rows[i]["xy_mm"], points[i]) for i in pending},
        nominal_ik=[])
    if optical:
        report.update(optical_plan=optical_plan, scope='仅限离线。假设按设计调整支杆和镜面，未验证实机光轴或抓放。')
        if not optical_plan['predicted_trace']['valid']:
            return dict(report, status='alignment_required')
    if not pending:
        return dict(report, order=[], status="already_placed")
    for _, order, travel, sweep in ranked[:3]:
        check = _nominal(order, problem, rows, targets, start)
        report["nominal_ik"].append(check)
        if check["found"]:
            return dict(report, status="offline_candidate", order=list(order),
                        empty_xy_mm=travel, peak_empty_sweep_deg=sweep)
    return dict(report, status="no_nominal_candidate_in_sample")


def main(argv=None):
    parser = argparse.ArgumentParser(description="离线六件排序，读取已保存的海康和 TCP 数据，不操作硬件")
    parser.add_argument("overhead", type=Path, help="overhead.json")
    parser.add_argument("status", type=Path, help="含 tcp 的记录或记录列表，列表取最后一项")
    parser.add_argument("--problem", type=Path, default=ROOT.parents[1] / "configs/probe/mzi.json")
    parser.add_argument("--optical", action="store_true", help="按 ROE 光心反推底座并在原 USB 工作区校验近屏方案")
    args = parser.parse_args(argv)
    try:
        rows = {int(k): v for k, v in json.loads(args.overhead.read_text()).items()}
        status = json.loads(args.status.read_text())
        start = (status[-1] if isinstance(status, list) else status)["tcp"]
        result = analyze(json.loads(args.problem.read_text()), rows, start, optical=args.optical)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return int(result["order"] is None)
    except (OSError, ValueError, KeyError, IndexError, TypeError, ImportError, ArmError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
