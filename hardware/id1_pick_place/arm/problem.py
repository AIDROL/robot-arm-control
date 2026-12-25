"""Inventory and ordering rules for hardware assembly problems."""

import math
from graphlib import CycleError, TopologicalSorter


HARDWARE_PROBLEM = "hardware-problem-v1"


def assembly_order(problem):
    ids = problem["assembly_order"]
    if not ids or any(type(marker_id) is not int for marker_id in ids) or len(set(ids)) != len(ids):
        raise ValueError("assembly_order 必须是非空且无重复的整数 ID 列表")
    return ids


def fixed_markers(problem):
    legacy = [problem["fixed_screen"]] if "fixed_screen" in problem else []
    return [*legacy, *problem.get("fixed_markers", ())]


def spare_markers(problem):
    legacy = [problem["spare_marker"]] if "spare_marker" in problem else []
    return [*legacy, *problem.get("spare_markers", ())]


def scene_marker_ids(problem):
    ids = [*assembly_order(problem),
           *(spec["marker_id"] for spec in (*fixed_markers(problem), *spare_markers(problem)))]
    if any(type(i) is not int for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("静止标记 ID 与在场清单冲突")
    known = set(ids)
    if "removed_marker" in problem:
        absent = problem["removed_marker"]["marker_id"]
        if type(absent) is not int or absent in known:
            raise ValueError("已移除标记 ID 与在场清单冲突")
        known.add(absent)
    if any(not 0 <= i < 40 or i + 10 in known for i in known):
        raise ValueError("顶标 ID 必须在 0–39 且不能与 ID+10 侧标冲突")
    return ids


def scene_inventory(problem):
    scene_marker_ids(problem)
    markers = problem["markers"]
    ids = assembly_order(problem)
    if set(markers) != set(map(str, ids)):
        raise ValueError("装配清单与 markers 不一致")
    inventory = {i: markers[str(i)] for i in ids}
    inventory.update((row["marker_id"], row) for row in (*fixed_markers(problem), *spare_markers(problem)))
    return inventory


def order_constraints(problem):
    ids = set(assembly_order(problem))
    edges = problem.get("order_constraints", [])
    if not isinstance(edges, list):
        raise ValueError("order_constraints 必须是先后 ID 对的列表")
    graph = TopologicalSorter()
    for edge in edges:
        if (not isinstance(edge, list) or len(edge) != 2
                or any(type(i) is not int or i not in ids for i in edge)):
            raise ValueError("顺序约束必须引用装配清单中的两个 ID")
        before, after = edge
        graph.add(after, before)
    try:
        graph.prepare()
    except CycleError as error:
        raise ValueError("顺序约束存在环路") from error
    return edges


def follows_constraints(order, constraints):
    position = {i: index for index, i in enumerate(order)}
    return all(position[a] < position[b] for a, b in constraints if a in position and b in position)


def base_radius(marker_id, spec):
    size = spec.get("base_size_mm")
    if "base_radius_mm" in spec:
        # Original Michelson M02 used a disk around the offset screen tag.
        # Never turn its radius into invented rectangular measurements.
        radius = spec["base_radius_mm"]
        if (marker_id != 2 or spec.get("role") != "detector" or size is not None
                or type(radius) not in (int, float) or not math.isfinite(radius) or radius < 75):
            raise ValueError("仅 ID02 可使用以顶标为中心的独立光屏包络，半径不得小于 75 mm")
        return float(radius)
    if (not isinstance(size, (list, tuple)) or len(size) != 2
            or any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in size)):
        raise ValueError(f"ID{marker_id:02d} 底座长宽必须是两个正数")
    return math.hypot(*size) / 2.
