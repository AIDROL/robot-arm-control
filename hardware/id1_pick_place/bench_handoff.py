"""File contract shared by the Michelson runner and the hardware batch."""

import json
import math


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def assembly_order(problem):
    ids = problem["assembly_order"]
    if not ids or any(type(marker_id) is not int for marker_id in ids) or len(set(ids)) != len(ids):
        raise ValueError("assembly_order 必须是非空且无重复的整数 ID 列表")
    return ids


def pose_values(observation, marker_id):
    if observation["marker_id"] != marker_id:
        raise ValueError(f"海康记录与 ID {marker_id:02d} 不符")
    x, y = observation["xy_mm"]
    values = (x, y, observation["base_z_mm"], observation["yaw_deg"])
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"ID {marker_id:02d} 海康位姿含非有限值")
    return values


def verified_routes(folder, problem_path, snapshot_path=None):
    """Only accept a complete PhysX bench assembly for this exact task input."""
    problem = read_json(problem_path)
    if (folder / "input-problem.json").read_bytes() != problem_path.read_bytes():
        raise ValueError("Isaac 输入和本轮任务 JSON 不一致")
    archived = folder / "input-overhead.json"
    if snapshot_path is not None and archived.read_bytes() != snapshot_path.read_bytes():
        raise ValueError("Isaac 输入和海康初扫不一致")
    initial = read_json(archived)
    result = read_json(folder / "result.json")
    if (not result["engine"].startswith("Isaac Sim ") or result["stage"] != "assembly"
            or result["success"] is not True or result["scene_gate_passed"] is not True
            or result["unsafe_contacts"] != []):
        reason = result.get("failure")
        raise ValueError(f"本轮 Isaac 未通过完整桌面摆放和接触检查：{reason}" if reason
                         else "本轮 Isaac 未通过完整桌面摆放和接触检查")
    ids = assembly_order(problem)
    names = [problem["markers"][str(marker_id)]["simulation_body"] for marker_id in ids]
    placements = result["placements"]
    if [row["id"] for row in placements] != names or result["bench_capture"]["assembly_order"] != names:
        raise ValueError("Isaac 已完成的器件顺序和本轮任务不一致")
    routes = {}
    for marker_id, row in zip(ids, placements):
        key = str(marker_id)
        x, y, z, yaw = pose_values(initial[key], marker_id)
        measured = result["bench_capture"]["observations"][key]
        if (measured["xy_mm"] != [x, y] or measured["tag_z_mm"] != z or measured["yaw_deg"] != yaw
                or result["bench_capture"]["marker_ids"][row["id"]] != marker_id
                or row["success"] is not True):
            raise ValueError(f"ID {marker_id:02d} 仿真位姿或摆放验收不匹配")
        route = row["route"]
        for name in ("observation_tcp_m", "lift_tcp_m", "transfer_tcp_m"):
            pose = route[name]
            if (len(pose) != 4 or any(len(axis) != 4 for axis in pose)
                    or not all(math.isfinite(value) for axis in pose for value in axis)):
                raise ValueError(f"ID {marker_id:02d} 的仿真路点格式无效")
        if not abs(route["transfer_turn_rad"]) <= math.pi:
            raise ValueError(f"ID {marker_id:02d} 的仿真搬运方向无效")
        routes[marker_id] = route
    return initial, routes


def check_scene(problem, initial, current):
    """Reject moved parts before dispatching any motion, using wrapped marker yaw."""
    settings = problem["workflow"]
    xy_limit, yaw_limit = settings["scene_match_xy_mm"], settings["scene_match_yaw_deg"]
    if not all(math.isfinite(limit) and limit > 0 for limit in (xy_limit, yaw_limit)):
        raise ValueError("场景复拍阈值必须是正数")
    differences = {}
    mismatches = []
    checked = list(assembly_order(problem))
    for key in ("fixed_screen", "spare_marker"):
        if key in problem and problem[key]["marker_id"] not in checked:
            checked.append(problem[key]["marker_id"])
    for marker_id in checked:
        x, y, z, yaw = pose_values(initial[str(marker_id)], marker_id)
        new_x, new_y, new_z, new_yaw = pose_values(current[marker_id], marker_id)
        delta_xy = math.hypot(new_x - x, new_y - y)
        yaw_correction = (yaw - new_yaw + 180.) % 360. - 180.
        delta_yaw = abs(yaw_correction)
        if delta_xy > xy_limit or delta_yaw > yaw_limit or not math.isclose(new_z, z, abs_tol=1e-6):
            mismatches.append(f"ID {marker_id:02d} XY 差 {delta_xy:.2f} mm，"
                              f"回到基准所需 ΔX {x-new_x:+.2f} mm，ΔY {y-new_y:+.2f} mm，"
                              f"Δyaw {yaw_correction:+.2f}°，ΔZ {z-new_z:+.2f} mm")
        differences[marker_id] = {"xy_mm": delta_xy, "yaw_deg": delta_yaw}
    if mismatches:
        raise ValueError("场景与基准不一致（机械臂基座坐标系）\n" + "\n".join(mismatches))
    return differences
