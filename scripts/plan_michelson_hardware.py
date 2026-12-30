"""Convert the fixed-FAT simulation layout into offline xArm placement targets."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from hardware.id1_pick_place.arm import bench_geometry as bench
from hardware.id1_pick_place.arm.bench_layout import (
    MICHELSON_LEGS, MZI_IDS, require_beam_clear, require_footprint_clear, require_mzi_layout,
)
from hardware.id1_pick_place.arm.m02 import RADII_MM
from hardware.id1_pick_place.arm.problem import (HARDWARE_PROBLEM, base_radius, fixed_markers,
                                                order_constraints, scene_inventory, spare_markers)
from hardware.id1_pick_place.bench_handoff import pose_values


LAYOUT = Path(__file__).resolve().parents[1] / "configs/optical_setups/michelson_fixed_fat.json"
MARKER_IDS = {"splitter": 3, "reference_mirror": 21, "adjustable_mirror": 22}


def rotation_xy(degrees):
    return Rotation.from_euler("z", degrees, degrees=True).as_matrix()[:2, :2]


def normalize_yaw(degrees):
    value = (degrees + 180.) % 360. - 180.
    return 180. if value == -180. else value


def finite(value, shape, name):
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"{name} must have shape {shape} and finite values")
    return result


def simulation_targets(layout, *, expected_profile=None):
    from simulation.mujoco.michelson_experiment import load_layout, make_scene

    config, body_targets = load_layout(layout)
    if (expected_profile is not None and
            (expected_profile == bench.PROFILE) != (config.get('workbench_profile') == bench.PROFILE)):
        raise ValueError('WDIT2012 requires matching simulation and probe bench profiles')
    model = make_scene(config, body_targets)
    base = model.body("link_base")
    base_from_world = Rotation.from_quat(base.quat[[1, 2, 3, 0]]).inv()
    targets = {}
    for component in config["components"]:
        body = body_targets[component["id"]]
        optical_world = np.asarray(component["optical_center_world_m"])
        optical_mm = base_from_world.apply(optical_world - base.pos) * 1000.
        origin_mm = base_from_world.apply(body[:3, 3] - base.pos) * 1000.
        yaw = (base_from_world * Rotation.from_matrix(body[:3, :3])).as_euler("xyz", degrees=True)[2]
        targets[component["role"]] = (optical_mm, origin_mm, float(yaw))
    splitter_name = next(c["id"] for c in config["components"] if c["role"] == "splitter")
    splitter_site = model.site(splitter_name + "_optical_axis")
    body_from_optical = Rotation.from_quat(splitter_site.quat[[1, 2, 3, 0]])
    world_from_body = Rotation.from_matrix(body_targets[splitter_name][:3, :3])
    normal = (base_from_world * world_from_body * body_from_optical).apply([0., 0., 1.])
    splitter_line_yaw = float(np.degrees(np.arctan2(normal[1], normal[0])) + 90.)
    return targets, splitter_line_yaw


def bench_registration(site, targets):
    """Register in XY using a splitter datum or already fixed laser and detector."""
    if "anchors_xy_mm" in site:
        anchors = site["anchors_xy_mm"]
        sim = np.array([targets[name][0][:2] for name in ("laser", "detector")])
        actual = np.array([finite(anchors[name], (2,), name) for name in ("laser", "detector")])
        sim_span, actual_span = sim[1] - sim[0], actual[1] - actual[0]
        if np.linalg.norm(actual_span) == 0.:
            raise ValueError("Laser and detector anchors must be distinct")
        yaw = float(np.degrees(np.arctan2(actual_span[1], actual_span[0])
                               - np.arctan2(sim_span[1], sim_span[0])))
        rotation = rotation_xy(yaw)
        offset = actual.mean(axis=0) - rotation @ sim.mean(axis=0)
        error = actual - (sim @ rotation.T + offset)
        details = {"source": "laser_and_detector", "anchor_spacing_error_mm":
                   float(np.linalg.norm(actual_span) - np.linalg.norm(sim_span)),
                   "max_anchor_residual_mm": float(np.max(np.linalg.norm(error, axis=1)))}
    else:
        point = finite(site["splitter_optical_xy_mm"], (2,), "splitter_optical_xy_mm")
        yaw = float(finite(site["layout_yaw_in_base_deg"], (), "layout_yaw_in_base_deg"))
        rotation = rotation_xy(yaw)
        offset = point - rotation @ targets["splitter"][0][:2]
        details = {"source": "splitter_datum"}
    details.update(rotation_deg=round(yaw, 6), translation_xy_mm=np.round(offset, 6).tolist())
    return rotation, offset, yaw, details


def marker_yaws(marker, *, role, optical_xy, splitter_xy, body_yaw, splitter_line_yaw):
    if "mirror_front_in_marker_deg" in marker:
        if role not in {"reference_mirror", "adjustable_mirror"}:
            raise ValueError("mirror_front_in_marker_deg requires a mirror role")
        to_splitter = splitter_xy - optical_xy
        front_yaw = np.degrees(np.arctan2(to_splitter[1], to_splitter[0]))
        front_in_marker = float(finite(marker["mirror_front_in_marker_deg"], (), "mirror_front_in_marker_deg"))
        return [normalize_yaw(front_yaw - front_in_marker)]
    if "splitter_plane_in_marker_deg" in marker:
        if role != "splitter":
            raise ValueError("splitter_plane_in_marker_deg requires the splitter role")
        axis = float(finite(marker["splitter_plane_in_marker_deg"], (), "splitter_plane_in_marker_deg"))
        direction = splitter_line_yaw - axis
        options = sorted(normalize_yaw(direction + shift) for shift in (0., 180.))
        if "preferred_marker_yaw_deg" in marker:
            preference = float(finite(marker["preferred_marker_yaw_deg"], (), "preferred_marker_yaw_deg"))
            return [min(options, key=lambda yaw: abs(normalize_yaw(yaw - preference)))]
        return options
    if "marker_yaw_in_body_deg" in marker:
        yaw_in_body = float(finite(marker["marker_yaw_in_body_deg"], (), "marker_yaw_in_body_deg"))
        return [normalize_yaw(body_yaw + yaw_in_body)]
    return []


def _check_michelson_bench(site, components, observations=None):
    """Check the registered targets, after marker-to-optical offsets and overrides."""
    if site['overhead']['base_mounting_height_mm'] != -bench.TABLE_Z_MM:
        raise ValueError('WDIT2012 base mounting height mismatch')
    centers = {}
    for role, row in components.items():
        xy = row['optical_center_base_xy_mm']
        if role == 'detector' and 'fixed_screen' in site:
            spec = site['fixed_screen']
            marker = spec['marker_id']
            placement = xy = spec['xy_mm']
            top = spec['base_z_mm']
        elif 'target' in row:
            marker = row['marker_id']
            spec = site['markers'][str(marker)]
            placement = (row['target']['x_mm'], row['target']['y_mm'])
            top = bench.TABLE_Z_MM + spec['height_above_table_mm']
        else:
            placement = None
        centers[role] = (*xy, row['optical_center_sim_base_mm'][2])
        if placement is not None:
            # Legacy Michelson jobs use the C02/M02 occupancy disks.
            radius = (RADII_MM[marker] if marker in RADII_MM and 'base_size_mm' not in spec
                      and 'base_radius_mm' not in spec else base_radius(marker, spec))
            try:
                require_footprint_clear(placement, radius, top)
                if observations and str(marker) in observations:
                    observed = observations[str(marker)]
                    require_footprint_clear(observed['xy_mm'], radius, observed['base_z_mm'])
            except ValueError as exc:
                raise ValueError(f'ID{marker:02d} {exc}') from exc
    for start, end in MICHELSON_LEGS:
        try:
            require_beam_clear(centers[start], centers[end])
        except ValueError as exc:
            raise ValueError(f'{start} → {end} {exc}') from exc


def plan(layout=LAYOUT, site=None, *, swap_mirrors=False):
    profile = site.get('workbench_profile', 'legacy_michelson') if site is not None else None
    targets, splitter_line_yaw = simulation_targets(layout, expected_profile=profile)
    marker_ids = dict(MARKER_IDS)
    if site is not None and site.get('schema_version') == 'michelson-problem-v1':
        marker_ids = {marker['role']: int(key) for key, marker in site['markers'].items()}
        roles = set(MARKER_IDS)
        if 'fixed_screen' in site:
            roles.add('laser')
        elif 'detector' in marker_ids:
            roles.update(('laser', 'detector'))
        static_ids = [site[k]['marker_id'] for k in ('fixed_screen', 'spare_marker') if k in site]
        ids = list(marker_ids.values()) + static_ids
        if (site.get('marker_dictionary') != 'DICT_4X4_50'
                or any(type(i) is not int or not 0 <= i < 40 for i in static_ids)
                or len(set(ids)) != len(ids)
                or len(marker_ids) != len(site['markers']) or set(marker_ids) != roles
                or sorted(site['assembly_order']) != sorted(marker_ids.values())
                or any(str(value) not in site['markers'] or not 0 <= value < 40 for value in marker_ids.values())
                or set(ids).intersection(value + 10 for value in ids)):
            raise ValueError('Use one DICT_4X4_50 ID (0–39) per role, avoid ID+10 side-marker collisions and list each ID in assembly_order')
    if swap_mirrors:
        marker_ids['reference_mirror'], marker_ids['adjustable_mirror'] = marker_ids['adjustable_mirror'], marker_ids['reference_mirror']

    report = {"layout": Path(layout).name, "frame": "simulated_xarm_base", "components": {}}
    if site is not None:
        rotation, offset, yaw_offset, details = bench_registration(site, targets)
        details["status"] = site.get("registration_status", "supplied")
        report.update(frame="xarm_base_from_supplied_bench_data", registration=details)
        splitter_xy = rotation @ targets["splitter"][0][:2] + offset

    for role, (optical, origin, yaw) in targets.items():
        row = {"optical_center_sim_base_mm": np.round(optical, 3).tolist(),
               "body_origin_sim_base_mm": np.round(origin, 3).tolist(),
               "body_yaw_sim_base_deg": round(normalize_yaw(yaw), 3)}
        marker_id = marker_ids.get(role)
        if marker_id is not None:
            row["marker_id"] = marker_id
        else:
            row["placement"] = "reserve_empty"
        if site is not None:
            optical_xy = rotation @ optical[:2] + offset
            body_yaw = normalize_yaw(yaw + yaw_offset)
            row.update(optical_center_base_xy_mm=np.round(optical_xy, 3).tolist(),
                       body_yaw_base_deg=round(body_yaw, 3))
            marker = site.get("markers", {}).get(str(marker_id))
            if marker_id is not None and marker is not None:
                yaws = marker_yaws(marker, role=role, optical_xy=optical_xy, splitter_xy=splitter_xy,
                                   body_yaw=body_yaw, splitter_line_yaw=splitter_line_yaw + yaw_offset)
                row["marker_yaw_candidates_base_deg"] = [round(yaw, 3) for yaw in yaws]
                if not swap_mirrors and 'target' in marker:
                    target = marker['target']
                    xy = finite([target['x_mm'], target['y_mm']], (2,), 'target XY')
                    yaw = float(finite(target['yaw_deg'], (), 'target heading'))
                    if not yaws:
                        raise ValueError(f'ID {marker_id} needs its marker-to-optics heading')
                    nominal_yaw = min(yaws, key=lambda angle: abs(normalize_yaw(yaw - angle)))
                    optical_in_marker = finite(marker['optical_center_in_marker_xy_mm'], (2,), 'optical center')
                    row.update(target={'x_mm': float(xy[0]), 'y_mm': float(xy[1]), 'yaw_deg': yaw},
                               optical_center_base_xy_mm=(xy + rotation_xy(yaw) @ optical_in_marker).tolist(),
                               body_yaw_base_deg=normalize_yaw(body_yaw + yaw - nominal_yaw))
                elif len(yaws) == 1 and "optical_center_in_marker_xy_mm" in marker:
                    optical_in_marker = finite(marker["optical_center_in_marker_xy_mm"], (2,),
                                               "optical_center_in_marker_xy_mm")
                    marker_xy = optical_xy - rotation_xy(yaws[0]) @ optical_in_marker
                    row["target"] = {"x_mm": round(float(marker_xy[0]), 3),
                                     "y_mm": round(float(marker_xy[1]), 3), "yaw_deg": round(yaws[0], 3)}
        report["components"][role] = row
    if site is not None:
        report['workbench_profile'] = profile
        if profile == bench.PROFILE:
            _check_michelson_bench(site, report['components'])
    return report


def hardware_targets(site):
    """Read marker poses already expressed in the robot base frame."""
    inventory = scene_inventory(site)
    order_constraints(site)
    if site.get("marker_dictionary") != "DICT_4X4_50":
        raise ValueError("硬件目标需要 DICT_4X4_50 标记")
    rows = {}
    for marker_id in site["assembly_order"]:
        spec = inventory[marker_id]
        row = {"marker_id": marker_id, "role": spec["role"]}
        target = spec.get("target")
        if target is not None:
            keys = ("x_mm", "y_mm", "yaw_deg")
            if (not isinstance(target, dict) or set(target) != set(keys)
                    or any(type(target[k]) not in (float, int) or not np.isfinite(target[k]) for k in keys)):
                raise ValueError(f"ID{marker_id:02d} 目标 XY 和偏航角必须是有限数值")
            row["target"] = {k: float(target[k]) for k in keys}
        rows[str(marker_id)] = row
    report = {"frame": "xarm_base", "components": rows}
    if site.get('workbench_profile') == bench.PROFILE:
        report['workbench_profile'] = bench.PROFILE
        if (MZI_IDS.issubset(inventory)
                and all('target' in row for row in rows.values())
                and all(s.get('base_size_mm') or 'base_radius_mm' in s for s in inventory.values())):
            _check_mzi_bench(site, rows)
    return report


def _check_mzi_bench(site, rows):
    inventory = scene_inventory(site)
    targets = {i: (rows[str(i)]['target']['x_mm'], rows[str(i)]['target']['y_mm'])
               if str(i) in rows else spec['xy_mm'] for i, spec in inventory.items()}
    radii = {i: base_radius(i, spec) for i, spec in inventory.items()}
    require_mzi_layout(site, targets, radii)


def write_tasks(directory, report, site, selected=None, speed_scale=1., *, smooth=False, transit_only=False):
    """Export tasks for measured parts with the requested motion speed scale."""
    if not 1. <= speed_scale <= 3.:
        raise ValueError("速度倍率必须在 1 到 3 之间")
    problems = []
    if site.get("camera_crosscheck_verified") is not True:
        problems.append("相机交叉验证尚未通过")
    if site.get("registration_status") != "confirmed":
        problems.append("实机布局基准尚未确认")
    if site.get("schema_version") == HARDWARE_PROBLEM:
        missing_targets = [f"ID{row['marker_id']:02d}" for row in report["components"].values()
                           if "target" not in row]
        if missing_targets:
            problems.append(f"缺少基座坐标目标位姿 {'、'.join(missing_targets)}")
        if problems:
            raise ValueError("；".join(problems))
        for marker_id, spec in scene_inventory(site).items():
            base_radius(marker_id, spec)
        for spec in fixed_markers(site):
            pose_values(spec, spec["marker_id"])
        for spec in spare_markers(site):
            finite(spec["base_z_mm"], (), "spare marker height")
        if site.get('workbench_profile') == bench.PROFILE and MZI_IDS.issubset(scene_inventory(site)):
            _check_mzi_bench(site, report['components'])
    elif site.get('workbench_profile') == bench.PROFILE:
        if report.get('workbench_profile') != bench.PROFILE:
            raise ValueError('WDIT2012 placement report required')
        _check_michelson_bench(site, report['components'])
    tasks = {}
    for row in report["components"].values():
        marker_id = row.get("marker_id")
        if marker_id is None or (selected is not None and marker_id not in selected):
            continue
        marker = site.get("markers", {}).get(str(marker_id), {})
        missing = [key for key in ("height_above_table_mm", "grasp_yaw_adjustment_deg", "grasp")
                   if key not in marker]
        if "target" not in row:
            missing.append("顶标到光心的 XY 偏移及唯一偏航角")
        if missing:
            problems.append(f"ID {marker_id} 缺少 {', '.join(missing)}")
            continue

        height = float(finite(marker["height_above_table_mm"], (), "height_above_table_mm"))
        if height <= 0.:
            raise ValueError(f"ID {marker_id} 的顶标高度必须大于零")
        grip = marker["grasp"]
        pinch = finite(grip["marker_to_pinch_mm"], (3,), "marker_to_pinch_mm")
        open_mm, close_mm = grip["open_mm"], grip["close_mm"]
        if type(open_mm) is not int or type(close_mm) is not int or not 0 <= close_mm < open_mm <= 84:
            raise ValueError(f"ID {marker_id} 的 G2 开合值无效")
        overhead = dict(site["overhead"])
        overhead["marker_plane_z_mm"] = height - overhead["base_mounting_height_mm"]
        tasks[marker_id] = {
            "marker_id": marker_id,
            "marker_dictionary": site.get('marker_dictionary'),
            "marker_size_mm": marker.get('marker_size_mm'),
            "target": row["target"],
            "source": {"mode": "hik", "manual_xy": {"x_mm": 0., "y_mm": 0.}},
            "adaptive_observation": True,
            "motion_speed_limit_mm_s": max(30., 20. * speed_scale),
            "wrist_speed_deg_s": 10. if transit_only else 10. * speed_scale,
            "release_speed_mm_s": 5.,
            "grasp_yaw_adjustment_deg": float(finite(marker["grasp_yaw_adjustment_deg"], (),
                                                     "grasp_yaw_adjustment_deg")),
            "part_grasp": {**grip, "marker_to_pinch_mm": pinch.tolist()},
            "profile": {"observation_mm_s": 15., "coarse_mm_s": 15., "fine_mm_s": 5.,
                        "transfer_mm_s": 20., "approach_mm_s": 5., "trial_mm_s": 5., "lift_mm_s": 15.,
                        "alignment_acceleration_mm_s2": 30., "transfer_acceleration_mm_s2": 30.,
                        "approach_acceleration_mm_s2": 20., "lift_acceleration_mm_s2": 30.},
            "overhead": overhead,
        }
        profile = tasks[marker_id]["profile"]
        # Avoid starting the loaded lift at the fast empty-retreat rate.
        if transit_only:
            profile["retreat_mm_s"] = profile["lift_mm_s"]
        for field in profile:
            if transit_only and field not in {"observation_mm_s", "transfer_mm_s", "retreat_mm_s"}:
                continue
            if field.endswith("_mm_s"):
                profile[field] *= speed_scale
        if smooth:
            if transit_only:
                # Check the measured entry at the requested rate before retiming it.
                empty_rate = min(40., 20. * speed_scale)
                profile.update(observation_mm_s=empty_rate, retreat_mm_s=empty_rate,
                               grasp_clearance_mm_s=20., lift_mm_s=20.)
                workflow = site.get('workflow', {})
                split = workflow.get('split_long_moves', True)
                if type(split) is not bool:
                    raise ValueError("split_long_moves must be a boolean")
                profile["split_long_moves"] = split
                entry = workflow.get('entry_limits_mm_s')
                if entry is not None and split:
                    vertical, empty = finite([entry['vertical'], entry['empty']], (2,), 'entry_limits_mm_s')
                    if min(vertical, empty) <= 0.:
                        raise ValueError('Entry speeds must be positive')
                    profile.update(grasp_entry_mm_s=min(vertical, profile['grasp_clearance_mm_s']),
                                   lift_entry_mm_s=min(vertical, profile['lift_mm_s']),
                                   empty_entry_mm_s=min(empty, profile['observation_mm_s'], profile['transfer_mm_s']))
            tasks[marker_id].update(combine_observation_motion=True,
                                    combine_transfer_motion=True,
                                    clearance_transit_mm_s=20. if transit_only else profile["transfer_mm_s"])
    if problems:
        raise ValueError("；".join(problems))
    if not tasks or (selected is not None and set(selected) != set(tasks)):
        raise ValueError('选中的 ID 不在实验配置中')
    directory.mkdir(parents=True, exist_ok=False)
    for marker_id, job in tasks.items():
        (directory / f"task-id{marker_id:02d}.json").write_text(
            json.dumps(job, indent=2) + "\n", encoding="utf-8")


def check_captured_pickup_reach(model, site, observations, order):
    """Reject poses outside the vertical-tool reach bound before starting PhysX."""
    tool = site.get('simulation_tool')
    if tool is None:
        return
    # Joint 3 rotates the link-4 offset perpendicular to the link-3
    # translation, so the shoulder-to-elbow distance is constant.
    upper_arm = np.hypot(np.linalg.norm(model.body('link3').pos), np.linalg.norm(model.body('link4').pos))
    forearm = np.linalg.norm(model.body('link5').pos) + np.linalg.norm(model.body('link6').pos)
    wrist = model.body('link7')
    wrist_axis = Rotation.from_quat(wrist.quat[[1, 2, 3, 0]]).apply([0., 0., 1.])
    wrist_axial = wrist.pos @ wrist_axis
    wrist_radial = np.linalg.norm(wrist.pos - wrist_axial * wrist_axis)
    # A downward TCP puts the wrist above the pinch point by the axial
    # wrist offset and the controller TCP extension combined.
    heights = [float(tool['observation_tcp_z_mm']), float(tool['transfer_tcp_z_mm'])]
    shoulder_z = model.body('link1').pos[2]
    height = max(heights, key=lambda z: abs((z + tool['tcp_offset_mm']) / 1000. + wrist_axial - shoulder_z))
    vertical = (height + tool['tcp_offset_mm']) / 1000. + wrist_axial - shoulder_z
    radius_squared = (upper_arm + forearm) ** 2 - vertical ** 2
    max_radius_mm = 1000. * (np.sqrt(max(radius_squared, 0.)) + wrist_radial)
    crosscheck = site.get('camera_crosscheck', {}).get('d435_minus_hik_xy_mm', [0., 0.])
    coarse_allowance_mm = np.linalg.norm(finite(crosscheck, (2,), 'camera crosscheck XY')) + .5
    rejected = []
    for marker_id in order:
        key = str(marker_id)
        observation = observations[key]
        pinch_offset = finite(site['markers'][key]['grasp']['marker_to_pinch_mm'], (3,), 'grasp offset')
        pickup = np.asarray(observation['xy_mm']) + rotation_xy(observation['yaw_deg']) @ pinch_offset[:2]
        radius_mm = np.linalg.norm(pickup)
        if radius_squared < 0. or radius_mm > max_radius_mm + coarse_allowance_mm:
            rejected.append(f'ID {marker_id:02d} 半径 {radius_mm:.1f} mm')
    if rejected:
        raise ValueError(f'PICKUP_OUTSIDE_VERTICAL_REACH: {", ".join(rejected)}。'
                         f'TCP Z={height:g} mm 时，模型水平半径上界为 {max_radius_mm:.1f} mm。'
                         '请将这些器件向基座移近后重新海康初扫。')


def isaac_capture_config(snapshot, report, site, selected=None, layout=LAYOUT):
    """Place the measured optical centers and body headings in the Isaac scene."""
    from simulation.mujoco.housing_profile import STL
    from simulation.mujoco.michelson_experiment import load_layout, make_scene

    if site.get('registration_status') != 'confirmed':
        raise ValueError('Isaac capture requires the measured bench registration')
    config, targets = load_layout(layout)
    if site.get('workbench_profile') == bench.PROFILE or config.get('workbench_profile') == bench.PROFILE:
        if any(item.get('workbench_profile') != bench.PROFILE for item in (site, config, report)):
            raise ValueError('WDIT2012 capture requires matching bench profiles')
    model = make_scene(config, targets)
    table = model.geom('workbench')
    table_z = float(table.pos[2] + table.size[2])
    base = model.body('link_base')
    world_from_base = Rotation.from_quat(base.quat[[1, 2, 3, 0]])
    if snapshot is None:
        observations = {
            key: dict(marker['initial_pose'], marker_id=int(key),
                      base_z_mm=marker['height_above_table_mm'] - site['overhead']['base_mounting_height_mm'])
            for key, marker in site['markers'].items() if 'initial_pose' in marker
        }
    else:
        observations = json.loads(snapshot.read_text(encoding='utf-8'))
    if site.get('workbench_profile') == bench.PROFILE:
        _check_michelson_bench(site, report['components'], observations)
    by_marker = {row['marker_id']: (role, row) for role, row in report['components'].items() if 'marker_id' in row}
    order = tuple(selected or site.get('assembly_order', (22, 21, 3)))
    if len(set(order)) != len(order) or any(str(marker) not in observations for marker in order):
        raise ValueError('Snapshot must contain every selected ID exactly once')
    items = {item['role']: item for item in config['components']}
    base_mounting_height = float(finite(site['overhead']['base_mounting_height_mm'], (), 'base mounting height'))
    staging, marker_ids, measured, geometry = {}, {}, {}, {}
    for marker, (role, row) in by_marker.items():
        item = items[role]
        name = item['id']
        spec = site['markers'][str(marker)]
        if spec.get('simulation_body', name) != name:
            raise ValueError(f'ID {marker} simulation_body must match the layout role {role}')
        item['optical_center_world_m'][:2] = (base.pos + world_from_base.apply(
            [*(np.asarray(row['optical_center_base_xy_mm']) / 1000.), 0.]))[:2].tolist()
        body_turn = row['body_yaw_base_deg'] - row['body_yaw_sim_base_deg']
        item['yaw_rad'] += np.deg2rad(body_turn)
        if str(marker) not in observations:
            continue
        observation = observations[str(marker)]
        if observation.get('marker_id') != marker:
            raise ValueError(f'Snapshot ID mismatch for {marker}')
        xy = finite(observation['xy_mm'], (2,), 'observed XY')
        marker_z = float(finite(observation['base_z_mm'], (), 'observed tag Z'))
        heading = float(finite(observation['yaw_deg'], (), 'observed tag heading'))
        body_from_optical_xy = (np.asarray(row['body_origin_sim_base_mm'])
                                - np.asarray(row['optical_center_sim_base_mm']))[:2]
        optical_in_body = -rotation_xy(-row['body_yaw_sim_base_deg']) @ body_from_optical_xy
        yaw_in_body = normalize_yaw(row['target']['yaw_deg'] - row['body_yaw_base_deg'])
        body_yaw = row['body_yaw_base_deg']
        if 'simulation_marker_yaw_in_body_deg' in spec:
            if role != 'splitter' or not config.get('standard_optics_hardware'):
                raise ValueError('The independent marker mounting angle requires the standard splitter model')
            mounted_yaw = float(finite(spec['simulation_marker_yaw_in_body_deg'], (), 'simulated tag heading'))
            fixture_turn = normalize_yaw(yaw_in_body - mounted_yaw)
            # Keep the prescribed optical pose while correcting the carrier pose.
            item['yaw_rad'] += np.deg2rad(fixture_turn)
            item['splitter_optics_yaw_deg'] = item.get('splitter_optics_yaw_deg', 0.) - fixture_turn
            optical_in_body = rotation_xy(-fixture_turn) @ optical_in_body
            body_yaw = normalize_yaw(body_yaw + fixture_turn)
            yaw_in_body = normalize_yaw(mounted_yaw)
        if 'simulation_marker_in_body_xy_mm' in spec:
            tag_xy = finite(spec['simulation_marker_in_body_xy_mm'], (2,), 'simulated tag XY')
        else:
            optical_in_marker = finite(spec['optical_center_in_marker_xy_mm'], (2,), 'optical center')
            tag_xy = optical_in_body - rotation_xy(yaw_in_body) @ optical_in_marker
        target_xy = np.array([row['target']['x_mm'], row['target']['y_mm']])
        target_optical_xy = target_xy + rotation_xy(body_yaw) @ (optical_in_body - tag_xy)
        item['optical_center_world_m'][:2] = (base.pos + world_from_base.apply(
            [*(target_optical_xy / 1000.), 0.]))[:2].tolist()
        body_xy = xy - rotation_xy(heading - yaw_in_body) @ tag_xy
        world_position = base.pos + world_from_base.apply([*(body_xy / 1000.), 0.])
        height_above_table = float(finite(spec['height_above_table_mm'], (), 'tag height above table')) / 1000.
        body_z = table_z + height_above_table - STL.top_z
        item['optical_center_world_m'][2] += body_z - targets[name][2, 3]
        world_position[2] = body_z
        world_rotation = world_from_base * Rotation.from_euler('z', heading - yaw_in_body, degrees=True)
        staging[name] = {'position_m': world_position.tolist(),
                         'quaternion_wxyz': world_rotation.as_quat()[[3, 0, 1, 2]].tolist()}
        marker_ids[name] = marker
        measured[str(marker)] = {'xy_mm': xy.tolist(), 'tag_z_mm': marker_z, 'yaw_deg': heading}
        geometry[name] = {
            'height_above_table_m': height_above_table,
            'marker_in_body_m': [*(tag_xy / 1000.).tolist(), STL.top_z],
            'marker_yaw_in_body_deg': yaw_in_body,
            'marker_size_mm': spec.get('marker_size_mm'),
            'marker_to_pinch_m': (finite(spec['grasp']['marker_to_pinch_mm'], (3,), 'grasp offset') / 1000.).tolist(),
            'grasp_yaw_adjustment_deg': float(finite(spec['grasp_yaw_adjustment_deg'], (), 'grasp heading adjustment')),
            'open_mm': spec['grasp']['open_mm'],
            'close_mm': spec['grasp']['close_mm'],
        }
    config['staging_poses'] = staging
    if snapshot is not None:
        check_captured_pickup_reach(model, site, measured, order)
    air_speed = site.get('workflow', {}).get('simulation_air_speed_scale', {})
    if (not isinstance(air_speed, dict) or set(air_speed) - {'lift', 'transfer', 'retreat'}
            or any(type(value) not in (int, float) or not 1. <= value <= 1.25
                   for value in air_speed.values())):
        raise ValueError('simulation_air_speed_scale supports lift, transfer and retreat between 1 and 1.25')
    config['bench_capture'] = {'snapshot': str(snapshot.resolve()) if snapshot is not None else None, 'frame': 'xarm_base',
                               'marker_ids': marker_ids, 'observations': measured, 'part_geometry': geometry,
                               'base_mounting_height_m': base_mounting_height / 1000.,
                               'simulation_tool': site.get('simulation_tool'),
                               'air_speed_scale': air_speed,
                               'assembly_order': [items[by_marker[marker][0]]['id'] for marker in order]}
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--problem", type=Path, help="Hardware or Michelson problem JSON")
    source.add_argument("--site", type=Path, help="Legacy measured bench JSON")
    parser.add_argument("--swap-mirrors", action="store_true", help="Use ID 22 in the reference arm")
    parser.add_argument("--write-tasks", type=Path, help="Export verified part tasks into a new directory")
    parser.add_argument("--snapshot", type=Path, help="Grouped Hikrobot overhead.json to import into Isaac")
    parser.add_argument("--write-isaac-config", type=Path, help="Create an Isaac configuration for the captured bench")
    parser.add_argument("--speed-scale", type=float, default=1., help="Motion speed multiplier from 1 to 3")
    parser.add_argument("--transit-only", action="store_true",
                        help="Scale observation, horizontal transfer and empty retreat speeds only")
    parser.add_argument("--smooth", action="store_true", help="Combine travel and rotation at observation and transfer heights, and speed up the upper descent")
    parser.add_argument("--part", type=int, action="append",
                        help="Export a chosen ID, repeat to select multiple IDs")
    args = parser.parse_args()
    site_path = args.problem or args.site
    if (args.write_tasks or args.write_isaac_config) and site_path is None:
        parser.error("Export requires --problem or --site")
    if args.snapshot and not args.write_isaac_config:
        parser.error("--snapshot requires --write-isaac-config")
    try:
        site = json.loads(site_path.read_text(encoding="utf-8")) if site_path else None
        if args.problem and site.get("schema_version") == HARDWARE_PROBLEM:
            if args.write_isaac_config or args.swap_mirrors:
                raise ValueError("直接硬件目标仅支持硬件任务导出")
            report = hardware_targets(site)
        else:
            if args.problem and site.get("schema_version") != "michelson-problem-v1":
                raise ValueError("Unknown problem schema")
            layout = (site_path.resolve().parent / site["simulation_layout"]
                      if args.problem else LAYOUT)
            report = plan(layout=layout, site=site, swap_mirrors=args.swap_mirrors)
        if args.write_isaac_config:
            config = isaac_capture_config(args.snapshot, report, site, args.part, layout)
            with args.write_isaac_config.open('x', encoding='utf-8') as out:
                out.write(json.dumps(config, indent=2, allow_nan=False) + '\n')
            print(f"Isaac 初始位姿已写入 {args.write_isaac_config}")
        elif args.write_tasks:
            write_tasks(args.write_tasks, report, site, args.part, args.speed_scale, smooth=args.smooth,
                        transit_only=args.transit_only)
            print(f"抓放任务已写入 {args.write_tasks}")
        else:
            print(json.dumps(report, indent=2))
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
