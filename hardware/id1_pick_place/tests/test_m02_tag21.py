"""ID21 plane regression using the 2026-12-14 12:03:40 readout and synthetic rays."""
import json
import numpy as np
import pytest

from bench_handoff import check_scene
from m02_tag21 import measured_height, project_tag21
from overhead_locator import OverheadCalibration


def test_independent_plane_reprojection_retains_target_and_rejects_motion():
    base_from_camera = np.diag([1., -1., -1., 1.])
    base_from_camera[:3, 3] = [292.93056572, -61.11777101, 1074.80692641]
    camera = OverheadCalibration(np.eye(3), np.zeros(5), (4024, 3036), base_from_camera)
    problem = dict(assembly_order=[21], workflow=dict(scene_match_xy_mm=4., scene_match_yaw_deg=3.))
    target = dict(marker_id=21, xy_mm=[73.193813, -191.858868], yaw_deg=-6.097422, base_z_mm=205.43)
    center = [77.46648, -186.80524, 205.43]
    corners = camera.project(np.asarray(center) + np.array([[x, y, 0] for x in (-30,30) for y in (-30,30)]))
    raw = dict(marker_id=21, xy_mm=center[:2], yaw_deg=-6.194, base_z_mm=center[2],
               frames=[dict(corners_px=corners.tolist(), yaw_deg=-6.194, exposure_us=t)
                       for t in (30000, 50000, 70000)])
    with pytest.raises(ValueError, match='6.62'):
        check_scene(problem, {'21': target}, {21: raw})
    new = project_tag21(raw, camera, 192.27)
    expected = {'21': dict(target, base_z_mm=192.27)}
    diff = check_scene(problem, expected, {21: new})
    assert diff[21]['xy_mm'] == pytest.approx(3.31, abs=.01)
    assert new['yaw_deg'] == pytest.approx(raw['yaw_deg'])
    assert raw['base_z_mm'] == 205.43 and 'xy_mm' not in raw['frames'][0]
    with pytest.raises(ValueError, match='ID 21'):
        check_scene(problem, expected, {21: dict(new, xy_mm=[80., -189.])})


def test_height_is_obtained_from_pick_geometry_without_release_or_target(tmp_path):
    cfg = dict(calibration=dict(calibration_id='cal', calibration_status='verified',
                                controller_tcp_offset_mm_deg=[0, 0, 172, 0, 0, 0]),
               vision=dict(marker_id=21, marker_size_mm=60), gripper=dict(tcp_to_pinch_mm=0),
               grasp=dict(marker_to_pinch_mm=[0,0,-40]))
    pose = np.eye(4)
    pose[2,3] = .15227
    rows = [dict(stage='depth_measurement', event='sample', marker_id=21, valid_fractions=[1.]*5, depth_m=.356),
            dict(stage='plan_grasp', event='ended', grasp_tcp_m=pose.tolist(), depth_m=.356)]
    (tmp_path/'config.json').write_text(json.dumps(cfg))
    (tmp_path/'events.jsonl').write_text('\n'.join(map(json.dumps,rows)))
    assert measured_height(tmp_path, 'cal') == pytest.approx(192.27)
    with pytest.raises(ValueError):
        measured_height(tmp_path, 'other')
