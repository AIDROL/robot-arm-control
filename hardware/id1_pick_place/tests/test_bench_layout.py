"""Offline target occupancy, intended optical legs and loaded transfer screens."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from arm import bench_geometry as bench
from arm.bench_layout import MZI_LEGS, require_beam_clear, require_footprint_clear
from arm.m02 import pending_pickups
import mzi
import six_layout

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def problem():
    path = ROOT / 'configs/probe/mzi-left-screen.json'
    problem = json.loads(path.read_text())
    problem.update(registration_status='confirmed', camera_crosscheck_verified=True)
    return problem


def targets(problem):
    return {int(k): mzi.target_xy(spec['target']) for k, spec in problem['markers'].items()}


def obstacle(monkeypatch, x, y, lo=10., hi=160., margin=0.):
    fixture = SimpleNamespace(name='fixture_test', lo_mm=(x - 1., y - 1., lo),
                              hi_mm=(x + 1., y + 1., hi), margin_mm=margin)
    monkeypatch.setattr(bench, 'FIXTURES', (fixture,))
    monkeypatch.setattr(bench, 'STATIC_OBSTACLES', (fixture,))


def test_real_post_occludes_low_beam_but_not_clear_center(problem):
    assert not mzi.check_configuration(problem)
    post = next(f for f in bench.FIXTURES if 'post' in f.name)
    x, y, _ = [(a + b) / 2 for a, b in zip(post.lo_mm, post.hi_mm)]
    with pytest.raises(ValueError, match=post.name):
        require_beam_clear([x, y - 200., 140.], [x, y + 200., 140.])
    with pytest.raises(ValueError, match='净空'):
        require_footprint_clear([x, y], 10., 200.)


def test_finite_segment_margin_and_camera_height(monkeypatch):
    obstacle(monkeypatch, 0., 0., 900., 1000., 20.)
    require_beam_clear((-100., 0., 100.), (100., 0., 100.))
    require_beam_clear((-100., 0., 900.), (-27., 0., 900.))
    with pytest.raises(ValueError, match='fixture_test'):
        require_beam_clear((-100., 26., 900.), (100., 26., 900.))
    with pytest.raises(ValueError, match='fixture_test'):
        require_beam_clear((0., 0., 1200.), (0., 0., 750.))
    with pytest.raises(ValueError):
        require_beam_clear((0., 0., float('nan')), (0., 0., 750.))


def test_disk_overhang_rejected_even_when_center_inside():
    x = bench.TABLE_MIN_MM[0] + 35.
    with pytest.raises(ValueError, match='台面'):
        require_footprint_clear((x, -350.), 55., 200.)


def test_base_leads_block_placement_but_allow_beam_above():
    with pytest.raises(ValueError, match="arm_base_leads"):
        require_footprint_clear((-250., 10.), 55., 200.)
    require_beam_clear((-250., -150., 130.), (-250., 150., 130.))


@pytest.mark.parametrize('a,b', MZI_LEGS)
def test_both_folded_arms_and_detector_are_checked_between_targets(problem, monkeypatch, a, b):
    points = targets(problem)
    x, y = np.mean([points[a], points[b]], axis=0)
    obstacle(monkeypatch, x, y)
    issues = mzi.check_configuration(problem)
    assert any(f'光路 ID{a:02d}→ID{b:02d}' in issue and 'fixture_test' in issue for issue in issues)


def test_far_screen_is_checked_independently(problem, monkeypatch):
    obstacle(monkeypatch, 265., -480.)
    issues = mzi.check_configuration(problem)
    assert len(issues) == 1 and issues[0].startswith('far ID02')


def test_adjacent_optical_devices_need_physical_spacing(problem):
    from scripts.plan_michelson_hardware import hardware_targets

    problem['markers']['1']['target']['x_mm'] = -275.
    with pytest.raises(ValueError, match='ID01.*ID04.*目标间距'):
        hardware_targets(problem)


def test_unrelated_mirror_blocks_beam_without_overlapping_neighbor_bases(problem):
    # Widen the source leg and put ID22 squarely between laser and splitter.
    problem['markers']['1']['target']['x_mm'] = -470.
    problem['markers']['4']['target']['x_mm'] = -195.
    problem['markers']['22']['target'].update(x_mm=-332.5, y_mm=-330.)
    issues = mzi.check_configuration(problem)
    assert any('光路 ID01→ID04 受阻 ID22' in issue for issue in issues)
    assert not any('目标间距' in issue for issue in issues)


def test_direct_ik_rejects_intermediate_bracket_before_solving(problem, monkeypatch):
    rows = {i: dict(xy_mm=xy, yaw_deg=problem['markers'][str(i)]['target']['yaw_deg'])
            for i, xy in targets(problem).items()}
    rows[1]['xy_mm'] = [-405., 10.]
    obstacle(monkeypatch, -405., -170., 300., 320.)
    assert not mzi.check_configuration(problem)
    monkeypatch.setattr(six_layout, '_nominal', lambda *args: pytest.fail('unexpected IK'))
    with pytest.raises(ValueError, match='搬运 ID01.*fixture_test'):
        six_layout.analyze(problem, rows, np.eye(4))


def test_occupancy_rejects_pickup_on_robot_mount(problem):
    rows = {i: dict(xy_mm=xy, yaw_deg=0.) for i, xy in targets(problem).items()}
    rows[4]['xy_mm'] = [0., 0.]
    with pytest.raises(ValueError, match='ID04.*arm_base'):
        pending_pickups(problem, rows)


def test_four_movable_library_uses_measured_laser(problem, monkeypatch):
    from library_plan import orders, radii

    goal = {i: np.array([*xy, 0.]) for i, xy in targets(problem).items()}
    source = {**goal, 1: np.array([-245., 350., 0.])}
    obstacle(monkeypatch, -245., 100.)
    with pytest.raises(ValueError, match='光路 ID01→ID04.*fixture_test'):
        orders(source, goal, radii(problem), problem)


def test_export_rechecks_edited_report_before_creating_tasks(problem, tmp_path):
    from scripts.plan_michelson_hardware import hardware_targets, write_tasks

    report = hardware_targets(problem)
    report['components']['4']['target'].update(x_mm=-460., y_mm=0.)
    output = tmp_path / 'jobs'
    with pytest.raises(ValueError, match='ID04.*gantry_left'):
        write_tasks(output, report, problem)
    assert not output.exists()


def test_legacy_probe_cannot_be_applied_to_wdit():
    from scripts.plan_michelson_hardware import plan

    site = json.loads((ROOT / 'configs/probe/michelson.json').read_text())
    layout = ROOT / 'configs/optical_setups/michelson_lab_fixed_fat.json'
    with pytest.raises(ValueError, match='matching simulation and probe'):
        plan(layout, site)
    site['workbench_profile'] = bench.PROFILE
    with pytest.raises(ValueError, match='ID22'):
        plan(layout, site)


def test_isaac_import_references_plate_top_not_raised_base():
    from scripts.plan_michelson_hardware import isaac_capture_config, plan

    # Synthetic registration for a geometry-only test, no exported task.
    site = json.loads((ROOT / 'configs/probe/michelson.json').read_text())
    layout = ROOT / 'configs/optical_setups/michelson_lab_fixed_fat.json'
    site.update(workbench_profile=bench.PROFILE, splitter_optical_xy_mm=[266., -350.])
    for key, xy in [('4', (266., -350.)), ('21', (470., -350.)), ('22', (266., -146.))]:
        site['markers'][key]['target'].update(x_mm=xy[0], y_mm=xy[1])
    config = isaac_capture_config(None, plan(layout, site), site, layout=layout)
    for name, geometry in config['bench_capture']['part_geometry'].items():
        z = config['staging_poses'][name]['position_m'][2]
        assert z + geometry['marker_in_body_m'][2] == pytest.approx(
            bench.TABLE_HEIGHT_MM / 1000. + geometry['height_above_table_m'])
