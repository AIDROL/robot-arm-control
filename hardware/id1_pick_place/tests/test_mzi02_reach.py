"""Regression for 20261222T055233Z-04c42679d5. Synthetic devices only."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from arm.geometry import ArmError
from arm.m02 import pickup_reach_warnings
from test_mzi_keep_placed import batch
import mzi_six as six

HIK = [402.18443670, -416.80499848]
WRIST = [407.75609093, -418.05281573]
INBOARD = [315., -420.]


def test_055233_must_not_dispatch_any_part_with_bad_screen_source(batch, capsys):
    for rows in (batch.initial, batch.fresh):
        rows[2]['xy_mm'] = HIK
        rows[2]['yaw_deg'] = -178.935
    assert pickup_reach_warnings({2:batch.initial[2]})
    code = six.main(['direct','--fast-z','--keep-placed','01','22'])
    assert not batch.moves and not batch.planned, (batch.moves, batch.planned)
    assert code == 1 and not batch.start.called
    assert 'ID02' in capsys.readouterr().out


def test_start_rescan_enters_margin_despite_small_scene_change(batch, capsys):
    for rows, x in ((batch.initial, 386.), (batch.fresh, 389.)):
        rows[2].update(xy_mm=[x, -418.], yaw_deg=-178.935)
    assert six.main(['direct', '--fast-z', '--keep-placed', '01', '22']) == 1
    assert batch.planned and batch.start.called and not batch.moves
    assert 'START 后海康复拍 ID02' in capsys.readouterr().out


RIGHT_RESUME = ['direct', '--fast-z', '--keep-placed', '01', '04', '22']


def right_scene(batch):
    for marker, (x, y, yaw) in {
            1: (-401.134, -327.885, .138), 2: (318.036, -412.663, -177.730),
            4: (-236.570, -325.898, 3.378), 5: (257.814, -242.997, .856),
            21: (415.009, -243.125, -178.618), 22: (-241.889, -477.368, 44.973)}.items():
        for scan in (batch.initial, batch.fresh, batch.final):
            if scan is batch.final and marker not in (1, 4, 22):
                continue
            scan[marker].update(xy_mm=[x, y], yaw_deg=yaw)
    assert not pickup_reach_warnings(batch.initial)


@pytest.mark.parametrize('speed', [[], ['--fast-empty']])
def test_060114_retains_measured_right_trio_through_final_scan(batch, tmp_path, speed):
    import json
    right_scene(batch)
    assert six.main([*RIGHT_RESUME, *speed]) == 0
    assert six.bench.SESSION_MZI_FAST_EMPTY.get() is None
    assert batch.planned == batch.moves == [2, 5, 21]
    assert batch.scans.call_count == 3
    ref = json.loads((tmp_path / 'pickup-reference.json').read_text())
    result = json.loads((tmp_path / 'target-match.json').read_text())
    for i in (1, 4, 22):
        assert ref[str(i)]['xy_mm'] == batch.initial[i]['xy_mm']
        assert result[str(i)]['xy_mm'] > 4.  # retain real residuals, never report artificial zeros


@pytest.mark.parametrize('phase', ['initial', 'fresh', 'final'])
@pytest.mark.parametrize('marker,xy,yaw', [(1, 5.01, 0.), (4, 10.01, 0.), (4, 9., 4.01), (22, 4., 3.01)])
def test_kept_outside_new_limit_never_rejoins_jobs(batch, marker, xy, yaw, phase):
    right_scene(batch)
    goal = six.mzi.read_problem(six.PROBLEM)['markers'][str(marker)]['target']
    getattr(batch, phase)[marker].update(xy_mm=[goal['x_mm']+xy, goal['y_mm']], yaw_deg=goal['yaw_deg']+yaw)
    assert six.main(RIGHT_RESUME) == (3 if phase == 'final' else 1)
    assert batch.moves == ([2, 5, 21] if phase == 'final' else [])


@pytest.mark.parametrize('phase', ['fresh', 'final'])
def test_retention_does_not_relax_drift_from_original_measured_position(batch, phase):
    right_scene(batch)
    # Closer to the goal, but more than 4 mm from the first scan.
    getattr(batch, phase)[4]['xy_mm'][0] -= 4.1
    assert six.main(RIGHT_RESUME) == (3 if phase == 'final' else 1)
    assert batch.moves == ([2, 5, 21] if phase == 'final' else [])


def test_retention_does_not_relax_placed_screen(batch):
    right_scene(batch)
    batch.final[2]['xy_mm'][0] += 4.1
    assert six.main(RIGHT_RESUME) == 3
    assert batch.moves == [2, 5, 21]


@pytest.mark.parametrize('xy', [WRIST, INBOARD])
def test_screen_refinement_before_any_pregrasp_path_query(xy):
    from arm.geometry import marker_pose
    from arm.pregrasp import select_target
    from test_full_bench_cycle import config_for
    cfg = config_for(2)
    assert not cfg.motion.mzi_pickup_margin
    motion = cfg.motion.model_copy(update={'mzi_pickup_margin': True})
    cfg = cfg.model_copy(update={'motion': motion})
    tag = marker_pose(np.array([*xy, 193.315880])/1000., np.deg2rad(-177.68))
    sample = np.diag([1., -1., -1., 1.])
    sample[:3, 3] = [.33, -.34, .4]
    arm = Mock()
    if xy == WRIST:
        with pytest.raises(ArmError, match='PICKUP_REACH_MARGIN.*D435 精定位 ID02'):
            select_target(arm, cfg, SimpleNamespace(pose=tag), (sample, 0.))
        arm.check_path.assert_not_called()
    else:
        pose, _ = select_target(arm, cfg, SimpleNamespace(pose=tag), (sample, 0.))
        np.testing.assert_allclose(pose[:2, 3]*1000., xy)
        arm.check_path.assert_called_once()


def test_layout_shows_visible_offsets_but_does_not_accept_missing_tags(batch, capsys, monkeypatch, tmp_path):
    mzi = six.mzi
    rows = {i: batch.initial[i] for i in (1, 2, 4)}
    rows[2].update(xy_mm=HIK, yaw_deg=-178.935)
    rows[4].update(xy_mm=[-236.56, -325.89], yaw_deg=3.406)
    monkeypatch.setattr(mzi, 'locate_many', lambda *a, **kw: rows)
    monkeypatch.setattr(mzi.bench, 'log_directory', lambda name: tmp_path)
    assert six.main(['layout']) == 1
    output = capsys.readouterr()
    assert 'ID01 容差内' in output.out and '偏航差 -3.00°' in output.out
    assert 'ID04 未到位' in output.out and 'XY 差 9.39 mm' in output.out
    assert '--keep-placed 01 04 22 下可原位保留（10 mm / 4°）' in output.out
    assert 'ID02 取料半径' in output.out and '偏航差 +1.06°' in output.out
    assert 'ID05 未识别' in output.out and '海康未识别' in output.err
    assert not batch.moves


@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_invalid_measured_position_never_passes(value):
    from arm.m02 import require_mzi_pickup_margin
    with pytest.raises(ArmError, match='INVALID_PICKUP_POSITION'):
        require_mzi_pickup_margin({2: {'xy_mm': [value, -420.]}}, 'D435')


def test_055233_warning_still_stops_before_write():
    import test_full_bench_cycle as five
    from arm.pick_place import at_z, transit_waypoints
    cfg = five.config_for(2)
    arm, _ = five.connection(cfg, [407.413055,-418.299561,400.000671,-3.141589,-.000104,.040464])
    arm.initialized = True
    sdk = arm.sdk
    start = arm.read_tcp_pose()
    end = at_z(start, .193315879982)
    end[:2,3] = np.array(WRIST)/1000.
    via = transit_waypoints(start,[end],True,max_distance=.052)[:-1]
    solve, counter = sdk.get_inverse_kinematics, []
    def warn_during_solve(*a, **kw):
        counter.append(1)
        result = solve(*a, **kw)
        if len(counter)==3:
            sdk.get_err_warn_code = lambda: (0,[0,14])
        return result
    sdk.get_inverse_kinematics = warn_during_solve
    with pytest.raises(ArmError, match=r'ROBOT_STATE_UNSAFE.*state=2, faults=\[0, 14\]'):
        arm.move_pose(end,.020,acceleration=.030,via=via,expected_start=start,monitor=lambda:None)
    assert not sdk.commands
