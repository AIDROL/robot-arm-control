"""Offline checks only. No SDK connection or camera."""
from unittest.mock import Mock

import numpy as np
import pytest

import id1_task
from arm.config import offline_config
from arm.geometry import ArmError, transform
from arm.pick_place import PickPlace
from arm.m02 import base_sweep_rad, park_pose, ranked_orders, validate_order


def test_base_sweep_wraps_at_pi_and_does_not_depend_on_radius():
    first = [-1., np.tan(np.deg2rad(1.))]
    second = [-400., -400. * np.tan(np.deg2rad(2.))]
    assert np.rad2deg(base_sweep_rad(first, second)) == pytest.approx(3.)
    assert base_sweep_rad(first, second) == base_sweep_rad(second, first)
    assert base_sweep_rad([2., 3.], [-2., -3.]) == pytest.approx(np.pi)
    assert base_sweep_rad([2., 3.], [4., 6.]) == pytest.approx(0.)


@pytest.mark.parametrize('resume', [False, True])
def test_new_scan_avoids_cross_table_approach_to_screen(monkeypatch, resume):
    from types import SimpleNamespace
    # C02, 20261215T165622602942Z. ID21 -> ID02 rejected all seven old views.
    targets = {21: (179.916,-228.402), 1: (453.360,-257.612), 22: (304.253,-382.480),
               5: (319.124,-243.272), 2: (348.759,34.149)}
    source = {21: (-22.16,-389.24), 1: (363.31,-412.29), 22: (158.48,-401.27),
              5: (504.47,47.67), 2: (297.56,247.21)}
    problem = dict(assembly_order=list(targets), removed_marker={'marker_id': 4},
                   markers={str(k): dict(target=dict(x_mm=x, y_mm=y)) for k,(x,y) in targets.items()})
    problem['markers']['5'].update(role='splitter', base_size_mm=[80,80])
    start = transform(translation=[-.09892,-.37586,.40127])
    pending = list(targets)
    if resume:
        source[21] = targets[21]
        pending.remove(21)
        start[:3,3] = [.179916,-.228402,.252271]
    obs = {k: dict(xy_mm=v) for k,v in source.items()}
    shortest, old_order = ranked_orders(problem, obs, start, pending=pending)[0]
    assert old_order == (() if resume else (21,)) + (2,5,1,22)
    attempts = []
    def check(arm, start, configs, *args, **kw):
        order = tuple(cfg.vision.marker_id for cfg in configs)
        validate_order(problem, obs, order, pending=pending)
        attempts.append(order)
        return {}, dict.fromkeys(order, (0., False, 1.))
    monkeypatch.setattr(id1_task, 'check_batch_routes', check)
    configs = [SimpleNamespace(vision=SimpleNamespace(marker_id=i)) for i in pending]
    report, _ = id1_task._search_orders(Mock(), start, configs, obs, lambda: False,
                                        2., problem, obs, per_item=True, direct=True, short_legs=True)
    assert attempts == [(() if resume else (21,)) + (1,2,5,22)]
    assert report['estimated_empty_xy_mm'] - shortest == pytest.approx(20.69, abs=.1)
    assert report['estimated_max_empty_sweep_deg'] == pytest.approx(69.3, abs=.1)
    assert report['feasible_table_orders'] == (12 if resume else 60)


def scene():
    targets = {21: (73, -192), 1: (521, -240), 22: (295, -467), 4: (322, -218)}
    xy = {21: [315, -440], 1: [-23, -426], 22: [140, -440], 4: [208, 314],
          2: [349, 34], 5: [69, 330]}
    problem = dict(assembly_order=list(targets), fixed_screen=dict(marker_id=2), spare_marker=dict(marker_id=5),
                   markers={str(i): dict(target=dict(x_mm=x, y_mm=y, yaw_deg=0)) for i, (x,y) in targets.items()})
    return problem, {k: dict(xy_mm=v) for k,v in xy.items()}


def test_order_depends_on_photo_and_never_places_22_on_21():
    p, obs = scene()
    a = ranked_orders(p, obs, park_pose())
    assert len(a) == 12
    assert all(order.index(21) < order.index(22) for cost, order in a)
    obs[21]['xy_mm'], obs[22]['xy_mm'] = obs[22]['xy_mm'], obs[21]['xy_mm']
    b = ranked_orders(p, obs, park_pose())
    assert len(b) == 24 and b[0][1] != a[0][1]
    assert p['assembly_order'] == [21, 1, 22, 4]


def test_blocked_order_cycle_bad_scan_and_fixed_obstruction():
    p, obs = scene()
    with pytest.raises(ValueError):
        validate_order(p, obs, [22, 21, 4, 1])
    obs[22]['xy_mm'] = [73, -192]
    with pytest.raises(ValueError):
        ranked_orders(p, obs, park_pose())
    for xy in ([float('nan'), 0], [520, -230], [349,34]):
        p, obs = scene()
        obs[5]['xy_mm'] = xy
        with pytest.raises(ValueError):
            ranked_orders(p, obs, park_pose())


@pytest.mark.parametrize('failure', ['carrying', 'unfinished', 'closed', 'canceled', 'preview', 'drift', None])
def test_park_is_checked_from_release_and_only_when_empty(failure):
    cfg = offline_config()
    arm = Mock(supervised=True, continuous_paths=False, carrying=failure == 'carrying')
    flow = PickPlace(cfg, arm, None, lambda _: None, canceled=lambda: failure == 'canceled', auto_once=True)
    flow.motion_completed = failure != 'unfinished'
    arm.gripper_status.return_value = dict(state='stopped', fault=0, position_mm=0 if failure == 'closed' else cfg.gripper.open_mm)
    start = transform(translation=[.321, -.218, .25])
    arm.read_settled_pose.side_effect = [(start, None), (start if failure == 'drift' else park_pose(), None)]
    flow._move = Mock()
    if failure == 'preview':
        arm.preview_cartesian_chain.side_effect = ArmError('SDK_ERROR')
    if failure:
        with pytest.raises(ArmError):
            flow.park_after_release()
        if failure != 'drift':
            flow._move.assert_not_called()
    else:
        assert flow.park_after_release()['park_completed']
        steps = arm.preview_cartesian_chain.call_args.args[0]
        np.testing.assert_allclose(steps[0][1][:2, 3], start[:2, 3])
        assert all(p[2,3] >= .4 for _,p,_,_ in steps)
        assert len(steps) == flow._move.call_count
        for (name, pose, speed, acc), call in zip(steps, flow._move.call_args_list):
            np.testing.assert_allclose(pose, call.args[1])
            assert name == 'park' and speed == call.kwargs['speed'] and acc == call.kwargs['acceleration']
        np.testing.assert_allclose(steps[-1][1], park_pose())
        assert park_pose()[1,3] < 0


@pytest.mark.parametrize('failure', ['BATCH_NO_VALID_ROUTE', 'JOB_CANCELED', 'SDK_ERROR'])
def test_only_infeasible_order_can_select_another_order(monkeypatch, failure):
    from types import SimpleNamespace
    p, obs = scene()
    configs = [SimpleNamespace(vision=SimpleNamespace(marker_id=i)) for i in p['assembly_order']]
    calls = []

    def check(arm, start, cfgs, observed, canceled, **options):
        assert options['park']
        order = tuple(c.vision.marker_id for c in cfgs)
        calls.append(order)
        if len(calls) == 1:
            raise ArmError(failure)
        return {}, dict.fromkeys(order, (0., False, 1.))

    monkeypatch.setattr(id1_task, 'check_batch_routes', check)
    args = (Mock(), park_pose(), configs, obs, lambda: False, 2., p, obs)
    if failure == 'BATCH_NO_VALID_ROUTE':
        report, selected = id1_task.plan_m02_orders(*args)
        assert calls[0] != calls[1] == tuple(selected) == report['assembly_order']
        assert len(report['rejected_orders']) == 1
    else:
        with pytest.raises(ArmError, match=failure):
            id1_task.plan_m02_orders(*args)
        assert len(calls) == 1


@pytest.mark.parametrize('name', ['observation_move', 'park'])
def test_slow_empty_start_does_not_slow_horizontal_motion(name):
    from arm.offline import replay
    cfg = offline_config()
    arm, _ = replay(cfg)
    arm.supervised = True
    flow = PickPlace(cfg, arm, None, lambda e: None, confirm_motion=lambda *a: True)
    start = arm.read_tcp_pose()
    up = start.copy()
    up[2,3] += .1
    end = up.copy()
    end[0,3] += .12
    route = [(name, p, .04, .03) for p in (up, end)]
    error = ArmError('CONTROLLER_PREVIEW_REJECTED')
    error.check_result, error.step_index = 24, 0
    arm.preview_cartesian_chain = Mock(side_effect=[error, []])
    arm.move_pose = Mock(side_effect=lambda p, *a, **kw: (p, None))
    flow._preview_refined_chain(route)
    accepted = arm.preview_cartesian_chain.call_args.args[0]
    assert [row[2] for row in accepted] == pytest.approx([.04 * 2/3, .04])
    for stage, point, rate, acc in route:
        flow._move(stage, point, speed=rate, acceleration=acc)
    assert [call.args[1] for call in arm.move_pose.call_args_list] == pytest.approx([.04 * 2/3, .04])


@pytest.mark.parametrize('mode', ['plan', 'run', 'drift', 'abort', 'final_mismatch', 'spare_drift',
                                  'screen_moved', 'spare_final', 'resume', 'resume_invalid',
                                  'direct_run', 'direct_drift', 'direct_abort', 'direct_incomplete'])
def test_dispatch_uses_checked_order_and_parks_only_after_last(monkeypatch, tmp_path, mode):
    import json
    from pathlib import Path
    import yaml

    p, rows = scene()
    p.update(overhead=dict(exposures_us=[50]), workflow=dict(scene_match_xy_mm=4, scene_match_yaw_deg=3))
    direct = mode.startswith('direct_')
    mode = mode.removeprefix('direct_')
    resume = mode in ('resume', 'resume_invalid')
    order = [1, 4, 22] if resume else [1, 21, 4, 22]
    for k, row in rows.items():
        row.update(marker_id=k, frames=[dict(exposure_us=50)], base_z_mm=200., yaw_deg=0.,
                   initial_snapshot=str(tmp_path/'photo.json'))
    problem, ref = tmp_path/'p.json', tmp_path/'ref.json'
    problem.write_text(json.dumps(p))
    # The spare was moved between experiments. Only the screen stays pinned.
    ref.write_text(json.dumps({**rows, 5: dict(rows[5], xy_mm=[-15.52, 435.85], yaw_deg=73.87)}))
    template = yaml.safe_load((id1_task.ROOT/'task-id1.yaml').read_text())
    entry = id1_task.main
    scans, moves = [], []

    def export(*options, **kwargs):
        folder = Path(options[options.index('--write-tasks')+1])
        folder.mkdir()
        for k in p['assembly_order']:
            (folder/f'task-id{k:02d}.json').write_text(json.dumps(dict(template, marker_id=k)))

    def photo(*args):
        scans.append(True)
        result = {k: dict(row) for k, row in rows.items()}
        if mode == 'resume':
            result[21]['xy_mm'] = [73., -192.]
        if mode == 'screen_moved':
            result[2]['xy_mm'] = [360., 34.]
        if (len(scans), mode) in ((2, 'spare_drift'), (3, 'spare_final')):
            result[5]['xy_mm'] = [60., 330.]
        if len(scans) == 2 and mode == 'drift':
            result[1]['xy_mm'] = [-33., -426.]
        if len(scans) == 3:
            for k in order:
                t = p['markers'][str(k)]['target']
                result[k]['xy_mm'] = [t['x_mm'], t['y_mm']]
            if mode == 'final_mismatch':
                result[21]['yaw_deg'] = 8.
        return result

    selection = (0., False, 1., 'current/direct/1', True) if direct else (0., False, 1.)

    def dispatch(args, **options):
        if args[0] == 'check':
            assert 'batch_direct' not in options
            return 0
        assert len(scans) == 2 and start.call_count == 1
        moves.append((options['initial_observation']['marker_id'], options.get('park_after', False)))
        assert options['batch_auto_once'] and options['planned_pickup'] == selection
        assert options.get('batch_direct', False) is direct
        return int(mode == 'abort')

    start = Mock()
    preplan = Mock(return_value=dict.fromkeys(order, selection))
    if mode == 'incomplete':
        preplan.return_value[order[-1]] = selection[:3]
    monkeypatch.setattr(id1_task, 'plan_michelson', export)
    monkeypatch.setattr(id1_task, 'isolated_snapshot', photo)
    monkeypatch.setattr(id1_task, 'preplan_batch', preplan)
    monkeypatch.setattr(id1_task, 'confirm_debug_start', start)
    monkeypatch.setattr(id1_task, 'main', dispatch)
    action = ['plan'] if mode == 'plan' else ['run', '--batch-auto']
    if direct:
        action.append('--direct')
    if resume:
        action.extend(['--resume-after', '21', '--preview'])
    result = entry([*action, '--measured-pickups', '--smooth', '--adaptive-m02',
                    '--problem', str(problem), '--scene-reference', str(ref)])
    if mode in ('screen_moved', 'resume_invalid'):
        assert result == 1 and not moves
        start.assert_not_called()
        preplan.assert_not_called()
        return
    if mode == 'incomplete':
        assert result == 1 and not moves
        start.assert_not_called()
        return
    assert result == {'drift': 1, 'spare_drift': 1, 'abort': 1, 'final_mismatch': 3, 'spare_final': 3}.get(mode, 0)
    assert set(preplan.call_args.kwargs['m02_scene'][1]) == set(rows)
    assert preplan.call_args.kwargs.get('per_item', False) == (mode != 'plan')
    assert preplan.call_args.kwargs.get('direct', False) is direct
    assert set(preplan.call_args.args[1]) == set(order)
    assert start.call_count == int(mode != 'plan')
    if direct:
        start.assert_called_once_with(automatic=True, direct=True)
    assert len(scans) == (1 if mode == 'plan' else 2 if mode in {'drift', 'spare_drift', 'abort'} else 3)
    expected = [(i, i == order[-1]) for i in order]
    assert moves == ([] if mode in {'plan', 'drift', 'spare_drift'} else expected[:1] if mode == 'abort' else expected)
    assert (tmp_path/'target-match.json').exists() == (mode in ('run', 'resume'))


@pytest.mark.parametrize('command', ['run', 'plan', 'status', 'run --task single.yaml', 'run --batch-auto',
                                     'run --batch-auto --measured-pickups --scene-reference test.json',
                                     'run --batch-auto --measured-pickups --scene-reference test.json --smooth --adaptive-m02 --resume-after 21'])
def test_direct_requires_supervised_fresh_full_batch(monkeypatch, command):
    batch = Mock()
    monkeypatch.setattr(id1_task, 'run_michelson', batch)
    monkeypatch.setattr(id1_task, 'log_directory', Mock(side_effect=AssertionError))
    with pytest.raises(SystemExit) as exc:
        id1_task.main([*command.split(), '--direct'])
    assert exc.value.code == 2
    batch.assert_not_called()


def fake_wrapper(tmp_path, script, *argv):
    import os
    import subprocess

    # Isolate the wrapper from the bench. Its only executable prints arguments.
    wrapper = tmp_path / script
    wrapper.write_bytes((id1_task.ROOT / script).read_bytes())
    fake = tmp_path / 'run-id1'
    fake.write_text('#!/bin/sh\necho "fake-run-id1 $*"\n')
    fake.chmod(0o700)
    master, slave = os.openpty()
    try:
        return subprocess.run(['bash', str(wrapper), *argv], stdin=slave, capture_output=True,
                              text=True, timeout=5)
    finally:
        os.close(master)
        os.close(slave)


@pytest.mark.parametrize('mode', ['check', 'locate', 'plan', 'auto-preview', 'direct-preview'])
@pytest.mark.parametrize('selection', [['--splitter-05'], ['--no-id04'], ['--splitter-05', '--no-id04']])
def test_c02_splitter_wrapper(tmp_path, mode, selection):
    options = selection if mode == 'locate' else [*selection, '--fast-z']
    result = fake_wrapper(tmp_path, 'run-c02', mode, *options)
    assert result.returncode == 0, result.stderr
    calls = [line.split()[1:] for line in result.stdout.splitlines() if line.startswith('fake-run-id1 ')]
    assert calls[:-1] == ([] if mode in ('check', 'locate') else [['status']])
    assert all(calls[-1].count(opt) == 1 for opt in options)
    assert calls[-1].count('--splitter-05') == 1
    assert ('--no-id04' in calls[-1]) == ('--no-id04' in selection)
    assert ('--direct' in calls[-1]) == (mode == 'direct-preview')


@pytest.mark.parametrize('script', ['run-c02', 'run-m02'])
@pytest.mark.parametrize('mode', ['check', 'plan', 'auto', 'auto-preview', 'direct', 'direct-preview'])
@pytest.mark.parametrize('fast', [False, True])
def test_wrapper_forwards_fast_z_only_to_task(tmp_path, script, mode, fast):
    result = fake_wrapper(tmp_path, script, mode, *(['--fast-z'] if fast else []))
    assert result.returncode == 0, result.stderr
    calls = [line.split()[1:] for line in result.stdout.splitlines() if line.startswith('fake-run-id1 ')]
    assert calls[:-1] == ([] if mode == 'check' else [['status']])
    args = calls[-1]
    assert args.count('--fast-z') == int(fast)
    if mode in ('check', 'plan'):
        assert args[0] == mode
    else:
        assert args[:2] == ['run', '--batch-auto']
    if mode != 'check':
        assert {'--measured-pickups', '--adaptive-m02', '--scene-reference', '--smooth'} <= set(args)
    assert ('--direct' in args) == mode.startswith('direct')
    assert ('--preview' in args) == mode.endswith('-preview')


@pytest.mark.parametrize('script', ['run-c02', 'run-m02'])
@pytest.mark.parametrize('argv', [[], ['--fast-z'], ['locate', '--fast-z'], ['resume', '--fast-z'],
                                  ['resume-plan', '--fast-z'], ['resume-preview', '--fast-z'],
                                  ['direct', '--fast'], ['plan', '--fast-z', '--fast-z']])
def test_wrapper_rejects_invalid_fast_z_before_status(tmp_path, script, argv):
    result = fake_wrapper(tmp_path, script, *argv)
    assert result.returncode == 2
    assert 'fake-run-id1' not in result.stdout


@pytest.mark.parametrize('script,mode', [('run-c02', 'locate'), ('run-c02', 'resume-plan'),
                                         ('run-c02', 'resume-preview'), ('run-m02', 'locate'),
                                         ('run-m02', 'resume-plan'), ('run-m02', 'resume-preview'),
                                         ('run-m02', 'resume')])
def test_wrapper_legacy_commands_keep_default_speed(tmp_path, script, mode):
    result = fake_wrapper(tmp_path, script, mode)
    assert result.returncode == 0 and '--fast-z' not in result.stdout
    calls = [line.split()[1:] for line in result.stdout.splitlines() if line.startswith('fake-run-id1 ')]
    if mode == 'locate':
        assert len(calls) == 1 and calls[0][:2] == ['locate', '--problem']
    else:
        assert calls[:-1] == [['status']]
        args = calls[-1]
        assert args[0] == ('plan' if mode == 'resume-plan' else 'run')
        assert args[args.index('--resume-after') + 1] == '21'
        assert ('--preview' in args) == (mode == 'resume-preview')


def test_direct_start_explains_delayed_rejection_before_confirmation(monkeypatch, capsys):
    def reply():
        notice = capsys.readouterr().out
        for word in ('直接执行', '自碰撞', 'check-only', '持件', 'START'):
            assert word in notice
        return 'no'

    terminal = Mock()
    terminal.isatty.return_value = True
    terminal.readline.side_effect = reply
    monkeypatch.setattr(id1_task.sys, 'stdin', terminal)
    with pytest.raises(ArmError, match='MOTION_UNAUTHORIZED'):
        id1_task.confirm_debug_start(automatic=True, direct=True)


def test_resume_21_uses_completed_pose_as_obstacle_and_never_schedules_it():
    p, rows = scene()
    rows[21]['xy_mm'] = [73., -192.]
    rows[1]['xy_mm'] = [307., -429.]
    rows[22]['xy_mm'] = [163., -398.]
    pending = [1, 22, 4]
    choices = ranked_orders(p, rows, park_pose(), pending=pending)
    assert len(choices) == 3
    for _, order in choices:
        assert 21 not in order and order.index(1) < order.index(22)
        validate_order(p, rows, order, pending=pending)
    with pytest.raises(ValueError):
        validate_order(p, rows, [1, 21, 22, 4], pending=pending)
    p['markers']['4']['target']['x_mm'] = 80.
    with pytest.raises(ValueError):
        ranked_orders(p, rows, park_pose(), pending=pending)


def test_id01_at_edge_warns_before_placing_any_part():
    from arm.m02 import pickup_reach_warnings
    notes = pickup_reach_warnings({1: {'xy_mm': [335.902, -469.594]}, 22: {'xy_mm': [163., -398.]}})
    assert len(notes) == 1 and 'ID01' in notes[0] and '577.4' in notes[0]
    assert not pickup_reach_warnings({1: {'xy_mm': [307., -429.]}})


def test_legacy_cable_options_do_not_filter_or_reorder_clear_paths():
    problem, obs = scene()
    expected = ranked_orders(problem, obs, park_pose())
    assert {o.index(1) < o.index(22) for _, o in expected} == {True, False}
    for key in ('prefer_22_before_01', 'source_cable_crosses_id22'):
        problem['workflow'] = {key: True}
        assert ranked_orders(problem, obs, park_pose()) == expected
        for _, order in expected:
            validate_order(problem, obs, order)


def test_laser_occupying_mirror_goal_must_be_moved_first():
    problem, obs = scene()
    problem['workflow'] = {'source_cable_crosses_id22': True}
    obs[1]['xy_mm'] = [295, -467]
    obs[21]['xy_mm'] = [-150, -100]
    orders = ranked_orders(problem, obs, park_pose())
    assert orders and all(o.index(1) < o.index(22) for _, o in orders)
    with pytest.raises(ValueError, match='ID22.*ID01'):
        validate_order(problem, obs, [21, 22, 1, 4])
