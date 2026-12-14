"""Offline checks only. No SDK connection or camera."""
from unittest.mock import Mock

import numpy as np
import pytest

import id1_task
from arm.config import offline_config
from arm.geometry import ArmError, transform
from arm.pick_place import PickPlace
from arm.m02 import park_pose, ranked_orders, validate_order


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
    arm = Mock(supervised=True, carrying=failure == 'carrying')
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


@pytest.mark.parametrize('mode', ['plan', 'run', 'drift', 'abort', 'final_mismatch', 'spare_drift', 'screen_moved', 'spare_final', 'resume', 'resume_invalid'])
def test_dispatch_uses_checked_order_and_parks_only_after_last(monkeypatch, tmp_path, mode):
    import json
    from pathlib import Path
    import yaml

    p, rows = scene()
    p.update(overhead=dict(exposures_us=[50]), workflow=dict(scene_match_xy_mm=4, scene_match_yaw_deg=3))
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

    def dispatch(args, **options):
        if args[0] == 'check':
            return 0
        moves.append((options['initial_observation']['marker_id'], options.get('park_after', False)))
        assert options['batch_auto_once'] and options['planned_pickup'] == (0., False, 1.)
        return int(mode == 'abort')

    start = Mock()
    preplan = Mock(return_value=dict.fromkeys(order, (0., False, 1.)))
    monkeypatch.setattr(id1_task, 'plan_michelson', export)
    monkeypatch.setattr(id1_task, 'isolated_snapshot', photo)
    monkeypatch.setattr(id1_task, 'preplan_batch', preplan)
    monkeypatch.setattr(id1_task, 'confirm_debug_start', start)
    monkeypatch.setattr(id1_task, 'main', dispatch)
    action = ['plan'] if mode == 'plan' else ['run', '--batch-auto']
    if resume:
        action.extend(['--resume-after', '21', '--preview'])
    result = entry([*action, '--measured-pickups', '--smooth', '--adaptive-m02',
                    '--problem', str(problem), '--scene-reference', str(ref)])
    if mode in ('screen_moved', 'resume_invalid'):
        assert result == 1 and not moves
        start.assert_not_called()
        preplan.assert_not_called()
        return
    assert result == {'drift': 1, 'spare_drift': 1, 'abort': 1, 'final_mismatch': 3, 'spare_final': 3}.get(mode, 0)
    assert set(preplan.call_args.kwargs['m02_scene'][1]) == set(rows)
    assert set(preplan.call_args.args[1]) == set(order)
    assert start.call_count == int(mode != 'plan')
    assert len(scans) == (1 if mode == 'plan' else 2 if mode in {'drift', 'spare_drift', 'abort'} else 3)
    expected = [(i, i == order[-1]) for i in order]
    assert moves == ([] if mode in {'plan', 'drift', 'spare_drift'} else expected[:1] if mode == 'abort' else expected)
    assert (tmp_path/'target-match.json').exists() == (mode in ('run', 'resume'))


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


def test_c02_puts_22_down_before_source_cable_when_possible():
    problem,obs = scene()
    problem['workflow'] = {'prefer_22_before_01': True}
    orders = ranked_orders(problem, obs, park_pose())
    priority = [order.index(1) < order.index(22) for _,order in orders]
    assert any(priority) and not all(priority) and priority == sorted(priority)
    # If ID01 occupies the ID22 goal, clearing it first remains possible.
    obs[1]['xy_mm'] = [295,-467]
    obs[21]['xy_mm'] = [-150,-100]
    orders = ranked_orders(problem, obs, park_pose())
    assert all(order.index(1) < order.index(22) for _,order in orders)


def test_source_cable_keepout_applies_only_on_configured_bench():
    problem, obs = scene()
    problem['workflow'] = {'source_cable_crosses_id22': True}
    orders = ranked_orders(problem,obs,park_pose())
    assert all(order.index(22) < order.index(1) for _,order in orders)
    with pytest.raises(ValueError,match='ID01'):
        validate_order(problem,obs,[21,1,22,4])
    obs[1]['xy_mm'] = [295,-467]
    obs[21]['xy_mm'] = [-150,-100]
    with pytest.raises(ValueError,match='ID01'):
        ranked_orders(problem,obs,park_pose())
