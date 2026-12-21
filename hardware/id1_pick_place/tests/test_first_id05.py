"""Five-tag C02 order constraint. All bench commands and sensors are simulated."""
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

import id1_task as tasks
from arm.geometry import ArmError
from arm.m02 import park_pose
from test_m02_batch import fake_wrapper


@pytest.mark.parametrize('mode', ['direct', 'direct-preview'])
def test_first_id05_wrapper(tmp_path, mode):
    result = fake_wrapper(tmp_path, 'run-c02', mode, '--first-id05', '--no-id04', '--fast-z', '--staged-view')
    assert result.returncode == 0, result.stderr
    calls = [s.split()[1:] for s in result.stdout.splitlines() if s.startswith('fake-run-id1 ')]
    assert calls[:-1] == [['status']]
    assert set(calls[-1]) >= {'run', '--batch-auto', '--direct', '--first-id05', '--no-id04',
                              '--measured-pickups', '--adaptive-m02', '--staged-view', '--fast-z'}
    assert ('--preview' in calls[-1]) == (mode == 'direct-preview')


@pytest.mark.parametrize('args', [
    ['direct'], ['direct', '--splitter-05'], ['direct-preview', '--no-id04', '--first-id05'],
    ['check', '--no-id04'], ['auto-preview', '--no-id04'], ['plan', '--no-id04'], ['resume-preview']])
def test_excluded_wrapper_modes_never_touch_the_bench(tmp_path, args):
    result = fake_wrapper(tmp_path, 'run-c02', *args, '--first-id05')
    assert result.returncode == 2 and 'fake-run-id1' not in result.stdout


@pytest.mark.parametrize('opts', [['--direct'], ['--no-id04'], ['--splitter-05', '--direct']])
def test_engine_rejects_first_without_direct_and_five_tags(monkeypatch, opts):
    run = Mock()
    monkeypatch.setattr(tasks, 'run_michelson', run)
    profile = tasks.SITE / 'profiles' / 'C02'
    with pytest.raises(SystemExit) as exc:
        tasks.main(['run', '--batch-auto', '--measured-pickups', '--adaptive-m02', '--smooth',
                    '--problem', str(profile/'problem.json'), '--scene-reference', str(profile/'reference.json'),
                    '--first-id05', *opts])
    assert exc.value.code == 2
    run.assert_not_called()


@pytest.mark.parametrize('case', ['normal', 'placed', 'blocked', 'kinematics', 'fresh_changed', 'wrong_order'])
def test_full_dispatch_filters_before_start_and_rechecks_scene(monkeypatch, tmp_path, case, capsys):
    folder = tmp_path / 'profiles' / 'C02'
    folder.mkdir(parents=True)
    monkeypatch.setattr(tasks, 'SITE', tmp_path)
    targets = {21: (180., -228.), 1: (453., -258.), 22: (304., -382.),
               4: (319., -243.), 2: (349., 34.)}
    markers = {str(i): dict(target=dict(x_mm=x, y_mm=y, yaw_deg=83.9), grasp_yaw_adjustment_deg=0.,
                            role='splitter' if i == 4 else 'other') for i, (x, y) in targets.items()}
    problem = dict(assembly_order=list(targets), markers=markers, spare_marker=dict(marker_id=5, base_z_mm=199.),
                   overhead=dict(exposures_us=[50]), workflow=dict(scene_match_xy_mm=4., scene_match_yaw_deg=3.))
    spec, ref = folder/'problem.json', folder/'reference.json'
    spec.write_text(json.dumps(problem))
    final = {i: dict(marker_id=i, xy_mm=list(targets[4 if i == 5 else i]), yaw_deg=83.9,
                     base_z_mm=199. if i == 5 else 189.33, initial_snapshot=str(tmp_path/'photo.json'),
                     frames=[dict(exposure_us=50)]) for i in [21, 1, 22, 5, 2]}
    ref.write_text(json.dumps({**final, 4: dict(final[5], marker_id=4, base_z_mm=189.33)}))
    # ID21 and ID01 are in tolerance. ID02 is still 4.75 mm away.
    initial = {i: dict(r) for i, r in final.items()}
    initial[2]['xy_mm'] = [344.25, 34.]
    initial[22]['xy_mm'] = [321., -269.] if case == 'blocked' else [156., -394.]
    if case != 'placed':
        initial[5]['xy_mm'] = [239., 320.]
    fresh = {i: dict(r) for i, r in initial.items()}
    if case == 'fresh_changed':
        fresh[2]['xy_mm'] = [346., 34.]  # <4mm scan drift, but now at target.
    scans = Mock(side_effect=[initial, fresh, final])
    start = Mock()
    moves, orders = [], []
    template = yaml.safe_load((tasks.ROOT/'task-id1.yaml').read_text())

    def export(*args, **kw):
        directory = Path(args[1])
        directory.mkdir()
        for i in targets:
            job = dict(template, marker_id=i, target=markers[str(i)]['target'], marker_size_mm=60.,
                       part_grasp=dict(open_mm=75, close_mm=50, marker_to_pinch_mm=[0., 0., -40.]),
                       overhead=dict(template['overhead'], marker_plane_z_mm=189.33))
            (directory/f'task-id{i:02d}.json').write_text(json.dumps(job))

    arm = Mock(authorize=None, gripper_authorize=None, initialized=False, activated=False,
               gripper_activated=False, carrying=False)
    arm.read_settled_pose.return_value = park_pose(), 0.
    arm.gripper_status.return_value = dict(state='stopped', fault=0)
    def prepare(job, *_):
        return (SimpleNamespace(robot_ip='offline', vision=SimpleNamespace(marker_id=job.marker_id)),)

    def check(arm, start, configs, *a, **kw):
        order = [c.vision.marker_id for c in configs]
        orders.append(order)
        assert kw['direct'] and kw['per_item'] and order[0] == 5 and set(order) == {5, 2, 22}
        if case == 'kinematics' or len(orders) == 1:
            raise ArmError('BATCH_NO_VALID_ROUTE', 'no solution')
        return dict(segments=[], entry_tcp_steps=2), dict.fromkeys(order, (0., False, 1., 'current/direct/1', True))

    def dispatch(args, **kw):
        if args[0] == 'run':
            moves.append(kw['initial_observation']['marker_id'])
            assert kw['batch_direct'] and kw['batch_auto_once']
            assert kw.get('park_after', False) == (len(moves) == 3)
        return 0

    entry = tasks.main
    monkeypatch.setattr(tasks.XArm, 'connect', Mock(return_value=arm))
    for key, value in dict(plan_michelson=export, isolated_snapshot=scans, prepare=prepare,
                           log_directory=lambda _: tmp_path, controller_lock=lambda _: nullcontext(),
                           check_batch_routes=check, confirm_debug_start=start, main=dispatch).items():
        monkeypatch.setattr(tasks, key, value)
    if case == 'wrong_order':
        monkeypatch.setattr(tasks, 'preplan_batch', Mock(return_value=dict.fromkeys(
            [22, 5, 2], (0., False, 1., 'current/direct/1', True))))
    code = entry(['run', '--batch-auto', '--direct', '--no-id04', '--first-id05', '--measured-pickups',
                  '--smooth', '--adaptive-m02', '--problem', str(spec), '--scene-reference', str(ref)])
    if case == 'normal':
        assert code == 0 and len(orders) == 2 and orders[0] != orders[1] and moves == orders[1]
        assert scans.call_count == 3 and start.call_count == 1
        return
    assert code == 1 and moves == []
    if case == 'fresh_changed':
        assert start.call_count == 1 and scans.call_count == 2
    else:
        start.assert_not_called()
        assert scans.call_count == 1
        assert 'ID05' in capsys.readouterr().out.split('任务停止')[-1]
        assert len(orders) == (2 if case == 'kinematics' else 0)
    if case == 'placed':
        tasks.XArm.connect.assert_not_called()
