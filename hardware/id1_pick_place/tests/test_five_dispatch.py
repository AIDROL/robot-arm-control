"""Full adaptive dispatch with recorded-format, synthetic five- and six-tag scans."""
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

import id1_task


@pytest.mark.parametrize('case', ['all', 'remaining', 'spare_drift', 'spare_block', 'spare_final', 'all_placed',
                                  'five_all', 'five_remaining', 'five_all_placed', 'five_missing',
                                  'five_unexpected', 'five_moved', 'five_incomplete', 'five_final'])
def test_id05_substitution_keeps_physical_heights_and_spare(monkeypatch, tmp_path, case):
    from arm.m02 import park_pose, ranked_orders
    removed = case.startswith('five_')
    case = case.removeprefix('five_')
    folder = tmp_path / 'profiles' / 'C02'
    folder.mkdir(parents=True)
    monkeypatch.setattr(id1_task, 'SITE', tmp_path)
    targets = {21: (180., -228.), 1: (453., -258.), 22: (304., -382.),
               4: (319., -243.), 2: (349., 34.)}
    markers = {str(i): dict(target=dict(x_mm=x, y_mm=y, yaw_deg=83.9), grasp_yaw_adjustment_deg=0.,
                            role='splitter' if i == 4 else 'other') for i, (x, y) in targets.items()}
    problem = dict(assembly_order=list(targets), markers=markers, spare_marker=dict(marker_id=5, base_z_mm=199.),
                   overhead=dict(exposures_us=[50]), workflow=dict(scene_match_xy_mm=4., scene_match_yaw_deg=3.))
    task, ref = folder/'problem.json', folder/'reference.json'
    task.write_text(json.dumps(problem))
    xy = {1: [358., -402.], 2: [409., 288.], 4: [53., 336.], 5: [234., 313.],
          21: [-40., -409.], 22: [158., -400.]}
    initial = {i: dict(marker_id=i, xy_mm=p, yaw_deg=-4.62, frames=[dict(exposure_us=50)],
                       base_z_mm=199. if i == 5 else 189.33, initial_snapshot=str(tmp_path/'photo.json'))
               for i, p in xy.items()}
    ref.write_text(json.dumps({**initial, 4: dict(initial[4], xy_mm=[150., 300.])}))
    if removed:
        spare = initial.pop(4)
    final = {i: dict(r, xy_mm=list(targets[4 if i == 5 else i]), yaw_deg=83.9) if i != 4 else dict(r)
             for i, r in initial.items()}
    if case == 'all_placed':
        initial = final
    elif case != 'all':
        initial.update({i: final[i] for i in [1, 2, 21]})
    if case == 'spare_block':
        initial[4]['xy_mm'] = list(targets[4])
    fresh = {i: dict(r) for i, r in initial.items()}
    if case in ('spare_drift', 'spare_final'):
        (fresh if case == 'spare_drift' else final)[4]['xy_mm'] = [61., 336.]
    if case == 'missing':
        initial.pop(5)
    elif case == 'unexpected':
        fresh[4] = spare
    elif case == 'moved':
        fresh[5]['xy_mm'] = [245., 313.]
    elif case == 'incomplete':
        fresh[21]['frames'] = []
    elif case == 'final':
        final.pop(22)
    scans = Mock(side_effect=[initial, fresh, final])
    start = Mock()
    planned, moves = [], []
    template = yaml.safe_load((id1_task.ROOT/'task-id1.yaml').read_text())
    def export(*args, **kw):
        tasks = Path(args[1])
        tasks.mkdir()
        for i in targets:
            data = dict(template, marker_id=i, target=markers[str(i)]['target'], marker_size_mm=60.,
                        part_grasp=dict(open_mm=75, close_mm=50, marker_to_pinch_mm=[0., 0., -40.]),
                        overhead=dict(template['overhead'], marker_plane_z_mm=189.33))
            (tasks/f'task-id{i:02d}.json').write_text(json.dumps(data))
    def plan(jobs, observed, **kw):
        p, scene = kw['m02_scene']
        assert ('spare_marker' in p) != removed and (4 in scene) != removed
        inactive = p['removed_marker' if removed else 'spare_marker']
        assert inactive['marker_id'] == 4 and inactive['base_z_mm'] == 189.33
        assert '4' not in p['markers'] and p['markers']['5']['target'] == markers['4']['target']
        assert set(observed) == {j.marker_id for j in jobs}
        order = ranked_orders(p, scene, park_pose(), pending=list(observed))[0][1]
        planned.extend(order)
        return dict.fromkeys(order, (0., False, 1., 'current/direct/1', True))
    def dispatch(args, **kw):
        job = id1_task.Job.model_validate_json(Path(args[args.index('--task')+1]).read_text())
        assert job.marker_id != 4
        if job.marker_id == 5:
            assert job.overhead.marker_plane_z_mm == 199.
            assert job.target.model_dump() == markers['4']['target']
            assert job.part_grasp.marker_to_pinch_mm == (0., 0., -40.)
        if args[0] == 'run':
            assert kw['initial_observation']['marker_id'] == job.marker_id
            assert kw.get('batch_staged_view', False) == (case == 'all' and removed)
            moves.append(job.marker_id)
        return 0
    entry = id1_task.main
    for name, value in dict(plan_michelson=export, isolated_snapshot=scans, preplan_batch=plan,
                            confirm_debug_start=start, main=dispatch).items():
        monkeypatch.setattr(id1_task, name, value)
    code = entry(['run', '--batch-auto', '--direct', '--no-id04' if removed else '--splitter-05',
                  *(['--staged-view'] if case == 'all' and removed else []),
                  '--measured-pickups', '--smooth',
                  '--adaptive-m02', '--problem', str(task), '--scene-reference', str(ref)])
    assert all(call.kwargs['splitter_05'] for call in scans.call_args_list)
    assert all(call.kwargs.get('no_id04', False) is removed for call in scans.call_args_list)
    assert code == {'spare_block': 1, 'spare_drift': 1, 'spare_final': 3, 'missing': 1, 'unexpected': 1,
                    'moved': 1, 'incomplete': 1, 'final': 3}.get(case, 0)
    if case in ('spare_block', 'all_placed', 'missing'):
        assert not moves and not start.called
    else:
        assert set(planned) == ({1, 2, 5, 21, 22} if case == 'all' else {5, 22})
        assert moves == ([] if case in ('spare_drift', 'unexpected', 'moved', 'incomplete') else planned)
        start.assert_called_once_with(automatic=True, direct=True)
    assert json.loads(task.read_text()) == problem
    if removed and code == 0:
        for name in ('pickup-reference.json', 'target-match.json'):
            assert set(json.loads((tmp_path/name).read_text())) == {'1', '2', '5', '21', '22'}
        assert '4' in json.loads(ref.read_text())


@pytest.mark.parametrize('case', [
    'only_screen', 'yaw_only', 'all_placed', 'all_pending', 'resume', 'resume_invalid',
    'skipped_drift', 'screen_drift', 'screen_final', 'missing_exposure', 'already_corrected',
])
def test_movable_screen_batch(monkeypatch, tmp_path, case):
    ids = [21, 1, 22, 4, 2]
    targets = {i: dict(x_mm=x, y_mm=-150., yaw_deg=179.)
               for i, x in zip(ids, [-360, -180, 0, 180, 360])}
    problem = dict(assembly_order=ids, spare_marker=dict(marker_id=5),
                   markers={str(i): dict(target=t) for i, t in targets.items()},
                   overhead=dict(exposures_us=[50]), workflow=dict(scene_match_xy_mm=4, scene_match_yaw_deg=3))
    posed = {i: dict(marker_id=i, xy_mm=[target['x_mm'], target['y_mm']], base_z_mm=200.,
                     yaw_deg=-179., frames=[dict(exposure_us=50)], initial_snapshot=str(tmp_path/'photo.json'))
             for i, target in targets.items()}
    posed[5] = dict(posed[2], marker_id=5, xy_mm=[0, 350])
    task = tmp_path/'p.json'
    ref = tmp_path/'reference.json'
    task.write_text(json.dumps(problem))
    ref.write_text(json.dumps(posed))
    initial = {k: dict(v) for k,v in posed.items()}
    if case == 'all_pending':
        for k in ids:
            initial[k]['xy_mm'] = [targets[k]['x_mm'], 150.]
    elif case == 'yaw_only':
        initial[2]['yaw_deg'] = 174.
    elif case != 'all_placed':
        initial[2]['xy_mm'] = [365., -150.]
    if case == 'resume_invalid':
        initial[21]['xy_mm'] = [-360., 150.]
    if case == 'missing_exposure':
        initial[22]['frames'] = []
    fresh = {k: dict(v) for k,v in initial.items()}
    if case == 'skipped_drift':
        fresh[4]['yaw_deg'] = -176.  # 3 degrees from scan but 5 from target
    if case == 'screen_drift':
        fresh[2]['xy_mm'] = [370., -150.]
    if case == 'already_corrected':
        fresh[2]['xy_mm'] = [362., -150.]
    final = {k: dict(v) for k,v in posed.items()}
    if case == 'screen_final':
        final[2]['yaw_deg'] = 172.

    template = yaml.safe_load((id1_task.ROOT/'task-id1.yaml').read_text())
    def export(*args, **kw):
        folder = Path(args[1])
        folder.mkdir()
        for i in ids:
            (folder/f'task-id{i:02d}.json').write_text(json.dumps(dict(template, marker_id=i, target=targets[i])))

    order = [2, 21, 4, 22, 1] if case == 'all_pending' else [2]
    start = Mock()
    scan = Mock(side_effect=[initial, fresh, final])
    planner = Mock(return_value=dict.fromkeys(order, (0., False, 1.)))
    moves = []
    def dispatch(args, **kw):
        if args[0] == 'run':
            moves.append((kw['initial_observation']['marker_id'], kw.get('park_after', False)))
            assert kw['batch_auto_once']
        return 0

    entry = id1_task.main
    for name, value in dict(plan_michelson=export, isolated_snapshot=scan, preplan_batch=planner,
                            confirm_debug_start=start, main=dispatch).items():
        monkeypatch.setattr(id1_task, name, value)
    resume = ['--resume-after', '21'] if case.startswith('resume') else []
    code = entry(['run', '--batch-auto', '--measured-pickups', '--smooth', '--adaptive-m02',
                  '--problem', str(task), '--scene-reference', str(ref), *resume])

    if case in ('all_placed', 'resume_invalid', 'missing_exposure'):
        assert code == (0 if case == 'all_placed' else 1)
        assert not moves and scan.call_count == 1
        start.assert_not_called()
        planner.assert_not_called()
        return
    assert set(planner.call_args.args[1]) == set(order)
    assert planner.call_args.kwargs['per_item'] is True
    start.assert_called_once()
    if case in ('skipped_drift', 'screen_drift', 'already_corrected'):
        assert code == 1 and not moves
        return
    assert code == (3 if case == 'screen_final' else 0)
    assert moves == [(i, i == order[-1]) for i in order]
    if code == 0:
        assert set(json.loads((tmp_path/'target-match.json').read_text())) == set(map(str, posed))
