"""Full adaptive dispatch with recorded-format, synthetic six-tag scans."""
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

import id1_task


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
