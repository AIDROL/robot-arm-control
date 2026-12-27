import io
from unittest.mock import Mock

import pytest

import id1_task


def test_scene_mismatch_reports_all_corrections_in_base_coordinates():
    p = dict(assembly_order=[21, 1], overhead={'exposures_us': [50]},
             workflow={'scene_match_xy_mm': 4, 'scene_match_yaw_deg': 3})
    reference = {str(k): dict(marker_id=k, xy_mm=[1, 2], base_z_mm=190, yaw_deg=179) for k in (21, 1)}
    obs = {int(k): dict(row, frames=[{'exposure_us': 50}]) for k, row in reference.items()}
    obs[21]['xy_mm'] = [7., -1.]
    obs[1]['yaw_deg'] = -176.
    with pytest.raises(ValueError) as error:
        id1_task.check_debug_scene(p, reference, obs)
    assert 'ID 21' in str(error.value) and 'ΔX -6.00 mm，ΔY +3.00 mm' in str(error.value)
    assert 'ID 01' in str(error.value) and 'Δyaw -5.00°' in str(error.value)


def test_reference_requires_matching_six_markers_and_all_frames():
    p = dict(assembly_order=[21, 1, 22, 4], fixed_screen={'marker_id': 2}, spare_marker={'marker_id': 5},
             overhead={'exposures_us': [50, 70, 30]}, workflow={'scene_match_xy_mm': 4, 'scene_match_yaw_deg': 3})
    reference = {str(k): dict(marker_id=k, xy_mm=[1, 2], base_z_mm=190, yaw_deg=0)
                 for k in (21, 1, 22, 4, 2, 5)}
    obs = {int(k): dict(row, frames=[{'exposure_us': t} for t in (30, 50, 70)]) for k, row in reference.items()}
    assert set(id1_task.check_debug_scene(p, reference, obs)) == set(obs)
    for marker in obs:
        with pytest.raises(ValueError, match=f"海康未识别 ID {marker:02d}"):
            id1_task.check_debug_scene(p, reference, {k: v for k, v in obs.items() if k != marker})
        for change in (dict(xy_mm=[6, 2]), dict(frames=obs[marker]['frames'][:-1])):
            with pytest.raises(ValueError):
                id1_task.check_debug_scene(p, reference, {**obs, marker: {**obs[marker], **change}})


@pytest.mark.parametrize("args", [["run"], ["run", "--continuous"], ["run", "--step-by-step", "--part", "1"],
                                  ["plan", "--simulation-handoff", "x"], ["run", "--step-by-step", "--recover-ready"]])
def test_scene_options_fail_closed(args, monkeypatch):
    run = Mock()
    monkeypatch.setattr(id1_task, "run_michelson", run)
    with pytest.raises(SystemExit):
        id1_task.main([*args, "--scene-reference", "ref"])
    run.assert_not_called()


def test_no_activation_from_redirected_or_blank_input(monkeypatch):
    for is_tty, value in ((False, 'START'), (True, ''), (True, 'MOVE')):
        stream = io.StringIO(value)
        stream.isatty = lambda: is_tty
        monkeypatch.setattr(id1_task.sys, 'stdin', stream)
        with pytest.raises(id1_task.ArmError, match='MOTION_UNAUTHORIZED'):
            id1_task.confirm_debug_start()


def test_resume_requires_completed_prefix_at_targets():
    p = dict(assembly_order=[21, 1, 22, 4], fixed_screen={'marker_id': 2}, spare_marker={'marker_id': 5},
             markers={'21': {'target': dict(x_mm=73., y_mm=-192., yaw_deg=-6.)}},
             overhead={'exposures_us': [30, 50, 70]}, workflow={'scene_match_xy_mm': 4, 'scene_match_yaw_deg': 3})
    baseline = {str(k): dict(marker_id=k, xy_mm=[1, 2], base_z_mm=190, yaw_deg=0)
                for k in (21, 1, 22, 4, 2, 5)}
    pending, expected = id1_task.resume_scene(p, baseline, 21)
    assert pending == [1, 22, 4]
    assert expected['21']['xy_mm'] == [73., -192.]
    assert baseline['21']['xy_mm'] == [1, 2]
    obs = {int(k): dict(row, frames=[{'exposure_us': t} for t in (30, 50, 70)]) for k, row in baseline.items()}
    with pytest.raises(ValueError, match='21'):
        id1_task.check_debug_scene(p, expected, obs)
    obs[21].update(xy_mm=[74., -192.], yaw_deg=354.)
    assert set(id1_task.check_debug_scene(p, expected, obs)) == set(obs)
    for bad in (2, 5, 4, 40):
        with pytest.raises(ValueError):
            id1_task.resume_scene(p, baseline, bad)


@pytest.mark.parametrize('args', [['run', '--batch-auto'], ['run', '--task', 'x', '--batch-auto'],
                                  ['run', '--batch-auto', '--scene-reference', 'r', '--recover-ready'],
                                  ['run', '--batch-auto', '--scene-reference', 'r', '--part', '21'],
                                  ['run', '--resume-after', '21'], ['plan', '--batch-auto', '--scene-reference', 'r']])
def test_batch_auto_requires_verified_scene_and_full_order(args, monkeypatch):
    main = Mock()
    monkeypatch.setattr(id1_task, 'run_michelson', main)
    with pytest.raises(SystemExit):
        id1_task.main(args)
    main.assert_not_called()


@pytest.mark.parametrize("failure", [None, "missing", "moved", "incomplete", "failed_pick"])
@pytest.mark.parametrize("completed", [21, 22])
def test_auto_resume_keeps_scene_checks_and_dispatches_only_pending(monkeypatch, tmp_path, failure, completed):
    import json
    from pathlib import Path
    import yaml

    entry = id1_task.main
    order = [21, 1, 22, 4]
    pending = order[order.index(completed)+1:]
    problem = dict(assembly_order=order, fixed_screen={'marker_id': 2}, spare_marker={'marker_id': 5},
                   markers={str(k): {'target': dict(x_mm=52.+k, y_mm=-192., yaw_deg=-6.)} for k in order},
                   overhead={'exposures_us': [30, 50, 70]}, workflow={'scene_match_xy_mm': 4, 'scene_match_yaw_deg': 3})
    refs = {str(k): dict(marker_id=k, xy_mm=[1., 2.], base_z_mm=190., yaw_deg=0.) for k in [*order, 2, 5]}
    path, ref = tmp_path/'job.json', tmp_path/'ref.json'
    path.write_text(json.dumps(problem))
    ref.write_text(json.dumps(refs))
    spec = yaml.safe_load((id1_task.ROOT/'task-id1.yaml').read_text())
    scans, moves = [], []

    def export(*args, **kwargs):
        folder = Path(args[args.index('--write-tasks') + 1])
        folder.mkdir()
        for k in order:
            (folder/f'task-id{k:02d}.json').write_text(json.dumps(dict(spec, marker_id=k)))

    def capture(jobs, **kwargs):
        assert [job.marker_id for job in jobs] == order
        scans.append(True)
        rows = {int(k): dict(v, initial_snapshot=str(tmp_path/'overhead.json'),
                             frames=[{'exposure_us': t} for t in (30, 50, 70)]) for k, v in refs.items()}
        for k in order:
            if k not in pending:
                rows[k].update(xy_mm=[52.+k, -192.], yaw_deg=-6.)
        if failure == 'missing':
            del rows[22]
        if failure == 'moved' and len(scans) == 2:
            rows[21]['xy_mm'] = [120., -190.]
        return rows

    def preplan(jobs, observed, **kwargs):
        assert list(observed) == pending == [job.marker_id for job in jobs]
        return {k: (0., False, 1.) for k in observed if not (failure == 'incomplete' and k == 4)}

    def run(args, **kwargs):
        if args[0] == 'check':
            return 0
        assert kwargs['batch_auto_once'] is True and '--step-by-step' not in args
        moves.append(kwargs['initial_observation']['marker_id'])
        return int(failure == 'failed_pick')

    start = Mock()
    monkeypatch.setattr(id1_task, 'plan_michelson', export)
    monkeypatch.setattr(id1_task, 'capture_initial_positions', capture)
    monkeypatch.setattr(id1_task, 'preplan_batch', preplan)
    monkeypatch.setattr(id1_task, 'confirm_debug_start', start)
    monkeypatch.setattr(id1_task, 'main', run)
    code = entry(['run', '--problem', str(path), '--batch-auto', '--resume-after', str(completed), '--scene-reference', str(ref)])
    assert code == int(failure is not None)
    assert moves == (pending if failure is None else pending[:1] if failure == 'failed_pick' else [])
    if failure in ('missing', 'incomplete'):
        start.assert_not_called()
    else:
        start.assert_called_once_with(automatic=True)


def test_measured_pickups_pin_fixed_completed_and_heights():
    p = dict(assembly_order=[21,1,22,4], fixed_screen={'marker_id':2}, spare_marker={'marker_id':5},
             overhead={'exposures_us':[50]}, workflow={'scene_match_xy_mm':4,'scene_match_yaw_deg':3})
    ref = {str(i):dict(marker_id=i,xy_mm=[i,0],base_z_mm=190,yaw_deg=0) for i in [21,1,22,4,2,5]}
    now = {int(k):dict(row,frames=[dict(exposure_us=50)]) for k,row in ref.items()}
    now[1].update(xy_mm=[-67,-365],yaw_deg=92)
    pinned = id1_task.measured_pickups(ref,now,[1,22,4])
    assert ref['1']['xy_mm']==[1,0]
    id1_task.check_debug_scene(p,pinned,now)
    for i,change in [(21,dict(xy_mm=[0,0])),(1,dict(xy_mm=[200,0])),(2,dict(yaw_deg=20)),
                     (5,dict(yaw_deg=20)), (4,dict(base_z_mm=220)),(22,dict(frames=[]))]:
        with pytest.raises(ValueError):
            id1_task.check_debug_scene(p,pinned,{**now,i:{**now[i],**change}})


@pytest.mark.parametrize("code", [0, -11])
def test_hik_child_must_finish_cleanly_even_with_snapshot(monkeypatch, tmp_path, code):
    out = tmp_path / 'scan'
    def child(args, **kwargs):
        assert args[3] == 'locate' and 'run' not in args
        out.mkdir()
        (out / 'overhead.json').write_text('{"21":{"marker_id":21}}')
        return Mock(returncode=code)
    monkeypatch.setattr(id1_task.subprocess, 'run', child)
    if code:
        with pytest.raises(RuntimeError):
            id1_task.isolated_snapshot(tmp_path / 'problem.json', out)
    else:
        assert id1_task.isolated_snapshot(tmp_path / 'problem.json', out)[21]['marker_id'] == 21
    with pytest.raises(ValueError):
        id1_task.isolated_snapshot(tmp_path / 'problem.json', out)
