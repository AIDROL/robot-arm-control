"""Offline MZI keep-placed checks using the real batch CLI and task exporter."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import mzi_six as six
from arm.xarm import XArm


@pytest.fixture
def batch(tmp_path, monkeypatch):
    bench = six.bench
    monkeypatch.setattr(XArm, "connect", lambda *a, **kw: pytest.fail("offline only"))
    monkeypatch.setattr(six.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(six, "hardware_profile", lambda: (bench.LOCAL / "hardware-tcp172.yaml").read_text())
    monkeypatch.setattr(six, "evidence", lambda p: dict(id05_xy_differences_mm=[2.1, 3.7]))
    monkeypatch.setattr(bench, "log_directory", lambda name: tmp_path)
    monkeypatch.setattr("builtins.input", lambda q: "VERIFIED")
    monkeypatch.delenv("MZI_HIK_URL", raising=False)
    monkeypatch.setattr(six.mzi, "configure_cameras", lambda task: None)
    problem = six.mzi.read_problem(six.PROBLEM)
    overhead = problem["overhead"]
    final = {}
    for key, part in problem["markers"].items():
        goal = part["target"]
        final[int(key)] = dict(marker_id=int(key), xy_mm=six.mzi.target_xy(goal), yaw_deg=goal["yaw_deg"],
                               base_z_mm=part["height_above_table_mm"] - overhead["base_mounting_height_mm"],
                               frames=[dict(exposure_us=e) for e in overhead["exposures_us"]],
                               initial_snapshot=str(tmp_path / "overhead.json"))
    initial = deepcopy(final)
    initial[4]["xy_mm"] = [430., -60.]
    initial[1]["xy_mm"][0] += 4.
    initial[1]["yaw_deg"] = 357.  # exactly 3 degrees from 0, across the wrap
    initial[22]["yaw_deg"] += 2.5
    fresh = deepcopy(initial)
    scans = Mock(side_effect=[initial, fresh, final])
    start = Mock()
    moves = []
    planned = []
    cli = bench.main

    def plan(jobs, observations, **options):
        # Keep all six obstacles in the scene, including other already placed parts.
        assert set(options["m02_scene"][1]) == six.mzi.IDS
        assert set(observations) == {j.marker_id for j in jobs}
        planned.extend(j.marker_id for j in jobs)
        return dict.fromkeys(planned, (0., False, 1., "current/direct/1", True))

    def dispatch(args, **kw):
        if "--task" not in args:
            return cli(args)
        if args[0] == "run":
            job = bench.Job.model_validate_json(Path(args[args.index("--task") + 1]).read_text())
            assert kw["initial_observation"]["marker_id"] == job.marker_id
            assert kw["batch_direct"] and kw["batch_staged_view"]
            moves.append(job.marker_id)
        return 0

    monkeypatch.setattr(bench, "main", dispatch)
    monkeypatch.setattr(bench, "isolated_snapshot", scans)
    monkeypatch.setattr(bench, "preplan_batch", plan)
    monkeypatch.setattr(bench, "confirm_debug_start", start)
    yield SimpleNamespace(initial=initial, fresh=fresh, final=final, planned=planned, moves=moves,
                          start=start, scans=scans)
    assert bench.SESSION_MZI_KEEP_PLACED.get() is None
    assert bench.SESSION_HARDWARE.get() is None
    assert bench.SESSION_MZI_FAST_Z.get() is None


@pytest.mark.parametrize("flags", [[], ["--fast-z"]])
def test_explicit_and_automatic_skips_keep_all_obstacles(batch, flags):
    assert six.main(["direct", *flags, "--keep-placed", "01", "22"]) == 0
    assert batch.planned == batch.moves == [4]
    assert batch.scans.call_count == 3
    batch.start.assert_called_once_with(automatic=True, direct=True)


@pytest.mark.parametrize("phase", ["initial", "fresh"])
@pytest.mark.parametrize("marker", [1, 22])
def test_protected_target_drift_aborts_before_dispatch(batch, capsys, phase, marker):
    # These changes from the first photo alone would be within tolerance.
    scan = getattr(batch, phase)
    if marker == 1:
        scan[1]["xy_mm"][0] += .25
    else:
        scan[22]["yaw_deg"] += .75
    assert six.main(["direct", "--fast-z", "--keep-placed", "01", "22"]) == 1
    assert not batch.moves
    assert batch.start.call_count == int(phase == "fresh")
    assert batch.scans.call_count == (2 if phase == "fresh" else 1)
    message = capsys.readouterr().out
    assert ("初扫" if phase == "initial" else "START 后复拍") + "保留器件" in message
    assert f"ID {marker:02d} XY 差" in message
    assert ("4.25 mm" if marker == 1 else "-3.25°") in message


def test_missing_kept_tag_on_rescan_never_dispatches(batch, capsys):
    del batch.fresh[22]
    assert six.main(["direct", "--keep-placed", "01", "22"]) == 1
    assert not batch.moves and batch.scans.call_count == 2
    assert "START 后复拍未看到保留器件 ID22" in capsys.readouterr().out


def test_unprotected_pending_change_is_still_rejected(batch):
    batch.fresh[4]["xy_mm"] = [-245., -330.]
    assert six.main(["direct", "--keep-placed", "01", "22"]) == 1
    assert not batch.moves and batch.scans.call_count == 2


@pytest.mark.parametrize("args", [["direct", "--keep-placed"], ["direct", "--keep-placed", "09"],
                                  ["check", "--keep-placed", "01"]])
def test_reject_unknown_or_missing_ids_and_other_modes(args):
    with pytest.raises(SystemExit) as error:
        six.main(args)
    assert error.value.code == 2


def test_repeated_option_does_not_replace_an_earlier_protection(batch):
    batch.initial[1]["xy_mm"][0] += 1.
    assert six.main(["direct", "--keep-placed", "01", "--keep-placed", "22"]) == 1
    assert not batch.planned and not batch.moves
