"""Configuration-driven assembly with synthetic poses and no equipment."""

import json
from pathlib import Path

import pytest

from arm.m02 import park_pose, pending_pickups, ranked_orders, validate_order
from bench_handoff import assembly_order

ROOT = Path(__file__).resolve().parents[3]
IDS = [1, 2, 4, 5, 21, 22]


@pytest.fixture
def template():
    return json.loads((ROOT / "configs/probe/mzi.json").read_text())


@pytest.fixture
def confirmed(template):
    # Generic schema exercise on an artificial 1 m row extending past the lab bench.
    template.pop('workbench_profile', None)
    template.update(registration_status="confirmed", camera_crosscheck_verified=True)
    for column, i in enumerate(IDS):
        marker = template["markers"][str(i)]
        marker["target"] = dict(x_mm=column * 200, y_mm=-200, yaw_deg=90)
        marker["height_above_table_mm"] = 210
        if marker["base_size_mm"] is None:
            marker["base_size_mm"] = [100, 100]
    return template


def test_template_lists_all_parts_and_blocks_export(template, tmp_path):
    from scripts.plan_michelson_hardware import hardware_targets, write_tasks

    assert assembly_order(template) == IDS
    assert {int(key): tuple(row["target"][field] for field in ("x_mm", "y_mm", "yaw_deg"))
            for key, row in template["markers"].items()} == {
        1: (405, -330, 180), 2: (-115, -480, 0), 4: (245, -330, 90),
        5: (45, -480, 90), 21: (45, -330, -45), 22: (245, -480, 135),
    }
    with pytest.raises(ValueError, match="尚未确认"):
        write_tasks(tmp_path / "jobs", hardware_targets(template), template)
    assert not (tmp_path / "jobs").exists()


def test_same_export_entry_creates_six_independent_jobs(confirmed, tmp_path, monkeypatch):
    from id1_task import Job, plan_michelson

    path = tmp_path / "problem.json"
    path.write_text(json.dumps(confirmed))
    jobs = tmp_path / "jobs"
    monkeypatch.setenv("ROBOT_ARM_SIM_PYTHON", "/does-not-exist")
    plan_michelson("--write-tasks", str(jobs), problem=path)
    assert sorted(p.name for p in jobs.iterdir()) == [f"task-id{i:02d}.json" for i in IDS]
    for i in IDS:
        job = Job.model_validate_json((jobs / f"task-id{i:02d}.json").read_text())
        assert job.marker_id == i
        assert job.target.model_dump() == confirmed["markers"][str(i)]["target"]


def test_both_splitters_ranked_with_precedence_and_already_placed(confirmed):
    confirmed["order_constraints"] = [[4, 5]]
    observations = {i: dict(xy_mm=[column * 200, 200], yaw_deg=90)
                    for column, i in enumerate(IDS)}
    observations[2]["xy_mm"][1] = -200
    pending = pending_pickups(confirmed, observations)
    assert pending == [1, 4, 5, 21, 22]
    assert all(order.index(4) < order.index(5)
               for _, order in ranked_orders(confirmed, observations, park_pose(), pending=pending))
    with pytest.raises(ValueError):
        validate_order(confirmed, observations, [1, 5, 4, 21, 22], pending=pending)
    confirmed["fixed_markers"] = [dict(marker_id=7, base_size_mm=[80, 80])]
    confirmed["spare_markers"] = [dict(marker_id=8, base_size_mm=[80, 80])]
    observations[7] = dict(xy_mm=[400, -200], yaw_deg=0)
    observations[8] = dict(xy_mm=[600, -200], yaw_deg=0)
    with pytest.raises(ValueError, match="目标区"):
        ranked_orders(confirmed, observations, park_pose(), pending=pending)


@pytest.mark.parametrize("fault", ["collision", "duplicate", "cycle", "unknown"])
def test_inventory_and_order_constraints_reject_invalid_config(confirmed, fault):
    from scripts.plan_michelson_hardware import hardware_targets

    if fault == "collision":
        confirmed["fixed_markers"] = [dict(marker_id=14)]
    elif fault == "duplicate":
        confirmed["spare_markers"] = [dict(marker_id=5)]
    elif fault == "cycle":
        confirmed["order_constraints"] = [[4, 5], [5, 4]]
    else:
        confirmed["order_constraints"] = [[4, 9]]
    with pytest.raises(ValueError):
        hardware_targets(confirmed)


def test_unconfirmed_problem_stops_before_any_device_access(template, tmp_path, monkeypatch, capsys):
    from unittest.mock import Mock

    import id1_task

    path = tmp_path / "problem.json"
    path.write_text(json.dumps(template))
    scan = Mock(side_effect=AssertionError("device access"))
    monkeypatch.setattr(id1_task, "capture_initial_positions", scan)
    monkeypatch.setattr(id1_task, "preplan_batch", scan)

    assert id1_task.main(["run", "--problem", str(path)]) == 1
    assert "尚未确认" in capsys.readouterr().out
    scan.assert_not_called()


def test_recapture_rejects_changed_pending_set(confirmed, tmp_path, monkeypatch, capsys):
    from unittest.mock import Mock

    import id1_task

    path = tmp_path / "problem.json"
    path.write_text(json.dumps(confirmed))
    rows = {i: dict(marker_id=i, xy_mm=[column * 200, 200], yaw_deg=90, base_z_mm=202,
                    frames=[dict(exposure_us=e) for e in confirmed["overhead"]["exposures_us"]],
                    initial_snapshot=str(tmp_path / "overhead.json"))
            for column, i in enumerate(IDS)}
    rows[5]["xy_mm"][1] = -195
    reference = tmp_path / "reference.json"
    reference.write_text(json.dumps(rows))
    # A 2 mm shift passes both scene comparisons but brings ID05 into target tolerance.
    fresh = dict(rows)
    fresh[5] = dict(rows[5], xy_mm=[600, -197])
    entry = id1_task.main
    dispatch = Mock(return_value=0)
    monkeypatch.setattr(id1_task, "main", dispatch)
    monkeypatch.setattr(id1_task, "isolated_snapshot", Mock(side_effect=[rows, fresh]))
    monkeypatch.setattr(id1_task, "confirm_debug_start", Mock())
    monkeypatch.setattr(id1_task, "preplan_batch",
                        Mock(return_value=dict.fromkeys(IDS, (0., False, 1.))))

    assert entry(["run", "--batch-auto", "--adaptive-m02", "--measured-pickups", "--smooth",
                  "--problem", str(path), "--scene-reference", str(reference)]) == 1
    assert "复拍后待搬运清单改变" in capsys.readouterr().out
    assert dispatch.call_count == len(IDS)
    assert all(call.args[0][0] == "check" for call in dispatch.call_args_list)
