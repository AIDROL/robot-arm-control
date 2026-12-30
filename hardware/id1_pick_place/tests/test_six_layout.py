"""File-only MZI planning. Screen dimensions here are synthetic test data."""
import json

import numpy as np
import pytest

import six_layout as six
from arm.geometry import ArmError


@pytest.fixture()
def scene():
    p = json.loads((six.ROOT.parents[1] / "configs/probe/mzi.json").read_text())
    p["markers"]["2"]["base_size_mm"] = [120, 120]  # Fixture only, never persisted.
    # Rounded historical coordinates to keep the test independent of ignored logs.
    saved = {1: (-338.23, -352.78, 7.58), 2: (360.18, -374.56, 179.93),
             4: (399.98, -3.18, -2.41), 5: (234.31, -223.82, 2.34),
             21: (418.79, -216.62, 138.63), 22: (224.20, -15.59, -48.72)}
    rows = {i: dict(marker_id=i, xy_mm=[x, y], yaw_deg=a) for i, (x, y, a) in saved.items()}
    start = np.diag([1., -1., -1., 1.])
    start[:3, 3] = [.238424, -.224936, .400005]
    return p, rows, start


@pytest.mark.parametrize("left_screen", [False, True])
def test_six_nominal_chain_and_occupancy(scene, monkeypatch, left_screen):
    pytest.importorskip("mujoco")
    from arm.xarm import XArm
    from test_full_bench_cycle import config_for

    # Test the complete nominal sequence without importing any bench files.
    cfg = config_for(5)
    monkeypatch.setattr("library_plan.settings", lambda: (cfg.model_dump(), cfg.tcp_from_camera))
    monkeypatch.setattr(XArm, "connect", lambda *a, **kw: pytest.fail("hardware access"))
    p, rows, start = scene
    if left_screen:
        p = json.loads((six.ROOT.parents[1] / "configs/probe/mzi-left-screen.json").read_text())
        assert p["markers"]["1"]["target"]["x_mm"] < 0 < p["markers"]["2"]["target"]["x_mm"]
        for row in rows.values():
            row["xy_mm"][0] *= -1
            row["yaw_deg"] = 180 - row["yaw_deg"]
        # Mirroring the historical row puts two pickups on the Base cables.
        with pytest.raises(ValueError, match="arm_base_leads"):
            six.analyze(p, rows, start)
        rows[4]["xy_mm"] = [-370., 200.]
        rows[22]["xy_mm"] = [-200., 200.]
        start[0, 3] *= -1
    before = json.dumps([p, rows])
    out = six.analyze(p, rows, start)
    assert not out["hardware_authorized"] and out["status"] == "offline_candidate"
    assert set(out["order"]) == set(out["pending"]) == set(out["targets"]) == six.IDS
    assert out["targets"][2] == p["screen_positions"]["near"]
    assert out["loaded_xy_mm"][1] > 740
    assert {(2, 1), (21, 1), (5, 4)} <= set(out["occupancy_precedence"])
    assert all(out["order"].index(i) < out["order"].index(j)
               for i, j in out["occupancy_precedence"])
    check = out["nominal_ik"][-1]
    assert [step["id"] for step in check["steps"]] == out["order"]
    assert check["park"]["samples"] > 1
    assert any(len(item["choices"]) == 2 for item in check["steps"])
    json.dumps(out, allow_nan=False)
    assert json.dumps([p, rows]) == before


def test_skip_only_already_placed(scene, monkeypatch):
    p, rows, start = scene
    for i, row in rows.items():
        t = p["markers"][str(i)]["target"]
        row.update(xy_mm=[t["x_mm"], t["y_mm"]], yaw_deg=t["yaw_deg"])
    assert six.analyze(p, rows, start)["order"] == []
    rows[2]["yaw_deg"] += 10
    monkeypatch.setattr(six, "_nominal", lambda *args: {"found": True})
    out = six.analyze(p, rows, start)
    assert out["order"] == out["pending"] == [2]
    assert set(out["skipped"]) == six.IDS - {2}


def test_reject_unknown_dimensions_and_missing_tag(scene):
    p, rows, start = scene
    p["markers"]["2"]["base_size_mm"] = None
    with pytest.raises(ValueError, match="ID02"):
        six.analyze(p, rows, start)
    del rows[1]
    with pytest.raises(ValueError, match="六个"):
        six.analyze(p, rows, start)


def test_reject_target_or_start_conflict(scene):
    p, rows, start = scene
    with pytest.raises(ArmError, match="INVALID_TRANSFORM"):
        six.analyze(p, rows, np.zeros((4, 4)))
    p["markers"]["5"]["target"] = p["markers"]["22"]["target"]
    with pytest.raises(ValueError, match="目标间距"):
        six.analyze(p, rows, start)


def test_refuse_initial_overlap(scene):
    p, rows, start = scene
    rows[1]["xy_mm"] = rows[2]["xy_mm"]
    with pytest.raises(ValueError, match="初始"):
        six.analyze(p, rows, start)


def test_preserve_failure_clues_and_bound_search(scene, monkeypatch):
    p, rows, start = scene
    monkeypatch.setattr(six, "_nominal", lambda order, *args: dict(found=False, failed_at=order[0]))
    out = six.analyze(p, rows, start)
    assert out["order"] is None
    assert out["candidate_count"] > len(out["nominal_ik"]) == 3
    assert all(item["failed_at"] in six.IDS for item in out["nominal_ik"])


def test_optical_design_and_deadband(scene):
    p, rows, start = scene
    p = json.loads((six.ROOT.parents[1] / "configs/probe/mzi-left-screen.json").read_text())
    design, plan = six.mzi_optics.plan(p, usb=True)
    for i, row in rows.items():
        t = design["markers"][str(i)]["target"]
        row.update(xy_mm=[t["x_mm"], t["y_mm"]], yaw_deg=t["yaw_deg"])
    r = six.analyze(p, rows, start, optical=True)
    assert r["status"] == "already_placed" and r["optical_plan"]["predicted_trace"]["valid"]
    assert r["targets"][21] == plan["poses"][21]["target"]
    assert not r["hardware_authorized"]
    rows[21]["yaw_deg"] += 1.
    r = six.analyze(p, rows, start, optical=True)
    assert r["status"] == "alignment_required" and r["order"] is None
    assert r["pending"] == [] and not r["optical_plan"]["predicted_trace"]["valid"]
