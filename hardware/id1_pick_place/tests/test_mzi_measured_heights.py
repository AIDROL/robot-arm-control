"""Replay archived top tags without camera, arm or motion permissions."""
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from arm.m02 import pending_pickups
from arm.problem import scene_inventory
from id1_task import check_exposure_consistency
from overhead_locator import (OverheadCalibration, OverheadMarker, correct_single_corner,
                              measure_markers, summarize)


ROOT = Path(__file__).resolve().parents[1]
PROBLEM = ROOT.parents[1] / "configs/probe/mzi-left-screen.json"
DATA = ROOT / "logs/20261222T053336047090Z-mzi-layout"
BASE_Z = {1: 192.278888, 22: 190.301047}


def test_measured_top_planes_leave_original_tolerances_and_permissions():
    problem = json.loads(PROBLEM.read_text())
    mount = problem["overhead"]["base_mounting_height_mm"]
    assert mount == 8.
    assert problem["workflow"]["scene_match_xy_mm"] == 4.
    assert problem["workflow"]["scene_match_yaw_deg"] == 3.
    assert problem["registration_status"] == "unconfirmed"
    assert problem["camera_crosscheck_verified"] is False
    for i, z in BASE_Z.items():
        part = problem["markers"][str(i)]
        assert part["height_above_table_mm"] - mount == pytest.approx(z, abs=1e-7)
        assert "events.jsonl" in part["height_source"] and "8 mm" in part["height_source"]


def test_per_tag_skip_remains_conditional_on_geometry():
    problem = json.loads(PROBLEM.read_text())
    # Observations from the three archived exposures, rounded for portability.
    fresh = {1: (-401.647, -328.219, -.265), 2: (409.258, -385.620, 108.882),
             4: (431.605, -61.497, .065), 5: (280.905, -240.047, 2.536),
             21: (435.315, -239.226, 178.681), 22: (-242.263, -477.555, 45.148)}
    rows = {i: dict(xy_mm=[x, y], yaw_deg=a) for i, (x, y, a) in fresh.items()}
    assert pending_pickups(problem, rows) == [2, 4, 5, 21]
    rows[1]["xy_mm"][0] += .4
    rows[22]["yaw_deg"] += 3.
    assert set(pending_pickups(problem, rows)) == set(rows)


def test_local_three_exposures_and_d435_provenance():
    report = DATA / "measured-heights.json"
    if not report.exists():
        pytest.skip("Local camera archives are not shipped with the code")
    saved = json.loads(report.read_text())
    assert saved["hardware_authorized"] is False
    assert saved["within_tolerance"] == [1, 22] and saved["pending"] == [2, 4, 5, 21]
    problem = json.loads(PROBLEM.read_text())
    mount = problem["overhead"]["base_mounting_height_mm"]
    cal = OverheadCalibration.load(ROOT / "config/site", mount)
    locators = [OverheadMarker(cal, problem["marker_dictionary"], i,
                               item["height_above_table_mm"] - mount,
                               marker_size_mm=item["marker_size_mm"])
                for i, item in scene_inventory(problem).items()]
    samples = {loc.marker_id: [] for loc in locators}
    for index, exposure in enumerate(problem["overhead"]["exposures_us"]):
        photo = DATA / f"hik-{exposure}.png"
        assert sha256(photo.read_bytes()).hexdigest() == saved["sources"]["frames"][index]["sha256"]
        frame = measure_markers(locators, cv2.imread(str(photo)))
        assert set(frame) == set(samples)
        for i, sample in frame.items():
            samples[i].append(dict(sample, exposure_us=exposure, frame_id=index))
    rows = {loc.marker_id: summarize(loc, correct_single_corner(loc, samples[loc.marker_id]))
            for loc in locators}
    check_exposure_consistency(rows, problem["workflow"])
    assert pending_pickups(problem, rows) == saved["pending"]
    for i, z in BASE_Z.items():
        record = saved["markers"][str(i)]
        src = record["d435"]
        log = ROOT / src["path"]
        assert sha256(log.read_bytes()).hexdigest() == src["sha256"]
        event = json.loads(log.read_text().splitlines()[src["line"] - 1])
        assert event["stage"] == "plan_grasp" and event["event"] == "ended"
        assert event["measured_marker_xyz_mm"][2] == pytest.approx(z, abs=1e-6)
        assert record["error"]["xy_mm"] <= 4. < record["old_error"]["xy_mm"]
        np.testing.assert_allclose(rows[i]["xy_mm"], record["reprojected"]["xy_mm"], atol=.01, rtol=0)
        assert rows[i]["yaw_deg"] == pytest.approx(record["reprojected"]["yaw_deg"], abs=.01)
