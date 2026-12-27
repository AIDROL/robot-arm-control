"""Offline six-part MZI cycle through the real exporter, planner and state machine.

The first scan is rounded from 20261222T043635430453Z, with 05 reprojected
at its corrected plane. The mock arm, wrist RGB-D and current cannot validate a
physical trajectory, grasp or optical alignment.
"""
import json
from pathlib import Path

import numpy as np
import pytest

import id1_task as bench
import test_full_bench_cycle as five
from arm.geometry import marker_pose, wrap_yaw, yaw_of
from arm.m02 import park_pose, pending_pickups, validate_order
from arm.pick_place import PickPlace
from arm.xarm import XArm, sdk_pose


PROBLEM = Path(__file__).resolve().parents[3] / "configs/probe/mzi-left-screen.json"
# Historical XY and yaw with the later D435 planes for 01, 02 and 22.
SCAN = {1: (-338.234, -352.784, 192.278888, 7.578),
        2: (360.180, -374.559, 193.315880, 179.927),
        4: (399.981, -3.182, 189.33, -2.413),
        5: (236.800, -223.700, 190.014, 2.337),
        21: (418.790, -216.616, 192.27, 138.634),
        22: (224.200, -15.595, 190.301047, -48.723)}

# 20261222T051023754399Z-snapshot. XY and nominal top plane in mm, yaw in degrees.
SCAN_051023 = {1: (-338.237417, -352.782388, 192.278888, 7.558448),
               2: (352.940944, -383.891500, 193.315880, -176.913794),
               4: (431.603604, -61.502901, 189.33, .057726),
               5: (280.854904, -240.078409, 190.014, 2.528328),
               21: (435.304325, -239.211564, 192.27, 178.648142),
               22: (290.072315, -48.007109, 190.301047, 178.125380)}


def _connect(cfg, start, *, planning=False):
    arm, camera = five.connection(cfg, start, planning=planning)
    # The C02 fixture used a different ID05 wrist-camera plane.
    x, y, z, yaw = five.SCAN[cfg.vision.marker_id]
    arm.sdk.marker_on_table = marker_pose(np.array([x, y, z]) / 1000., np.deg2rad(yaw))
    return arm, camera


def _export(tmp_path, scan, *, fast_z):
    problem = json.loads(PROBLEM.read_text())
    # Only the temporary test fixture accepts the synthetic camera registration.
    problem.update(registration_status="confirmed", camera_crosscheck_verified=True)
    path = tmp_path / "problem.json"
    path.write_text(json.dumps(problem))
    jobs = tmp_path / "jobs"
    bench.plan_michelson("--write-tasks", str(jobs), "--smooth", "--transit-only",
                         "--speed-scale", str(problem["workflow"]["speed_scale"]), problem=path)
    configs = {}
    for i, (x, y, z, _) in scan.items():
        job = bench.Job.model_validate_json((jobs / f"task-id{i:02d}.json").read_text())
        if fast_z:
            job = bench.fast_z_job(job, mzi_six=True)
        out = tmp_path / f"prepared-{i}"
        out.mkdir()
        cfg, _, _ = bench.prepare(job, bench.XY(x_mm=x, y_mm=y), out)
        assert cfg.vision.marker_id == i
        assert cfg.task.target.model_dump() == problem["markers"][str(i)]["target"]
        assert cfg.grasp.marker_to_pinch_mm[2] == pytest.approx(-15.9 if i == 1 else -40.)
        assert job.overhead.marker_plane_z_mm == pytest.approx(z)
        assert not cfg.safety.arm_motion_enabled and not cfg.safety.gripper_motion_enabled
        # replay() needs an initial orientation and reference plane before the
        # fake SDK pose is seeded. These defaults do not alter the job profile.
        motion = cfg.motion.model_copy(update=dict(observation_reference_z_mm=z,
                                                   observation_rpy_deg=(180., 0., 0.)))
        configs[i] = cfg.model_copy(update=dict(motion=motion))
    return problem, configs


def test_mirrored_six_direct_mock_grasp_lift_place_and_park(tmp_path, monkeypatch):
    _cycle(tmp_path, monkeypatch, SCAN)


@pytest.mark.parametrize("fast_z", [False, True])
def test_051023_six_direct_remote_id22_and_park(tmp_path, monkeypatch, fast_z):
    # Exercise the reviewed session export with both motion flags still off.
    token = bench.SESSION_HARDWARE.set((bench.LOCAL / "hardware-tcp172.yaml").read_text())
    try:
        _cycle(tmp_path, monkeypatch, SCAN_051023, remote_22=True, fast_z=fast_z)
    finally:
        bench.SESSION_HARDWARE.reset(token)


def test_proposed_right_id04_pickup_with_stopped_start(tmp_path, monkeypatch):
    # Proposed, not a detection. ID04 was occluded at 05:21:26 UTC.
    scene = {**SCAN_051023, 4: (-285., -150., 189.33, 0.)}
    token = bench.SESSION_HARDWARE.set((bench.LOCAL / "hardware-tcp172.yaml").read_text())
    try:
        _cycle(tmp_path, monkeypatch, scene, remote_22=True, fast_z=True,
               initial=[292.337982, -46.47163, 400.001465, -3.141577, -.000048, -.021164])
    finally:
        bench.SESSION_HARDWARE.reset(token)


def _simulate_remote_22(arm):
    sdk = arm.sdk
    dispatch = sdk.set_position
    checks = {False: [], True: []}
    pickup = np.array(SCAN_051023[22][:2])

    def static_veto(pose, **kwargs):
        # From the pickup the far transfer and vertical tail are disputed.
        # Each short live leg must pass from its own measured start.
        return 0, bool(np.linalg.norm(sdk.pose[:2] - pickup) < 5. and pose[0] <= -21.
                       and np.linalg.norm(np.subtract(pose[:2], sdk.pose[:2])) > 380.)

    def check_or_move(*pose, **kwargs):
        mode = kwargs.get("only_check_type", 0)
        if not mode:
            return dispatch(*pose, **kwargs)
        checks[arm.carrying].append(mode)
        sdk.only_check_result = 0
        return 0

    sdk.is_tcp_limit = static_veto
    sdk.set_position = check_or_move
    return checks


@pytest.mark.parametrize("screen", [(315., -420., 193.315880, -178.935),
                                     (318.036, -412.663, 193.315880, -177.730)])
def test_inboard_screen_resume_after_three_verified_placements(tmp_path, monkeypatch, screen):
    # Proposed screen and 06:01:14 snapshot, each with hypothetical corrected 01, 04, 22.
    scene = {1: (-405., -330., 192.278888, 0.), 4: (-245., -330., 189.33, 0.),
             22: (-245., -480., 190.301047, 45.), 2: screen,
             5: (257.814, -242.997, 190.014, .856), 21: (415.009, -243.125, 192.27, -178.618)}
    token = bench.SESSION_HARDWARE.set((bench.LOCAL / "hardware-tcp172.yaml").read_text())
    try:
        _cycle(tmp_path, monkeypatch, scene, fast_z=True, kept={1, 4, 22})
    finally:
        bench.SESSION_HARDWARE.reset(token)


@pytest.mark.parametrize("fast_empty", [False, True])
def test_three_remaining_with_unmodified_actual_obstacles(tmp_path, monkeypatch, fast_empty):
    # 14:06 uncorrected placements. The three right-hand parts must never be picked.
    scene = {1: (-401.14, -327.91, 192.278888, .11), 4: (-236.57, -325.91, 189.33, 3.41),
             22: (-241.89, -477.36, 190.301047, 44.99), 2: (318.07, -412.64, 193.315880, -177.74),
             5: (257.81, -243., 190.014, .86), 21: (415.03, -243.09, 192.27, -178.64)}
    token = bench.SESSION_HARDWARE.set((bench.LOCAL / "hardware-tcp172.yaml").read_text())
    empty = bench.SESSION_MZI_FAST_EMPTY.set((PROBLEM, tmp_path, {}) if fast_empty else None)
    try:
        _cycle(tmp_path, monkeypatch, scene, fast_z=True, kept={1, 4, 22})
    finally:
        bench.SESSION_MZI_FAST_EMPTY.reset(empty)
        bench.SESSION_HARDWARE.reset(token)


def _cycle(tmp_path, monkeypatch, scan, *, remote_22=False, fast_z=False, initial=None, kept=frozenset()):
    monkeypatch.setattr(XArm, "connect", lambda *a, **kw: pytest.fail("physical arm access"))
    monkeypatch.setattr(five, "SCAN", scan)
    problem, configs = _export(tmp_path, scan, fast_z=fast_z)
    scene = {i: dict(xy_mm=[x, y], base_z_mm=z, yaw_deg=yaw)
             for i, (x, y, z, yaw) in scan.items()}
    candidates = [i for i in problem["assembly_order"] if i not in kept]
    if kept:
        for i, row in scene.items():
            row.update(marker_id=i, frames=[dict(exposure_us=e) for e in problem["overhead"]["exposures_us"]])
        bench.check_right_targets(problem, scene, bench.mzi_keep_limits(kept))
    pending = pending_pickups(problem, scene, pending=candidates)
    assert set(pending) == {1, 2, 4, 5, 21, 22} - kept
    assert all(cfg.motion.mzi_pickup_margin == (bench.SESSION_HARDWARE.get() is not None)
               for cfg in configs.values())
    start = sdk_pose(park_pose()) if initial is None else initial
    planner, _ = _connect(configs[pending[0]], start, planning=True)
    report, selections = bench.plan_m02_orders(
        planner, planner.read_tcp_pose(), [configs[i] for i in pending], scene,
        planner.chain_canceled, problem["workflow"]["speed_scale"], problem, scene,
        per_item=True, direct=True)
    assert not planner.sdk.commands and report["controller_steps"] == 0
    if bench.SESSION_MZI_FAST_EMPTY.get() is not None:
        for part in report["parts"]:
            for row in part["steps"]:
                if row["stage"] in ("observation", "pregrasp_transfer"):
                    assert row["speed_mm_s"] == 50.
                else:
                    assert row["speed_mm_s"] <= 40.
    validate_order(problem, scene, list(selections), pending=pending)
    if not kept:
        assert list(selections).index(1) < list(selections).index(4)

    wrist = planner.sdk.j7
    for i, (yaw, flipped, scale, style, short) in selections.items():
        assert scale == 1. and short
        cfg = configs[i]
        arm, camera = _connect(cfg, start)
        arm.sdk.j7 = wrist
        if remote_22:
            assert cfg.motion.mzi_remote_review == (i in (4, 21, 22))
            assert cfg.motion.clearance_transit_mm_s == (30. if fast_z and i != 2 else 20.)
        if remote_22 and i == 22:
            checks = _simulate_remote_22(arm)
        events = []
        arm.emit = events.append
        flow = PickPlace(cfg, arm, camera, events.append, confirm_motion=lambda *_: True,
                         auto_once=True, short_legs=short, planned_observation_yaw=yaw,
                         planned_observation_style=style, planned_grasp_flip=flipped)
        result = flow.pick_place()
        if remote_22 and i == 22:
            reviews = [e for e in events if e["event"] == "lower_review_passed"]
            assert [e["carrying"] for e in reviews] == [False, True]
            assert all(e["marker_id"] == 22 for e in events if e["event"] in {
                "lower_review_required", "lower_review_passed", "splitter_grasp_selected",
                "splitter_grasp_rejected", "splitter_lower_review_pending"})
            for review in reviews:
                assert review["transfer_review"]
                n = review["step_count"]
                assert checks[review["carrying"]] == [1] + [3] * (n - 2) + [2]
            transfers = [e for e in events if e["event"] == "controller_preview_checked"
                         and e["stage"] == "transfer"]
            assert transfers and all(e["radius_mm"] == -1. for e in transfers)
            assert any(e["static_tcp_limits"] for e in transfers)
        assert result["marker_id"] == i and result["motion_completed"] and result["grasp_verified"]
        assert not result["placement_confirmed"]
        assert not arm.carrying and not flow.object_gripped and arm.sdk.tcp_from_marker is None
        ended = {e["stage"]: e for e in events if e["event"] == "ended"}
        if bench.SESSION_MZI_FAST_EMPTY.get() is not None:
            assert cfg.motion.mzi_fast_empty and cfg.motion.speed_mm_s == 40.
            assert np.degrees(cfg.motion.max_joint_speed_rad_s) == pytest.approx(10.)
            assert ended["observation_move"]["speed_m_s"] == .050
            assert ended["pregrasp_transfer"]["speed_m_s"] == .050
            assert ended["transfer"]["speed_m_s"] == ended["retreat"]["speed_m_s"] == .040
            for stage in ("grasp_clearance", "lift", "lower"):
                assert ended[stage]["speed_m_s"] == (.020 if i == 2 else .030)
            for stage in ("grasp_approach", "trial_lift", "release_height"):
                assert ended[stage]["speed_m_s"] == .005
            turns = [e for e in events if e["event"] == "command" and e["method"] == "set_servo_angle"]
            assert turns and all(np.degrees(e["options"]["speed"]) == pytest.approx(14.) for e in turns)
            assert all(e["options"]["mvacc"] == .5 for e in turns)
        stages = list(ended)
        assert stages.index("close") < stages.index("trial_lift") < stages.index("transfer")
        assert stages.index("transfer") < stages.index("release") < stages.index("retreat")
        assert ended["trial_lift"]["active_hold_checked_s"] == 3.
        assert ended["trial_lift"]["verification_method"] == "g2_hold_after_trial_lift"
        assert [e["carrying"] for e in events if e["event"] == "load_state"] == [True, False]
        assert [e["before_grip"] for e in events if e["event"] == "transfer_route_selected"] == [True, False]
        assert ended["transfer"]["actual_tcp_m"][2][3] == pytest.approx(.400)
        marker_z = ended["plan_grasp"]["measured_marker_xyz_mm"][2]
        assert marker_z == pytest.approx(scan[i][2], abs=.1)
        assert ended["close"]["actual_tcp_m"][2][3] == pytest.approx(
            (marker_z - (15.9 if i == 1 else 40.)) / 1000.)
        actual = arm.sdk.marker_on_table
        scene[i].update(xy_mm=(actual[:2, 3] * 1000.).tolist(), yaw_deg=np.degrees(yaw_of(actual)))
        assert abs(np.degrees(wrap_yaw(yaw_of(actual) - cfg.task.target_yaw_rad))) < 3.
        assert i not in pending_pickups(problem, scene)
        start, wrist = sdk_pose(arm.read_tcp_pose()), arm.sdk.j7
    assert flow.park_after_release()["park_completed"]
    if bench.SESSION_MZI_FAST_EMPTY.get() is not None:
        assert [e["speed_m_s"] for e in events if e["stage"] == "park" and e["event"] == "ended"] == [.05, .05]
    np.testing.assert_allclose(flow.arm.read_tcp_pose(), park_pose(), atol=1e-8)
    assert pending_pickups(problem, scene, pending=candidates) == []
    if kept:
        bench.check_right_targets(problem, scene, bench.mzi_keep_limits(kept))
        for i in kept:
            assert scene[i]["xy_mm"] == list(scan[i][:2]) and scene[i]["yaw_deg"] == scan[i][3]
