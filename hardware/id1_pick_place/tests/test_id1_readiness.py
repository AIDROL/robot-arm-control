from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

import id1_task
from arm.cli import main as engine_entry
from arm.config import offline_config
from arm.offline import OfflineClock, OfflineSDK
from arm.xarm import XArm


@pytest.fixture(scope="module")
def synthetic_site(tmp_path_factory):
    root = tmp_path_factory.mktemp("id1-site")
    local, site = root / "local", root / "site"
    local.mkdir()
    site.mkdir()
    data = offline_config().model_dump(mode="json")
    data["robot"]["ip"] = "192.0.2.10"
    data["motion"]["speed_mm_s"] = 100.
    data["motion"]["approach_speed_mm_s"] = 30.
    data["calibration"]["calibration_source"] = "measured"
    id1_task.save_yaml(local / "task-tcp172.yaml", data.pop("task"))
    id1_task.save_yaml(local / "calibration-tcp172.yaml", data.pop("calibration"))
    id1_task.save_yaml(local / "hardware-tcp172.yaml", data)
    intrinsics = site / "hik_intrinsics.npz"
    np.savez(intrinsics, K=np.diag([800., 800., 1.]), D=np.zeros(5), image_size=[640, 480])
    (site / "hik_camera_to_base.json").write_text(json.dumps({
        "source_intrinsics_sha256": sha256(intrinsics.read_bytes()).hexdigest(),
        "T_base_from_camera_mm": np.diag([1., -1., -1., 1.]).tolist(),
        "z_reference_mm": {"optical_table": 0.},
    }))
    return local, site


@pytest.fixture(autouse=True)
def use_synthetic_site(monkeypatch, synthetic_site):
    local, site = synthetic_site
    monkeypatch.setattr(id1_task, "LOCAL", local)
    monkeypatch.setattr(id1_task, "SITE", site)
    monkeypatch.setattr(id1_task, "CALIBRATION", local / "calibration-tcp172.yaml")


def bench_job(marker_id):
    data = yaml.safe_load((id1_task.ROOT / "task-id1.yaml").read_text())
    data.update(marker_id=marker_id, motion_speed_limit_mm_s=40., clearance_transit_mm_s=20.,
                adaptive_observation=True, combine_transfer_motion=True, wrist_speed_deg_s=10.)
    data['profile'].update(coarse_mm_s=15., fine_mm_s=5., observation_mm_s=40., transfer_mm_s=40.,
                           lift_mm_s=20., grasp_clearance_mm_s=20., retreat_mm_s=40.,
                           approach_mm_s=5., trial_mm_s=5., lift_acceleration_mm_s2=30.)
    return id1_task.Job.model_validate(data)


@pytest.mark.parametrize('marker_id', [21, 1, 22, 4, 2])
@pytest.mark.parametrize('factor', [1., .5])
def test_fast_z_changes_only_three_upper_rates_and_respects_retiming(tmp_path, marker_id, factor):
    normal = bench_job(marker_id)
    fast = id1_task.fast_z_job(normal)
    expected = normal.model_dump()
    if marker_id != 2:
        expected['clearance_transit_mm_s'] = 30.
        expected['profile'].update(lift_mm_s=30., grasp_clearance_mm_s=30.)
    assert fast.model_dump() == expected and normal.profile.lift_mm_s == 20.
    job = id1_task.apply_validated_rate(fast, factor)
    cfg, _, _ = id1_task.prepare(job, job.source.manual_xy, tmp_path)
    p = cfg.motion.pregrasp_profiles.conservative
    target = (20. if marker_id == 2 else 30.) * factor
    assert p.lift_mm_s == cfg.motion.clearance_transit_mm_s == target
    assert cfg.motion.grasp_clearance_m_s == pytest.approx(target / 1000)
    assert cfg.motion.speed_mm_s == 40. and cfg.motion.release_speed_mm_s == 5.


@pytest.mark.parametrize('override', [{'motion_speed_limit_mm_s': 25.}, {'clearance_transit_mm_s': 10.},
                                      {'marker_id': 5}])
def test_fast_z_rejects_unexpected_base_job(override):
    with pytest.raises(ValueError):
        id1_task.fast_z_job(bench_job(21).model_copy(update=override))


@pytest.mark.parametrize('command', ['run', 'locate', 'check --task task-id1.yaml',
                                      'plan --smooth --transit-only --speed-scale 3'])
def test_fast_z_requires_packaged_batch_before_devices(monkeypatch, command):
    monkeypatch.setattr(id1_task, 'run_michelson', Mock(side_effect=AssertionError))
    monkeypatch.setattr(id1_task, 'log_directory', Mock(side_effect=AssertionError))
    with pytest.raises(SystemExit):
        id1_task.main([*command.split(), '--fast-z'])


@pytest.mark.parametrize(
    ("ceiling", "transfer_speed", "expected_error"),
    [
        (None, 70., None),
        (None, 280., "平移速度上限"),
        (280., 280., None),
        (301., 280., "speed_mm_s"),
    ],
)
def test_prepare_enforces_task_speed_ceiling(tmp_path, ceiling, transfer_speed, expected_error):
    data = yaml.safe_load((id1_task.ROOT / "task-id1.yaml").read_text())
    data.pop("motion_speed_limit_mm_s", None)
    if ceiling is not None:
        data["motion_speed_limit_mm_s"] = ceiling
    data["profile"].update(coarse_mm_s=50., fine_mm_s=20., transfer_mm_s=transfer_speed, lift_mm_s=70.)
    data["wrist_speed_deg_s"] = 28.6
    job = id1_task.Job.model_validate(data)

    if expected_error:
        with pytest.raises(ValueError, match=expected_error):
            id1_task.prepare(job, job.source.manual_xy, tmp_path)
        return

    cfg, _, _ = id1_task.prepare(job, job.source.manual_xy, tmp_path)
    assert cfg.motion.speed_mm_s == (100. if ceiling is None else ceiling)
    assert cfg.motion.pregrasp_profiles.conservative.transfer_mm_s == transfer_speed


@pytest.mark.parametrize("state, ready, step_by_step, preview, planned_pickup, auto", [
    (5, False, False, True, None, False), (2, True, False, False, None, False), (2, True, True, False, None, False),
    (2, True, False, True, (0., False, 2. / 3.), False),
    (2, True, False, False, (0., False, 2. / 3.), True),
    (2, True, False, False, (0., False, 2. / 3., 'current/direct/1', True), True),
    (4, False, False, False, (0., False, 2. / 3.), True),
])
def test_run_checks_settled_controller_before_localization(
    monkeypatch, tmp_path, state, ready, step_by_step, preview, planned_pickup, auto
):
    job = Path(id1_task.__file__).resolve().parent / "task-id1.yaml"
    clock = OfflineClock()
    sdk = OfflineSDK(offline_config(), np.eye(4), False)
    sdk.state = state

    def connect(cfg):
        return XArm(sdk, cfg, clock=clock, pause=clock.advance)

    camera = Mock(return_value={"marker_id": 1, "xy_mm": [440.16, -204.77], "yaw_deg": 19.53, "frames": [{}]})
    engine = Mock(spec=engine_entry, return_value=0)
    monkeypatch.setattr(id1_task, "controller_lock", lambda ip: nullcontext(), raising=False)
    monkeypatch.setattr(XArm, "connect", staticmethod(connect))
    monkeypatch.setattr(id1_task, "ROOT", tmp_path)
    monkeypatch.setattr(id1_task, "locate", camera)
    monkeypatch.setattr("arm.cli.main", engine)
    hik_source = Mock(return_value=nullcontext())
    publisher = Mock(return_value=nullcontext())
    monkeypatch.setattr(id1_task, "hik_preview_source", hik_source)
    monkeypatch.setattr("arm.preview.publish", publisher)
    args = ["id1_task.py", "run", "--task", str(job)]
    if step_by_step:
        args.append("--step-by-step")
    if preview:
        args.append("--preview")
    monkeypatch.setattr(sys, "argv", args)

    assert id1_task.main(planned_pickup=planned_pickup, batch_auto_once=auto,
                         initial_observation=camera.return_value if auto else None) == (0 if ready else 1)
    report = json.loads(next(tmp_path.glob("logs/*/controller_status.json")).read_text())
    assert report["state"] == state
    assert report["ready"] is ready
    assert camera.called is (ready and not auto)
    assert engine.called is ready
    assert hik_source.called is (ready and preview)
    assert publisher.called is (ready and preview)
    assert not sdk.commands
    if ready:
        assert engine.call_args.kwargs == {}
        assert ("--confirm-grasp-only" in engine.call_args.args[0]) == (not step_by_step and not auto)
        assert ("--auto-once" in engine.call_args.args[0]) == auto
        assert ("--planned-short-legs" in engine.call_args.args[0]) == (len(planned_pickup or ()) == 5)
        assert ("--preview-dir" in engine.call_args.args[0]) == preview
        if planned_pickup:
            run_dir = next(tmp_path.glob("logs/*-run"))
            submitted = yaml.safe_load((run_dir / "hardware.yaml").read_text())["motion"]
            source = yaml.safe_load(job.read_text())
            profile = submitted["pregrasp_profiles"]["conservative"]
            assert profile["transfer_mm_s"] == pytest.approx(source["profile"]["transfer_mm_s"] * 2. / 3.)
            assert submitted["max_joint_speed_rad_s"] == pytest.approx(np.deg2rad(source["wrist_speed_deg_s"]) * 2. / 3.)
            assert submitted["release_speed_mm_s"] == source["release_speed_mm_s"]
        if preview:
            assert publisher.call_args.args[:2] == (next(tmp_path.glob("logs/*-run")) / "preview", "hik")
    else:
        assert report["error_code"] == "ROBOT_STATE_UNSAFE"


@pytest.mark.parametrize("fault", [None, "preview", "missing_start_context", "missing_scan",
                                   "yaw", "style", "short_legs", "not_ready"])
def test_direct_engine_requires_confirmed_batch_context(monkeypatch, tmp_path, fault):
    # The USB package deliberately excludes the old C02 site installation.
    # Isolate this simulated authorization from both site and camera profiles.
    job = Path(__file__).parent / "fixtures/c02-task-id01.json"
    profile = yaml.safe_load((id1_task.LOCAL / "hardware-tcp172.yaml").read_text())
    profile["safety"].update(arm_motion_enabled=True, gripper_motion_enabled=True)
    monkeypatch.setattr(id1_task, "SESSION_HARDWARE", SimpleNamespace(get=lambda: yaml.safe_dump(profile)))
    monkeypatch.setattr(XArm, "connect", Mock(side_effect=AssertionError("offline only")))
    monkeypatch.setattr(id1_task, "ROOT", tmp_path)
    engine = Mock(return_value=0)
    check = Mock(return_value=fault != "not_ready")
    monkeypatch.setattr(id1_task, "check_controller", check)
    monkeypatch.setattr(id1_task, "locate", Mock(side_effect=AssertionError))
    monkeypatch.setattr("arm.cli.main", engine)
    preview = Mock(return_value=nullcontext())
    monkeypatch.setattr("arm.preview.isolated_hik_preview", preview)
    args = ["run", "--task", str(job)]
    if fault == "preview":
        args.append("--preview")
    plan = (np.nan if fault == "yaw" else 0., False, 1.,
            "" if fault == "style" else "current/direct/1", fault != "short_legs")
    row = {"marker_id": 1, "xy_mm": [430., -292.], "yaw_deg": 10.}
    result = id1_task.main(args, initial_observation=None if fault == "missing_scan" else row,
                           planned_pickup=plan, batch_auto_once=fault != "missing_start_context", batch_direct=True)
    if fault not in (None, "preview"):
        assert result == 1
        engine.assert_not_called()
        if fault != "not_ready":
            check.assert_not_called()
        return
    assert result == 0 and preview.called == (fault == "preview")
    engine.assert_called_once()
    assert engine.call_args.kwargs == {"direct": True}
    assert {"--planned-short-legs", "--auto-once", "--supervised"} <= set(engine.call_args.args[0])
    assert "--direct" not in engine.call_args.args[0]


@pytest.mark.parametrize("camera", ["hik", "d435"])
def test_view_command_uses_preview_without_connecting_devices(monkeypatch, tmp_path, camera):
    viewer = Mock(return_value=0)
    monkeypatch.setattr(id1_task, "ROOT", tmp_path)
    monkeypatch.setattr("arm.preview.view", viewer)
    monkeypatch.setattr(sys, "argv", ["id1_task.py", f"view-{camera}"])

    assert id1_task.main() == 0
    viewer.assert_called_once_with(tmp_path / "logs", camera)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("parts", "continuous", "planner_ready", "failed_part", "checked", "ran"),
    [
        (None, False, True, None, [22, 21, 4], [22, 21, 4]),
        (None, True, True, None, [22, 21, 4], [22, 21, 4]),
        (None, True, True, 21, [22, 21, 4], [22, 21]),
        ([22], True, True, None, [22], [22]),
        ([22, 21], True, True, None, [22, 21], [22, 21]),
        ([22, 21], True, True, "missing", [22, 21], []),
        ([22, 21], True, True, "preflight", [22, 21], []),
        (None, True, False, None, [], []),
    ],
)
def test_michelson_validates_every_selected_part_before_dispatch(
    monkeypatch, parts, continuous, planner_ready, failed_part, checked, ran
):
    sequence = []
    entry = id1_task.main
    source = yaml.safe_load((id1_task.ROOT / "task-id1.yaml").read_text())

    def plan(command, **options):
        assert command[1:3] == ["-m", "scripts.plan_michelson_hardware"]
        assert command[command.index("--speed-scale") + 1] == "3.0"
        assert "--smooth" in command
        selected = [int(command[i + 1]) for i, value in enumerate(command) if value == "--part"]
        assert selected == (parts or [])
        if not planner_ready:
            return SimpleNamespace(returncode=2, stderr="Missing measured grasp geometry")
        folder = Path(command[command.index("--write-tasks") + 1])
        folder.mkdir()
        for marker in checked:
            (folder / f"task-id{marker:02d}.json").write_text(json.dumps(dict(source, marker_id=marker)))
        return SimpleNamespace(returncode=0, stdout="")

    observations = {marker: {"marker_id": marker, "xy_mm": [350., float(marker)], "yaw_deg": 0., "frames": [{}]}
                    for marker in checked if not (failed_part == "missing" and marker == 21)}

    def capture(jobs):
        assert [job.marker_id for job in jobs] == checked
        assert sequence == [("check", marker) for marker in checked]
        sequence.append(("snapshot", None))
        return observations

    def preplan(jobs, found, *, recover_ready=False, speed_scale):
        assert list(found) == checked
        assert [job.marker_id for job in jobs] == checked
        assert sequence[-1] == ("snapshot", None)
        assert speed_scale == 3.
        sequence.append(("preplan", None))
        if failed_part == "preflight":
            raise id1_task.ArmError('BATCH_NO_VALID_ROUTE')
        return {marker: (float(marker), False, 1.) for marker in checked}

    def execute(arguments, *, initial_observation=None, planned_pickup=None):
        command, _, path, *options = arguments
        marker = json.loads(Path(path).read_text())["marker_id"]
        sequence.append((command, marker))
        if command == "run":
            assert options == (["--preview"] if continuous else ["--step-by-step", "--preview"])
            assert initial_observation is observations[marker]
            assert planned_pickup == ((float(marker), False, 1.) if continuous else None)
        return int(command == "run" and failed_part == marker)

    monkeypatch.setattr(id1_task.subprocess, "run", plan)
    monkeypatch.setattr(id1_task, "capture_initial_positions", capture)
    monkeypatch.setattr(id1_task, "preplan_batch", preplan)
    monkeypatch.setattr(id1_task, "main", execute)
    arguments = ["run", "--preview", "--speed-scale", "3", "--smooth"]
    if continuous:
        arguments.append("--continuous")
    for part in parts or ():
        arguments.extend(["--part", str(part)])
    assert entry(arguments) == int(not planner_ready or failed_part is not None)
    assert sequence == ([("check", marker) for marker in checked] + ([("snapshot", None)] if checked else [])
                        + ([("preplan", None)] if checked and continuous and failed_part != "missing" else [])
                        + [("run", marker) for marker in ran])


def test_shared_hik_frame_localizes_two_markers_at_their_respective_heights(tmp_path, monkeypatch):
    import cv2
    import overhead_locator

    dictionary_name = "DICT_4X4_50"
    dictionary = overhead_locator.marker_dictionary(dictionary_name)
    frame = np.full((480, 640, 3), 255, dtype=np.uint8)
    for marker, start in ((21, 100), (22, 350)):
        tag = cv2.aruco.generateImageMarker(dictionary, marker, 150)
        frame[130:280, start:start+150] = tag[..., None]
    transform = np.diag([1., -1., -1., 1.])
    transform[2, 3] = 600.
    calibration = overhead_locator.OverheadCalibration(
        np.array([[800., 0., 320.], [0., 800., 240.], [0., 0., 1.]]), np.zeros(5), (640, 480), transform)
    locators = tuple(overhead_locator.OverheadMarker(calibration, dictionary_name, marker, z)
                     for marker, z in ((21, 199.), (22, 180.), (3, 199.)))
    capture = Mock(return_value=iter([(frame, 50000., 12)]))
    monkeypatch.setattr(overhead_locator, "capture_overhead", capture)
    observations = overhead_locator.locate_many(locators, 0, [50000.], tmp_path)
    capture.assert_called_once_with(0, [50000.])
    assert set(observations) == {21, 22}
    assert observations[22]["frames"][0]["frame_id"] == observations[21]["frames"][0]["frame_id"] == 12
    assert observations[21]["base_z_mm"] == 199.
    assert observations[22]["base_z_mm"] == 180.
    for marker, midpoint in ((21, [174.5, 204.5]), (22, [424.5, 204.5])):
        observed = observations[marker]
        projected = calibration.project([[*observed["xy_mm"], observed["base_z_mm"]]])
        np.testing.assert_allclose(projected[0], midpoint, atol=.5)


@pytest.mark.parametrize('check_result', [21, 24])
def test_batch_checks_every_part_from_the_previous_retreat_before_dispatch(monkeypatch, check_result):
    from arm.config import Target
    from arm.geometry import ArmError
    from arm.offline import replay

    base = offline_config()
    base = base.model_copy(update={
        'grasp': base.grasp.model_copy(update={'symmetric_180': True}),
        'motion': base.motion.model_copy(update={'adaptive_observation': True, 'combine_transfer_motion': True}),
        'placement': base.placement.model_copy(update={'z_offset_mm': 0.}),
    })
    ids = [22, 21, 3]
    configs = [base.model_copy(update={
        'vision': base.vision.model_copy(update={'marker_id': marker, 'marker_selection': 'specified_id'}),
        'task': base.task.model_copy(update={'target': Target(x_mm=330.+idx*65., y_mm=0., yaw_deg=90.)}),
    }) for idx, marker in enumerate(ids)]
    snapshot = {marker: {'xy_mm': [350., 110.+idx*65.], 'base_z_mm': 90., 'yaw_deg': 0.}
                for idx, marker in enumerate(ids)}
    arm, _ = replay(base)
    arm.supervised = True
    checked = []

    def reject_first_route(steps):
        checked.append(steps)
        if len(checked) == 1:
            error = ArmError('CONTROLLER_PREVIEW_REJECTED')
            error.step_index = next(idx for idx, step in enumerate(steps) if step[0] == 'ID 21 lower')
            error.check_result = check_result
            raise error

    monkeypatch.setattr(arm, 'preview_cartesian_chain', reject_first_route)
    start, _ = arm.read_settled_pose()
    report, selections = id1_task.check_batch_routes(arm, start, configs, snapshot, lambda: False, speed_scale=3.)
    assert len(checked) == 2
    assert [part['marker_id'] for part in report['parts']] == ids
    assert [part['route_choice'] for part in report['parts']] == [0, int(check_result == 21), 0]
    assert [part['speed_scale'] for part in report['parts']] == [3., 2. if check_result == 24 else 3., 3.]
    assert selections[21][1] is report['parts'][1]['grasp_flipped']
    if check_result == 24:
        assert selections[21][2] == 2. / 3.
        for (label, before, original, acc), (after_label, after, reduced, after_acc) in zip(*checked, strict=True):
            assert label == after_label
            np.testing.assert_allclose(before, after)
            assert acc == after_acc
            factor = 2. / 3. if label.startswith('ID 21 ') and label != 'ID 21 release_height' else 1.
            assert reduced == pytest.approx(original * factor)
    assert checked[-1][-1][0] == 'ID 03 retreat'
    end_22 = next(pose for label, pose, *_ in checked[-1] if label == 'ID 22 retreat')
    lift_to_21 = next(pose for label, pose, *_ in checked[-1] if label == 'ID 21 observation')
    np.testing.assert_allclose(end_22[:2, 3], lift_to_21[:2, 3])
    assert not arm.sdk.commands


def test_native_batch_preview_never_uses_a_motion_mode(monkeypatch):
    from arm.offline import replay

    arm, _ = replay(offline_config())
    sdk_calls = []
    monkeypatch.setattr(arm.sdk, 'version_number', (2, 8, 2), raising=False)
    monkeypatch.setattr(arm.sdk, 'set_position', lambda *pose, **options: sdk_calls.append(options) or 0)
    start = arm.read_tcp_pose()
    targets = []
    for idx in range(1, 4):
        pose = start.copy()
        pose[2, 3] += idx * .02
        targets.append(('preview', pose, .02, .03))
    arm.preview_cartesian_chain(targets)
    assert [call['only_check_type'] for call in sdk_calls] == [1, 3, 2]
    np.testing.assert_allclose(arm.read_tcp_pose(), start)
    assert not arm.activated
    assert not arm.sdk.commands


def test_batch_previews_the_simulated_observation_and_combined_pregrasp():
    from scipy.spatial.transform import Rotation
    from arm.geometry import transform
    from arm.offline import replay

    base = offline_config()
    cfg = base.model_copy(update={
        'motion': base.motion.model_copy(update={'adaptive_observation': True, 'combine_transfer_motion': True}),
        'vision': base.vision.model_copy(update={'marker_selection': 'specified_id', 'marker_id': 3}),
        'placement': base.placement.model_copy(update={'z_offset_mm': 0.}),
    })
    arm, _ = replay(cfg)
    arm.supervised = True
    arm.preview_cartesian_chain = Mock()
    start = arm.read_tcp_pose()
    goal = transform(Rotation.from_euler('xyz', [180., 0., 18.], degrees=True).as_matrix(),
                     [.36, .12, .4])
    carry = goal.copy()
    carry[2, 3] = cfg.motion.transfer_height_m
    route = {'observation_tcp_m': goal.tolist(), 'lift_tcp_m': carry.tolist(),
             'transfer_tcp_m': carry.tolist(), 'transfer_turn_rad': 0.}
    snapshot = {3: {'xy_mm': [380., 160.], 'base_z_mm': 90., 'yaw_deg': 0.}}
    report, _ = id1_task.check_batch_routes(arm, start, [cfg], snapshot, lambda: False, routes={3: route})
    moves = report['parts'][0]['steps']
    observation = [step['tcp_m'] for step in moves if step['stage'] == 'observation'][-1]
    np.testing.assert_allclose(observation, goal)
    assert not any(step['stage'] == 'pregrasp_rotation' for step in moves)
    arm.preview_cartesian_chain.assert_called_once()
    assert not arm.sdk.commands


@pytest.mark.parametrize('reject_all', [False, True])
def test_batch_checks_first_observation_against_live_tcp_limits(monkeypatch, reject_all):
    from scipy.spatial.transform import Rotation
    from arm.geometry import transform
    from arm.offline import replay
    from arm.xarm import sdk_pose

    base = offline_config()
    cfg = base.model_copy(update={
        'motion': base.motion.model_copy(update={'adaptive_observation': True, 'combine_observation_motion': True}),
        'vision': base.vision.model_copy(update={'marker_selection': 'specified_id', 'marker_id': 3}),
        'placement': base.placement.model_copy(update={'z_offset_mm': 0.}),
    })
    arm, _ = replay(cfg)
    arm.supervised = True
    start = transform(Rotation.from_euler('xyz', [180., 0., 90.], degrees=True).as_matrix(),
                      [.346, -.204, .26128])
    arm.sdk.pose = sdk_pose(start)
    snapshot = {3: {'xy_mm': [132.778, 293.115], 'base_z_mm': 90., 'yaw_deg': 92.}}
    preview = Mock()
    monkeypatch.setattr(arm, 'preview_cartesian_chain', preview)
    monkeypatch.setattr(arm.sdk, 'is_tcp_limit', lambda pose, **_: (
        0, bool(pose[2] >= 390. and (reject_all or np.linalg.norm(pose[:2]) < 245.))))

    if reject_all:
        with pytest.raises(id1_task.ArmError, match='BATCH_NO_VALID_ROUTE.*ID 03 observation.*TCP_LIMIT'):
            id1_task.check_batch_routes(arm, start, [cfg], snapshot, lambda: False)
        preview.assert_not_called()
    else:
        report, _ = id1_task.check_batch_routes(arm, start, [cfg], snapshot, lambda: False)
        assert report['parts'][0]['route_choice'] > 0
        preview.assert_called_once()
    assert not arm.sdk.commands


@pytest.mark.parametrize(
    "state, queued, enabled, faults, responds_to_reset, expected_writes, ready",
    [
        (5, 0, [1]*7, [0, 0], True, [("set_state", 0)], True),
        (5, 0, [1]*7, [0, 0], False, [("set_state", 0)], False),
        (4, 0, [1]*7, [0, 0], True, [], False),
        (3, 0, [1]*7, [0, 0], True, [], False),
        (5, 1, [1]*7, [0, 0], True, [], False),
        (5, 0, [0]+[1]*6, [0, 0], True, [], False),
        (5, 0, [1]*7, [2, 0], True, [], False),
    ],
)
def test_explicit_recovery_applies_only_to_guarded_mode_changed(
    monkeypatch, tmp_path, state, queued, enabled, faults, responds_to_reset, expected_writes, ready
):
    clock = OfflineClock()
    config = offline_config()
    sdk = OfflineSDK(config, np.eye(4), False)
    sdk.state = state
    sdk.motor_enable_states = enabled
    sdk.get_cmdnum = lambda: (0, queued)
    sdk.get_err_warn_code = lambda: (0, faults)
    arm = XArm(sdk, config, clock=clock)
    original_set_state = sdk.set_state

    def update_report():
        arm.report_time = clock()
        arm.report = {"state": sdk.state}

    def pause(seconds):
        clock.advance(seconds)
        update_report()

    def set_state(value):
        status = original_set_state(value)
        sdk.state = 2 if responds_to_reset else 5
        update_report()
        return status

    arm.pause = pause
    sdk.set_state = set_state
    update_report()
    monkeypatch.setattr(XArm, "connect", staticmethod(lambda _: arm))
    monkeypatch.setattr(id1_task, "controller_lock", lambda _: nullcontext())

    assert id1_task.check_controller(config, tmp_path, recover_ready=True) is ready
    assert sdk.commands == expected_writes
    result = json.loads((tmp_path / "controller_status.json").read_text())
    assert result["state"] == (2 if ready else state)
    assert result["set_state_0_sent"] is bool(expected_writes)


def test_run_passes_explicit_recovery_flag(monkeypatch, tmp_path):
    task = Path(id1_task.__file__).resolve().parent / "task-id1.yaml"
    check = Mock(return_value=False)
    monkeypatch.setattr(id1_task, "ROOT", tmp_path)
    monkeypatch.setattr(id1_task, "check_controller", check)
    monkeypatch.setattr(sys, "argv", ["id1_task.py", "run", "--task", str(task), "--recover-ready"])
    assert id1_task.main() == 1
    assert check.call_args.kwargs == {"recover_ready": True}


def test_status_rejects_write_option_before_connecting(monkeypatch):
    check = Mock()
    monkeypatch.setattr(id1_task, "check_controller", check)
    monkeypatch.setattr(sys, "argv", ["id1_task.py", "status", "--recover-ready"])
    with pytest.raises(SystemExit) as error:
        id1_task.main()
    assert error.value.code == 2
    check.assert_not_called()


@pytest.mark.parametrize("previous,terminal,reply,expected", [
    ("canceled", True, "READY", True),
    ("move_not_confirmed", True, "READY", True),
    ("camera_depth_timeout", True, "READY", True),
    ("camera_timeout_untraced", True, "READY", False),
    ("camera_timeout_while_grasping", True, "READY", False),
    ("canceled", True, "", False),
    ("canceled", False, "READY", False),
    ("holding", True, "READY", False),
    ("unknown", True, "READY", False),
])
def test_ready_command_recovers_only_acknowledged_software_stop(
    monkeypatch, tmp_path, previous, terminal, reply, expected
):
    config = offline_config()
    clock = OfflineClock()
    sdk = OfflineSDK(config, np.eye(4), False)
    sdk.state = 4
    sdk.motor_enable_states = [1] * 7
    arm = XArm(sdk, config, clock=clock)
    original_set_state = sdk.set_state

    def update_report():
        arm.report_time = clock()
        arm.report = {"state": sdk.state}

    def pause(seconds):
        clock.advance(seconds)
        update_report()

    def set_state(value):
        status = original_set_state(value)
        sdk.state = 2
        update_report()
        return status

    arm.pause = pause
    sdk.set_state = set_state
    update_report()
    previous_log = tmp_path / "logs/20261205T120001000000Z-run/arm/20261205T120002Z-test"
    if previous != "unknown":
        previous_log.mkdir(parents=True)
        cause = "JOB_CANCELED"
        if previous == "move_not_confirmed":
            cause = "MOTION_UNAUTHORIZED"
        elif previous.startswith("camera_"):
            cause = "CAMERA_TIMEOUT"
        (previous_log / "result.json").write_text(json.dumps({
            "mode": "hardware", "error_code": cause,
            "stop_confirmed": True, "object_gripped": previous == "holding",
        }))
        (previous_log / "config.json").write_text(json.dumps({"robot": {"ip": "192.0.2.10"}}))
        if previous in {"camera_depth_timeout", "camera_timeout_while_grasping"}:
            events = [{"stage": "depth_measurement", "event": "retry", "error_code": "CAMERA_TIMEOUT"}]
            if previous == "camera_timeout_while_grasping":
                events.append({"stage": "grasp_approach", "event": "started"})
            (previous_log / "events.jsonl").write_text("\n".join(map(json.dumps, events)) + "\n")
    camera = Mock()
    engine = Mock()
    monkeypatch.setattr(XArm, "connect", staticmethod(lambda _: arm))
    monkeypatch.setattr(id1_task, "controller_lock", lambda _: nullcontext())
    monkeypatch.setattr(id1_task, "ROOT", tmp_path)
    monkeypatch.setattr(id1_task, "locate", camera)
    monkeypatch.setattr("arm.cli.main", engine)
    monkeypatch.setattr(sys, "argv", ["id1_task.py", "ready"])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: terminal)
    monkeypatch.setattr("builtins.input", lambda _: reply)

    assert id1_task.main() == (0 if expected else 1)
    assert sdk.commands == ([("set_state", 0)] if expected else [])
    camera.assert_not_called()
    engine.assert_not_called()


def test_ready_command_does_not_write_when_already_ready(monkeypatch, tmp_path):
    config = offline_config()
    clock = OfflineClock()
    sdk = OfflineSDK(config, np.eye(4), False)
    arm = XArm(sdk, config, clock=clock, pause=clock.advance)
    monkeypatch.setattr(XArm, "connect", staticmethod(lambda _: arm))
    monkeypatch.setattr(id1_task, "controller_lock", lambda _: nullcontext())
    monkeypatch.setattr(id1_task, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["id1_task.py", "ready"])
    terminal_prompt = Mock(side_effect=AssertionError)
    monkeypatch.setattr("builtins.input", terminal_prompt)

    assert id1_task.main() == 0
    assert not sdk.commands
    terminal_prompt.assert_not_called()


def test_measured_batch_checks_first_leg_live_then_previews_cross_table(monkeypatch):
    from arm.offline import replay
    from arm.geometry import transform
    from arm.xarm import sdk_pose
    from scipy.spatial.transform import Rotation

    base = offline_config()
    profile = base.motion.pregrasp_profiles.conservative.model_copy(update={'split_long_moves': True})
    cfg = base.model_copy(update={
        'motion': base.motion.model_copy(update={
            'adaptive_observation': True, 'combine_observation_motion': True,
            'pregrasp_profile': 'conservative', 'pregrasp_profiles':
                base.motion.pregrasp_profiles.model_copy(update={'conservative': profile})}),
        'vision': base.vision.model_copy(update={'marker_selection': 'specified_id', 'marker_id': 4}),
        'placement': base.placement.model_copy(update={'z_offset_mm': 0.}),
    })
    arm, _ = replay(cfg)
    arm.supervised = True
    arm.chain_canceled = lambda: False
    arm.diagnose_remote_tcp = False
    start = transform(Rotation.from_euler('xyz', [180., 0., -96.1], degrees=True).as_matrix(),
                      [.295, -.467, .254])
    arm.sdk.pose = sdk_pose(start)
    obs = {4: {'xy_mm': [208.23, 314.07], 'base_z_mm': 199., 'yaw_deg': 67.77}}
    preview = Mock(return_value=[])
    monkeypatch.setattr(arm, 'preview_cartesian_chain', preview)
    monkeypatch.setattr(arm.sdk, 'is_tcp_limit', lambda pose, **_: (0, bool(pose[1] > 0)))
    report, _ = id1_task.check_batch_routes(arm, start, [cfg], obs, lambda: False)
    assert report['parts'][0]['route_choice'] == 0
    assert any(label == 'ID 04 observation' and pose[1, 3] > 0
               for label, pose, *_ in preview.call_args.args[0])
    preview.reset_mock()
    monkeypatch.setattr(arm.sdk, 'is_tcp_limit', lambda pose, **_: (0, True))
    with pytest.raises(id1_task.ArmError, match='BATCH_NO_VALID_ROUTE'):
        id1_task.check_batch_routes(arm, start, [cfg], obs, lambda: False)
    preview.assert_not_called()
    assert not arm.sdk.commands
