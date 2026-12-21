import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_default_templates_do_not_enable_motion():
    from arm.config import load_config
    cfg = load_config(ROOT / "config/task.yaml", ROOT / "config/hardware.yaml")
    assert not cfg.safety.arm_motion_enabled
    assert not cfg.safety.gripper_motion_enabled
    assert cfg.motion.workspace_min_m is None
    assert cfg.calibration.normalized_matrix() is None


def test_real_permissions_checked_before_opening_hardware(monkeypatch, tmp_path):
    from arm import cli
    monkeypatch.setattr(cli.XArm, "connect", lambda *a, **k: pytest.fail("opened hardware"))
    assert cli.main(["pick-place", "--authorize-arm", "--authorize-gripper", "--logs", str(tmp_path)]) == 1
    result = json.loads(next(tmp_path.glob("*/result.json")).read_text())
    assert result["error_code"] == "REAL_MOTION_DISABLED"
    assert not result["placement_confirmed"]


def test_dry_run_reports_mock_and_unverified_placement(monkeypatch, tmp_path):
    from arm import cli
    monkeypatch.setattr(cli.XArm, "connect", lambda *a, **k: pytest.fail("opened hardware"))
    assert cli.main(["self-test", "--logs", str(tmp_path)]) == 0
    result = json.loads(next(tmp_path.glob("*/result.json")).read_text())
    assert result["mode"] == "offline"
    assert result["motion_completed"] and result["grasp_verified"]
    assert not result["placement_confirmed"]
    assert "xy_error_mm" not in result


@pytest.mark.parametrize('state, answer, expected_error', [
    (2, 'NO', 'GRIPPER_FORCE_UNVERIFIED'), (2, 'FORCE 25', None), (4, 'FORCE 25', 'ROBOT_STATE_UNSAFE'),
])
def test_supervised_approach_requires_ready_controller_and_force_confirmation(
        monkeypatch, tmp_path, capsys, state, answer, expected_error):
    from contextlib import nullcontext
    from io import StringIO
    from arm import cli
    from arm.config import offline_config
    from arm.offline import replay

    cfg = offline_config()
    cfg = cfg.model_copy(update={
        'robot': cfg.robot.model_copy(update={'ip': '127.0.0.1'}),
        'calibration': cfg.calibration.model_copy(update={'calibration_source': 'measured'}),
        'motion': cfg.motion.model_copy(update={'approach_test_clearance_mm': 40.}),
        'gripper': cfg.gripper.model_copy(update={'verified_max_force': None, 'tcp_to_pinch_verified': True}),
    })
    arm, camera = replay(cfg)
    arm.sdk.state = state
    camera.start = camera.stop = lambda: None
    monkeypatch.setattr(cli, 'load_config', lambda *args: cfg)
    monkeypatch.setattr(cli, 'controller_lock', lambda *args: nullcontext())
    monkeypatch.setattr(cli.XArm, 'connect', lambda *args, **kwargs: arm)
    monkeypatch.setattr(cli, 'D435', lambda *args, **kwargs: camera)
    monkeypatch.setattr(cli.sys, 'stdin', StringIO(answer + '\n' + '\nMOVE\n' * 10))
    monkeypatch.setattr(cli.select, 'select', lambda readers, *_: (readers, [], []))
    assert cli.main(['approach-test', '--supervised', '--authorize-arm', '--authorize-gripper',
                     '--logs', str(tmp_path)]) == (0 if expected_error is None else 1)
    result = json.loads(next(tmp_path.glob('*/result.json')).read_text())
    if expected_error is None:
        assert result['motion_completed'] and result['clearance_mm'] == 40
        assert arm.sdk.grip == cfg.gripper.open_mm
    else:
        assert result['error_code'] == expected_error
        assert not arm.sdk.commands
        if state == 4:
            assert '请输入 FORCE 25' not in capsys.readouterr().out


@pytest.mark.parametrize('argv', [
    ['pick-place', '--auto-once'],
    ['pick-test', '--supervised', '--auto-once'],
    ['pick-place', '--confirm-grasp-only'],
    ['pick-test', '--supervised', '--confirm-grasp-only'],
    ['pick-place', '--supervised', '--auto-once', '--confirm-grasp-only'],
])
def test_automatic_confirmation_modes_require_supervised_pick_place(argv):
    from arm import cli

    with pytest.raises(SystemExit) as error:
        cli.main(argv)
    assert error.value.code == 2


@pytest.mark.parametrize('missing', ['--authorize-arm', '--authorize-gripper', '--auto-once',
                                    '--planned-short-legs', '--supervised'])
def test_direct_requires_authorized_batch_before_connection(monkeypatch, tmp_path, missing):
    from arm import cli

    monkeypatch.setattr(cli.XArm, 'connect', lambda *a, **kw: pytest.fail('opened hardware'))
    args = ['pick-place', '--supervised', '--authorize-arm', '--authorize-gripper', '--auto-once',
            '--planned-short-legs', '--planned-observation-style=current/direct/0',
            '--planned-observation-yaw=0', '--logs', str(tmp_path)]
    args.remove(missing)
    with pytest.raises(SystemExit) as error:
        cli.main(args, direct=True)
    assert error.value.code == 2 and not list(tmp_path.iterdir())


def _trace_direct_plans(monkeypatch, arm, fault):
    """Count real sampled solves separately from the live path checks in OfflineSDK."""
    from unittest.mock import Mock
    from arm.geometry import ArmError

    arm.sdk.self_collision_params = [int(fault != 'timing_no_collision'), 9, [0.] * 6]
    arm.sdk.collision_sensitivity = 3
    arm.report_time = arm.clock()
    advance = arm.pause

    def advance_with_report(seconds):
        advance(seconds)
        arm.report_time = arm.clock()

    monkeypatch.setattr(arm, 'pause', advance_with_report)
    position = Mock(wraps=arm.sdk.set_position)
    monkeypatch.setattr(arm.sdk, 'set_position', position)
    ik = Mock(wraps=arm.sdk.get_inverse_kinematics)
    fk = Mock(wraps=arm.sdk.get_forward_kinematics)
    monkeypatch.setattr(arm.sdk, 'get_inverse_kinematics', ik)
    monkeypatch.setattr(arm.sdk, 'get_forward_kinematics', fk)
    solve = arm._continuous_chain
    plans = []
    failed_at = []

    def sampled_chain(start, joints, steps, *, live, **options):
        if live:
            return solve(start, joints, steps, live=True)
        if arm.carrying and steps[0][0] == 'lift' and fault == 'timing_held_ik':
            failed_at.append(position.call_count)
            raise ArmError('IK_FK_MISMATCH')
        before_ik, before_fk = ik.call_count, fk.call_count
        rows = solve(start, joints, steps, live=False, **options)
        plans.append((arm.carrying, steps, rows, ik.call_count - before_ik, fk.call_count - before_fk))
        return rows

    monkeypatch.setattr(arm, '_continuous_chain', sampled_chain)
    return position, plans, failed_at


@pytest.mark.parametrize(('mode', 'fault'), [
    ('auto_once', None),
    ('auto_once', 'hold'),
    ('auto_once', 'lift'),
    ('auto_once', 'path'),
    ('auto_once', 'cancel'),
    ('auto_once', 'camera_startup_retry'),
    ('auto_once', 'camera_startup_failed'),
    ('auto_once', 'refined_speed_limit'),
    ('auto_once', 'refined_capped'),
    ('auto_once', 'refined_entry'),
    ('auto_once', 'refined_persistent_speed_limit'),
    ('auto_once', 'refined_kinematic_limit'),
    ('auto_once', 'timing_slow_twice'),
    ('auto_once', 'timing_recovers'),
    ('auto_once', 'timing_255'),
    ('auto_once', 'timing_held_255'),
    ('auto_once', 'timing_short'),
    ('auto_once', 'timing_line_error'),
    ('direct', 'timing_short'),
    ('direct', 'timing_line_error'),
    ('direct', 'timing_held_ik'),
    ('direct', 'timing_no_collision'),
    ('step_by_step', None),
    ('grasp_only', None),
    ('grasp_only', 'preview'),
    ('grasp_only', 'clearance_transit'),
    ('grasp_only', 'refined_speed_limit'),
    ('grasp_only', 'refined_persistent_speed_limit'),
    ('grasp_only', 'refined_kinematic_limit'),
    ('grasp_only', 'declined'),
    ('grasp_only', 'blank_input'),
    ('grasp_only', 'eof'),
    ('grasp_only', 'pose_changed'),
    ('grasp_only', 'hold'),
    ('grasp_only', 'lift'),
])
def test_pick_place_confirmation_modes_use_real_checks(monkeypatch, tmp_path, request, mode, fault):
    from contextlib import nullcontext
    from io import StringIO
    import os
    from types import SimpleNamespace
    from unittest.mock import Mock

    import numpy as np

    from arm import cli
    from arm.config import offline_config
    from arm.geometry import ArmError, marker_pose
    from arm.offline import replay

    cfg = offline_config()
    cfg = cfg.model_copy(update={
        'robot': cfg.robot.model_copy(update={'ip': '127.0.0.1'}),
        'calibration': cfg.calibration.model_copy(update={'calibration_source': 'measured'}),
        'placement': cfg.placement.model_copy(update={'z_offset_mm': 0.}),
        'gripper': cfg.gripper.model_copy(update={'tcp_to_pinch_verified': True}),
        'grasp': cfg.grasp.model_copy(update={'symmetric_180': True, 'closing_axis_tcp': (0., 1., 0.)}),
    })
    if fault == 'clearance_transit':
        cfg = cfg.model_copy(update={'motion': cfg.motion.model_copy(update={'clearance_transit_mm_s': 40.})})
    direct = mode == 'direct'
    timing = (fault or '').startswith('timing_')
    refined = timing or fault in ('refined_speed_limit', 'refined_persistent_speed_limit', 'refined_kinematic_limit', 'refined_capped', 'refined_entry')
    if refined:
        profiles = cfg.motion.pregrasp_profiles
        if fault in ('refined_capped', 'refined_entry'):
            profiles = profiles.model_copy(update={
                'conservative': profiles.conservative.model_copy(update={
                    'grasp_clearance_mm_s': 60. if fault == 'refined_entry' else 40., 'split_long_moves': True})})
        cfg = cfg.model_copy(update={
            'motion': cfg.motion.model_copy(update={
                'pregrasp_profiles': profiles,
                'clearance_transit_mm_s': 60., 'speed_mm_s': 60., 'combine_transfer_motion': True,
            }),
            'vision': cfg.vision.model_copy(update={'marker_selection': 'specified_id', 'marker_id': 22}),
        })
        if direct or fault in ('timing_short', 'timing_line_error'):
            cfg = cfg.model_copy(update={'motion': cfg.motion.model_copy(update={'pregrasp_clearance_mm': 40.})})
        if direct:
            cfg = cfg.model_copy(update={'motion': cfg.motion.model_copy(update={'adaptive_observation': True})})
    arm, camera = replay(cfg, object_pose=marker_pose([.31, .195, .06], np.deg2rad(32.3)))
    checked_descent_speeds = []
    if refined:
        capture = camera.capture
        pending = iter((False, True))

        def capture_with_stale_first_observation(timeout):
            if next(pending, False):
                raise ArmError('STALE_FRAME')
            return capture(timeout)

        monkeypatch.setattr(camera, 'capture', capture_with_stale_first_observation)
        # OfflineSDK normally models J7 only. Give the refined-route tests
        # a reversible pose mapping for the sampled IK/FK consistency check.
        def inverse(pose, ref_angles=None, **kwargs):
            return 0, [*(np.asarray(pose[:3]) / 10000.), *(np.asarray(pose[3:]) / 100.), arm.sdk.j7]

        wrist_fk = arm.sdk.get_forward_kinematics

        def forward(q, **kwargs):
            if not any(q[:6]):
                return wrist_fk(q, **kwargs)
            return 0, [*(np.asarray(q[:3]) * 10000.), *(np.asarray(q[3:6]) * 100.)]

        monkeypatch.setattr(arm.sdk, 'get_inverse_kinematics', inverse)
        monkeypatch.setattr(arm.sdk, 'get_forward_kinematics', forward)
        sdk_position = arm.sdk.set_position
        loaded_points = []
        monkeypatch.setattr(arm.sdk, 'version_number', (2, 8, 2), raising=False)
        monkeypatch.setattr(arm.sdk, 'only_check_result', 0, raising=False)

        def set_position(*pose, only_check_type=0, **options):
            if not only_check_type:
                if fault == 'timing_line_error' and arm.carrying:
                    if options['radius'] == 0. or loaded_points:
                        loaded_points.append(pose)
                    if len(loaded_points) == 2:
                        return 1
                return sdk_position(*pose, **options)
            if not timing and only_check_type == 1 and pose[2] < arm.sdk.pose[2] - 50.:
                speed = options['speed']
                checked_descent_speeds.append(speed)
                if fault not in ('refined_speed_limit', 'refined_capped', 'refined_entry') or speed > 40.:
                    arm.sdk.only_check_result = 21 if fault == 'refined_kinematic_limit' else 24
                    return 1
            arm.sdk.only_check_result = 0
            return 0

        monkeypatch.setattr(arm.sdk, 'set_position', set_position)
    if direct:
        position, plans, failed_at = _trace_direct_plans(monkeypatch, arm, fault)
    elif timing:
        # ID01 2026-12-15. Feed elapsed times to the real preview code via
        # the replay clock. A transfer error before or after closing is fatal.
        durations = dict(grasp_clearance=.5616, grasp_approach=2.4518, trial_lift=3.8086,
                         lift=6.6257, transfer=7.7246, lower=6.9394, release_height=5.2276, retreat=2.3292)
        previews = []
        original_preview = arm._preview_segment

        def timed_preview(label, pose, speed, acc, mode, before, joints, **options):
            if label in durations:
                if mode == 1:
                    previews.append([])
                previews[-1].append((label, pose.tolist(), speed, acc, mode))
                if label == 'transfer' and ((arm.carrying and fault == 'timing_held_255')
                                           or (not arm.carrying and fault == 'timing_255')):
                    arm.pause(8.0021)
                    arm.sdk.only_check_result = 255
                    err = ArmError('SDK_ERROR', 'set_position returned 1')
                    err.vendor_method, err.vendor_code = 'set_position', 1
                    raise err
                if label == 'release_height' and fault in ('timing_short', 'timing_slow_twice'):
                    # Both check-only requests succeeded in 20261215T115521Z.
                    arm.pause(6.3602 if arm.carrying else 6.5972)
                elif fault in ('timing_recovers', 'timing_held_255', 'timing_line_error') and not arm.carrying:
                    arm.pause(durations[label])
                else:
                    arm.pause(.4)
            return original_preview(label, pose, speed, acc, mode, before, joints, **options)

        monkeypatch.setattr(arm, '_preview_segment', timed_preview)
    camera_events = []
    camera.start = lambda: camera_events.append('start')
    camera.stop = lambda: camera_events.append('stop')
    if fault in ('camera_startup_retry', 'camera_startup_failed'):
        capture = camera.capture

        def rgbd_capture(timeout):
            if camera_events.count('start') == 1 or fault == 'camera_startup_failed':
                assert not arm.sdk.commands, 'The arm was enabled before detecting the missing depth stream'
                raise ArmError('CAMERA_TIMEOUT')
            return capture(timeout)

        camera.capture = rgbd_capture
    canceled = False
    monkeypatch.setattr(cli, 'load_config', lambda *args: cfg)
    monkeypatch.setattr(cli, 'controller_lock', lambda *args: nullcontext())
    monkeypatch.setattr(cli, 'cancellation_signal', lambda: nullcontext(lambda: canceled))
    monkeypatch.setattr(cli.XArm, 'connect', lambda *args, **kwargs: arm)
    monkeypatch.setattr(cli, 'D435', lambda *args, **kwargs: camera)

    if mode == 'step_by_step':
        monkeypatch.setattr(cli.sys, 'stdin', StringIO('MOVE\n' * 6 + 'CONFIRM LIFTED\n' + 'MOVE\n' * 12))
        monkeypatch.setattr(cli.select, 'select', lambda readers, *_: (readers, [], []))
    elif mode == 'grasp_only':
        response = {'declined': b'MOVE\nGRASP\n', 'blank_input': b' \r\nGRASP\r\n',
                    'eof': b'GRASP'}.get(fault, b'GRASP\n')
        read_fd, write_fd = os.pipe()
        with os.fdopen(write_fd, 'wb') as writer:
            writer.write(response)
        stdin = os.fdopen(read_fd, 'r')
        request.addfinalizer(stdin.close)
        monkeypatch.setattr(cli.sys, 'stdin', stdin)
        if fault == 'pose_changed':
            select_input = cli.select.select

            def change_pose_then_select(*args):
                monkeypatch.setattr(cli.select, 'select', select_input)
                arm.sdk.pose[0] += 5.
                return select_input(*args)

            monkeypatch.setattr(cli.select, 'select', change_pose_then_select)
    else:
        monkeypatch.setattr(cli.sys, 'stdin', SimpleNamespace(readline=lambda: pytest.fail('read stdin')))
        monkeypatch.setattr(cli.select, 'select', lambda *args: pytest.fail('waited for stdin'))

    original_move = arm.move_pose
    monkeypatch.setattr(arm.sdk, 'set_rs485_data', lambda *args, **kwargs: (
        0, [8, 3, 8, 0, 2, 0, 0, 0, 100, 0, 0 if fault == 'hold' else 100]), raising=False)

    def move(goal, *args, **kwargs):
        nonlocal canceled
        start = arm.read_tcp_pose()
        if arm.sdk.tcp_from_marker is not None and np.isclose(goal[2, 3] - start[2, 3], .03):
            if fault == 'lift':
                return start, arm.clock()
            if fault == 'cancel':
                canceled = True
        return original_move(goal, *args, **kwargs)

    monkeypatch.setattr(arm, 'move_pose', move)
    if fault == 'path':
        original_place_path = cli.PickPlace._place_path

        def reject_path(*args, **kwargs):
            if arm.sdk.tcp_from_marker is not None:
                raise ArmError('TCP_LIMIT')
            return original_place_path(*args, **kwargs)

        monkeypatch.setattr(cli.PickPlace, '_place_path', reject_path)

    args = ['pick-place', '--supervised', '--authorize-arm', '--authorize-gripper', '--logs', str(tmp_path)]
    if mode in ('auto_once', 'direct'):
        args.append('--auto-once')
    elif mode == 'grasp_only':
        args.append('--confirm-grasp-only')
    if refined:
        args.append('--planned-observation-yaw=0')
    if direct:
        args.extend(['--planned-observation-style=current/direct/0', '--planned-short-legs'])
    elif fault in ('timing_short', 'timing_line_error'):
        args.extend(['--planned-observation-style=fixed', '--planned-short-legs'])
    if fault == 'preview':
        monkeypatch.setattr(camera, 'preview_rgb', lambda: None, raising=False)
        publisher = Mock(return_value=nullcontext())
        monkeypatch.setattr('arm.preview.publish', publisher)
        args.extend(['--preview-dir', str(tmp_path / 'preview')])
    succeeds = fault in (None, 'camera_startup_retry', 'preview', 'clearance_transit', 'blank_input',
                         'refined_speed_limit', 'refined_capped', 'refined_entry', 'timing_recovers',
                         'timing_slow_twice', 'timing_short')
    code = cli.main(args, direct=True) if direct else cli.main(args)
    assert code == (0 if succeeds else 1)
    if fault == 'preview':
        publisher.assert_called_once()
        assert publisher.call_args.args[:2] == (tmp_path / 'preview', 'd435')
        assert publisher.call_args.kwargs == {'rgb': True}
    result_file = next(tmp_path.glob('*/result.json'))
    result = json.loads(result_file.read_text())
    events = [json.loads(line) for line in result_file.with_name('events.jsonl').read_text().splitlines()]
    assert result['motion_completed'] == succeeds
    if fault == 'clearance_transit':
        ended = {row['stage']: row for row in events if row.get('event') == 'ended'}
        assert ended['grasp_clearance']['speed_m_s'] == pytest.approx(.04)
        assert ended['lower']['speed_m_s'] == pytest.approx(.04)
        assert ended['grasp_approach']['speed_m_s'] == pytest.approx(.005)
        assert ended['release_height']['speed_m_s'] == pytest.approx(.004)
        distance = ended['grasp_clearance']['actual_tcp_m'][2][3] - ended['grasp_approach']['actual_tcp_m'][2][3]
        assert distance == pytest.approx(cfg.motion.pregrasp_clearance_m)
    if direct:
        assert all('only_check_type' not in call.kwargs for call in position.call_args_list)
        if fault == 'timing_no_collision':
            assert result['error_code'] == 'SELF_COLLISION_CHECK_UNAVAILABLE'
            assert not arm.sdk.commands and not position.called
            return
        assert result['direct'] is True
        assert not any(e['event'].startswith('controller_preview_') for e in events)
        planned = [e for e in events if e['event'] == 'direct_path_planned']
        assert planned and all(e['controller_steps'] == 0 for e in planned)
        assert [(e['first_segment'], e['kinematic_steps'], e['carrying']) for e in planned] == [
            (steps[0][0], len(steps), carrying) for carrying, steps, *_ in plans]
        for _, steps, rows, ik_count, fk_count in plans:
            assert [r['stage'] for r in rows] == [s[0] for s in steps]
            assert all(r['samples'] > 0 for r in rows)
            assert ik_count == fk_count == sum(r['samples'] for r in rows)
        if fault == 'timing_held_ik':
            assert result['error_code'] == 'IK_FK_MISMATCH'
            assert result['object_gripped'] and result['lift_completed'] and result['stop_confirmed']
            assert failed_at == [position.call_count]
            assert arm.sdk.commands[-1] == ('set_state', 4)
            assert not any(e['event'] == 'started' and e['stage'] in ('lift', 'transfer', 'release')
                           for e in events)
            assert not any(e['first_segment'] == 'lift' for e in planned)
        else:
            assert [e['first_segment'] for e in planned][-2:] == ['grasp_clearance', 'lift']
            assert [carrying for carrying, *_ in plans[-2:]] == [False, True]
            placement, = [e for e in events if e['stage'] == 'plan_placement' and e['event'] == 'ended']
            assert len(placement['raised_joints_rad']) == 7
            np.testing.assert_allclose(planned[-1]['measured_start_joints_rad'], placement['raised_joints_rad'])
            previews = [steps for _, steps, *_ in plans[-2:]]
            # This synthetic fixture has a 490 mm transfer height and four lift legs.
            tail = ['lift'] * 4 + ['transfer'] * 2 + ['lower'] * 2 + ['release_height', 'retreat']
            pickup = ['grasp_clearance'] * 2 + ['grasp_approach', 'trial_lift']
            assert [s[0] for s in previews[0]] == pickup + tail
            assert [s[0] for s in previews[1]] == tail
    elif timing:
        slow = [e for e in events if e.get('event') == 'controller_preview_slow']
        if fault == 'timing_255':
            assert not slow
        else:
            expected = (('release_height', 6.5972) if fault in ('timing_slow_twice', 'timing_short')
                        else ('transfer', 7.7246))
            assert [(e['segment'], e['check_seconds']) for e in slow] == [expected]
            # A single successful empty check, then one fresh check after a verified trial lift.
            assert [chain[0][0] for chain in previews] == ['grasp_clearance', 'lift']
    if fault == 'timing_line_error':
        # A failed second write must stop the queued lift with the claw held.
        assert result['error_code'] == 'SDK_ERROR' and result['stop_confirmed']
        assert result['object_gripped'] and '可能仍在夹持' in result['operator_warning']
        assert len(loaded_points) == 2 and arm.sdk.commands[-1] == ('set_state', 4)
        assert not any(e['stage'] in ('transfer', 'release') and e['event'] == 'started' for e in events)
    elif fault == 'timing_short':
        assert result['short_legs'] and result['continuous_paths'] and len(previews) == 2
        for stage in ('grasp_clearance', 'lift', 'transfer', 'lower'):
            actual = [r for r in events if r['stage'] == stage and r['event'] == 'ended']
            checked = [s for s in previews[int(stage != 'grasp_clearance')] if s[0] == stage]
            assert len(checked) >= 2 and len(actual) == 1
            move_event = actual[0]
            sent = [*move_event['through_tcp_m'], move_event['target_tcp_m']]
            np.testing.assert_allclose(sent, [s[1] for s in checked])
            for step in checked:
                assert (move_event['speed_m_s'], move_event['acceleration_m_s2']) == step[2:4]
    elif fault == 'timing_held_ik':
        assert '可能仍在夹持' in result['operator_warning']
    elif timing:
        started = [e['stage'] for e in events if e.get('event') == 'started']
        if fault in ('timing_255', 'timing_held_255'):
            assert result['preview_failure']['check_result'] == 255
            assert result['preview_failure']['check_seconds'] == 8.0021
        if fault == 'timing_255':
            assert not result['object_gripped']
            assert not set(started).intersection({'grasp_clearance', 'grasp_approach', 'close', 'trial_lift'})
            assert len(previews) == 1
            assert '8.002 秒后返回 255' in result['operator_warning']
            assert '实测 TCP Z' in result['operator_warning'] and '预检目标' in result['operator_warning']
        elif fault == 'timing_held_255':
            assert len(previews) == 2
            assert result['object_gripped'] and result['lift_completed'] and not result['object_lifted']
            assert '可能仍在夹持' in result['operator_warning']
            report = result['preview_failure']
            assert report['measured_chain_start_xyz_mm'] == pytest.approx(arm.sdk.pose[:3], abs=.001)
            assert report['measured_chain_start_xyz_mm'][2] != report['xyz_mm'][2]
            assert '预检目标' in result['operator_warning']
            assert not set(started).intersection({'lift', 'transfer', 'release'})
        else:
            assert all(started.count(s) == 1 for s in ('close', 'lift', 'transfer', 'lower', 'release'))
    elif refined:
        expected = {'refined_speed_limit': [60., 40.], 'refined_persistent_speed_limit': [60., 40., 20.],
                    'refined_kinematic_limit': [60.], 'refined_capped': [40.], 'refined_entry': [60., 40.]}
        assert checked_descent_speeds == pytest.approx(expected[fault])
        if succeeds:
            ended = {row['stage']: row for row in events if row.get('event') == 'ended'}
            if fault == 'refined_entry':
                legs = [row for row in events if row.get('stage') == 'grasp_clearance' and row.get('event') == 'ended']
                assert [row['speed_m_s'] for row in legs] == pytest.approx([.04, .06])
            else:
                assert ended['grasp_clearance']['speed_m_s'] == pytest.approx(.04)
            assert ended['lower']['speed_m_s'] == pytest.approx(.06)
            assert ended['release_height']['speed_m_s'] == pytest.approx(.004)
            if fault == 'refined_capped':
                for name in ('grasp_clearance', 'lift'):
                    legs = [row for row in events if row.get('stage') == name and row.get('event') == 'ended']
                    assert len(legs) == (2 if name == 'grasp_clearance' else 14)
                    assert all(leg['speed_m_s'] == legs[0]['speed_m_s'] for leg in legs)
                    z = [leg['actual_tcp_m'][2][3] for leg in legs]
                    assert all((a < b) == (name == 'lift') for a, b in zip(z, z[1:]))
                    assert max(abs(a - b) for a, b in zip(z, z[1:])) <= 4. * legs[0]['speed_m_s']
            assert any(row.get('stage') == 'depth_measurement' and row.get('event') == 'sample' for row in events)
            assert not any(row.get('stage') == 'align_rgb' for row in events)
        else:
            assert result['error_code'] == 'CONTROLLER_PREVIEW_REJECTED'
            assert not result['object_gripped']
            assert not any(row.get('stage') in {'grasp_clearance', 'close'} and row.get('event') == 'started'
                           for row in events)
    if mode == 'grasp_only':
        confirmations = [row for row in events if row.get('event') == 'grasp_confirmation']
        assert len(confirmations) == int(not refined or succeeds)
        if confirmations:
            assert confirmations[0]['stage'] == 'grasp_approach'
            assert confirmations[0]['approved'] is (fault not in ('declined', 'eof'))
            assert confirmations[0]['input_status'] == {'declined': 'unexpected_input', 'eof': 'input_closed'}.get(fault, 'approved')
        assert result['confirmation_mode'] == 'grasp_only'
        if fault in ('declined', 'eof', 'pose_changed'):
            assert result['error_code'] == ('START_POSE_CHANGED' if fault == 'pose_changed' else 'MOTION_UNAUTHORIZED')
            assert not any(row.get('stage') == 'close' for row in events)
            assert arm.sdk.pose[2] == pytest.approx(400.)
    if mode in ('auto_once', 'direct'):
        assert result['operator_confirmation_skipped']
    if mode != 'step_by_step':
        assert result['verification_method'] == 'g2_hold_after_trial_lift'
        assert result['object_lifted'] is False
    if fault in ('camera_startup_retry', 'camera_startup_failed'):
        assert camera_events == ['start', 'stop', 'start', 'stop']
        assert any(row.get('stage') == 'camera_startup' and row.get('event') == 'retry' for row in events)
    if fault == 'camera_startup_failed':
        assert result['error_code'] == 'CAMERA_TIMEOUT'
        assert not arm.sdk.commands
        assert not result.get('stop_confirmed', False)
    elif succeeds:
        assert sum(row.get('stage') == 'close' and row.get('event') == 'started' for row in events) == 1
        assert sum(row.get('stage') == 'release' and row.get('event') == 'started' for row in events) == 1
    else:
        assert result['stop_confirmed']
        # A successful check-only transfer can precede an abort. No physical
        # transfer or release phase may have started.
        assert not any(row.get('stage') in {'transfer', 'release'} and row.get('event') != 'controller_preview_checked'
                       for row in events)
