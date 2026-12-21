"""Replay slow check-only replies on a planning connection with no write authority."""
from contextlib import nullcontext
import json
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import id1_task
from arm.config import offline_config
from arm.geometry import ArmError, rotation_error
from arm.offline import replay
from arm.pick_place import PickPlace


@pytest.fixture
def planning(monkeypatch):
    base = offline_config()
    cfg = base.model_copy(update={
        'vision': base.vision.model_copy(update={'marker_id': 1}),
        'motion': base.motion.model_copy(update={
            'adaptive_observation': True, 'combine_observation_motion': True,
            'combine_transfer_motion': True, 'clearance_transit_mm_s': 20.}),
        'placement': base.placement.model_copy(update={'z_offset_mm': 0.})})
    arm, _ = replay(cfg)
    arm.supervised, arm.diagnose_remote_tcp = True, False
    arm.authorize = arm.gripper_authorize = None
    arm.chain_canceled = lambda: False
    arm.sdk.version_number = (2, 8, 2)
    start = arm.read_tcp_pose()
    view = start.copy()
    view[:2, 3] += [.086, -.103]
    view[:3, :3] = start[:3, :3] @ Rotation.from_euler('z', 109., degrees=True).as_matrix()
    calls = []
    def options(flow, current, xy):
        yield flow._path_to(current, view, .4, rotate_during_translation=True), 'current/direct/1'
    monkeypatch.setattr(PickPlace, '_observation_options', options)
    monkeypatch.setattr(id1_task, 'ranked_orders', lambda *a, **kw: [(1815., (1,))])
    arm.check_path = Mock()
    def ik(origin, seed, steps, *, live):
        assert not live
        calls.append(steps)
        return [dict(stage=name, peak_joint_step_rad=.01) for name, *_ in steps]
    arm._continuous_chain = ik
    arm.sdk.set_position = Mock(return_value=0)
    obs = {1: dict(xy_mm=[310., 200.], base_z_mm=60., yaw_deg=4.)}
    args = (arm, start, [cfg], obs, arm.chain_canceled, 2., {}, obs)
    yield args, calls
    assert not arm.sdk.commands and not arm.activated and not arm.gripper_activated
    assert all(c.kwargs['only_check_type'] in (1, 2, 3) for c in arm.sdk.set_position.call_args_list)


@pytest.mark.parametrize('case', ['success', 'failure', 'writable', 'existing_profiler'])
def test_preview_sdk_timing_only_samples_read_only_requests(planning, case):
    import sys
    args, _ = planning
    arm, start = args[:2]
    events = []
    arm.emit = events.append
    if case == 'writable':
        arm.authorize = lambda: None

    def wait_until_not_pause():
        pass

    def recv_modbus_response():
        return int(case == 'failure')

    def request(*args, **kwargs):
        wait_until_not_pause()
        return recv_modbus_response()

    arm.sdk.set_position.side_effect = request
    original = sys.getprofile()
    profiler = (lambda *a: None) if case == 'existing_profiler' else original
    try:
        sys.setprofile(profiler)
        steps = [('observation', start, .02, .03)]
        if case == 'failure':
            arm.sdk.only_check_result = 255
            with pytest.raises(ArmError, match='check_result=255'):
                arm.preview_cartesian_chain(steps)
        else:
            arm.preview_cartesian_chain(steps)
        assert sys.getprofile() is profiler
    finally:
        sys.setprofile(original)
    arm.sdk.set_position.assert_called_once()
    row, = [e for e in events if e['event'] in ('controller_preview_checked', 'controller_preview_failed')]
    if case in ('writable', 'existing_profiler') or original is not None:
        assert 'sdk_timing' not in row
    else:
        assert row['sdk_timing']['recv_modbus_response']['calls'] == 1
        assert row['sdk_timing']['wait_until_not_pause']['seconds'] >= 0.


@pytest.mark.parametrize('cause', ['fast', 'slow', 'late_255', 'twice', 'vendor', 'early_255',
                                   'drift', 'fault', 'gripped', 'closed', 'authorized', 'queued', 'cancel'])
def test_restart_from_measured_seed_only_for_unloaded_preplan(planning, cause):
    args, calls = planning
    arm, start = args[:2]
    if cause == 'authorized':
        arm.authorize = lambda: None
    def reply(*args, **kwargs):
        if cause == 'fast' or (len(calls) == 2 and cause != 'twice'):
            return 0
        if cause == 'slow':
            arm.pause(4.1551)
            return 0
        if cause == 'drift':
            arm.sdk.j7 += .01
        if cause == 'fault':
            arm.sdk.state = 4
        if cause == 'gripped':
            arm.sdk.get_gripper_status = lambda: (0, 2)
        if cause == 'closed':
            arm.sdk.grip = 0
        if cause == 'queued':
            arm.sdk.get_cmdnum = lambda: (0, 1)
        if cause == 'cancel':
            arm.chain_canceled = lambda: True
        arm.pause(.2 if cause == 'early_255' else 8.002)
        arm.sdk.only_check_result = 255
        return 3 if cause == 'vendor' else 1
    arm.sdk.set_position.side_effect = reply
    if cause not in ('fast', 'slow', 'late_255'):
        with pytest.raises(ArmError):
            id1_task.plan_m02_orders(*args)
        assert len(calls) == (2 if cause == 'twice' else 1)
        return
    report, selected = id1_task.plan_m02_orders(*args)
    assert report['status'] == 'checked'
    if cause == 'fast':
        assert len(calls) == 1 and len(selected[1]) == 4
        return
    assert len(calls) == 2 and selected[1][4] is True
    assert report['short_legs'] and report['replan_reason']
    modes = [c.kwargs['only_check_type'] for c in arm.sdk.set_position.call_args_list]
    assert modes == [1, 1] + [3] * (len(calls[1]) - 2) + [2]
    assert calls[1][-1][0] == 'park'
    assert not np.allclose(calls[0][0][1], calls[1][0][1])
    previous = start
    for label, point, speed, acc in calls[1]:
        assert np.degrees(rotation_error(previous, point)) <= 55.001
        previous = point
    np.testing.assert_allclose(calls[0][0][1], calls[1][1][1])
    assert calls[0][0][2:] == calls[1][1][2:]


@pytest.mark.parametrize('angle', [109., 15.])
def test_step_13_virtual_failure_does_not_repeat_unchanged_prefix(planning, monkeypatch, angle):
    args, calls = planning
    arm = args[0]
    def options(flow, current, xy):
        # Preserve 13 short legs before the reported virtual turn.
        path = [current]
        for _ in range(13):
            point = path[-1].copy()
            point[2, 3] += .005
            path.append(point)
        goal = point.copy()
        goal[:2, 3] += [.086, -.103]
        goal[:3, :3] = point[:3, :3] @ Rotation.from_euler('z', angle, degrees=True).as_matrix()
        yield path + flow._path_to(point, goal, .4, rotate_during_translation=True)[1:], 'current/direct/1'
    monkeypatch.setattr(PickPlace, '_observation_options', options)
    modes = []
    def reply(*pose, **kw):
        modes.append(kw['only_check_type'])
        if len(modes) == 14:
            arm.pause(8.002)
            arm.sdk.only_check_result = 255
            return 1
        return 0
    arm.sdk.set_position.side_effect = reply
    if angle == 15.:
        with pytest.raises(ArmError, match='BATCH_PREVIEW_UNCHANGED'):
            id1_task.plan_m02_orders(*args)
        assert modes == [1] + [3] * 13
    else:
        report, _ = id1_task.plan_m02_orders(*args)
        assert modes[:15] == [1] + [3] * 13 + [1]
        assert len(report['segments']) == len(calls[1]) and modes[-1] == 2
        np.testing.assert_allclose(calls[0][13][1], calls[1][14][1])
        assert not np.allclose(calls[0][13][1], calls[1][13][1])


def test_replanned_chain_cannot_return_a_partial_success(planning):
    args, calls = planning
    arm = args[0]
    actual = arm.preview_cartesian_chain
    def incomplete(steps, **options):
        if options.get('slow_after_s'):
            raise ArmError('BATCH_PREVIEW_SLOW')
        return actual(steps, **options)[:-1]
    arm.preview_cartesian_chain = incomplete
    with pytest.raises(ArmError, match='CONTROLLER_PREVIEW_INCOMPLETE'):
        id1_task.plan_m02_orders(*args)


@pytest.mark.parametrize('fault', ['fast', 'slow', 'late_ik', 'drift', 'write_enabled', 'incomplete',
                                   'wrong_stage', 'cancel'])
def test_per_item_preview_checks_initial_observation_and_full_ik(planning, fault):
    args, calls = planning
    arm, start = args[:2]
    original = arm._continuous_chain
    if fault == 'write_enabled':
        arm.authorize = lambda: None
    def solve(origin, seed, steps, **opts):
        rows = original(origin, seed, steps, **opts)
        if steps[-1][0] == 'park':
            if fault == 'late_ik':
                raise ArmError('IK_FK_MISMATCH')
            if fault == 'drift':
                arm.sdk.j7 += .01
            if fault == 'incomplete':
                return rows[:-1]
            if fault == 'wrong_stage':
                rows[-1]['stage'] = 'unexpected'
            if fault == 'cancel':
                arm.chain_canceled = lambda: True
        return rows
    arm._continuous_chain = solve
    def reply(*pose, **kw):
        if fault == 'slow' and arm.sdk.set_position.call_count == 1:
            arm.pause(4.5682)
        return 0
    arm.sdk.set_position.side_effect = reply
    if fault not in ('fast', 'slow'):
        reason = {'late_ik':'IK_FK_MISMATCH', 'drift':'CONTROLLER_PREVIEW_POSITION_CHANGED',
                  'write_enabled':'INVALID_BATCH_PREVIEW', 'incomplete':'CONTROLLER_PREVIEW_INCOMPLETE',
                  'wrong_stage':'CONTROLLER_PREVIEW_INCOMPLETE', 'cancel':'JOB_CANCELED'}[fault]
        with pytest.raises(ArmError, match=reason):
            id1_task.plan_m02_orders(*args, per_item=True)
        arm.sdk.set_position.assert_not_called()
        arm.check_path.assert_not_called()
        return
    report, selected = id1_task.plan_m02_orders(*args, per_item=True)
    assert len(calls) == 1
    arm.check_path.assert_not_called()
    assert report['status'] == 'entry_checked' and list(selected) == [1]
    modes = [c.kwargs['only_check_type'] for c in arm.sdk.set_position.call_args_list]
    # The 109-degree entry is split up front, even if its first check is fast.
    assert modes == [1, 2]
    assert report['short_legs'] and selected[1][4] is True
    n = 2
    assert report['controller_steps'] == n < len(report['segments'])
    assert all(s['stage'].endswith('observation') for s in report['segments'][:n])
    assert all('only_check_type' not in s for s in report['segments'][n:])
    assert [r['stage'] for r in report['segments']] == [s[0] for s in calls[-1]]
    assert calls[-1][-1][0] == 'park' and any(s[0].endswith('transfer') for s in calls[-1])
    np.testing.assert_allclose(start, arm.read_tcp_pose())


@pytest.mark.parametrize('flag,value', [
    ('authorize', lambda: None), ('gripper_authorize', lambda: None), ('initialized', True),
    ('activated', True), ('gripper_activated', True), ('gripper_initialized', True),
    ('carrying', True), ('diagnose_remote_tcp', True), ('supervised', False), ('chain_canceled', None),
])
def test_partial_firmware_requires_read_only_planner(planning, flag, value):
    args, calls = planning
    arm, start = args[:2]
    setattr(arm, flag, value)
    try:
        with pytest.raises(ArmError, match='INVALID_BATCH_PREVIEW'):
            arm.preview_cartesian_chain([('a', start, .01, .02), ('b', start, .01, .02)],
                                        firmware_prefix_count=1)
    finally:
        arm.activated = arm.gripper_activated = False
    assert not calls
    arm.sdk.set_position.assert_not_called()


@pytest.mark.parametrize('count', (0, -1, 2, True, 1.))
def test_invalid_firmware_prefix_never_checks_a_partial_path(planning, count):
    args, calls = planning
    arm, start = args[:2]
    with pytest.raises(ArmError, match='INVALID_BATCH_PREVIEW'):
        arm.preview_cartesian_chain([('a', start, .01, .02)], firmware_prefix_count=count)
    assert not calls
    arm.sdk.set_position.assert_not_called()


@pytest.mark.parametrize('fail_at', [None, 1, 2])
def test_continuous_firmware_prefix_ends_at_checked_endpoint(planning, fail_at):
    args, calls = planning
    arm, start = args[:2]
    arm.continuous_paths = True
    steps = []
    for i in range(1, 5):
        pose = start.copy()
        pose[0, 3] += i * .02
        steps.append(('ID 01 observation', pose, .02, .03))

    def reply(*pose, **params):
        if arm.sdk.set_position.call_count - 1 == fail_at:
            arm.sdk.only_check_result = 21
            return 1
        return 0

    arm.sdk.set_position.side_effect = reply
    if fail_at is not None:
        with pytest.raises(ArmError, match='CONTROLLER_PREVIEW_REJECTED') as rejected:
            id1_task.preview_candidate(arm, steps, {}, entry_count=3)
        assert rejected.value.preview_failure['radius_mm'] == (0. if fail_at == 1 else -1.)
    else:
        report = id1_task.preview_candidate(arm, steps, {}, entry_count=3)
        assert [r.get('radius_mm') for r in report] == [0., 0., -1., None]
        assert [r.get('step_count') for r in report] == [3, 3, 3, None]
        assert [c.kwargs['only_check_type'] for c in arm.sdk.set_position.call_args_list] == [1, 3, 2]
        assert [c.kwargs['radius'] for c in arm.sdk.set_position.call_args_list] == [0., 0., -1.]
    assert len(calls) == 1 and calls[0] is steps


@pytest.mark.parametrize('limit', ('first_path', 'all_paths', 'seed'))
def test_per_item_tcp_limit_only_replaces_rejected_observation(planning, monkeypatch, limit):
    args, calls = planning
    arm, start, configs = args[:3]
    cfg = configs[0]
    configs[0] = cfg.model_copy(update={'grasp': cfg.grasp.model_copy(update={'symmetric_180': True})})

    def options(flow, current, xy):
        for dx, style in ((-.045, 'left'), (.045, 'right')):
            view = current.copy()
            view[0, 3] += dx
            yield [current, view], style

    monkeypatch.setattr(PickPlace, '_observation_options', options)
    solved, attempts = arm._continuous_chain, []
    def solve(origin, seed, steps, **opts):
        np.testing.assert_allclose(origin, start)
        attempts.append(steps[0][1][0, 3] - origin[0, 3])
        if attempts[-1] < 0 or limit != 'first_path':
            # Exercise the actual sampled TCP gate on the rejected path.
            return type(arm)._continuous_chain(arm, origin, seed, steps, **opts)
        return solved(origin, seed, steps, **opts)
    arm._continuous_chain = solve
    arm.sdk.is_tcp_limit = lambda pose, **kw: (0, limit == 'seed' or bool(abs(pose[0] - start[0, 3]*1000.) > 1e-6))
    if limit == 'first_path':
        report, _ = id1_task.plan_m02_orders(*args, per_item=True)
        assert report['parts'][0]['observation_style'] == 'right'
        assert report['parts'][0]['route_choice'] == 2
        assert arm.sdk.set_position.call_count == 1 and len(calls) == 1
        assert arm.sdk.set_position.call_args.args[0] == pytest.approx(1000.*(start[0, 3] + .045))
    else:
        with pytest.raises(ArmError, match='TCP_LIMIT' if limit == 'seed' else 'BATCH_NO_VALID_ROUTE.*TCP_LIMIT'):
            id1_task.plan_m02_orders(*args, per_item=True)
        arm.sdk.set_position.assert_not_called()
    assert attempts == pytest.approx([-.045] if limit == 'seed' else [-.045, .045])
    arm.check_path.assert_not_called()


@pytest.fixture
def direct_planner(planning):
    args, _ = planning
    arm = args[0]
    arm.sdk.self_collision_params = [1, 9, [0.] * 6]
    arm.sdk.collision_sensitivity = 3
    arm.report_time = arm.clock()
    # Run the real sampler against a deterministic IK/FK pair.
    del arm._continuous_chain
    ik = arm.sdk.get_inverse_kinematics = Mock(return_value=(0, arm.read_joint_angles().tolist()))
    arm.sdk.get_forward_kinematics = Mock(side_effect=lambda *a, **kw: (0, ik.call_args.args[0]))
    arm.sdk.set_position.side_effect = AssertionError('unexpected check-only or motion')
    yield args
    assert not arm.direct_planning


def test_direct_order_checks_the_whole_path_without_entry_rehearsal(direct_planner, capsys, monkeypatch, tmp_path):
    arm, _, configs, obs, _, speed, problem, scene = direct_planner
    monkeypatch.setattr(id1_task, 'log_directory', lambda _: tmp_path)
    monkeypatch.setattr(id1_task, 'prepare', lambda *a: (configs[0], None, None))
    monkeypatch.setattr(id1_task, 'controller_lock', lambda _: nullcontext())
    monkeypatch.setattr(id1_task.XArm, 'connect', Mock(return_value=arm))
    arm.disconnect = Mock()
    arm.gripper_status = Mock(return_value={'state': 'stopped', 'fault': 0})
    selected = id1_task.preplan_batch([Mock(marker_id=1)], obs, speed_scale=speed, measured=True,
                                      m02_scene=(problem, scene), per_item=True, direct=True)
    arm.disconnect.assert_called_once()
    report = json.loads((tmp_path/'plan.json').read_text())
    events = [json.loads(line) for line in (tmp_path/'controller-preview.jsonl').read_text().splitlines()]
    assert [e['event'] for e in events] == ['direct_batch_started', 'direct_batch_planned']
    assert report['batch_mode'] == 'direct'
    assert report['status'] == 'kinematics_checked' and report['controller_steps'] == 0
    assert report['entry_tcp_steps'] == 2 and list(selected) == [1]
    rows = report['segments']
    assert rows[-1]['stage'] == 'park'
    assert all(row['static_tcp_queried'] for row in rows[:2])
    assert all('only_check_type' not in row and 'check_seconds' not in row for row in rows)
    assert arm.sdk.get_inverse_kinematics.call_count == sum(row['samples'] for row in rows)
    arm.sdk.set_position.assert_not_called()
    assert '执行控制器预检' not in capsys.readouterr().out


@pytest.mark.parametrize('direct', [False, True])
def test_id21_three_leg_entry_and_102_step_plan(direct_planner, direct):
    # 20261215T151754Z: mode 3 returned 255 after 8.0021 s at the second waypoint.
    arm, start = direct_planner[:2]
    arm.continuous_paths = True
    arm.sdk.pose[:3] = [-130.148, -326.530, 400.07]
    start = arm.read_tcp_pose()
    steps = []
    for i in range(102):
        p = start.copy()
        p[:3, 3] += min(i + 1, 3) * (np.array([-.013693, -.269843, .40007]) - start[:3, 3]) / 2.
        turn = 42.866 * min(i + 1, 3)
        p[:3, :3] = start[:3, :3] @ Rotation.from_euler('z', turn, degrees=True).as_matrix()
        steps.append(('ID 21 observation' if i < 3 else 'park', p, .04, .03))
    def reply(*pose, **kw):
        if kw['only_check_type'] == 3:
            arm.pause(8.0021)
            arm.sdk.only_check_result = 255
            return 1
        return 0
    arm.sdk.set_position.side_effect = reply
    if direct:
        rows = id1_task.preview_candidate(arm, steps, {}, entry_count=3, direct=True)
        assert len(rows) == 102 and [s['step_index'] for s in rows] == list(range(102))
        assert all(row['static_tcp_queried'] for row in rows[:3])
        assert arm.sdk.get_forward_kinematics.call_count == sum(s['samples'] for s in rows)
        arm.sdk.set_position.assert_not_called()
    else:
        with pytest.raises(ArmError, match='check_result=255') as error:
            id1_task.preview_candidate(arm, steps, {}, entry_count=3)
        assert error.value.preview_failure['xyz_mm'] == [-13.693, -269.843, 400.07]
        assert error.value.preview_failure['check_seconds'] == 8.0021
        assert [c.kwargs['only_check_type'] for c in arm.sdk.set_position.call_args_list] == [1, 3]


@pytest.mark.parametrize('index,value,reason', [(2, .1, 'SPEED_LIMIT'), (3, np.nan, 'ACCELERATION_LIMIT')])
def test_direct_batch_checks_rates_through_park(direct_planner, monkeypatch, index, value, reason):
    def invalid_park(flow, pose):
        step = ['park', pose, .04, .03]
        step[index] = value
        return [tuple(step)]
    monkeypatch.setattr(PickPlace, 'park_steps', invalid_park)
    with pytest.raises(ArmError, match=reason):
        id1_task.plan_m02_orders(*direct_planner, per_item=True, direct=True)
    direct_planner[0].sdk.set_position.assert_not_called()


@pytest.mark.parametrize('limit', ['second_leg', 'all', 'seed'])
def test_direct_checks_even_later_entry_samples_and_requires_an_alternate(direct_planner, monkeypatch, limit):
    arm, start = direct_planner[:2]
    def options(flow, current, xy):
        for sign, label in [(-1, 'left'), (1, 'right')]:
            path = [current]
            for dx in (.02, .04, .06):
                p = current.copy()
                p[0, 3] += sign * dx
                path.append(p)
            yield path, label
    monkeypatch.setattr(PickPlace, '_observation_options', options)
    def tcp_limit(pose, **kw):
        dx = pose[0] - start[0, 3] * 1000.
        return 0, bool(limit == 'seed' or (25. < abs(dx) < 40. and (dx < 0 or limit == 'all')))
    arm.sdk.is_tcp_limit = tcp_limit
    if limit == 'second_leg':
        report, selected = id1_task.plan_m02_orders(*direct_planner, per_item=True, direct=True)
        assert report['entry_tcp_steps'] == 3 and selected[1][3] == 'right'
    else:
        with pytest.raises(ArmError, match='^TCP_LIMIT' if limit == 'seed' else 'BATCH_NO_VALID_ROUTE.*TCP_LIMIT'):
            id1_task.plan_m02_orders(*direct_planner, per_item=True, direct=True)
    arm.sdk.set_position.assert_not_called()


@pytest.mark.parametrize('case,reason', [
    ('writable', 'INVALID_BATCH_PREVIEW'), ('no_entry', 'INVALID_BATCH_PREVIEW'),
    ('not_per_item', 'INVALID_BATCH_PREVIEW'), ('canceled', 'JOB_CANCELED'),
    ('no_protection', 'SELF_COLLISION_CHECK_UNAVAILABLE'), ('changed', 'SELF_COLLISION_CHECK_UNAVAILABLE'),
    ('late_fk', 'IK_FK_MISMATCH'), ('drift', 'CONTROLLER_PREVIEW_POSITION_CHANGED'),
    ('missing_limit', 'DIRECT_PLAN_INCOMPLETE'), ('partial', 'DIRECT_PLAN_INCOMPLETE'),
])
def test_direct_batch_does_not_authorize_an_unverified_path(direct_planner, case, reason):
    arm, start = direct_planner[:2]
    if case == 'writable':
        arm.authorize = lambda: None
    if case == 'no_protection':
        arm.sdk.self_collision_params[0] = 0
    if case == 'canceled':
        arm.chain_canceled = lambda: True
    solve = arm._continuous_chain
    def inject(origin, seed, steps, **kw):
        if case == 'late_fk':
            assert steps[-1][0] == 'park'
            count = sum(len(list(arm._segment_samples(a, b[1])))
                        for a, b in zip([origin, *(s[1] for s in steps[:-1])], steps))
            fk = arm.sdk.get_forward_kinematics
            valid = fk.side_effect
            fk.side_effect = lambda *a, **k: (0, [0.]*6) if fk.call_count == count else valid(*a, **k)
        rows = solve(origin, seed, steps, **kw)
        if case == 'changed':
            arm.sdk.collision_sensitivity = 4
        if case == 'drift':
            arm.sdk.j7 += .01
        if case == 'missing_limit':
            rows[1]['static_tcp_queried'] = False
        if case == 'partial':
            return rows[:-1]
        return rows
    arm._continuous_chain = inject
    with pytest.raises(ArmError, match=reason):
        if case == 'no_entry':
            id1_task.preview_candidate(arm, [('park', start, .04, .03)], {}, direct=True)
        else:
            id1_task.plan_m02_orders(*direct_planner, per_item=case != 'not_per_item', direct=True)
    arm.sdk.set_position.assert_not_called()


def test_per_item_255_aborts_without_replaying_short_entry(planning):
    args, calls = planning
    arm = args[0]
    def reply(*pose, **kw):
        if arm.sdk.set_position.call_count == 2:
            arm.pause(8.002)
            arm.sdk.only_check_result = 255
            return 1
        return 0
    arm.sdk.set_position.side_effect = reply
    with pytest.raises(ArmError, match='check_result=255') as exc:
        id1_task.plan_m02_orders(*args, per_item=True)
    assert exc.value.preview_failure['check_seconds'] == 8.002
    assert arm.sdk.set_position.call_count == 2 and len(calls) == 1


def test_short_entry_does_not_select_full_length_id21_descent(planning, monkeypatch):
    """10:38:56. A 2.9665 s camera check hid a 7.6432 s first descent."""
    args, calls = planning
    arm, start, configs, obs = args[:4]
    base = configs[0]
    configs[0] = base.model_copy(update={
        'motion': base.motion.model_copy(update={
            'transfer_tcp_z_mm': 400., 'pregrasp_clearance_mm': 40.}),
        'gripper': base.gripper.model_copy(update={'tcp_to_pinch_mm': 0.}),
        'grasp': base.grasp.model_copy(update={'marker_to_pinch_mm': (0., 0., -40.)})})
    obs[1]['base_z_mm'] = 192.27

    def entry(flow, current, xy):
        clear = current.copy()
        clear[2, 3] += .000017
        view = clear.copy()
        view[0, 3] += .077554
        view[:3, :3] = clear[:3, :3] @ Rotation.from_euler('z', 33.366, degrees=True).as_matrix()
        yield [current, clear, view], 'current/direct/1'

    monkeypatch.setattr(PickPlace, '_observation_options', entry)
    durations = iter((.0138, 2.9665))
    def check_entry(*pose, **kw):
        arm.pause(next(durations))
        return 0
    arm.sdk.set_position.side_effect = check_entry
    report, selection = id1_task.plan_m02_orders(*args, per_item=True)
    assert report['controller_steps'] == arm.sdk.set_position.call_count == 2
    # Feed the chosen policy into the measured pre-grip check. Reproduce the
    # recorded failure only if the actual offending prefix is requested.
    flow = PickPlace(configs[0], arm, None, lambda _: None,
                     short_legs=selection[1][4:] == (True,))
    pick = start.copy()
    pick[2, 3] = .151274
    trial = pick.copy()
    trial[2, 3] += .030
    route = (flow._approach_steps(start, pick, trial)
             + flow._placement_steps(flow._placement_geometry(trial, pick, np.eye(4)), trial))
    checked = []
    def check_pick(*pose, **kw):
        checked.append(pose[2])
        if len(checked) == 1 and pose[2] == pytest.approx(191.274):
            arm.pause(7.6432)
        if len(checked) == 2 and pose[2] == pytest.approx(151.274):
            arm.pause(8.002)
            arm.sdk.only_check_result = 255
            return 1
        return 0
    arm.sdk.set_position.side_effect = check_pick
    flow._preview_refined_chain(route, origin=start, before_grip=True)
    assert report['short_legs'] and len(checked) == len(route)
    assert checked[:5] == pytest.approx([330.424667, 260.849333, 191.274, 151.274, 181.274])
    for stage in ('grasp_clearance', 'lift'):
        assert sum(s[0] == stage for s in route) == 3
        assert sum(s[0] == f'ID 01 {stage}' for s in calls[0]) == 3


def test_id21_slow_empty_descent_does_not_repeat_successful_pregrip_chain(planning):
    args, _ = planning
    arm, start, configs = args[:3]
    # First full check passed. Re-sending the empty descent produced 255 on
    # the second leg during 20261215T102344Z, before any physical descent.
    labels = ('grasp_clearance grasp_clearance grasp_approach trial_lift lift lift '
              'transfer transfer lower lower release_height retreat').split()
    times = (4.1508, 7.683, 5.5424, 4.133, 4.2942, 4.4687, 4.2834, 4.5583,
             4.5826, 4.4697, 5.5376, 2.8695)
    checks = [dict(stage=s, check_seconds=t) for s,t in zip(labels, times)]
    arm.preview_cartesian_chain = Mock(side_effect=[checks, ArmError('SDK_ERROR', 'check_result=255')])
    flow = PickPlace(configs[0], arm, None, lambda e: None, short_legs=True)
    flow._preview_refined_chain([(s, start, .02, .03) for s in labels], origin=start, before_grip=True)
    arm.preview_cartesian_chain.assert_called_once()


@pytest.mark.parametrize('short', [True, False])
def test_id21_measured_vertical_starts_preserve_endpoints_and_match_preview(planning, short):
    args, _ = planning
    arm, current, configs = args[:3]
    base = configs[0]
    cfg = base.model_copy(update={'motion': base.motion.model_copy(update={
        'pregrasp_clearance_mm': 40., 'transfer_tcp_z_mm': 400.,
        'clearance_transit_mm_s': 20.})})
    flow = PickPlace(cfg, arm, None, lambda _: None, short_legs=short)
    pick = current.copy()
    pick[2, 3] = .151271515
    trial = pick.copy()
    trial[2, 3] += .03
    geometry = flow._placement_geometry(trial, pick, np.eye(4))
    route = flow._approach_steps(current, pick, trial) + flow._placement_steps(geometry, trial)
    for stage, start, end_z in (('grasp_clearance', current, .191271515), ('lift', trial, .4)):
        points = [p for name,p,_,_ in route if name == stage]
        assert len(points) == (3 if short else 1)
        assert points[-1][2,3] == pytest.approx(end_z)
        if short:
            assert abs(points[1][2,3]-start[2,3]) <= .150
        legs = flow._vertical_legs(stage, start, points[-1], .02)
        np.testing.assert_allclose([p for p,_ in legs], points)
