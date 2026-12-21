"""ID05 20261216T015357Z-f84aa2cb89. Recorded geometry, synthetic SDK.
No motion, real device or global SDK calls.
"""
from unittest.mock import Mock

import numpy as np
import pytest

from arm.geometry import ArmError
from arm.pick_place import PickPlace
import test_adaptive_transfer as bench
from test_full_bench_cycle import START, config_for, connection


PICKUP = (.480297377553008, .093191919046687, .190304009283317, -.008950419641285)
VETO_Z_MM = {True: 225.253, False: 230.246}
PICKUP_024819 = (.23609733444011914, .3254170616569418, .1893207427774486, 1.527571899501413)


def recorded(p):
    return bool(np.linalg.norm(np.subtract(p[:2], bench.SPLITTER_TARGET[:2])) < .01
                and abs(p[2] - VETO_Z_MM[p[5] > 0.]) < .01)


def wrist_bench(monkeypatch, direct=True, pickup=PICKUP):
    monkeypatch.setattr(bench, 'ID05_PICKUP', pickup)
    flow, events = bench.splitter_at_wrist(preferred=1, direct=direct)
    arm = flow.arm
    arm.emit = events.append
    sdk = arm.sdk
    motion = flow.config.motion.model_copy(update={'retreat_clearance_mm': 100.})
    arm.config = flow.config = sdk.config = flow.config.model_copy(update={'motion': motion})
    sdk.j7 = .466798
    sdk.pose = [480.296082, 93.191566, 400., -3.14159230718, 0., -.267936]
    flow._go_to_observation.return_value = (arm.read_tcp_pose(), arm.clock())
    sdk.is_tcp_limit = Mock(side_effect=lambda p, **kw: (0, recorded(p)))
    return flow, events


@pytest.mark.parametrize('failures,rate', [(1, 30.), (2, 20.), (3, 20.)])
def test_recorded_021823_entry_speed_rechecks_entire_chain(monkeypatch, failures, rate):
    # D435 pickup and measured wrist XY from 20261216T021823Z-768b905cf1.
    pickup = (.48034339728114, .0930490650403363, .1903034188383764, np.deg2rad(-.472078082926))
    flow, events = wrist_bench(monkeypatch, pickup=pickup)
    sdk = flow.arm.sdk
    sdk.pose[:2] = list(np.array(pickup[:2]) * 1000.)
    rotate = sdk.set_servo_angle
    def measured_wrist(**kwargs):
        code = rotate(**kwargs)
        sdk.pose[:2] = [480.300598, 92.968094]
        return code
    sdk.set_servo_angle = measured_wrist
    flow._go_to_observation.return_value = (flow.arm.read_tcp_pose(), flow.arm.clock())
    # Only the initial measured path is vetoed, not the forecast or any replan.
    sdk.is_tcp_limit = lambda p, **kw: (0, bool(sdk.commands and not sdk.set_position.called and recorded(p)))
    def check(*p, **kw):
        sdk.only_check_result = 24 if sdk.set_position.call_count <= failures else 0
        return int(sdk.only_check_result != 0)
    sdk.set_position.side_effect = check
    with pytest.raises(ArmError, match='TEST_DESCENT'):
        flow._pick(preflight_placement=True)
    calls = sdk.set_position.call_args_list
    assert calls[0].args[:3] == pytest.approx([480.315, 92.995, 330.101], abs=.001)
    assert calls[0] == calls[1] and calls[0].kwargs['speed'] == 30.
    assert [c.kwargs['only_check_type'] for c in calls] == [1]*failures + [1] + [3]*12 + [2]
    assert [c.kwargs['speed'] for c in calls[failures:failures+3]] == [rate]*3
    assert [p.speed for p in flow._checked_stages['grasp_clearance']] == [rate / 1000.]*3
    assert sum(e['event'] == 'lower_review_passed' for e in events) == 1
    flow._grip.assert_not_called()


def test_replanned_transfer_veto_cannot_discard_mandatory_review(monkeypatch):
    flow, events = wrist_bench(monkeypatch)
    sdk = flow.arm.sdk
    refused = []
    def veto(p, **kw):
        if not sdk.set_position.called:
            return 0, bool(sdk.commands and recorded(p))
        if not refused and abs(p[1]) < 30. and abs(p[2] - 400.) < .01:
            refused.append(p)
            return 0, True
        return 0, False
    sdk.is_tcp_limit = veto
    sdk.only_check_result = 24
    sdk.set_position.side_effect = lambda *a, **kw: 1
    with pytest.raises(ArmError, match='TCP_LIMIT'):
        flow._pick(preflight_placement=True)
    assert refused and sdk.set_position.call_count == 2
    assert not any(e['event'] == 'transfer_route_rejected' for e in events)
    flow._move_path.assert_not_called()
    flow._grip.assert_not_called()


@pytest.mark.parametrize('when', ['forecast', 'measured', 'both', 'interior', 'speed', 'control_reject'])
def test_024819_remote_transfer_requires_complete_review(monkeypatch, when):
    flow, events = wrist_bench(monkeypatch, pickup=PICKUP_024819)
    arm, sdk = flow.arm, flow.arm.sdk
    sdk.pose = [236.096603, 325.415802, 400., np.pi-3.4641e-7, 0., .476241]
    sdk.j7 = .361761
    flow._go_to_observation.return_value = (arm.read_tcp_pose(), arm.clock())
    def veto(p, **kw):
        if (when == 'forecast' and sdk.commands) or (when == 'measured' and not sdk.commands):
            return 0, False
        if when == 'interior':
            return 0, bool(abs(p[1]) < 9. and abs(p[2]-400.) < .01)
        return 0, bool(bench.at_splitter_end(p) and not sdk.set_position.called)
    sdk.is_tcp_limit = veto
    def check(*p, **kw):
        assert kw.get('only_check_type') in (1, 2, 3)
        sdk.only_check_result = (24 if when == 'speed' and sdk.set_position.call_count <= 2
                                 else 21 if when == 'control_reject' and bench.at_splitter_end(p) else 0)
        return int(sdk.only_check_result != 0)
    sdk.set_position.side_effect = check
    rejected = when == 'control_reject'
    with pytest.raises(ArmError, match='CONTROLLER_PREVIEW_REJECTED' if rejected else 'TEST_DESCENT'):
        flow._pick(preflight_placement=True)
    assert [c[0] for c in sdk.commands] == ['set_servo_angle']
    flow._grip.assert_not_called()
    checks = sdk.set_position.call_args_list
    if rejected:
        flow._move_path.assert_not_called()
        assert not flow._checked_stages and not flow._checked_vertical
        assert len(checks) == 11 and bench.at_splitter_end(checks[-1].args)
        return
    if when == 'speed':
        assert [c.kwargs['speed'] for c in checks[:3]] == [30., 30., 20.]
        checks = checks[2:]
    assert [c.kwargs['only_check_type'] for c in checks] == [1]+[3]*13+[2]
    assert all(c.kwargs['radius'] == -1. for c in checks[8:11])
    assert bench.at_splitter_end(checks[10].args)
    assert flow._transfer_review
    assert any(e['event'] == 'lower_review_passed' and e['transfer_review'] for e in events)


@pytest.mark.parametrize('after_turn', [False, True])
def test_near_transfer_veto_never_opens_a_review(monkeypatch, after_turn):
    flow, events = wrist_bench(monkeypatch)
    sdk = flow.arm.sdk
    def veto(p, **kwargs):
        distance = np.linalg.norm(np.subtract(p[:2], [480.296082, 93.191566]))
        return 0, bool((sdk.commands or not after_turn) and abs(p[2]-400.) < .01 and 75 < distance < 160)
    sdk.is_tcp_limit = veto
    with pytest.raises(ArmError, match='TCP_LIMIT'):
        flow._pick(preflight_placement=True)
    assert len(sdk.commands) == int(after_turn)
    assert not any(e['event'] == 'lower_review_required' for e in events)
    sdk.set_position.assert_not_called()
    flow._move_path.assert_not_called()
    flow._grip.assert_not_called()


def test_only_lower_review_beats_a_remote_transfer_veto(monkeypatch):
    flow, events = wrist_bench(monkeypatch)
    sdk = flow.arm.sdk
    sdk.is_tcp_limit = lambda p, **kw: (0, bool(bench.at_splitter_end(p) if p[5] > 0. else recorded(p)))
    with pytest.raises(ArmError, match='TEST_DESCENT'):
        flow._pick(preflight_placement=True)
    selected, = [e for e in events if e['event'] == 'splitter_grasp_selected']
    assert selected['flipped'] is False
    assert not flow._transfer_review
    assert [c.kwargs['only_check_type'] for c in sdk.set_position.call_args_list] == [1] + [3]*12 + [2]


def test_recorded_remote_lower_veto(monkeypatch):
    flow, events = wrist_bench(monkeypatch)
    with pytest.raises(ArmError, match='TEST_DESCENT'):
        flow._pick(preflight_placement=True)
    flow._grip.assert_not_called()
    pending = [e['lower_veto'] for e in events if e['event'] == 'splitter_lower_review_pending']
    assert [row['sample'] for row in pending] == [14, 13]
    assert [row['xyz_mm'][2] for row in pending] == [225.253, 230.246]
    sdk = flow.arm.sdk
    assert [c[0] for c in sdk.commands] == ['set_servo_angle']
    calls = sdk.set_position.call_args_list
    assert [c.kwargs['only_check_type'] for c in calls] == [1] + [3]*12 + [2]
    stages = [e['stage'] for e in events if e['event'] == 'controller_preview_checked']
    assert stages == (['grasp_clearance']*3 + ['grasp_approach', 'trial_lift'] + ['lift']*3
                      + ['transfer']*2 + ['lower']*2 + ['release_height', 'retreat'])
    assert calls[-1].args[2] == pytest.approx(250.304, abs=.001)
    assert flow._move_path.call_args.args[0] == 'grasp_clearance'


def test_clear_alternate_grip_avoids_check_only(monkeypatch):
    flow, events = wrist_bench(monkeypatch)
    sdk = flow.arm.sdk
    sdk.is_tcp_limit = lambda p, **kw: (0, bool(recorded(p) and p[5] > 0.))
    with pytest.raises(ArmError, match='TEST_DESCENT'):
        flow._pick(preflight_placement=True)
    assert not [e for e in events if e['event'] == 'lower_review_required']
    sdk.set_position.assert_not_called()
    assert [e['flipped'] for e in events if e['event'] == 'splitter_grasp_selected'] == [False]


@pytest.mark.parametrize('when', ['forecast_only', 'measured_only'])
def test_either_veto_requires_full_check_from_measured_wrist(monkeypatch, when):
    flow, _ = wrist_bench(monkeypatch)
    sdk = flow.arm.sdk
    sdk.is_tcp_limit = lambda p, **kw: (0, recorded(p) and bool(sdk.commands) == (when == 'measured_only'))
    def check(*p, **kw):
        assert kw['only_check_type'] and sdk.commands[0][0] == 'set_servo_angle'
        return 0
    sdk.set_position.side_effect = check
    with pytest.raises(ArmError, match='TEST_DESCENT'):
        flow._pick(preflight_placement=True)
    assert sdk.set_position.call_count == 14


@pytest.mark.parametrize('failure,code', [
    ('first_speed', 'CONTROLLER_PREVIEW_REJECTED'), ('later_speed', 'CONTROLLER_PREVIEW_REJECTED'),
    ('first_timeout', 'SDK_ERROR'), ('transfer', 'CONTROLLER_PREVIEW_REJECTED'),
    ('entry_drift', 'CONTROLLER_PREVIEW_POSITION_CHANGED'), ('entry_cancel', 'JOB_CANCELED'),
    ('entry_fault', 'GRIPPER_NOT_RELEASED'), ('entry_protection', 'SELF_COLLISION_CHECK_UNAVAILABLE'),
    ('lower', 'CONTROLLER_PREVIEW_REJECTED'), ('retreat', 'SDK_ERROR'),
    ('invalid', 'CONTROLLER_PREVIEW_INCOMPLETE'), ('incomplete', 'CONTROLLER_PREVIEW_INCOMPLETE'),
    ('cancel', 'JOB_CANCELED'), ('drift', 'CONTROLLER_PREVIEW_POSITION_CHANGED'),
    ('fault', 'GRIPPER_NOT_RELEASED'), ('collision', 'SELF_COLLISION_CHECK_UNAVAILABLE'),
    ('communication', 'SDK_COMMUNICATION_ERROR')])
def test_controller_review_failure_does_not_start_descent(monkeypatch, failure, code):
    flow, events = wrist_bench(monkeypatch)
    arm = flow.arm
    sdk = arm.sdk
    def check(*p, **kw):
        assert kw.get('only_check_type') in (1, 2, 3)
        n = sdk.set_position.call_count
        if failure.startswith('entry_'):
            sdk.only_check_result = 24
            if failure == 'entry_drift':
                sdk.pose[0] += 1.
            if failure == 'entry_cancel':
                arm.chain_canceled = lambda: True
            if failure == 'entry_fault':
                sdk.grip = 25.
            if failure == 'entry_protection':
                sdk.collision_sensitivity = 0
            return 1
        stop = {'later_speed': 2, 'first_timeout': 1, 'transfer': 9, 'lower': 12, 'retreat': 14}
        if failure == 'first_speed' or n == stop.get(failure):
            sdk.only_check_result = {'first_speed': 24, 'later_speed': 24,
                                     'retreat': 255, 'first_timeout': 255}.get(failure, 21)
            return 1
        if n == 2:
            if failure == 'invalid':
                sdk.only_check_result = None
            if failure == 'cancel':
                arm.chain_canceled = lambda: True
            if failure == 'drift':
                sdk.pose[0] += 1.
            if failure == 'fault':
                sdk.grip = 25.
            if failure == 'collision':
                sdk.collision_sensitivity = 0
            if failure == 'communication':
                raise OSError()
        return 0
    sdk.set_position.side_effect = check
    if failure == 'incomplete':
        preview = arm.preview_cartesian_chain
        arm.preview_cartesian_chain = lambda *a, **kw: preview(*a, **kw)[:-1]
    with pytest.raises(ArmError, match=code):
        flow._pick(preflight_placement=True)
    assert [c[0] for c in sdk.commands] == ['set_servo_angle']
    expected = {'first_speed': 4, 'first_timeout': 1, 'transfer': 9, 'lower': 12, 'retreat': 14,
                'incomplete': 14}.get(failure, 1 if failure.startswith('entry_') else 2)
    assert sdk.set_position.call_count == expected
    assert not any(e['event'] == 'lower_review_passed' for e in events)
    assert not flow.object_gripped and not arm.carrying
    assert not flow._checked_stages and not flow._checked_vertical
    flow._grip.assert_not_called()
    flow._move_path.assert_not_called()


@pytest.mark.parametrize('cause', ['ik', 'feedback', 'not_direct', 'pickup', 'joint'])
def test_forecast_excludes_unrelated_failures(monkeypatch, cause):
    flow, _ = wrist_bench(monkeypatch, direct=cause != 'not_direct')
    sdk = flow.arm.sdk
    if cause == 'ik':
        solve = sdk.get_inverse_kinematics
        sdk.get_inverse_kinematics = lambda p, **kw: (10, []) if recorded(p) else solve(p, **kw)
    if cause == 'feedback':
        sdk.is_tcp_limit = lambda p, **kw: (0, 1 if recorded(p) else False)
    if cause == 'pickup':
        sdk.is_tcp_limit = lambda p, **kw: (0, bool(p[1] > 90. and p[2] < 350.))
    if cause == 'joint':
        sdk.is_joint_limit = lambda q, **kw: (0, recorded(np.array(q[:6])*10000.))
    code = {'ik': 'CONTROLLER_PREVIEW_REJECTED', 'feedback': 'INVALID_TCP_LIMIT_FEEDBACK',
            'joint': 'CONTROLLER_PREVIEW_REJECTED'}.get(cause, 'TCP_LIMIT')
    with pytest.raises(ArmError, match=code):
        flow._pick(preflight_placement=True)
    assert not sdk.commands
    sdk.set_position.assert_not_called()


@pytest.mark.parametrize('field', ['speed_mm_s', 'acceleration_mm_s2', 'target_tcp_mm_rad'])
def test_changed_review_cannot_allow_descent(monkeypatch, field):
    flow, _ = wrist_bench(monkeypatch)
    preview = flow.arm.preview_cartesian_chain
    def altered(*args, **kwargs):
        checked = preview(*args, **kwargs)
        checked[1][field] = None
        return checked
    flow.arm.preview_cartesian_chain = altered
    with pytest.raises(ArmError, match='CONTROLLER_PREVIEW_INCOMPLETE'):
        flow._pick(preflight_placement=True)
    flow._move_path.assert_not_called()
    flow._grip.assert_not_called()


@pytest.mark.parametrize('case', ['success', 'held_reject', 'lost_current', 'live_veto', 'only_held',
                                  'held_speed', 'slower_review'])
def test_measured_cycle_separates_held_preview_and_live_veto(case):
    cfg = config_for(5)
    arm, camera = connection(cfg, START)
    sdk = arm.sdk
    events = []
    arm.emit = events.append
    flow = PickPlace(cfg, arm, camera, events.append, confirm_motion=lambda *_: True,
                     auto_once=True, short_legs=True, planned_observation_yaw=-.35849,
                     planned_observation_style='current/direct/1', planned_grasp_flip=True)
    mode_history = {False: [], True: []}
    checked, sent = [], []
    move = sdk.set_position
    def check_or_move(*p, **kw):
        mode = kw.get('only_check_type', 0)
        args = (p, kw['speed'], kw['mvacc'], kw['radius'])
        if mode:
            mode_history[arm.carrying].append(mode)
            sdk.only_check_result = 0
            if case == 'held_speed' and arm.carrying:
                sdk.only_check_result = 24
                return 1
            if case == 'slower_review' and not arm.carrying:
                if len(mode_history[False]) <= 2:
                    sdk.only_check_result = 24
                    return 1
                checked.append(args)
            if arm.carrying and len(mode_history[True]) == 3:
                if case == 'held_reject':
                    sdk.only_check_result = 255
                    return 1
                if case == 'lost_current':
                    registers = sdk.set_rs485_data
                    def current_lost(*args, **kwargs):
                        code, data = registers(*args, **kwargs)
                        data[-1] = 0
                        return code, data
                    sdk.set_rs485_data = current_lost
            return 0
        if checked:
            sent.append(args)
        return move(*p, **kw)
    def veto(p, **kw):
        vertical = abs(p[1] - bench.SPLITTER_TARGET[1]) < 1. and p[2] < 231.
        remote = abs(sdk.pose[1] - p[1]) > 220.
        return 0, bool(vertical and (remote or case == 'live_veto') and (case != 'only_held' or arm.carrying))
    sdk.set_position = check_or_move
    sdk.is_tcp_limit = veto
    if case in ('success', 'only_held', 'slower_review'):
        assert flow.pick_place()['motion_completed']
        assert not arm.carrying and not flow.object_gripped
        if case == 'slower_review':
            assert mode_history[False][:2] == [1, 1]
            mode_history[False] = mode_history[False][2:]
            assert checked[:3] == sent[:3]
            assert [a[1] for a in sent[:3]] == [20.]*3
            assert sent[3][1] == 5.
    else:
        code = {'live_veto': 'TCP_LIMIT', 'lost_current': 'GRIPPER_ACTIVE_HOLD_UNCONFIRMED',
                'held_speed': 'CONTROLLER_PREVIEW_REJECTED', 'held_reject': 'SDK_ERROR'}[case]
        with pytest.raises(ArmError, match=code):
            flow.pick_place()
        assert arm.carrying and flow.object_gripped
        assert not any(e['stage'] in ('release', 'retreat') and e['event'] == 'started' for e in events)
        if case == 'live_veto':
            assert sdk.pose[2] == pytest.approx(400.)
            assert sdk.pose[1] == pytest.approx(bench.SPLITTER_TARGET[1], abs=.01)
        else:
            assert not any(e['stage'] in ('lift', 'transfer') and e['event'] == 'started' for e in events)
    for held, modes in mode_history.items():
        if case == 'only_held' and not held:
            assert not modes
        elif held and case == 'held_speed':
            # Persistent 24 at both rates exhausts four check-only requests.
            assert modes == [1, 1, 1, 1]
        elif held and case in ('lost_current', 'held_reject'):
            assert modes == [1, 3, 3]
        else:
            assert len(modes) >= 8 and modes == [1] + [3]*(len(modes)-2) + [2]


@pytest.mark.parametrize('case', ['nearby', 'height', 'duplicate_release', 'nonvertical', 'duplicate_retreat',
                                  'overlong'])
def test_remote_review_requires_one_complete_vertical_tail(monkeypatch, case):
    flow, _ = wrist_bench(monkeypatch)
    arm = flow.arm
    original = arm._continuous_chain
    captured = []

    def record(start, q, steps, **kwargs):
        if not captured and kwargs.get('screen_transfer'):
            captured.append((start.copy(), [(n, p.copy(), s, a) for n, p, s, a in steps]))
        return original(start, q, steps, **kwargs)
    arm._continuous_chain = record
    with pytest.raises(ArmError, match='TEST_DESCENT'):
        flow._pick(preflight_placement=True)
    start, steps = captured[0]
    assert arm._remote_lower(start, steps)
    if case == 'nearby':
        start[:2, 3] = steps[-1][1][:2, 3]
    elif case == 'overlong':
        steps.pop(next(i for i, s in enumerate(steps) if s[0] == 'transfer'))
    elif case == 'height':
        next(p for n, p, *_ in steps if n == 'transfer')[2, 3] -= .01
    elif case == 'duplicate_release':
        steps.insert(-1, steps[-2])
    elif case == 'duplicate_retreat':
        steps.append(steps[-1])
    else:
        steps[-2][1][0, 3] += .01
    assert not arm._remote_lower(start, steps)
