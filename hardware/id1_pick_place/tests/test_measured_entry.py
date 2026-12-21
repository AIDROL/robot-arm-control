"""Measured xArm entry legs. No connection or live command is allowed."""
from unittest.mock import Mock

import numpy as np
import pytest

from arm.config import offline_config
from arm.geometry import ArmError
from arm.offline import replay
from arm.pick_place import PickPlace, bound_pick_steps


@pytest.fixture
def measured():
    arm, _ = replay(offline_config())
    arm.supervised = True
    arm.chain_canceled = lambda: False
    arm.diagnose_remote_tcp = False
    sdk = arm.sdk
    sdk.version_number = (2, 8, 2)
    start = arm.read_tcp_pose()
    end = start.copy()
    end[0, 3] += .03
    base = sdk.pose[0]

    def solve(pose, **kw):
        if "ref_angles" not in kw:
            return 10, []
        return 0, [(pose[0] - base)/1000., *([0.] * 6)]

    sdk.get_inverse_kinematics = Mock(side_effect=solve)
    sdk.get_forward_kinematics = Mock(side_effect=lambda q, **kw: (0, [base + 1000.*q[0], *sdk.pose[1:]]))
    sdk.set_position = Mock(return_value=0)
    yield arm, start, end
    assert not arm.activated and not sdk.commands
    assert all(call.kwargs.get('only_check_type') in (1, 2, 3) for call in sdk.set_position.call_args_list)


def test_measured_first_leg_has_seed_even_before_motion_initialization(measured):
    arm, start, end = measured
    arm.check_path([start, end])
    assert not arm.initialized
    calls = arm.sdk.get_inverse_kinematics.call_args_list
    assert len(calls) > 1 and calls[0].kwargs['ref_angles'] == pytest.approx([0.]*7)
    assert calls[-1].kwargs['ref_angles'][0] > 0.
    assert arm.sdk.get_forward_kinematics.call_count == len(calls)
    arm.sdk.set_position.assert_not_called()


def test_single_leg_observation_checks_future_pickup_from_camera_pose(measured):
    arm, start, end = measured
    flow = PickPlace(arm.config, arm, None, lambda _: None, planned_observation_yaw=0.)
    flow._observation_paths = lambda *args: [[start, end]]
    arm.sdk.is_tcp_limit = lambda pose, **kw: (0, bool(pose[0] > arm.sdk.pose[0] + 31.))
    flow._plan_observation(start, end[:2, 3] + [.03, 0.], {}, check_pickup=True)
    assert [c.kwargs['only_check_type'] for c in arm.sdk.set_position.call_args_list] == [1, 2]
    assert arm.sdk.get_inverse_kinematics.call_args.kwargs['ref_angles'][0] > .03


def automatic_observation(arm, start, end, n):
    arm.continuous_paths = True
    arm.config = arm.config.model_copy(update={
        'motion': arm.config.motion.model_copy(update={'adaptive_observation': True})})
    flow = PickPlace(arm.config, arm, None, lambda _: None, auto_once=True,
                     planned_observation_yaw=0., short_legs=True)
    path = [start + (end - start) * i / n for i in range(n + 1)]
    flow._observation_paths = lambda *args: [path]
    assert flow._needs_coarse_pickup_check()
    return flow


@pytest.mark.parametrize('legs,modes', [(1, [1]), (3, [1, 3, 2])])
def test_automatic_observation_previews_only_real_motion_and_checks_coarse_ik(measured, legs, modes):
    arm, start, end = measured
    flow = automatic_observation(arm, start, end, legs)
    events = []
    arm.emit = events.append
    details = {}
    xy = end[:2, 3] + [.03, 0.]
    flow._plan_observation(start, xy, details, check_pickup=True)
    calls = arm.sdk.set_position.call_args_list
    assert [c.kwargs['only_check_type'] for c in calls] == modes
    assert [c.kwargs['radius'] for c in calls] == [0.] * (legs - 1) + [-1.]
    assert calls[-1].args[0] == pytest.approx(1000 * end[0, 3])
    assert arm.sdk.get_inverse_kinematics.call_args.kwargs['ref_angles'][0] > .03
    assert arm.sdk.get_forward_kinematics.call_args.args[0][0] == pytest.approx(.06)
    assert list(flow._checked_stages) == ['observation_move']
    assert len(flow._checked_stages['observation_move']) == legs
    assert events[-1]['kinematic_steps'] == legs + 1
    assert events[-1]['controller_steps'] == legs
    # Refine from the actual camera position. Even an identical XY needs a fresh check.
    arm.sdk.pose[0] = end[0, 3] * 1000
    target = end.copy()
    target[:2, 3] = xy
    flow._preview_refined_chain(flow._pregrasp_transit_steps([target]))
    assert [c.kwargs['only_check_type'] for c in calls] == [*modes, 1]
    assert calls[-1].args[0] == pytest.approx(1000 * xy[0])


def test_automatic_observation_rejects_unreachable_coarse_pickup_before_firmware(measured):
    arm, start, end = measured
    flow = automatic_observation(arm, start, end, 2)
    solve = arm.sdk.get_inverse_kinematics.side_effect
    arm.sdk.get_inverse_kinematics.side_effect = lambda pose, **kw: (
        (10, []) if pose[0] > 1000 * end[0, 3] + 1 else solve(pose, **kw))
    with pytest.raises(ArmError, match='CONTROLLER_PREVIEW_REJECTED'):
        flow._plan_observation(start, end[:2, 3] + [.03, 0.], {}, check_pickup=True)
    arm.sdk.set_position.assert_not_called()
    assert not flow._checked_stages


@pytest.mark.parametrize('fault,reason', [('partial', 'INVALID_OBSERVATION_PREVIEW'),
                                          ('carrying', 'INVALID_OBSERVATION_PREVIEW'),
                                          ('wrong_stage', 'INVALID_OBSERVATION_PREVIEW'),
                                          ('incomplete', 'CONTROLLER_PREVIEW_INCOMPLETE'),
                                          ('canceled', 'JOB_CANCELED')])
def test_coarse_lookahead_cannot_truncate_or_authorize_a_chain(measured, fault, reason):
    arm, start, end = measured
    automatic_observation(arm, start, end, 1)
    arm.carrying = fault == 'carrying'
    if fault == 'incomplete':
        arm._continuous_chain = Mock(return_value=[{'stage': 'observation_move'}])
    if fault == 'canceled':
        arm.chain_canceled = lambda: True
    stage = 'lift' if fault == 'wrong_stage' else 'observation_move'
    with pytest.raises(ArmError, match=reason):
        arm.preview_cartesian_chain([(stage, end, .04, .03)], coarse_pickup_xy=end[:2, 3] + [.03, 0.],
                                    firmware_prefix_count=1 if fault == 'partial' else None)
    arm.sdk.set_position.assert_not_called()


@pytest.mark.parametrize("stage", ["park", "observation_move", "pregrasp_transfer"])
@pytest.mark.parametrize("rate,entry", [(.04, 80/3), (.02, 80/3), (.04, None)])
def test_configured_empty_entry_matches_preview_and_preserves_later_rate(measured, stage, rate, entry):
    arm, start, end = measured
    cfg = arm.config
    profiles = cfg.motion.pregrasp_profiles
    profile = profiles.conservative.model_copy(update={"split_long_moves": True, "empty_entry_mm_s": entry})
    cfg = cfg.model_copy(update={"motion": cfg.motion.model_copy(update={
        "pregrasp_profile": "conservative",
        "pregrasp_profiles": profiles.model_copy(update={"conservative": profile})})})
    flow = PickPlace(cfg, arm, None, lambda _: None, confirm_motion=lambda *a: True)
    next_goal = end.copy()
    next_goal[0, 3] += .03
    points = (end,) if stage == "pregrasp_transfer" else (end, next_goal)
    route = [(stage, p, rate, .03) for p in points]
    expected = [min(rate, entry/1000.) if entry else rate, rate][:len(points)]

    def preview(*args, **kw):
        if entry and kw["only_check_type"] == 1 and kw["speed"] > entry + 1e-6:
            arm.sdk.only_check_result = 24
            return 1
        return 0

    arm.sdk.set_position.side_effect = preview
    flow._preview_refined_chain(route)
    assert [call.kwargs['speed']/1000. for call in arm.sdk.set_position.call_args_list] == pytest.approx(expected)
    arm.move_pose = Mock(side_effect=lambda point, *a, **kw: (point, None))
    for name, goal, speed, acceleration in route:
        flow._move(name, goal, speed=speed, acceleration=acceleration)
    assert [call.args[1] for call in arm.move_pose.call_args_list] == pytest.approx(expected)


def test_whole_cycle_entry_rates_match_refined_legs(measured):
    arm, start, end = measured
    motion = arm.config.motion
    profiles = motion.pregrasp_profiles
    profile = profiles.conservative.model_copy(update={
        "split_long_moves": True, "empty_entry_mm_s": 80/3,
        "grasp_entry_mm_s": 40/3, "lift_entry_mm_s": 40/3})
    motion = motion.model_copy(update={"pregrasp_profile": "conservative",
                                       "pregrasp_profiles": profiles.model_copy(update={"conservative": profile})})
    up = end.copy()
    up[0, 3] += .05
    down = up.copy()
    down[2, 3] -= .104
    cycle = [("observation", end, .04, .03), ("pregrasp_transfer", up, .04, .03),
             ("grasp_clearance", down, .02, .03), ("lift", up, .02, .03),
             ("transfer", start, .04, .03)]
    whole = bound_pick_steps(start, cycle, motion, measured_entry=True)
    separate = []
    for step in cycle:
        separate.extend(bound_pick_steps(start, [step], motion, measured_entry=True))
        start = step[1]
    assert [row[2]*1000 for row in whole] == pytest.approx([80/3, 80/3, 40/3, 20., 40/3, 20., 40.])
    for first, second in zip(whole, separate, strict=True):
        assert first[0] == second[0] and first[2:] == second[2:]
        np.testing.assert_allclose(first[1], second[1])


@pytest.mark.parametrize("failure", [None, "unreachable", "jump", "fk", "tcp", "warn", "sdk"])
def test_only_invalid_seed_can_refine_without_bypassing_a_veto(measured, failure):
    arm, start, end = measured
    sdk = arm.sdk
    goal = end.copy()
    goal[0, 3] = start[0, 3] + .004
    x = sdk.pose[0]
    attempts = []

    def solve(pose, **kw):
        delta = pose[0] - x
        attempts.append(delta)
        if len(attempts) == 1:
            if failure == "warn":
                sdk.get_err_warn_code = lambda: (0, [0, 1])
            return (1 if failure == "sdk" else 10), []
        if failure == "unreachable" and delta > 3.:
            return 10, []
        gain = .05 if failure == "jump" else .001
        if delta > 3.:
            assert kw["ref_angles"][0] == pytest.approx(2. * gain)
        return 0, [delta * gain, *([0.]*6)]

    sdk.get_inverse_kinematics = solve
    sdk.is_tcp_limit = lambda pose, **kw: (0, failure == "tcp" and abs(pose[0] - x - 2.) < .01)

    def forward(q, **kw):
        pos = x + (q[0] * 20. if failure == "jump" else q[0] * 1000.)
        return 0, [pos + (.1e3 if failure == "fk" else 0.), *sdk.pose[1:]]

    sdk.get_forward_kinematics = forward
    if not failure:
        results = arm.preview_cartesian_chain([("observation", goal, .02, .03)])
        assert results[0]["samples"] == 2
        assert attempts == pytest.approx([4., 2., 4.])
        sdk.set_position.assert_called_once()
        assert sdk.set_position.call_args.args[0] == pytest.approx(x + 4.)
        return
    code = {"unreachable": "returned 10", "jump": "IK_BRANCH_CHANGE", "fk": "IK_FK_MISMATCH",
            "warn": "ROBOT_STATE_UNSAFE", "tcp": "TCP_LIMIT", "sdk": "returned 1"}[failure]
    with pytest.raises(ArmError, match=code):
        arm.preview_cartesian_chain([("observation", goal, .02, .03)])
    assert len(attempts) <= 3
    if failure in {"warn", "sdk"}:
        assert len(attempts) == 1
    sdk.set_position.assert_not_called()


def test_preview_segment_cannot_send_a_motion(measured):
    arm, start, end = measured
    with pytest.raises(ArmError, match="INVALID_PREVIEW_MODE"):
        arm._preview_segment('lift', end, .02, .03, 0, start, np.zeros(7))
    arm.sdk.set_position.assert_not_called()


@pytest.mark.parametrize("fault", [None, "persistent", "cancel", "drift", "timeout", "other", "later"])
def test_only_first_check_only_speed_rejection_can_be_rechecked_once(measured, fault):
    arm, start, end = measured
    sdk = arm.sdk
    # The adaptive bench checks the full unsplit leg before any command.
    arm.config = arm.config.model_copy(update={"motion": arm.config.motion.model_copy(update={
        "adaptive_observation": True, "combine_transfer_motion": True})})
    events = []
    arm.emit = events.append
    attempts = []
    def check(*args, **options):
        attempts.append((args, options))
        if fault is None:
            arm.pause(.014 if len(attempts) == 1 else 2.)
        if fault == "later" and len(attempts) == 1:
            return 0
        if fault == "cancel":
            arm.chain_canceled = lambda: True
        if fault == "drift":
            sdk.j7 += .05
        sdk.only_check_result = {"timeout":255, "other":21}.get(fault, 24)
        return 1 if len(attempts) == 1 or fault in ("persistent", "later") else 0

    sdk.set_position.side_effect = check
    last = end.copy()
    last[0,3] += .025
    path = [('lift', end, .02, .03), ('transfer', last, .04, .03)]
    if fault is None:
        report = arm.preview_cartesian_chain(path)
        assert [row['only_check_type'] for row in report] == [1,2]
        assert [row[1]['only_check_type'] for row in attempts] == [1,1,2]
        assert attempts[0] == attempts[1]
        assert [e['first_check_seconds'] for e in events if e['event'] == 'controller_preview_entry_recheck'] == [.014]
        assert report[0]['check_seconds'] >= 2.014
        assert report[1]['distance_mm'] == 25. and report[1]['chain_start_distance_mm'] == 55.
        assert sdk.get_inverse_kinematics.call_count == sum(row['samples'] for row in report)
    else:
        with pytest.raises(ArmError) as exc:
            arm.preview_cartesian_chain(path)
        assert len(attempts) == (2 if fault in ("persistent", "later") else 1)
        if fault == "persistent":
            assert attempts[0] == attempts[1]
            assert exc.value.check_result == 24
        if fault == "later":
            assert exc.value.step_index == 1
        if fault == "timeout":
            assert exc.value.code == "SDK_ERROR"
