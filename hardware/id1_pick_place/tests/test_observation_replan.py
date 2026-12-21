"""Offline replay of the empty observation failure 20261215T145454Z-787d5ad602."""
from unittest.mock import Mock

import numpy as np
import pytest

from arm.config import offline_config
from arm.geometry import ArmError, nominal_observation_pose, yaw_of
from arm.offline import replay
from arm.pick_place import PickPlace

COARSE = np.array([.046695264, .303619382])
YAW = np.deg2rad(55.30411542)
REJECTED = [48.201, 222.878, 400.]


def bench(direct=True):
    cfg = offline_config()
    # Synthetic equivalent in-plane camera offset for this height.
    eye = np.eye(4)
    eye[:2, 3] = [.06619909, -.03221702]
    calibration = cfg.calibration
    hand = calibration.hand_eye.model_copy(update={'T_tcp_from_camera': eye.tolist()})
    profiles = cfg.motion.pregrasp_profiles
    profile = profiles.conservative.model_copy(update=dict(
        observation_mm_s=40., transfer_acceleration_mm_s2=30., split_long_moves=False))
    cfg = cfg.model_copy(update={
        'calibration': calibration.model_copy(update={'hand_eye': hand}),
        'motion': cfg.motion.model_copy(update=dict(
            adaptive_observation=True, combine_transfer_motion=True, combine_observation_motion=True,
            transfer_tcp_z_mm=400., pregrasp_profiles=profiles.model_copy(update={'conservative': profile}))),
        'placement': cfg.placement.model_copy(update={'z_offset_mm': 0.})})
    arm, _ = replay(cfg)
    sdk = arm.sdk
    arm.chain_canceled = lambda: False
    arm.supervised = arm.supervised_pick_test = arm.continuous_paths = True
    arm.diagnose_remote_tcp = False
    sdk.version_number = (2, 8, 2)
    sdk.self_collision_params = [1, 9, [0.] * 6]
    sdk.collision_sensitivity = 3
    sdk.pose = [348.759216, 34.149376, 250.3165, -3.141592307, 0., 1.464376]
    arm.report_time = arm.clock()
    advance = arm.pause

    def tick(seconds):
        advance(seconds)
        arm.report_time = arm.clock()
    arm.pause = tick
    sdk.only_check_result = 0
    send = sdk.set_position

    def move(*p, **kw):
        if kw.get('only_check_type'):
            return 0
        result = send(*p, **kw)
        if len(moves(arm)) == 1:
            sdk.pose[2] = 399.9985
        return result
    sdk.set_position = Mock(side_effect=move)
    # Only test control flow, with a reversible synthetic IK and FK.
    sdk.get_inverse_kinematics = lambda p, ref_angles, **kw: (
        0, [*(np.asarray(p[:3]) / 10000.), *(np.asarray(p[3:]) / 100.), ref_angles[6]])
    sdk.get_forward_kinematics = lambda q, **kw: (0, [*(np.asarray(q[:3])*10000.), *(np.asarray(q[3:6])*100.)])
    if direct:
        arm.enable_direct_planning()
    events = []
    flow = PickPlace(cfg, arm, None, events.append, short_legs=True, auto_once=True,
                     planned_observation_yaw=YAW, planned_observation_style='current/direct/1',
                     planned_grasp_flip=False, confirm_motion=lambda *_: True)
    return flow, events


def moves(arm):
    return [p for name, p in arm.sdk.commands if name == 'set_position']


def hits(p):
    return bool(np.linalg.norm(np.array(p[:3]) - REJECTED) < .01 and abs(np.rad2deg(p[5])-56.464) < .01)


# 20261215T165859Z-9af04f6b0c, starting from ID21's measured retreat.
SCREEN_XY = np.array([.29754533957357205, .24721635007033856])
SCREEN_VETOES = np.array([
    [207.142, 51.442], [265.450, 149.117], [229.699, 121.350], [219.048, 108.969],
    [351.997, 213.167], [310.216, 162.421], [261.534, 82.160]])


def screen_bench(direct):
    flow, events = bench(direct)
    flow.planned_observation_yaw = np.deg2rad(-16.23125371194292)
    flow.arm.sdk.pose = [179.916016, -228.401566, 252.271469, -3.1415923071795864, 0., 3.035172]
    return flow, events


@pytest.mark.parametrize('direct', [True, False])
@pytest.mark.parametrize('obstacle', ['recorded', 'sector'])
def test_screen_after_id21_keeps_marker_centered_with_smaller_base_sweep(direct, obstacle):
    flow, events = screen_bench(direct)
    arm = flow.arm
    start = arm.read_tcp_pose()
    # Exercise both the actual rejected samples and a broad synthetic exclusion
    # that all seven old paths enter. Neither check models firmware internals.
    def blocked(p):
        if obstacle == 'recorded':
            return np.min(np.linalg.norm(SCREEN_VETOES - p[:2], axis=1)) < .02
        return np.rad2deg(np.arctan2(p[1], p[0])) > 30.
    arm.sdk.is_tcp_limit = Mock(side_effect=lambda p, **kw: (0, bool(blocked(p))))
    goal, _ = flow._go_to_observation(SCREEN_XY, gripper_needed=True)
    expected = nominal_observation_pose(start, flow.config.tcp_from_camera,
                                        SCREEN_XY, flow.config.vision.observation_m, yaw=yaw_of(goal))
    np.testing.assert_allclose(expected, goal, atol=1e-7)
    assert abs(goal[:2, 3] @ (SCREEN_XY-goal[:2, 3])) < 1e-8
    assert np.rad2deg(np.arctan2(goal[1, 3], goal[0, 3])) < 30.
    assert not any(map(blocked, moves(arm)))
    assert not arm.carrying and not any(e['stage'] == 'close' for e in events)
    assert any(e['event'] == 'observation_route_selected' for e in events)
    assert sum(np.linalg.norm(c.args[0][:2]-goal[:2, 3]*1000) < .01
               for c in arm.sdk.is_tcp_limit.call_args_list) >= 2


def test_screen_all_additional_views_rejected_without_motion():
    flow, events = screen_bench(True)
    flow.arm.sdk.is_tcp_limit = lambda p, **kw: (0, bool(p[1] > 25.))
    with pytest.raises(ArmError, match='OBSERVATION_PATH_REJECTED'):
        flow._go_to_observation(SCREEN_XY, gripper_needed=True)
    rows = events[-1]['rejected_observation_paths']
    assert len(rows) == 9
    assert len({round(e['yaw_deg'], 4) for e in rows}) == 9
    assert not flow.arm.sdk.commands and not flow._checked_stages


@pytest.mark.parametrize('failure', ['sync_only', 'both', 'feedback'])
def test_screen_turn_before_crossing_only_when_full_alternate_passes(failure):
    flow, events = screen_bench(True)
    arm = flow.arm
    sdk = arm.sdk
    start = arm.read_tcp_pose()
    goal = next(flow._observation_paths(start, SCREEN_XY))[-1]
    expected_yaw = yaw_of(goal)
    # Every combined turn is vetoed about 100 mm into the cross-table stroke.
    # The initial angle is far enough that the planned camera yaw cannot
    # already have been reached there. All endpoints are statically clear.
    def limit(p, **kw):
        if -135. < p[1] < -115.:
            if abs(p[5] - expected_yaw) < 1.e-4:
                if failure == 'feedback':
                    return 1, False
                if failure == 'sync_only':
                    return 0, False
            return 0, True
        return 0, False
    sdk.is_tcp_limit = limit
    if failure != 'sync_only':
        expected = 'SDK_ERROR' if failure == 'feedback' else 'OBSERVATION_PATH_REJECTED'
        with pytest.raises(ArmError, match=expected):
            flow._go_to_observation(SCREEN_XY, gripper_needed=True)
        assert not sdk.commands and not flow._checked_stages
        return
    actual, _ = flow._go_to_observation(SCREEN_XY, gripper_needed=True)
    np.testing.assert_allclose(actual, goal, atol=1e-7)
    chosen, = [e for e in events if e['event'] == 'observation_route_selected']
    assert chosen['style'] == 'current/direct/0' and chosen['rejected_views'] == 9
    for pose in moves(arm):
        if np.linalg.norm(np.array(pose[:2]) - start[:2, 3]*1000.) > .01:
            assert pose[5] == pytest.approx(expected_yaw)
    assert not arm.carrying and not any(e['stage'] == 'close' for e in events)


@pytest.mark.parametrize('point', [[0., 0.], [.01, -.03]])
def test_view_candidates_finite_inside_camera_offset_circle(point):
    flow, _ = bench()
    with np.errstate(all='raise'):
        paths = list(flow._observation_options(flow.arm.read_tcp_pose(), np.array(point)))
    assert paths and all(np.isfinite(path).all() for path, _ in paths)


@pytest.mark.parametrize('direct', [True, False])
@pytest.mark.parametrize('after_lift', [False, True])
def test_id04_observation_veto_after_vertical_clearance(direct, after_lift):
    flow, events = bench(direct)
    arm = flow.arm
    rejected = []

    def veto(p, **kw):
        if hits(p) and (not after_lift or moves(arm)):
            rejected.append(len(moves(arm)))
            return 0, True
        return 0, False
    arm.sdk.is_tcp_limit = veto
    actual, _ = flow._go_to_observation(COARSE, gripper_needed=True)
    assert rejected == [int(after_lift)]
    assert flow.planned_grasp_flip is False
    expected = nominal_observation_pose(actual, flow.config.tcp_from_camera, COARSE,
                                        flow.config.vision.observation_m, yaw=yaw_of(actual))
    np.testing.assert_allclose(actual, expected, atol=1e-7)
    np.testing.assert_allclose(flow._stage_paths['observation'][-1], actual, atol=1e-7)
    assert sum(np.linalg.norm(np.array(p[:2]) - [348.759216, 34.149376]) < .001 for p in moves(arm)) == 1
    assert all(p[2] == pytest.approx(400., abs=.01) for p in moves(arm))
    assert not any(e.get('stage') == 'close' for e in events)
    assert not arm.carrying
    selected = [e for e in events if e['event'] == 'observation_route_selected']
    assert selected and selected[-1]['after_clearance'] == after_lift
    if direct:
        assert not any(c.kwargs.get('only_check_type') for c in arm.sdk.set_position.call_args_list)
    else:
        assert any(c.kwargs.get('only_check_type') for c in arm.sdk.set_position.call_args_list)


def test_no_limit_preserves_the_batch_view_and_continuous_motion():
    flow, events = bench()
    arm = flow.arm
    arm.sdk.is_tcp_limit = Mock(return_value=(0, False))
    actual, _ = flow._go_to_observation(COARSE, gripper_needed=True)
    assert yaw_of(actual) == pytest.approx(YAW)
    assert len(moves(arm)) == 3
    assert [c.kwargs['radius'] for c in arm.sdk.set_position.call_args_list] == [-1., 0., -1.]
    assert {c.kwargs['speed'] for c in arm.sdk.set_position.call_args_list} == {40.}
    assert not any(e['event'] == 'observation_route_selected' for e in events)
    assert any(hits(c.args[0]) for c in arm.sdk.is_tcp_limit.call_args_list)


@pytest.mark.parametrize('radius, min_rejections', [(240., 1), (280., 3)])
def test_multiple_camera_angles_rejected_by_region_not_just_single_coordinate(radius, min_rejections):
    flow, events = bench()
    arm = flow.arm
    def inside(p):
        return bool(np.linalg.norm(p[:2]) < radius and p[2] > 395.)
    arm.sdk.is_tcp_limit = lambda p, **kw: (0, inside(p))
    goal, _ = flow._go_to_observation(COARSE, gripper_needed=True)
    selected, = [e for e in events if e['event'] == 'observation_route_selected']
    # The tangent clears 240 mm on the first retry, but not the wider region.
    assert selected['rejected_views'] >= min_rejections
    assert not any(map(inside, moves(arm)))
    assert np.linalg.norm(goal[:2, 3]) >= radius / 1000.
    assert flow.planned_grasp_flip is False


@pytest.mark.parametrize('failure,code', [
    ('all', 'OBSERVATION_PATH_REJECTED'), ('measured', 'TCP_LIMIT'), ('vertical', 'TCP_LIMIT'),
    ('malformed', 'INVALID_TCP_LIMIT_FEEDBACK'), ('sdk', 'SDK_ERROR'),
    ('protection', 'SELF_COLLISION_CHECK_UNAVAILABLE'), ('drift', 'CONTROLLER_PREVIEW_POSITION_CHANGED'),
    ('cancel', 'JOB_CANCELED'), ('stale', 'ROBOT_REPORT_STALE'), ('fixed', 'OBSERVATION_ROUTE_CHANGED'),
])
def test_initial_rejection_never_enables_or_moves_on_invalid_candidates(failure, code):
    flow, events = bench()
    arm = flow.arm
    sdk = arm.sdk
    if failure == 'fixed':
        flow.planned_observation_style = 'never-approved'

    def veto(p, **kw):
        if failure == 'measured':
            return 0, True
        if failure == 'vertical' and p[2] > 300.:
            return 0, True
        if failure == 'all':
            return 0, bool(p[0] < 338.)
        if not hits(p):
            return 0, False
        if failure == 'malformed':
            return 0, 1
        if failure == 'sdk':
            return 1, False
        if failure == 'protection':
            sdk.collision_sensitivity = 0
        if failure == 'drift':
            sdk.pose[1] += 2.
        if failure == 'cancel':
            flow.canceled = lambda: True
        if failure == 'stale':
            arm.report_time -= 1.
        return 0, True

    sdk.is_tcp_limit = veto
    with pytest.raises(ArmError, match=code):
        flow._go_to_observation(COARSE, gripper_needed=True)
    assert not sdk.commands and not flow._checked_stages
    assert not any(e['event'] == 'observation_route_selected' for e in events)


@pytest.mark.parametrize('failure,code', [
    ('grip', 'GRIPPER_NOT_RELEASED'), ('pending', 'GRIPPER_NOT_RELEASED'),
    ('measured', 'TCP_LIMIT'), ('sent', 'TCP_LIMIT'), ('partial', 'SDK_ERROR'),
    ('fault', 'ROBOT_STATE_UNSAFE'), ('cancel', 'JOB_CANCELED'),
])
def test_no_replan_if_not_empty_or_any_command_in_the_stroke_already_issued(failure, code):
    flow, events = bench()
    arm = flow.arm
    sdk = arm.sdk
    send = sdk.set_position.side_effect
    if failure == 'partial':
        sdk.set_position.side_effect = lambda *p, **kw: 1 if len(moves(arm)) == 2 else send(*p, **kw)
    def veto(p, **kw):
        count = len(moves(arm))
        if failure == 'sent':
            return 0, count == 2
        if failure == 'measured' and count == 1:
            return 0, True
        if failure == 'partial' or not count or not hits(p):
            return 0, False
        if failure == 'grip':
            sdk.grip -= 10.
        if failure == 'pending':
            sdk.get_gripper_status = lambda: (0, 1)
        if failure == 'fault':
            sdk.state = 4
        if failure == 'cancel':
            flow.canceled = lambda: True
        return 0, True
    sdk.is_tcp_limit = veto
    with pytest.raises(ArmError, match=code):
        flow._go_to_observation(COARSE, gripper_needed=True)
    assert len(moves(arm)) == (2 if failure in {'sent', 'partial'} else 1)
    assert not any(e['event'] == 'observation_route_selected' for e in events)
    assert not any(e['stage'] == 'close' for e in events)


def test_live_recheck_uses_measured_g2_opening_on_the_supervised_bench():
    flow, events = bench()
    sdk = flow.arm.sdk
    sdk.is_tcp_limit = lambda p, **kw: (0, bool(moves(flow.arm) and hits(p)))
    sdk.get_gripper_status = lambda: (0, 0)
    flow._go_to_observation(COARSE, gripper_needed=True)
    assert any(e['event'] == 'observation_route_selected' and e['after_clearance'] for e in events)


@pytest.mark.parametrize('reason', ['seeded', 'mismatch', 'communication'])
def test_only_kinematic_view_rejection_can_switch_camera_angle(reason):
    flow, events = bench()
    arm = flow.arm
    inverse = arm.sdk.get_inverse_kinematics

    def solve(p, **kw):
        if hits(p):
            if reason == 'communication':
                raise OSError()
            if reason == 'mismatch':
                wrong = list(p)
                wrong[0] += 4.
                return inverse(wrong, **kw)
            return 10, []
        return inverse(p, **kw)
    arm.sdk.get_inverse_kinematics = solve
    if reason == 'seeded':
        actual, _ = flow._go_to_observation(COARSE, gripper_needed=True)
        assert abs(yaw_of(actual) - YAW) > .1
        assert any(e['event'] == 'observation_route_selected' for e in events)
    else:
        with pytest.raises(ArmError, match='IK_FK_MISMATCH' if reason == 'mismatch' else 'SDK_COMMUNICATION_ERROR'):
            flow._go_to_observation(COARSE, gripper_needed=True)
        assert not arm.sdk.commands
        assert not any(e['event'] == 'observation_route_selected' for e in events)
