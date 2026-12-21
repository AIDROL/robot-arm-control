"""Offline regression for the 20261215 ID04 transfer veto. No device access."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from arm.config import Target, offline_config
from arm.geometry import ArmError, marker_pose, rotation_error, transform
from arm.offline import replay
from arm.pick_place import PickPlace, at_z
from arm.strokes import strokes
from arm.transfer import transfer_corners, transfer_metrics
from arm.xarm import sdk_pose


def id04(*, direct=True, target=(319.124, -243.272, 83.90258), pickup=None):
    cfg = offline_config()
    profiles = cfg.motion.pregrasp_profiles
    profile = profiles.conservative.model_copy(update=dict(
        transfer_mm_s=40., transfer_acceleration_mm_s2=30., lift_mm_s=30.,
        grasp_clearance_mm_s=30., split_long_moves=False))
    cfg = cfg.model_copy(update={
        'vision': cfg.vision.model_copy(update={'marker_id': 4}),
        'motion': cfg.motion.model_copy(update=dict(
            adaptive_observation=True, combine_transfer_motion=True, transfer_tcp_z_mm=400.,
            pregrasp_clearance_mm=40., path_step_m=.005, path_step_rad=.05,
            pregrasp_profiles=profiles.model_copy(update={'conservative': profile}))),
        'placement': cfg.placement.model_copy(update={'z_offset_mm': 0.}),
        'task': cfg.task.model_copy(update={
            'target': Target(x_mm=target[0], y_mm=target[1], yaw_deg=target[2])})})
    arm, _ = replay(cfg)
    sdk = arm.sdk
    arm.chain_canceled = lambda: False
    arm.supervised = arm.supervised_pick_test = arm.continuous_paths = True
    arm.diagnose_remote_tcp = False
    sdk.version_number = (2, 8, 2)
    sdk.self_collision_params = [1, 9, [0.] * 6]
    sdk.collision_sensitivity = 3
    arm.report_time = arm.clock()
    advance = arm.pause

    def tick(seconds):
        advance(seconds)
        arm.report_time = arm.clock()

    arm.pause = tick
    x, y, z, yaw = pickup or (.08354187, .29762775, .19, np.deg2rad(-103.8074))
    start = transform(Rotation.from_euler('xyz', [np.pi, 0., yaw + np.pi]).as_matrix(), [x, y, .4])
    pick = at_z(start, z - .04)
    trial = at_z(start, z - .01)
    marker = marker_pose([x, y, z], yaw)
    sdk.pose = sdk_pose(start)
    sdk.only_check_result = 0
    send = sdk.set_position
    sdk.set_position = Mock(side_effect=lambda *p, **kw: 0 if kw.get('only_check_type') else send(*p, **kw))
    # Reversible test mapping, not a physical model of xArm inverse kinematics.
    sdk.get_inverse_kinematics = lambda pose, ref_angles, **kw: (
        0, [*(np.asarray(pose[:3]) / 10000.), *(np.asarray(pose[3:]) / 100.), ref_angles[6]])
    sdk.get_forward_kinematics = lambda q, **kw: (0, [*(np.asarray(q[:3])*10000.), *(np.asarray(q[3:6])*100.)])
    if direct:
        arm.enable_direct_planning()
    arm.initialized = True
    events = []
    flow = PickPlace(cfg, arm, None, events.append, short_legs=True, auto_once=True,
                     planned_observation_yaw=0., planned_observation_style='current/direct/1',
                     confirm_motion=lambda *_: True)
    flow._pregrasp = Mock(return_value=(SimpleNamespace(pose=marker), pick))
    held = np.linalg.solve(pick, marker)

    def plan(*, carrying=False):
        details = {}
        if carrying:
            sdk.pose = sdk_pose(trial)
            arm.carrying = flow.object_gripped = True
            sdk.tcp_load = [cfg.robot.loaded.mass_kg, list(cfg.robot.loaded.center_of_gravity_mm)]
            arm.check_held = Mock(return_value=32.)
        options = {} if carrying else dict(preview_origin=start, preview_prefix=flow._approach_steps(start, pick, trial))
        geometry = flow._place_path(trial, pick, held, details=details, **options)
        return geometry, details['transfer_route']

    return flow, events, plan


def recorded_veto(pose):
    return bool(abs(pose[0]-228.818) < .01 and abs(pose[1]+35.927) < .01
                and abs(pose[2]-400.) < .01 and abs(np.rad2deg(pose[5])+30.053) < .01)


# D435 positions (m, rad), then the straight and outward vetoes (mm).
SPLITTER_TARGET = (319.12401110101047, -243.27226795065562, 83.90257816088115)
ID05_PICKUP = (.23189583271090487, .31135957451551366, .1893218087211811, -1.6344822016885183)


def splitter_at_wrist(*, preferred=0, direct=True, marker_id=5, target=SPLITTER_TARGET):
    """Recorded ID05 geometry, synthetic joint feedback and vetoes. Stop before descending."""
    flow, events, _ = id04(direct=direct, pickup=ID05_PICKUP, target=target)
    arm, cfg = flow.arm, flow.config
    sdk = arm.sdk
    flow.config = arm.config = sdk.config = cfg.model_copy(update={
        'vision': cfg.vision.model_copy(update={'marker_id': marker_id}),
        'motion': cfg.motion.model_copy(update={'clearance_transit_mm_s': 30.}),
        'gripper': cfg.gripper.model_copy(update={'tcp_to_pinch_mm': 0.}),
        'grasp': cfg.grasp.model_copy(update=dict(
            symmetric_180=True, marker_to_pinch_mm=(0., 0., -40.), closing_axis_tcp=(0., 1., 0.)))})
    arm.gripper_initialized = sdk.gripper_enabled = True
    sdk.j7 = np.deg2rad(19.622)
    sdk.pose[5] -= np.deg2rad(59.852)
    # Keep the offline wrist FK for J7-only turns and the reversible mapping for XYZ.
    cartesian_fk = sdk.get_forward_kinematics
    sdk.get_forward_kinematics = lambda q, **kw: (
        type(sdk).get_forward_kinematics(sdk, q, **kw) if not any(q[:6]) else cartesian_fk(q, **kw))
    flow.planned_grasp_flip = preferred  # CLI sends an integer, including zero.
    del flow._pregrasp
    obs = SimpleNamespace(pose=marker_pose(ID05_PICKUP[:3], ID05_PICKUP[3]), marker_id=marker_id)
    flow._go_to_observation = Mock(return_value=(arm.read_tcp_pose(), arm.clock()))
    flow.observe_rgb = Mock(return_value=(None, SimpleNamespace(center_px=np.array([320., 240.]))))
    flow.measure_center = Mock(return_value=(obs, SimpleNamespace(depth_m=.21, temporal_range_m=.0002)))
    flow._move_path = Mock(side_effect=ArmError('TEST_DESCENT'))
    flow._grip = Mock(side_effect=AssertionError('must not close'))
    return flow, events


def at_splitter_end(p):
    return np.linalg.norm(np.subtract(p[:3], [*SPLITTER_TARGET[:2], 400.])) < .01


@pytest.mark.parametrize('preferred,direct', [(0, True), (1, True), (0, False)])
def test_splitter_chooses_other_wrist_before_motion_and_rechecks_measured_chain(preferred, direct):
    flow, events = splitter_at_wrist(preferred=preferred, direct=direct)
    sdk = flow.arm.sdk
    sampled = []
    def limit(p, **kw):
        if at_splitter_end(p):
            sampled.append((bool(sdk.commands), np.rad2deg(p[5])))
            return 0, bool((p[5] > 0.) == preferred)
        return 0, False
    sdk.is_tcp_limit = limit
    with pytest.raises(ArmError, match='TEST_DESCENT'):
        flow._pick(preflight_placement=True)
    assert [c[0] for c in sdk.commands] == ['set_servo_angle']
    assert sampled[0][0] is False
    yaw = SPLITTER_TARGET[2] - 180. * preferred
    assert any(not moved and p == pytest.approx(yaw) for moved, p in sampled)
    assert any(moved and p == pytest.approx(yaw) for moved, p in sampled)
    choice, = [e for e in events if e['event'] == 'splitter_grasp_selected']
    assert choice['flipped'] is (not preferred)
    placement, = [e for e in events if e['stage'] == 'placement_preflight' and e['event'] == 'ended']
    release = np.array(placement['release_tcp_m'])
    assert placement['transfer_route']['turn_deg'] == pytest.approx(177.55, abs=.01)
    np.testing.assert_allclose(release[:3, 3], [*np.divide(SPLITTER_TARGET[:2], 1000.), ID05_PICKUP[2]-.04])
    assert np.rad2deg(sdk_pose(release)[5]) == pytest.approx(yaw)
    assert flow._move_path.call_args.args[0] == 'grasp_clearance'
    flow._grip.assert_not_called()


def test_nondirect_id05_both_endpoints_rejected_without_wrist_or_repeated_detours():
    flow, events = splitter_at_wrist(direct=False)
    sdk = flow.arm.sdk
    endpoints = []
    def limit(p, **kw):
        if at_splitter_end(p):
            endpoints.append(np.rad2deg(p[5]))
            return 0, True
        return 0, bool(p[1] < -138.)
    sdk.is_tcp_limit = limit
    with pytest.raises(ArmError, match='TCP_LIMIT.*两种'):
        flow._pick(preflight_placement=True)
    assert endpoints == pytest.approx([-96.09742184, 83.90257816])
    assert not sdk.commands and not flow._checked_stages
    assert not any(e['event'] == 'transfer_route_rejected' for e in events)
    flow._grip.assert_not_called()
    flow._move_path.assert_not_called()


def test_id05_projected_joint_branch_can_reject_first_grip_even_with_clear_endpoint():
    flow, events = splitter_at_wrist()
    sdk = flow.arm.sdk
    ik = sdk.get_inverse_kinematics
    # A projected negative J7 cannot cross Y=0. No hardware commands are permitted
    # for that grip. Every route must still be checked against the measured branch.
    def solve(p, **kw):
        if abs(p[1]) < 20. and kw['ref_angles'][6] < 0.:
            return 10, []
        return ik(p, **kw)
    sdk.get_inverse_kinematics = solve
    with pytest.raises(ArmError, match='TEST_DESCENT'):
        flow._pick(preflight_placement=True)
    assert len([e for e in events if e['event'] == 'splitter_forecast_rejected']) == 8
    assert [c[0] for c in sdk.commands] == ['set_servo_angle']
    assert np.rad2deg(sdk.j7) == pytest.approx(139.77, abs=.001)
    assert flow._transfer_screened
    flow._grip.assert_not_called()


@pytest.mark.parametrize('obstacle', ['endpoint', 'crossing'])
def test_nondirect_measured_veto_after_wrist_blocks_grasp_even_if_forecast_passed(obstacle):
    flow, events = splitter_at_wrist(direct=False)
    sdk = flow.arm.sdk
    sdk.is_tcp_limit = lambda p, **kw: (0, bool(sdk.commands and
        (p[1] < -138. if obstacle == 'endpoint' else abs(p[1]) < 20.)))
    with pytest.raises(ArmError, match='TCP_LIMIT'):
        flow._pick(preflight_placement=True)
    assert [c[0] for c in sdk.commands] == ['set_servo_angle']
    summary, = [e for e in events if e['event'] == 'transfer_routes_exhausted']
    assert summary['attempts'] == (0 if obstacle == 'endpoint' else 8)
    assert summary['target_tcp_limit'] is (obstacle == 'endpoint')
    assert not flow._checked_stages
    flow._move_path.assert_not_called()
    flow._grip.assert_not_called()


def test_splitter_does_not_substitute_for_other_objects():
    flow, events = splitter_at_wrist(marker_id=21)
    sdk = flow.arm.sdk
    sdk.is_tcp_limit = lambda p, **kw: (0, bool(at_splitter_end(p)))
    with pytest.raises(ArmError, match='TCP_LIMIT'):
        flow._pick(preflight_placement=True)
    assert not any(e['event'].startswith('splitter_') for e in events)
    flow._grip.assert_not_called()


def test_short_splitter_path_keeps_both_grips_and_screens_selected_stroke():
    flow, events = splitter_at_wrist(marker_id=4, target=(275., 250., -80.))
    sdk = flow.arm.sdk
    sdk.is_tcp_limit = lambda p, **kw: (0, bool(abs(p[1]-250.) < .01 and p[5] > 0.))
    with pytest.raises(ArmError, match='TEST_DESCENT'):
        flow._pick(preflight_placement=True)
    selected, = [e for e in events if e['event'] == 'splitter_grasp_selected']
    assert selected['flipped']
    report, = [e for e in events if e['event'] == 'transfer_route_selected']
    assert report['screened'] and report['strokes'] == 1
    assert report['distance_mm'] < 80 and report['turn_deg'] < 15


@pytest.mark.parametrize('after_turn', [False, True])
def test_id05_checks_final_vertical_approach_before_closing(after_turn):
    flow, _ = splitter_at_wrist()
    sdk = flow.arm.sdk
    sdk.is_tcp_limit = lambda p, **kw: (0, bool((sdk.commands or not after_turn)
        and abs(p[1]-SPLITTER_TARGET[1]) < .01 and 161. < p[2] < 178.))
    with pytest.raises(ArmError, match='TCP_LIMIT.*release_height'):
        flow._pick(preflight_placement=True)
    assert len(sdk.commands) == int(after_turn)
    flow._move_path.assert_not_called()
    flow._grip.assert_not_called()


def test_id05_no_second_command_after_failed_wrist_motion():
    flow, _ = splitter_at_wrist()
    sdk = flow.arm.sdk
    sdk.set_servo_angle = Mock(return_value=1)
    with pytest.raises(ArmError, match='SDK_ERROR.*set_servo_angle'):
        flow._pick(preflight_placement=True)
    sdk.set_servo_angle.assert_called_once()
    flow._move_path.assert_not_called()
    flow._grip.assert_not_called()


@pytest.mark.parametrize('problem,code', [('changed', 'CONTROLLER_PREVIEW_POSITION_CHANGED'),
                                         ('comm', 'SDK_ERROR'), ('cancel', 'JOB_CANCELED'),
                                         ('grip', 'GRIPPER_NOT_RELEASED')])
def test_splitter_does_not_flip_on_fault(problem, code):
    flow, events = splitter_at_wrist()
    sdk = flow.arm.sdk
    def limit(p, **kw):
        if not at_splitter_end(p):
            return 0, False
        if problem == 'changed':
            sdk.j7 += .1
        elif problem == 'cancel':
            flow.canceled = lambda: True
        elif problem == 'grip':
            sdk.grip -= 20.
        else:
            return 1, False
        return 0, True
    sdk.is_tcp_limit = limit
    with pytest.raises(ArmError, match=code):
        flow._pick(preflight_placement=True)
    assert not sdk.commands and not flow._checked_stages
    assert not any(e['event'] == 'splitter_grasp_selected' for e in events)
    flow._grip.assert_not_called()


RECORDINGS = [
    ((.04456759707922506, .30486796317179454, .18829650648923962, -1.604343655275557),
     [(197.345, -.146), (235.621, -3.092)]),
    ((.05122813860111336, .33683827564344293, .18929215368393514, -1.5392383071301405),
     [(201.920, 10.526), (239.242, 7.767)]),
]


@pytest.mark.parametrize('pickup,blocked', RECORDINGS)
def test_recorded_splitter_vetoes_have_matching_positions_and_turns(pickup, blocked):
    flow, events, plan = id04(target=SPLITTER_TARGET, pickup=pickup)
    flow.arm.sdk.is_tcp_limit = lambda p, **kw: (
        0, bool(min(np.linalg.norm(np.subtract(p[:2], xy)) for xy in blocked) < .01))
    _, report = plan()
    rejected = [e for e in events if e['event'] == 'transfer_route_rejected']
    assert len(rejected) == 4
    for event, xy in zip(rejected, [blocked[0]]*3 + [blocked[1]]):
        assert f'xyz_mm=[{xy[0]}, {xy[1]}, 400.0]' in event['reason']
    assert report['offset_mm'] == 20.
    flow.arm.sdk.set_position.assert_not_called()


@pytest.mark.parametrize('pickup,blocked', RECORDINGS)
@pytest.mark.parametrize('direct', [True, False])
def test_splitter_reroutes_between_two_blocked_tracks(pickup, blocked, direct):
    flow, events, plan = id04(target=SPLITTER_TARGET, pickup=pickup, direct=direct)
    sdk = flow.arm.sdk
    # Use finite regions, so a small change to the sampling grid cannot solve this.
    sdk.is_tcp_limit = lambda p, **kw: (0, bool(min(np.linalg.norm(np.subtract(p[:2], p0)) for p0 in blocked) < 12.))
    before, report = plan()
    assert report['style'] == 'offset_late' and report['screened'] and report['strokes'] == 2
    assert report['offset_mm'] == pytest.approx(20.)
    rejected = [e['style'] for e in events if e['event'] == 'transfer_route_rejected']
    assert rejected == ['sync', 'early', 'late', 'outward']
    after, recheck = plan(carrying=True)
    assert recheck['style'] == 'offset_late' and recheck['attempts'] == 1 and recheck['screened']
    np.testing.assert_allclose(after[-1], before[-1])
    np.testing.assert_allclose(after[-1][:2, 3]*1000., SPLITTER_TARGET[:2])
    assert not sdk.commands
    if direct:
        sdk.set_position.assert_not_called()


@pytest.mark.parametrize('direct', [True, False])
def test_splitter_alternate_turn_rechecks_and_stops_at_corner(direct):
    flow, events, plan = id04(target=SPLITTER_TARGET, pickup=RECORDINGS[-1][0], direct=direct)
    sdk = flow.arm.sdk
    # Synthetic attitude-dependent veto across both recorded Y crossings.
    sdk.is_tcp_limit = lambda p, **kw: (0, bool(abs(p[1]) < 20. and abs(np.rad2deg(p[5])) > 90.))
    before, choice = plan()
    assert choice['style'] == 'offset_reverse' and choice['turn_deg'] == pytest.approx(187.91, abs=.01)
    assert choice['screened'] and choice['strokes'] == 2
    assert not sdk.commands
    (lift, travel, target, _, release), recheck = plan(carrying=True)
    assert recheck['style'] == choice['style'] and recheck['attempts'] == 1 and recheck['screened']
    np.testing.assert_array_equal(target, travel[-1])
    np.testing.assert_array_equal(release, before[-1])
    np.testing.assert_allclose(release[:2, 3]*1000., SPLITTER_TARGET[:2])
    assert np.rad2deg(sdk_pose(release)[5]) == pytest.approx(SPLITTER_TARGET[2]-180.)
    assert not sdk.commands
    sdk.pose = sdk_pose(lift)
    sdk.set_position.reset_mock()
    flow._move_path('transfer', [(p, .04) for p in travel], .03, check_held=True)
    assert [call.kwargs['radius'] for call in sdk.set_position.call_args_list] == [0., -1., 0., -1.]
    np.testing.assert_allclose(sdk.pose, sdk_pose(target))


@pytest.mark.parametrize('target_blocked', [False, True])
def test_splitter_continuous_veto_band_still_blocks_grasp(target_blocked):
    flow, events, plan = id04(target=SPLITTER_TARGET, pickup=RECORDINGS[-1][0])
    sdk = flow.arm.sdk
    sdk.is_tcp_limit = lambda p, **kw: (0, bool(abs(p[1]) < 20. or (target_blocked and p[1] < -240.)))
    with pytest.raises(ArmError, match='TCP_LIMIT') as failure:
        plan()
    rejected = [e for e in events if e['event'] == 'transfer_route_rejected']
    if target_blocked:
        assert not rejected and '终点' in str(failure.value)
    else:
        assert len(rejected) > 4 and str(len(rejected)) + ' 条' in str(failure.value)
    summary, = [e for e in events if e['event'] == 'transfer_routes_exhausted']
    assert summary['target_tcp_limit'] is target_blocked
    assert summary['attempts'] == len(rejected)
    assert not flow._checked_stages and not sdk.commands
    sdk.set_position.assert_not_called()


@pytest.mark.parametrize('direct', [True, False])
def test_id04_rejection_before_close_and_measured_replan(direct):
    flow, events, plan = id04(direct=direct)
    arm = flow.arm
    sdk = arm.sdk
    sdk.is_tcp_limit = Mock(side_effect=lambda p, **kw: (0, recorded_veto(p)))
    before, choice = plan()
    assert choice['style'] == 'early' and choice['screened'] and choice['attempts'] == 2
    assert choice['strokes'] == 2 and choice['distance_mm'] == pytest.approx(589.98, abs=.01)
    assert choice['turn_deg'] == pytest.approx(172.29, abs=.01)
    rejected, = [e for e in events if e['event'] == 'transfer_route_rejected']
    assert rejected['before_grip'] and 'TCP_LIMIT' in rejected['reason']
    assert 'transfer' not in flow._checked_stages
    assert sum(recorded_veto(c.args[0]) for c in sdk.is_tcp_limit.call_args_list) == 1
    sdk.is_tcp_limit.reset_mock()
    sdk.set_position.reset_mock()
    after, confirmed = plan(carrying=True)
    assert confirmed['style'] == 'early' and confirmed['attempts'] == 1
    assert not confirmed['before_grip']
    assert len(sdk.is_tcp_limit.call_args_list) > 100
    assert not sdk.commands
    commands = strokes(flow._checked_stages['transfer'], [(p, .04) for p in after[1]], .03)
    assert len(commands) == 2
    np.testing.assert_array_equal(after[-1], before[-1])
    if direct:
        sdk.set_position.assert_not_called()
    else:
        # Firmware preview has exactly the same stop and through radii.
        checked = [c.kwargs['radius'] for c in sdk.set_position.call_args_list
                   if c.args[2] == pytest.approx(400.) and c.args[0] > 84.]
        assert checked == [0., -1., 0., -1.]


@pytest.mark.parametrize('failure', ['all', 'start', 'target', 'stale', 'collision', 'drift', 'cancel', 'sdk'])
def test_faults_cannot_authorize_descent_or_closure(failure):
    flow, events, _ = id04()
    arm = flow.arm
    sdk = arm.sdk
    flow._grip = Mock(side_effect=AssertionError('must not close'))

    def limit(p, **kw):
        if failure == 'start':
            return 0, True
        if failure == 'target':
            return 0, bool(abs(p[0]-319.124) < .01)
        if failure == 'all' and at_splitter_end(p):
            return 0, False  # Force every route to fail at an interior sample.
        if p[0] < 100.:
            return 0, False
        if failure == 'stale':
            arm.report_time -= 1.
        elif failure == 'collision':
            sdk.collision_sensitivity += 1
        elif failure == 'drift':
            sdk.pose[0] += 2.
        elif failure == 'cancel':
            flow.canceled = lambda: True
        elif failure == 'sdk':
            return 1, False
        return 0, True

    sdk.is_tcp_limit = limit
    codes = {'stale': 'ROBOT_REPORT_STALE', 'collision': 'SELF_COLLISION_CHECK_UNAVAILABLE',
             'drift': 'CONTROLLER_PREVIEW_POSITION_CHANGED', 'cancel': 'JOB_CANCELED', 'sdk': 'SDK_ERROR'}
    with pytest.raises(ArmError, match=codes.get(failure, 'TCP_LIMIT')):
        flow._pick(preflight_placement=True)
    rejected = [e['style'] for e in events if e['event'] == 'transfer_route_rejected']
    if failure == 'all':
        assert rejected == ['sync', 'early', 'late', 'outward', 'offset_late', 'offset_early',
                            'offset_reverse', 'outward_reverse']
    else:
        assert len(rejected) <= 1
    assert not flow._checked_stages and not sdk.commands
    sdk.set_position.assert_not_called()
    flow._grip.assert_not_called()


@pytest.mark.parametrize('direct', [True, False])
def test_approved_id04_sync_stops_at_midpoint_and_rechecks_second_half(direct):
    flow, events, plan = id04(direct=direct)
    arm = flow.arm
    sdk = arm.sdk
    (lift, travel, *_), choice = plan(carrying=True)
    assert choice['style'] == 'sync' and choice['strokes'] == 2
    assert len(travel) == 4
    sdk.pose = sdk_pose(lift)
    sdk.set_position.reset_mock()
    sdk.is_tcp_limit = lambda p, **kw: (0, recorded_veto(p))
    with pytest.raises(ArmError, match='TCP_LIMIT'):
        flow._move_path('transfer', [(p, .04) for p in travel], .03, check_held=True)
    assert sdk.set_position.call_count == 2
    assert [c.kwargs['radius'] for c in sdk.set_position.call_args_list] == [0., -1.]
    np.testing.assert_allclose(sdk.pose, sdk_pose(travel[1]))
    assert len([e for e in events if e['event'] == 'transfer_route_selected']) == 1
    assert not any(e['event'] == 'transfer_route_rejected' for e in events)


def test_ordinary_stroke_preserves_rate_without_extra_queries_or_stops():
    flow, _, plan = id04(target=(253., 102., -13.8074))
    arm = flow.arm
    arm.sdk.is_tcp_limit = Mock(return_value=(0, False))
    (lift, travel, *_), result = plan(carrying=True)
    assert result['style'] == 'sync' and result['strokes'] == 1 and not result['screened']
    assert not any(c.args[0][0] > 84. for c in arm.sdk.is_tcp_limit.call_args_list)
    arm.sdk.pose = sdk_pose(lift)
    arm.wait_until_motion_complete = Mock(wraps=arm.wait_until_motion_complete)
    flow._move_path('transfer', [(p, .04) for p in travel], .03, check_held=True)
    arm.wait_until_motion_complete.assert_called_once()
    assert all(c.kwargs['speed'] == 40. and c.kwargs['mvacc'] == 30.
               for c in arm.sdk.set_position.call_args_list)


def test_joint_excursion_inside_a_short_leg_promotes_all_samples_and_splits():
    flow, _, plan = id04(target=(253., 102., -13.8074))
    sdk = flow.arm.sdk
    solve = sdk.get_inverse_kinematics
    def swing(pose, **kw):
        code, q = solve(pose, **kw)
        # A large J7 excursion peaks between endpoints, then returns.
        progress = np.clip((pose[0] - 83.54187) / (253. - 83.54187), 0., 1.)
        q[-1] = np.deg2rad(145.) * np.sin(np.pi * progress)
        return code, q
    sdk.get_inverse_kinematics = swing
    sdk.is_tcp_limit = Mock(return_value=(0, False))
    _, result = plan()
    assert result['screened'] and result['joint_span_deg'] > 140. and result['strokes'] == 2
    xs = [c.args[0][0] for c in sdk.is_tcp_limit.call_args_list if c.args[0][0] > 84.]
    assert len(xs) > 50 and xs[0] < 88. and xs[-1] == pytest.approx(253.)
    sdk.get_inverse_kinematics = solve
    sdk.is_tcp_limit.reset_mock()
    _, result = plan(carrying=True)
    assert result['screened'] and result['joint_span_deg'] < 10.
    assert any(c.args[0][0] > 250. for c in sdk.is_tcp_limit.call_args_list)


@pytest.mark.parametrize('turn', [178.99, 179.001, 180., -179.99])
def test_near_half_turn_stops_in_middle_not_after_three_quarters(turn):
    flow, _, plan = id04(target=(319.124, -243.272, -103.8074 + turn))
    (_, travel, *_), report = plan(carrying=True)
    assert report['strokes'] == 2
    assert len(travel) == 4
    assert [p.through for p in flow._checked_stages['transfer']] == [True, False, True, False]


@pytest.mark.parametrize('turn', [0., -179.98, 180., 72.])
def test_corners_keep_height_turn_direction_and_reach(turn):
    start = transform(np.eye(3), [.08354, .29763, .4])
    goal = transform(Rotation.from_euler('z', turn, degrees=True).as_matrix(), [.31912, -.24327, .4])
    corners = dict(transfer_corners(start, goal))
    assert set(corners) == ({'outward'} if turn == 0. else {'outward', 'early', 'late'})
    for corner in corners.values():
        assert corner[2, 3] == goal[2, 3]
        assert rotation_error(start, corner) + rotation_error(corner, goal) == pytest.approx(np.deg2rad(abs(turn)))
        assert np.linalg.norm(corner[:2, 3]) <= max(np.linalg.norm(p[:2, 3]) for p in (start, goal))
        for t in np.linspace(0., 1., 31):
            old = (1.-t)*start + t*goal
            new = old + (1.-abs(2.*t-1.)) * (corner - .5*(start+goal))
            assert np.linalg.norm(new[:2, 3]) >= np.linalg.norm(old[:2, 3]) - 1e-12


@pytest.mark.parametrize('turn', [0., 90., 164., 166., 172., -172., 180.])
def test_splitter_candidates_are_bounded_and_reverse_only_near_half_turn(turn):
    start = transform(Rotation.from_euler('x', 180., degrees=True).as_matrix(), [.051, .337, .4])
    goal = transform(Rotation.from_euler('xyz', [180., 0., turn], degrees=True).as_matrix(), [.319, -.243, .4])
    midpoint = .5 * (start[:2, 3] + goal[:2, 3])
    corners = dict(transfer_corners(start, goal, splitter=True))
    assert ('offset_reverse' in corners) == (abs(turn) >= 165.)
    assert not any(name.endswith('_reverse') for name, _ in transfer_corners(start, goal))
    for name, p in corners.items():
        assert np.linalg.norm(p[:2, 3] - midpoint) <= .040 + 1e-12
        assert np.all(abs(p[:2, 3]-midpoint) <= abs(goal[:2, 3]-midpoint))
        assert np.linalg.norm(p[:2, 3]) <= max(np.linalg.norm(q[:2, 3]) for q in (start, goal))
        assert p[2, 3] == .4
        np.testing.assert_allclose(p[:3, 2], [0., 0., -1.], atol=1e-12)
        total = np.rad2deg(rotation_error(start, p) + rotation_error(p, goal))
        expected = 360. - abs(turn) if name.endswith('_reverse') else abs(turn)
        assert total == pytest.approx(expected, abs=1e-6)
    tilted = start.copy()
    tilted[:3, :3] = Rotation.from_euler('x', 179., degrees=True).as_matrix()
    assert not any(k.endswith('_reverse') for k, _ in transfer_corners(tilted, goal, splitter=True))


@pytest.mark.parametrize('violation', ['offset', 'height', 'endpoint'])
def test_validate_actual_transfer_points_before_any_command(violation):
    start = transform(np.eye(3), [.05, .3, .4])
    goal = transform(np.eye(3), [.05, -.3, .4])
    corner = transform(np.eye(3), [.09, 0., .4])
    assert transfer_metrics(start, goal, [corner, goal])['offset_mm'] == 40.
    end = goal.copy()
    if violation == 'offset':
        corner[0, 3] += .00001
    elif violation == 'height':
        corner[2, 3] -= .001
    else:
        end[0, 3] += .001
    with pytest.raises(ArmError, match='INVALID_TRANSFER_PATH'):
        transfer_metrics(start, goal, [corner, end])


def test_held_recheck_replaces_newly_blocked_preference_without_moving():
    flow, _, plan = id04(target=SPLITTER_TARGET, pickup=RECORDINGS[-1][0])
    sdk = flow.arm.sdk
    blocked = RECORDINGS[-1][1]
    sdk.is_tcp_limit = lambda p, **kw: (0, bool(min(np.linalg.norm(np.subtract(p[:2], xy)) for xy in blocked) < 12.))
    before, first = plan()
    assert first['style'] == 'offset_late'
    sdk.is_tcp_limit = lambda p, **kw: (0, bool(abs(p[1]) < 20. and abs(np.rad2deg(p[5])) > 90.))
    after, checked = plan(carrying=True)
    assert checked['style'] == 'offset_reverse' and checked['attempts'] > 1 and checked['screened']
    assert checked['strokes'] == 2 and flow.arm.check_held.called
    np.testing.assert_array_equal(before[-1], after[-1])
    sdk.set_position.assert_not_called()
    assert not sdk.commands


@pytest.mark.parametrize('expected', ['late', 'outward'])
def test_alternate_geometry_preserves_final_target_and_speed(expected):
    flow, _, plan = id04()
    sdk = flow.arm.sdk
    center = np.array([201.333, 27.178])
    # A physical exclusion across the straight chord requires a real XY bend.
    # A yaw-dependent veto can be resolved without changing the XY line.
    def veto(p, **kw):
        near = np.linalg.norm(p[:2] - center) < 10.
        return 0, bool(near and (expected == 'outward' or np.rad2deg(p[5]) < 0.))
    sdk.is_tcp_limit = veto
    (lift, travel, _, _, release), result = plan(carrying=True)
    assert result['style'] == expected and result['strokes'] == 2
    np.testing.assert_allclose(release[:2, 3], [.319124, -.243272], atol=1e-8)
    assert all(p[2, 3] == .4 for p in travel)
    sdk.pose = sdk_pose(lift)
    flow._move_path('transfer', [(p, .04) for p in travel], .03, check_held=True)
    assert all(c.kwargs['speed'] == 40. for c in sdk.set_position.call_args_list)
    np.testing.assert_allclose(sdk.pose, sdk_pose(travel[-1]))


def test_trial_fallback_to_original_geometry_still_checks_tcp_after_ik_rejection():
    flow, _, plan = id04(target=(253., 102., -13.8074))
    sdk = flow.arm.sdk
    inverse = sdk.get_inverse_kinematics
    def ik(p, **kw):
        if abs(p[0]-168.27) < 2. and abs(np.rad2deg(p[5])-121.19) < 1.:
            return 10, []
        return inverse(p, **kw)
    sdk.get_inverse_kinematics = ik
    _, before = plan()
    assert before['style'] == 'early'
    sdk.get_inverse_kinematics = inverse
    sdk.is_tcp_limit = Mock(side_effect=lambda p, **kw: (
        0, bool(abs(p[0]-168.27) < 2. and np.rad2deg(p[5]) > 128.)))
    _, after = plan(carrying=True)
    assert after['style'] == 'sync' and after['attempts'] == 2 and after['screened']
    assert any(c.args[0][0] == pytest.approx(253.) for c in sdk.is_tcp_limit.call_args_list)
    sdk.set_position.assert_not_called()


def test_held_feedback_loss_during_retry_is_terminal():
    flow, events, plan = id04()
    sdk = flow.arm.sdk
    def limit(p, **kw):
        if recorded_veto(p):
            flow.arm.check_held.side_effect = ArmError('GRIPPER_HOLD_LOST')
            return 0, True
        return 0, False
    sdk.is_tcp_limit = limit
    with pytest.raises(ArmError, match='GRIPPER_HOLD_LOST'):
        plan(carrying=True)
    assert [e['style'] for e in events if e['event'] == 'transfer_route_rejected'] == ['sync']
    sdk.set_position.assert_not_called()
    assert not sdk.commands
