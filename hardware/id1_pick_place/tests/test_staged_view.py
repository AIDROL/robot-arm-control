"""Optional empty observation staging only. No devices or real motion."""
from unittest.mock import Mock

import numpy as np
import pytest

from arm.geometry import ArmError
from test_observation_replan import SCREEN_XY, screen_bench, moves


@pytest.mark.parametrize("case", ["clear", "veto", "fault", "lost_open", "cancel", "bad_tail", "early"])
def test_empty_crossing_stops_and_rechecks_from_feedback(case):
    flow, events = screen_bench(True)
    flow.staged_view = True
    arm = flow.arm
    sdk = arm.sdk
    start = arm.read_tcp_pose()
    target = next(flow._observation_paths(start, SCREEN_XY))[-1]
    mid = (target[:2, 3] + start[:2, 3]) * 500.
    at_mid = lambda: np.linalg.norm(sdk.pose[:2] - mid) < .01
    initial = sdk.get_servo_angle
    def measured(**kwargs):
        if at_mid():
            return 0, [.012] + [0.] * 6
        return initial(**kwargs)
    sdk.get_servo_angle = measured
    original = sdk.get_inverse_kinematics
    measured_seeds = []
    def solve(p, **kw):
        if case == 'bad_tail' and p[1] > 110.:
            return 10, []
        if at_mid():
            measured_seeds.append(kw['ref_angles'])
        return original(p, **kw)
    sdk.get_inverse_kinematics = solve
    def limit(p, **kw):
        if p[1] > (-160. if case == 'early' else 40.):
            if at_mid() and case == 'fault':
                return 1, False
            return 0, bool(case == 'veto' or sdk.pose[1] < -160.)
        return 0, False
    sdk.is_tcp_limit = limit
    if case == 'lost_open':
        status = arm.gripper_status
        arm.gripper_status = lambda: dict(status(), position_mm=30.) if at_mid() else status()
    if case == 'cancel':
        flow.canceled = at_mid
    if case == 'clear':
        actual, _ = flow._go_to_observation(SCREEN_XY, gripper_needed=True)
        np.testing.assert_allclose(actual, target, atol=1e-7)
        assert measured_seeds[0][0] == pytest.approx(.012)
        assert len([e for e in events if e['event'] == 'empty_view_midpoint']) == 1
    else:
        code = {'veto': 'TCP_LIMIT', 'fault': 'SDK_ERROR', 'lost_open': 'GRIPPER_NOT_RELEASED',
                'cancel': 'JOB_CANCELED', 'bad_tail': 'CONTROLLER_PREVIEW_REJECTED',
                'early': 'OBSERVATION_PATH_REJECTED'}[case]
        with pytest.raises(ArmError, match=code):
            flow._go_to_observation(SCREEN_XY, gripper_needed=True)
        if case in ('bad_tail', 'early'):
            assert not sdk.commands
        else:
            assert at_mid() and moves(arm)[-1][2] == pytest.approx(400.)
            assert max(p[1] for p in moves(arm)) <= mid[1] + 1e-6
    assert not arm.carrying and not flow.object_gripped
    assert not any(e['stage'] == 'close' for e in events)


def test_optional_staging_never_changes_an_accepted_path():
    flow, events = screen_bench(True)
    flow.staged_view = True
    arm = flow.arm
    arm.sdk.is_tcp_limit = Mock(return_value=(0, False))
    flow._go_to_observation(SCREEN_XY, gripper_needed=True)
    assert not any(e['event'] == 'empty_view_midpoint' for e in events)


@pytest.mark.parametrize("flag", ["gripped", "carrying", "pending", "contact"])
def test_no_midpoint_check_or_move_with_load_or_ambiguous_state(flag):
    flow, _ = screen_bench(True)
    flow.staged_view = True
    arm = flow.arm
    current = arm.read_tcp_pose()
    target = next(flow._observation_paths(current, SCREEN_XY))[-1]
    seed = arm.read_joint_angles()
    flow.object_gripped = flag == 'gripped'
    arm.carrying = flag == 'carrying'
    arm._gripper_command_pending = flag == 'pending'
    arm._at_contact = flag == 'contact'
    arm._continuous_chain = Mock(side_effect=AssertionError("unexpected forecast"))
    with pytest.raises(ArmError, match='INVALID_OBSERVATION_PREVIEW'):
        flow._plan_empty_midpoint(current, SCREEN_XY, (target, seed), {})
    assert not arm.sdk.commands and not flow._checked_stages


@pytest.mark.parametrize("args", [["check", "--staged-view"], ["run", "--staged-view"]])
def test_staging_requires_authorized_five_tag_batch(args):
    import id1_task
    with pytest.raises(SystemExit) as failed:
        id1_task.main(args)
    assert failed.value.code == 2
