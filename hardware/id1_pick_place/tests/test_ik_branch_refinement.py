"""Guard the original sample span when a seeded IK reply changes branches."""
from unittest.mock import Mock

import numpy as np
import pytest

from arm.config import offline_config
from arm.geometry import ArmError
from arm.offline import replay


@pytest.fixture
def branch():
    arm, _ = replay(offline_config())
    arm.supervised = True
    arm.diagnose_remote_tcp = False
    arm.chain_canceled = lambda: False
    sdk = arm.sdk
    sdk.version_number = (2, 8, 2)
    sdk.set_position = Mock(return_value=0)
    start = arm.read_tcp_pose()
    goal = start.copy()
    goal[0, 3] += .004
    x = sdk.pose[0]
    # J1 encodes X. The first solve additionally returns a discontinuous J7.
    sdk.get_inverse_kinematics = Mock(side_effect=[
        (0, [.12, 0., 0., 0., 0., 0., -.6]),
        (0, [.06] + [0.] * 6),
        (0, [.12] + [0.] * 6),
    ])
    sdk.get_forward_kinematics = Mock(side_effect=lambda q, **kw: (0, [x + q[0] / .03, *sdk.pose[1:]]))
    sdk.is_tcp_limit = Mock(return_value=(0, False))
    events = []
    arm.emit = events.append
    yield arm, start, goal, events
    assert not arm.activated and not sdk.commands
    assert all(c.kwargs['only_check_type'] in (1, 2, 3) for c in sdk.set_position.call_args_list)


@pytest.mark.parametrize("live", [True, False])
def test_midpoint_reseeds_original_goal_without_commanding_it(branch, live):
    arm, start, goal, events = branch
    sdk = arm.sdk
    if live:
        q = arm.check_path([start, goal])
        assert q == pytest.approx([.12] + [0.] * 6)
        sdk.set_position.assert_not_called()
    else:
        segment, = arm.preview_cartesian_chain([('observation', goal, .02, .03)])
        assert segment['ik_seed_refined'] and segment['samples'] == 2
        assert segment['peak_joint_step_rad'] == pytest.approx(.12)
        sdk.set_position.assert_called_once()
        assert sdk.set_position.call_args.args[0] == pytest.approx(sdk.pose[0] + 4.)
    calls = sdk.get_inverse_kinematics.call_args_list
    assert [c.args[0][0] - sdk.pose[0] for c in calls] == pytest.approx([4., 2., 4.])
    np.testing.assert_allclose([c.kwargs['ref_angles'] for c in calls],
                               [[0.] * 7, [0.] * 7, [.06] + [0.] * 6])
    assert [c.args[0][0] for c in sdk.get_forward_kinematics.call_args_list] == pytest.approx([.06, .12])
    assert sum(e['event'] == 'ik_seed_refinement' for e in events) == 1


def test_second_branch_change_in_one_leg_does_not_trigger_another_refinement(branch):
    arm, start, goal, events = branch
    goal[0, 3] += .004  # Two original 4 mm samples.
    sdk = arm.sdk
    sdk.get_inverse_kinematics.side_effect = [
        (0, [q] + [0.] * 6) for q in (.6, .06, .12, .6)]
    with pytest.raises(ArmError, match='IK_BRANCH_CHANGE'):
        arm.check_path([start, goal])
    assert sdk.get_inverse_kinematics.call_count == 4
    assert sdk.get_inverse_kinematics.call_args.kwargs['ref_angles'][0] == pytest.approx(.12)
    assert sum(e['event'] == 'ik_seed_refinement' for e in events) == 1
    sdk.set_position.assert_not_called()


@pytest.mark.parametrize('axis', [0, 2, 4, 6])
@pytest.mark.parametrize('sign', [1., -1.])
def test_recover_only_principal_angles_of_multiturn_joints(branch, axis, sign):
    arm, _, _, _ = branch
    prior = sign * np.eye(7)[axis] * (np.pi - .005)
    raw = -prior
    q = arm._continuous_ik_angles(prior, raw)
    assert (q - prior)[axis] == pytest.approx(sign * .01)
    arm.sdk.is_joint_limit = lambda angles, **kw: (0, bool(abs(angles[axis]) > np.pi))
    with pytest.raises(ArmError, match='JOINT_LIMIT'):
        arm._continuous_ik_angles(prior, raw)


@pytest.mark.parametrize('count', [2, 4])
def test_adaptive_chain_can_refine_separate_intervals(branch, count):
    arm, start, goal, events = branch
    arm.continuous_paths = True
    motion = arm.config.motion.model_copy(update={'adaptive_observation': True})
    arm.config = arm.config.model_copy(update={'motion': motion})
    goal[0, 3] += .004*(count-1)
    arm.sdk.get_inverse_kinematics.side_effect = [
        (0, [.12*i + x] + [0.] * 6) for i in range(count) for x in (.6, .06, .12)]
    if count == 2:
        assert arm.check_path([start, goal])[0] == pytest.approx(.24)
    else:
        with pytest.raises(ArmError, match='IK_BRANCH_CHANGE'):
            arm.check_path([start, goal])
        assert arm.sdk.get_inverse_kinematics.call_count == 10
    assert sum(e['event'] == 'ik_seed_refinement' for e in events) == min(3, count)
    arm.sdk.set_position.assert_not_called()


@pytest.mark.parametrize('fault, code, attempts', [
    ('original_span', 'IK_BRANCH_CHANGE', 3),
    ('second_half', 'IK_BRANCH_CHANGE', 3),
    ('midpoint_jump', 'IK_BRANCH_CHANGE', 2),
    ('midpoint_fk', 'IK_FK_MISMATCH', 2),
    ('midpoint_joint', 'JOINT_LIMIT', 2),
    ('midpoint_tcp', 'TCP_LIMIT', 1),
    ('unreachable', 'returned 10', 3),
    ('remote', 'IK_BRANCH_CHANGE', 1),
])
def test_branch_refinement_preserves_limits_and_single_retry(branch, fault, code, attempts):
    arm, start, goal, events = branch
    sdk = arm.sdk
    midpoint, final = .06, .12
    if fault == 'original_span':
        midpoint, final = .10, .20  # Both halves fit. The original step does not.
        sdk.get_forward_kinematics.side_effect = lambda q, **kw: (0, [sdk.pose[0] + 20*q[0], *sdk.pose[1:]])
    elif fault == 'second_half':
        final = -.12  # Full span fits, but the step from the midpoint does not.
    elif fault == 'midpoint_jump':
        midpoint = .25
    elif fault == 'midpoint_fk':
        sdk.get_forward_kinematics.side_effect = lambda q, **kw: (0, [sdk.pose[0] + 50., *sdk.pose[1:]])
    elif fault == 'midpoint_joint':
        sdk.is_joint_limit = lambda q, **kw: (0, q[0] == .06)
    elif fault == 'midpoint_tcp':
        sdk.is_tcp_limit.side_effect = lambda pose, **kw: (0, bool(abs(pose[0] - sdk.pose[0] - 2.) < .001))
    elif fault == 'remote':
        arm.diagnose_remote_tcp = True
        arm.initialized = True
    sdk.get_inverse_kinematics.side_effect = [
        (0, [.6] + [0.] * 6), (0, [midpoint] + [0.] * 6),
        (10, []) if fault == 'unreachable' else (0, [final] + [0.] * 6)]
    with pytest.raises(ArmError, match=code):
        arm.check_path([start, goal])
    assert sdk.get_inverse_kinematics.call_count == attempts
    assert sum(e['event'] == 'ik_seed_refinement' for e in events) == int(fault != 'remote')
    sdk.set_position.assert_not_called()
