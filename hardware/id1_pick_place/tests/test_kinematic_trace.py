"""Model-free controller boundary tests. Never connect to a device."""
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from arm.geometry import ArmError
from arm.xarm import sdk_pose
from test_observation_replan import screen_bench, moves


def test_nominal_turn_seeds_j7_only_and_still_checks_fk():
    flow, _ = screen_bench(True)
    arm = flow.arm
    start = arm.read_tcp_pose()
    original = arm.read_joint_angles()
    end = start.copy()
    end[:3,:3] = start[:3,:3] @ Rotation.from_euler('z', -.125).as_matrix()
    calls = []
    def solve(pose, ref_angles, **kw):
        calls.append(ref_angles)
        return 0, ref_angles
    arm.sdk.get_inverse_kinematics = solve
    def forward(q, **kw):
        pose = start.copy()
        pose[:3, :3] = start[:3, :3] @ Rotation.from_euler('z', q[6] - original[6]).as_matrix()
        return 0, sdk_pose(pose)
    arm.sdk.get_forward_kinematics = Mock(side_effect=forward)
    rows = arm._continuous_chain(start, original, [('ID 02 pregrasp_rotation', end, .04, .03)], live=False)
    assert rows[0]['samples'] == len(calls) == arm.sdk.get_forward_kinematics.call_count
    np.testing.assert_allclose(np.array(calls)[:,:6], np.zeros((len(calls),6)))
    assert calls[-1][6] == pytest.approx(original[6] - .125)
    assert not arm.sdk.commands


@pytest.mark.parametrize('result', ['solved', 'ik10', 'communication'])
def test_static_veto_stays_fatal_despite_secondary_ik_diagnosis(result):
    flow, events = screen_bench(True)
    arm = flow.arm
    arm.emit = events.append
    sdk = arm.sdk
    goal = arm.read_tcp_pose()
    goal[0, 3] += .012
    sdk.is_tcp_limit = lambda p, **kw: (0, bool(p[0] > 189.))
    solve = sdk.get_inverse_kinematics
    def inverse(pose, **kw):
        if pose[0] > 189. and result != 'solved':
            return (10 if result == 'ik10' else 1), []
        return solve(pose, **kw)
    sdk.get_inverse_kinematics = inverse
    with pytest.raises(ArmError, match='SDK_ERROR' if result == 'communication' else 'TCP_LIMIT'):
        arm.plan_direct_chain([('observation_move', goal, .04, .03)])
    assert not sdk.commands
    if result != 'communication':
        probe, = [e for e in events if e['event'] == 'static_veto_ik_diagnostic']
        assert probe['outcome'] == ('continuous' if result == 'solved' else 'ik_rejected')
        assert probe['seed_rad'][0] == pytest.approx((sdk.pose[0]+8.)/10000.)


def test_actual_wrist_may_differ_from_seed_without_changing_next_start():
    flow, events = screen_bench(True)
    arm = flow.arm
    arm.initialized = True
    sdk = arm.sdk
    sdk.pose[2] = 400.
    goal = arm.read_tcp_pose()
    goal[0, 3] += .004
    flow._move('observation_move', goal, speed=.04, acceleration=.03)
    row = events[-1]
    assert row['event'] == 'ended' and len(moves(arm)) == 1
    assert row['live_ik_end_rad'][0] == pytest.approx(sdk_pose(goal)[0]/10000.)
    assert row['actual_joints_rad'][0] == 0.
    np.testing.assert_allclose(row['actual_minus_ik_deg'],
                               np.degrees(np.subtract(row['actual_joints_rad'], row['live_ik_end_rad'])))
    # Next stroke must start from actual feedback, never the diagnostic prediction.
    sdk.get_inverse_kinematics = Mock(wraps=sdk.get_inverse_kinematics)
    goal[0, 3] += .004
    flow._move('observation_move', goal, speed=.04, acceleration=.03)
    assert sdk.get_inverse_kinematics.call_args_list[0].kwargs['ref_angles'] == row['actual_joints_rad']
