"""Offline numerical checks. No robot SDK, camera or control interface."""
from unittest.mock import Mock

import mujoco as mj
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from arm.geometry import rotation_error, transform
from arm.sim_joint import CALIBRATION, SimJointPlanner, SimPlanError


# ID05 settled lift, 20261222T061725Z. Joints only, no connection to the bench.
Q = np.array([-.279762, -.403356, -.345293, 1.297163, -.136852, 1.678209, -.62915])


@pytest.fixture(scope="module")
def planner():
    return SimJointPlanner(calibrated=CALIBRATION.is_file())


def test_dense_fk_matches_mujoco_attachment_and_172mm_extension(planner):
    m, d = planner.model, planner.data
    qs = np.random.default_rng(3).uniform(planner.low + .05, planner.high - .05, (24, 7))
    for q, pose in zip(qs, planner._fk_rows(qs)):
        d.qpos[:] = q
        mj.mj_fwdPosition(m, d)
        site = m.site("attachment_site").id
        r = d.site_xmat[site].reshape(3, 3).copy()
        p = d.site_xpos[site] - d.body("link_base").xpos + .172 * r[:, 2]
        np.testing.assert_allclose(pose, transform(r, p), atol=2e-14)
        np.testing.assert_allclose(pose, planner.fk(q), atol=2e-14)


def test_synchronized_quintic_real_fk_rates_and_joint_margin(planner):
    a = planner.fk(Q)
    b = a.copy()
    b[:3, 3] = [-.045, -.48, .4]
    rv = np.array([0., 0., .73])
    b[:3, :3] = a[:3, :3] @ Rotation.from_rotvec(rv).as_matrix()
    traj = planner.plan(Q, b, dt_s=.01, speed_m_s=.08, linear_acc_m_s2=.017,
                        joint_speed_rad_s=.14, joint_acc_rad_s2=.051)
    np.testing.assert_array_equal(traj.q_rad[0], Q)
    np.testing.assert_allclose(np.diff(traj.t_s), .01, atol=1e-12)
    u = traj.t_s / traj.t_s[-1]
    s = 10*u**3 - 15*u**4 + 6*u**5
    ref = traj.reference_m
    np.testing.assert_allclose(ref[:, :3, 3], a[:3, 3] + s[:, None]*(b[:3, 3]-a[:3, 3]), atol=1e-12)
    np.testing.assert_allclose(ref[:, :3, :3], a[:3, :3] @ Rotation.from_rotvec(s[:, None]*rv).as_matrix(),
                               atol=1e-12)
    for i in range(0, len(u), 75):
        np.testing.assert_allclose(traj.tcp_m[i], planner.fk(traj.q_rad[i]), atol=1e-12)
    vq = np.diff(traj.q_rad, axis=0) / .01
    vp = np.diff(traj.tcp_m[:, :3, 3], axis=0) / .01
    assert np.abs(vq).max() <= .14 and np.abs(np.diff(vq, axis=0)).max() / .01 <= .051
    assert np.max(np.linalg.norm(vp, axis=1)) <= .08
    assert np.max(np.linalg.norm(np.diff(vp, axis=0), axis=1)) / .01 <= .017
    assert np.max(np.abs(vq[[0, -1]])) < 1e-4
    assert traj.metrics["max_position_error_mm"] < .10
    assert traj.metrics["max_orientation_error_deg"] < .05
    assert traj.metrics["min_joint_margin_deg"] >= 1.
    assert not traj.metrics["hardware_authorized"]


def test_measured_start_and_two_vertical_segments_have_no_jump(planner):
    first = planner.fk(Q)
    first[:3, 3] += [.002, -.001, -.0003]
    first[:3, :3] = Rotation.from_rotvec([.003, .002, .001]).as_matrix() @ first[:3, :3]
    target = first.copy()
    target[2, 3] = .19
    first_leg = planner.plan(Q, target, mode="vertical", measured_start=first)
    np.testing.assert_allclose(first_leg.tcp_m[0], first, atol=1e-13)
    np.testing.assert_array_equal(first_leg.q_rad[0], Q)
    assert 2 < first_leg.metrics["start_model_gap_mm"] < 3
    second = first_leg.tcp_m[-1].copy()
    second[2, 3] -= .04
    leg = planner.plan(first_leg.q_end, second, measured_start=first_leg.tcp_m[-1],
                       mode="vertical", speed_m_s=.005)
    np.testing.assert_allclose(leg.alignment, first_leg.alignment, atol=1e-12)
    np.testing.assert_array_equal(first_leg.q_end, leg.q_rad[0])
    np.testing.assert_allclose(leg.tcp_m[0], first_leg.tcp_m[-1], atol=1e-12)
    assert np.max(np.linalg.norm(leg.tcp_m[:, :2, 3] - second[:2, 3], axis=1)) < .0001
    assert np.all(np.diff(leg.reference_m[:, 2, 3]) <= 0)
    assert leg.metrics["peak_linear_speed_m_s"] <= .005


def test_only_j7_turns_and_does_not_wrap_through_a_stop(planner):
    q = Q.copy()
    q[6] = np.deg2rad(-350.)
    start = planner.fk(q)
    for angle in (65., -12.):
        goal = start.copy()
        goal[:3, :3] = start[:3, :3] @ Rotation.from_euler("z", angle, degrees=True).as_matrix()
        if angle < 0:
            with pytest.raises(SimPlanError, match="JOINT_MARGIN") as caught:
                planner.plan(q, goal, mode="wrist")
            assert caught.value.details["axis"] == 7
            continue
        traj = planner.plan(q, goal, mode="wrist", joint_speed_rad_s=.21, joint_acc_rad_s2=.03)
        assert np.all(traj.q_rad[:, :6] == q[:6])
        assert traj.q_end[6] == pytest.approx(q[6] + np.deg2rad(angle))
        assert np.max(np.abs(traj.tcp_m[:, :3, 3] - start[:3, 3])) < 1e-12
        assert traj.metrics["peak_joint_speed_rad_s"] <= .21
        assert traj.metrics["peak_joint_acc_rad_s2"] <= .03


def test_reject_invalid_or_unreachable_targets_and_misregistration(planner):
    start = planner.fk(Q)
    goal = start.copy()
    goal[0, 3] += .002
    for mode, code in (("vertical", "NOT_VERTICAL"), ("wrist", "NOT_WRIST_ROTATION")):
        with pytest.raises(SimPlanError, match=code):
            planner.plan(Q, goal, mode=mode)
    with pytest.raises(SimPlanError, match="INVALID_PLAN_OPTIONS"):
        planner.plan(Q, start, dt_s=0.)
    with pytest.raises(SimPlanError, match="INVALID_JOINTS"):
        planner.plan([0., np.nan], start)
    with pytest.raises(SimPlanError, match="INVALID_TRANSFORM"):
        planner.plan(Q, np.zeros((4, 4)))
    with pytest.raises(SimPlanError, match="JOINT_MARGIN"):
        planner.plan([0., -2.04, *Q[2:]], start)
    goal[0, 3] += .005
    with pytest.raises(SimPlanError, match="MODEL_START_MISMATCH"):
        planner.plan(Q, start, measured_start=goal)
    goal[0, 3] = 1.5
    with pytest.raises(SimPlanError, match="IK_NOT_CONVERGED|IK_BRANCH_CHANGE|JOINT_MARGIN"):
        planner.plan(Q, goal)
    goal[2, 3] = -.04
    with pytest.raises(SimPlanError, match="WORKSPACE_BOUNDARY"):
        planner.plan(Q, goal)


def test_refine_uses_local_feedback_and_does_not_modify_seed(planner):
    target = planner.fk(Q)
    seed = Q.copy()
    bias = np.array([.001, -.002, .002, .001, -.003, .001, -.002])
    feedback = Mock(side_effect=lambda q: planner.fk(q + bias))
    q = planner.refine(seed, target, feedback)
    assert 2 <= feedback.call_count <= 5
    np.testing.assert_array_equal(seed, Q)
    actual = planner.fk(q + bias)
    assert np.linalg.norm(actual[:3, 3] - target[:3, 3]) <= .00012
    assert np.degrees(rotation_error(actual, target)) <= .05
    assert 0 < np.max(abs(q - seed)) <= .03
    np.testing.assert_array_equal(planner.refine(seed, target, planner.fk), seed)


def test_refine_rejects_stale_large_or_invalid_feedback(planner):
    target = planner.fk(Q)
    stale = target.copy()
    stale[1, 3] += .002
    with pytest.raises(SimPlanError, match="FK_NOT_CONVERGED"):
        planner.refine(Q, target, lambda _: stale)
    stale[1, 3] += .005
    with pytest.raises(SimPlanError, match="FK_FEEDBACK_MISMATCH"):
        planner.refine(Q, target, lambda _: stale)
    with pytest.raises(SimPlanError, match="INVALID_TRANSFORM"):
        planner.refine(Q, target, lambda _: np.zeros((4, 4)))
    with pytest.raises(RuntimeError, match="feedback stopped"):
        planner.refine(Q, target, Mock(side_effect=RuntimeError("feedback stopped")))
    source = Mock()
    with pytest.raises(SimPlanError, match="JOINT_MARGIN"):
        planner.refine(planner.high, target, source)
    source.assert_not_called()


def test_small_cartesian_residual_does_not_authorize_large_joint_change(planner):
    q = np.array([0., -.25, 0., 2., 0., 1., 0.])
    goal = planner.fk(q)
    goal[2, 3] -= .0049
    with pytest.raises(SimPlanError, match="FK_CORRECTION_LIMIT") as caught:
        planner.refine(q, goal, planner.fk)
    assert caught.value.details["peak_rad"] > .03
