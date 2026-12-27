"""No hardware. Only the opt-in USB job may accelerate verified empty motions."""
import json
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import yaml

import id1_task as bench
import mzi_six as six
from arm.geometry import ArmError
from arm.xarm import XArm
from test_full_bench_cycle import config_for, connection


def empty_arm(enabled=True, *, z=400., lowered_rate=False):
    cfg = config_for(5)
    rate = .5 if lowered_rate else 1.
    profiles = cfg.motion.pregrasp_profiles
    profile = profiles.conservative.model_copy(update=dict(
        observation_mm_s=40.*rate, transfer_mm_s=40.*rate, retreat_mm_s=40.*rate))
    motion = cfg.motion.model_copy(update=dict(
        mzi_fast_empty=enabled, mzi_pickup_margin=True, max_joint_speed_rad_s=np.deg2rad(10.*rate),
        pregrasp_profiles=profiles.model_copy(update={'conservative': profile})))
    cfg = cfg.model_copy(update={'motion': motion})
    arm, _ = connection(cfg, [280., -240., z, np.pi, 0., 0.])
    arm.initialized = arm.gripper_initialized = arm.sdk.gripper_enabled = True
    return arm


@pytest.mark.parametrize('failure', ['disabled', 'not_open', 'carrying', 'pending', 'low', 'not_direct'])
@pytest.mark.parametrize('rotation', [False, True])
def test_empty_eligibility_before_sdk_motion(failure, rotation):
    arm = empty_arm(failure != 'disabled', z=225. if failure == 'low' else 400.)
    if failure == 'not_open':
        arm.sdk.grip = 46.
    if failure == 'carrying':
        arm.carrying = True
        load = arm.config.robot.loaded
        arm.sdk.tcp_load = [load.mass_kg, list(load.center_of_gravity_mm)]
    if failure == 'pending':
        arm._gripper_command_pending = True
    if failure == 'not_direct':
        arm._direct_protection = None
    goal = arm.read_tcp_pose()
    with pytest.raises(ArmError, match='INVALID_EMPTY_TRAVEL|GRIPPER_NOT_RELEASED|SPEED_LIMIT'):
        if rotation:
            goal[:3, :3] = goal[:3, :3] @ Rotation.from_euler('z', 15, degrees=True).as_matrix()
            arm.rotate_j7([goal], lambda row: None, lambda: None, empty_pregrasp=True)
        else:
            goal[0, 3] += .010
            arm.move_pose(goal, .050, acceleration=.030, monitor=lambda: None, empty_stage='observation_move')
    assert not arm.sdk.commands


@pytest.mark.parametrize('stage', ['transfer', 'retreat', 'lift', 'grasp_clearance', 'lower',
                                   'grasp_approach', 'trial_lift', 'release_height', 'pregrasp_rotation'])
def test_fast_flag_never_increases_other_stages(stage):
    arm = empty_arm()
    goal = arm.read_tcp_pose()
    with pytest.raises(ArmError, match='SPEED_LIMIT'):
        XArm.check_direct_rates([(stage, goal, .05, .03)], arm.config.motion)
    with pytest.raises(ArmError, match='INVALID_EMPTY_TRAVEL'):
        arm.move_pose(goal, .050, acceleration=.030, monitor=lambda: None, empty_stage=stage)
    with pytest.raises(ArmError, match='SPEED_LIMIT'):
        arm.move_pose(goal, .050, acceleration=.030, monitor=lambda: None)
    assert not arm.sdk.commands


@pytest.mark.parametrize('slow', [False, True])
def test_measured_leg_height_and_rate_fallback(slow):
    arm = empty_arm(lowered_rate=slow)
    factor = .5 if slow else 1.
    top = arm.read_tcp_pose()
    low = top.copy()
    low[2, 3] = .250
    near = low.copy()
    near[2, 3] = .153
    motion = arm.config.motion
    assert motion.empty_leg_speed('park', low, top) == .05*factor
    assert motion.empty_leg_speed('park', near, low) == .04*factor
    assert motion.empty_leg_speed('observation_move', top, low) == .04*factor
    assert motion.empty_leg_speed('pregrasp_transfer', low, top) == .04*factor
    assert np.degrees(motion.empty_j7_rad_s) == pytest.approx(14.*factor)
    assert np.degrees(motion.max_joint_speed_rad_s) == pytest.approx(10.*factor)
    with pytest.raises(ArmError, match='SPEED_LIMIT'):
        arm.move_pose(top, .05*factor + .001, acceleration=.03, monitor=lambda: None, empty_stage='park')
    assert not arm.sdk.commands


def test_dedicated_turn_does_not_change_ordinary_j7_or_other_joint_limits():
    arm = empty_arm()
    events = []
    arm.emit = events.append
    goal = arm.read_tcp_pose()
    goal[:3, :3] = goal[:3, :3] @ Rotation.from_euler('z', 10, degrees=True).as_matrix()
    arm.rotate_j7([goal], events.append, lambda: None)
    command, = [e for e in events if e['event'] == 'command' and e['method'] == 'set_servo_angle']
    assert np.degrees(command['options']['speed']) == pytest.approx(10.)
    with pytest.raises(ArmError, match='SPEED_LIMIT'):
        arm.move_joints(arm.read_joint_angles(), np.deg2rad(14.))


def test_pose_only_rotation_stays_at_normal_cartesian_setting():
    arm = empty_arm()
    start = arm.read_tcp_pose()
    goal = start.copy()
    goal[:3, :3] = goal[:3, :3] @ Rotation.from_euler('z', 30, degrees=True).as_matrix()
    assert arm.config.motion.empty_leg_speed('observation_move', start, goal) == .04


@pytest.mark.parametrize('rotation', [False, True])
def test_opening_changes_during_ik_or_confirmation_prevent_dispatch(rotation):
    arm = empty_arm()
    goal = arm.read_tcp_pose()
    solve = arm.sdk.get_inverse_kinematics
    def changed(*args):
        arm.sdk.grip = 45
        return True
    def inverse(*args, **kw):
        changed()
        return solve(*args, **kw)
    with pytest.raises(ArmError, match='GRIPPER_NOT_RELEASED'):
        if rotation:
            goal[:3, :3] = goal[:3, :3] @ Rotation.from_euler('z', 10, degrees=True).as_matrix()
            arm.rotate_j7([goal], lambda row: None, lambda: None, empty_pregrasp=True, confirm=changed)
        else:
            arm.sdk.get_inverse_kinematics = inverse
            goal[0, 3] += .020
            arm.move_pose(goal, .050, acceleration=.030, monitor=lambda: None, empty_stage='observation_move')
    assert not arm.sdk.commands


@pytest.mark.parametrize('limit,value', [('speed_mm_s', 49.), ('max_joint_speed_rad_s', .22)])
def test_cannot_raise_lower_installed_limit(tmp_path, limit, value):
    profile = yaml.safe_load((bench.LOCAL / 'hardware-tcp172.yaml').read_text())
    profile['motion'][limit] = value
    jobs = tmp_path / 'jobs'
    fixture = six.read(six.PROBLEM)
    fixture.update(registration_status='confirmed', camera_crosscheck_verified=True)
    problem = tmp_path / 'test-problem.json'
    problem.write_text(json.dumps(fixture))
    bench.plan_michelson('--write-tasks', str(jobs), '--smooth', '--transit-only',
                         '--speed-scale', '2', problem=problem)
    job = bench.Job.model_validate_json((jobs / 'task-id05.json').read_text())
    motion = bench.SESSION_HARDWARE.set(yaml.safe_dump(profile))
    token = bench.SESSION_MZI_FAST_EMPTY.set((problem, tmp_path, fixture))
    try:
        with pytest.raises(ValueError, match='现场限速'):
            bench.prepare(job, job.source.manual_xy, tmp_path)
    finally:
        bench.SESSION_MZI_FAST_EMPTY.reset(token)
        bench.SESSION_HARDWARE.reset(motion)
