from types import SimpleNamespace
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from arm.geometry import ArmError, transform
from arm.pregrasp import align_rgb, plan_target


def test_nominal_observation_uses_vertical_attitude_and_handeye():
    from arm.geometry import nominal_observation_pose
    tcp = transform(Rotation.from_euler('x', 170, degrees=True).as_matrix(), [.2, .1, .42])
    handeye = transform(Rotation.from_euler('z', 25, degrees=True).as_matrix(), [.06, -.03, -.14])
    goal = nominal_observation_pose(tcp, handeye, [.4, 0], .35)
    point = goal @ handeye @ np.array([0., 0., .35, 1.])
    np.testing.assert_allclose(point[:2], [.4, 0], atol=1e-9)
    np.testing.assert_allclose(goal[:3,:3], np.diag([1.,-1.,-1.]), atol=1e-9)
    assert goal[2,3] == pytest.approx(.4)


def test_pick_opens_gripper_before_observation_motion():
    from arm.config import offline_config
    from arm.offline import replay
    from arm.pick_place import PickPlace
    cfg = offline_config()
    arm, camera = replay(cfg)
    PickPlace(cfg, arm, camera, lambda row: None).pick_test()
    commands = [entry[0] for entry in arm.sdk.commands]
    assert commands.index('set_gripper_g2_position') < commands.index('set_position')


def test_observation_combines_turn_and_travel_after_vertical_clearance():
    from arm.config import offline_config
    from arm.offline import replay
    from arm.pick_place import PickPlace
    from arm.xarm import sdk_pose

    cfg = offline_config()
    motion = cfg.motion.model_copy(update={"combine_observation_motion": True})
    cfg = cfg.model_copy(update={"motion": motion})
    arm, camera = replay(cfg)
    arm.supervised = True
    start = transform(Rotation.from_euler("xyz", [180, 0, 24], degrees=True).as_matrix(),
                      [.25, .14, .35])
    arm.sdk.pose = sdk_pose(start)
    requests = []
    flow = PickPlace(cfg, arm, camera, lambda row: None, confirm_motion=lambda *args: requests.append(args) is None)
    actual, _ = flow._go_to_observation([.36, .25], gripper_needed=False)

    commands = [row[1] for row in arm.sdk.commands if row[0] == "set_position"]
    assert len(commands) == 2
    np.testing.assert_allclose(commands[0][:3], [250, 140, 400])
    np.testing.assert_allclose(commands[0][3:], sdk_pose(start)[3:])
    assert commands[1][2] == pytest.approx(400.)
    assert commands[1][:2] != commands[0][:2]
    assert commands[1][-1] == pytest.approx(0.)
    assert len(requests) == 1
    np.testing.assert_allclose(actual[:3, :3], np.diag([1., -1., -1.]), atol=1e-9)


def test_pick_rejects_unverified_force_before_any_motion():
    from arm.config import offline_config
    from arm.offline import replay
    from arm.pick_place import PickPlace
    cfg = offline_config()
    cfg = cfg.model_copy(update={'gripper': cfg.gripper.model_copy(update={'verified_max_force': None})})
    arm, camera = replay(cfg)
    with pytest.raises(ArmError, match='GRIPPER_FORCE_UNVERIFIED'):
        PickPlace(cfg, arm, camera, lambda row: None).pick_test()
    assert not arm.sdk.commands


def test_stage_speed_limit_is_not_silently_clipped():
    from arm.config import offline_config
    from arm.offline import replay
    from arm.pick_place import PickPlace
    cfg = offline_config()
    arm, camera = replay(cfg)
    arm.initialize_motion()
    flow = PickPlace(cfg, arm, camera, lambda row: None)
    with pytest.raises(ArmError, match='SPEED_LIMIT'):
        flow._move('test', arm.read_tcp_pose(), speed=.08)


def test_candidate_pick_sends_stage_rates_to_sdk():
    from arm.config import offline_config
    from arm.offline import replay
    from arm.pick_place import PickPlace
    cfg = offline_config()
    motion = cfg.motion.model_copy(update={'pregrasp_profile': 'candidate', 'speed_mm_s': 100.,
        'acceleration_mm_s2': 150., 'approach_speed_mm_s': 30.})
    cfg = cfg.model_copy(update={'motion': motion})
    arm, camera = replay(cfg, object_pose=transform(translation=[.35,.2,.06]))
    calls = []
    events = []
    arm.emit = events.append
    original = arm.sdk.set_position
    def record(*args, **kwargs):
        calls.append((kwargs['speed'], kwargs['mvacc']))
        return original(*args, **kwargs)
    arm.sdk.set_position = record
    PickPlace(cfg, arm, camera, events.append).pick_test()
    for expected in [(80.,150.), (50.,100.), (20.,100.), (30.,100.)]:
        assert expected in calls
    stage = None
    stage_calls = {}
    for event in events:
        if event.get('event') == 'started':
            stage = event['stage']
        elif event.get('stage') == 'sdk' and event.get('event') == 'command' and event.get('method') == 'set_position':
            stage_calls.setdefault(stage, []).append((event['options']['speed'], event['options']['mvacc']))
    assert (80., 150.) in stage_calls['observation_move']
    assert (50., 100.) in stage_calls['align_correction']
    assert (20., 100.) in stage_calls['align_correction']
    assert (80., 150.) in stage_calls['pregrasp_transfer']
    assert any(row[:2] == ('set_servo_angle', 7) for row in arm.sdk.commands)
    assert (30., 100.) in stage_calls['grasp_approach']
    assert (30., 100.) in stage_calls['trial_lift_motion']
    transfer = next(row for row in events if row.get('stage') == 'pregrasp_transfer' and row.get('event') == 'ended')
    rotation = next(row for row in events if row.get('stage') == 'pregrasp_rotation' and row.get('event') == 'ended')
    start = np.asarray(transfer['actual_tcp_m'])
    end = np.asarray(rotation['target_tcp_m'])
    np.testing.assert_allclose(start[:3,3], end[:3,3], atol=1e-9)
    np.testing.assert_allclose((start[:3,:3].T @ end[:3,:3])[:,2], [0,0,1], atol=1e-9)


def test_supervised_motion_requires_operator_confirmation():
    from arm.config import offline_config
    from arm.offline import replay
    from arm.pick_place import PickPlace
    cfg = offline_config()
    arm, camera = replay(cfg)
    arm.supervised = True
    flow = PickPlace(cfg, arm, camera, lambda row: None, confirm_motion=lambda *args: False)
    with pytest.raises(ArmError, match='MOTION_UNAUTHORIZED'):
        flow._move('test', arm.read_tcp_pose())
    assert not any(item[0] == 'set_position' for item in arm.sdk.commands)


def test_supervised_pick_works_without_custom_envelope_after_verification():
    from arm.config import offline_config
    from arm.offline import replay
    from arm.pick_place import PickPlace
    cfg = offline_config()
    motion = cfg.motion.model_copy(update={'workspace_min_mm': None, 'workspace_max_mm': None,
        'corridor_min_mm': None, 'corridor_max_mm': None, 'joint_min_deg': None, 'joint_max_deg': None,
        'tool_envelope_radius_mm': None, 'tool_envelope_offset_mm': None,
        'carried_envelope_radius_mm': None, 'carried_envelope_offset_mm': None})
    cfg = cfg.model_copy(update={'motion': motion})
    arm, camera = replay(cfg)
    arm.supervised = True
    stages = []
    flow = PickPlace(cfg, arm, camera, lambda row: None, confirm_lift=lambda: True,
                     confirm_motion=lambda stage, start, goal: stages.append(stage) or True)
    flow.pick_test()
    assert flow.grasp_verified and 'grasp_approach' in stages and 'trial_lift_motion' in stages
    assert stages.count('align') <= 1
    assert 'transfer' not in stages


def test_rgb_alignment_uses_no_depth():
    tcp = transform(Rotation.from_euler('x', 180, degrees=True).as_matrix(), [.2, .1, .4])
    intr = np.array([[600., 0, 320], [0, 600., 240], [0, 0, 1]])
    pixels = iter([[380., 240.], [320., 240.]])
    moves = []
    def observe(sample):
        center = np.array(next(pixels))
        frame = SimpleNamespace(k=intr, distortion=(), distortion_model='none', rgb=np.zeros((480,640,3)))
        return frame, SimpleNamespace(marker_id=1, center_px=center, corners_px=np.array([center+[-10,-10],center+[10,-10],center+[10,10],center+[-10,10]]))
    def move(sample, goal, distance, deadline):
        moves.append(goal)
        return goal, 1
    _, _, actual = align_rgb((tcp, 0), np.eye(4), observe, move, lambda: 0, lambda: False, lambda row: None)
    assert len(moves) == 1 and moves[0][0,3] > tcp[0,3]
    assert actual[0][2,3] == .4


def test_plan_target_retains_observation_height():
    marker = transform(translation=[.3, .2, .1])
    tcp = transform(Rotation.from_euler('x', 180, degrees=True).as_matrix(), [.2, .2, .4])
    goal = plan_target(marker, tcp, [0, 0, -.02], 0., [1,0,0], 0.)
    assert goal.pregrasp_tcp[2,3] == pytest.approx(.4)
    assert goal.grasp_tcp[2,3] == pytest.approx(.08)
    np.testing.assert_allclose(goal.pregrasp_tcp[:2,3], [.3,.2])


def test_pregrasp_planning_checks_only_executed_path():
    from arm.config import offline_config
    from arm.pregrasp import select_target
    cfg = offline_config()
    tcp = transform(Rotation.from_euler('x', 180, degrees=True).as_matrix(), [.2,.2,.4])
    paths = []
    class Arm:
        def read_joint_angles(self): return np.zeros(7)
        def validate_pose(self, pose): return np.zeros(7)
        def check_path(self, poses): paths.append(poses)
    horizontal, target = select_target(Arm(), cfg, SimpleNamespace(pose=transform(translation=[.3,.2,.06])), (tcp, 0))
    assert target.grasp_tcp[2,3] != pytest.approx(.4)
    assert all(pose[2,3] == pytest.approx(.4) for pose in paths[0])


def test_reject_wrong_observation_height():
    tcp = transform(translation=[0,0,.35])
    with pytest.raises(ArmError, match='OBSERVATION_HEIGHT_MISMATCH'):
        align_rgb((tcp, 0), np.eye(4), None, None, lambda: 0, lambda: False, lambda row: None)


def test_no_depth_stops_before_pregrasp_transfer():
    from dataclasses import replace
    from arm.config import offline_config
    from arm.offline import replay
    from arm.pick_place import PickPlace
    cfg = offline_config()
    arm, camera = replay(cfg)
    original = camera.capture
    def no_depth(timeout):
        value = original(timeout)
        return replace(value, depth_m=np.full_like(value.depth_m, np.nan))
    camera.capture = no_depth
    events = []
    flow = PickPlace(cfg, arm, camera, events.append)
    with pytest.raises(ArmError, match='INVALID_DEPTH'):
        flow.pregrasp_test()
    assert not any(row.get('stage') == 'pregrasp_transfer' for row in events)


@pytest.mark.parametrize('side', [70, 140])
def test_marker_size_not_required_for_depth_lock(side):
    import cv2
    from arm.camera import Frame
    from arm.config import offline_config
    from arm.perception import MarkerTracker
    from arm.pregrasp import measure_marker
    cfg = offline_config()
    vision = cfg.vision.model_copy(update={'marker_size_mm': None})
    gray = np.full((480, 640), 255, np.uint8)
    marker = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 7, side)
    gray[240-side//2:240-side//2+side, 320-side//2:320-side//2+side] = marker
    rgb = np.repeat(gray[:,:,None], 3, axis=2)
    k = np.array([[600.,0,320], [0,600.,240], [0,0,1]])
    def frame(n):
        return Frame(rgb, np.full((480,640), .3), k, (), 'none', n, float(n), float(n))
    sample = (transform(Rotation.from_euler('x', 180, degrees=True).as_matrix(), [0,0,.4]), 0.)
    tracker = MarkerTracker(cfg.vision.marker_dictionary)
    tracker.detect(frame(1))
    observation, quality = measure_marker([frame(n) for n in range(2,7)], tracker, sample, np.eye(4), vision)
    assert quality.depth_m == pytest.approx(.3)
    np.testing.assert_allclose(observation.pose[:3,3], [0,0,.1], atol=.001)
    target = plan_target(observation.pose, sample[0], [0, 0, -.02], 0., [1,0,0], 0.)
    np.testing.assert_allclose(target.grasp_tcp[:3,3], [0, 0, .08], atol=.001)


def test_j7_tries_equivalent_angle_when_shortest_path_hits_limit():
    from arm.config import offline_config
    from arm.offline import replay

    arm, _ = replay(offline_config())
    arm.sdk.j7 = np.deg2rad(155)
    arm.initialize_motion()
    goal = arm.read_tcp_pose()
    goal[:3, :3] = goal[:3, :3] @ Rotation.from_euler('z', 40, degrees=True).as_matrix()
    events = []
    settled, _ = arm.rotate_j7([goal], events.append, lambda: None)
    assert np.rad2deg(arm.sdk.j7) == pytest.approx(-165)
    np.testing.assert_allclose(settled[0], goal, atol=1e-9)
    assert any('J7' in row.get('reason', '') for row in events)


def test_j7_rejects_fk_tcp_sweep_before_command(monkeypatch):
    from arm.config import offline_config
    from arm.offline import replay

    arm, _ = replay(offline_config())
    arm.initialize_motion()
    goal = arm.read_tcp_pose()
    goal[:3, :3] = goal[:3, :3] @ Rotation.from_euler('z', 40, degrees=True).as_matrix()
    original = arm.sdk.get_forward_kinematics

    def offset_fk(joints, **kwargs):
        code, pose = original(joints, **kwargs)
        pose[0] += 10 * np.sin(joints[6])
        return code, pose

    monkeypatch.setattr(arm.sdk, 'get_forward_kinematics', offset_fk)
    with pytest.raises(ArmError, match='NO_SAFE_J7_ROTATION'):
        arm.rotate_j7([goal], lambda row: None, lambda: None)
    assert not any(row[0] == 'set_servo_angle' for row in arm.sdk.commands)


@pytest.mark.parametrize('allow_clearance', [True, False])
def test_symmetric_pick_selects_short_rotation_and_preserves_marker_yaw(allow_clearance):
    from arm.config import offline_config
    from arm.geometry import marker_pose, release_pose, yaw_of
    from arm.offline import replay
    from arm.pick_place import PickPlace

    cfg = offline_config()
    cfg = cfg.model_copy(update={'grasp': cfg.grasp.model_copy(update={
        'closing_axis_tcp': [0, 1, 0], 'symmetric_180': True,
    })})
    marker = marker_pose([.31, .195, .06], np.deg2rad(32.3))
    arm, camera = replay(cfg, object_pose=marker)
    arm.supervised = True
    events = []

    def confirm(stage, start, goal):
        if stage != 'pregrasp_rotation':
            return True
        # Yaw selection is disclosed and nothing has rotated yet.
        selected = next(event for event in events if event.get('event') == 'j7_selected')
        assert abs(selected['delta_j7_deg']) == pytest.approx(32.3, abs=1.)
        assert not any(command[0] == 'set_servo_angle' for command in arm.sdk.commands)
        return allow_clearance

    flow = PickPlace(cfg, arm, camera, events.append, confirm_motion=confirm)
    if not allow_clearance:
        with pytest.raises(ArmError, match='J7 path clearance not confirmed'):
            flow.pick_test()
        assert not any(command[0] == 'set_servo_angle' for command in arm.sdk.commands)
        return

    record = flow.pick_test()
    np.testing.assert_allclose(record.pick_tcp @ record.tcp_from_marker, marker, atol=.005)
    target_xy = cfg.task.target_xy_m
    for target_yaw in (None, cfg.task.target_yaw_rad):
        release = release_pose(record.pick_tcp, record.tcp_from_marker, target_xy, target_yaw, 0.)
        placed_marker = release @ record.tcp_from_marker
        np.testing.assert_allclose(placed_marker[:2, 3], target_xy, atol=1e-9)
        expected_yaw = yaw_of(marker) if target_yaw is None else target_yaw
        assert yaw_of(placed_marker) == pytest.approx(expected_yaw, abs=.01)


def test_supervised_pick_place_releases_at_pick_height_and_keeps_target_yaw():
    from arm.config import offline_config
    from arm.geometry import marker_pose, yaw_of
    from arm.offline import replay
    from arm.pick_place import PickPlace

    original = offline_config()
    cfg = original.model_copy(update={
        'motion': original.motion.model_copy(update={
            'transfer_tcp_z_mm': 400., 'pregrasp_clearance_mm': 40., 'retreat_clearance_mm': 100.,
        }),
        'placement': original.placement.model_copy(update={'z_offset_mm': 0.}),
        'grasp': original.grasp.model_copy(update={'symmetric_180': True, 'closing_axis_tcp': [0, 1, 0]}),
    })
    arm, camera = replay(cfg, object_pose=marker_pose([.31, .195, .06], np.deg2rad(32.3)))
    arm.supervised = True
    stages, events = [], []
    flow = PickPlace(cfg, arm, camera, events.append, confirm_lift=lambda: True,
                     confirm_motion=lambda stage, *_: stages.append(stage) or True)
    assert flow.pick_place()['motion_completed']
    assert stages.index('trial_lift_motion') < stages.index('transfer') < stages.index('lower')
    assert stages.index('release_height') < stages.index('release') < stages.index('retreat')
    plan = next(row for row in events if row.get('stage') == 'plan_placement' and 'release_tcp_m' in row)
    release_z = plan['release_tcp_m'][2][3]
    assert release_z == pytest.approx(plan['actual_pick_tcp_z_m'])
    assert plan['planned_tcp_m'][1][2][3] == pytest.approx(.4)
    assert plan['planned_tcp_m'][3][2][3] - release_z == pytest.approx(.04)
    assert arm.read_tcp_pose()[2, 3] - release_z == pytest.approx(.1)
    np.testing.assert_allclose(arm.sdk.marker_on_table[:2, 3], cfg.task.target_xy_m, atol=.005)
    assert yaw_of(arm.sdk.marker_on_table) == pytest.approx(cfg.task.target_yaw_rad, abs=.01)
