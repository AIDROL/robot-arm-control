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


def test_observation_preflight_reports_rejected_sample_without_starting_motion(monkeypatch):
    from arm.config import offline_config
    from arm.offline import replay
    from arm.pick_place import PickPlace
    from arm.xarm import sdk_pose

    cfg = offline_config()
    arm, camera = replay(cfg)
    arm.supervised = True
    start = transform(cfg.motion.observation_rotation, [.550, 0., .263])
    arm.sdk.pose = sdk_pose(start)
    events = []
    original_ik = arm.sdk.get_inverse_kinematics

    def inverse_kinematics(pose, **kwargs):
        if 100. <= pose[1] <= 200.:
            return 10, []
        return original_ik(pose, **kwargs)

    monkeypatch.setattr(arm.sdk, 'get_inverse_kinematics', inverse_kinematics)
    flow = PickPlace(cfg, arm, camera, events.append, confirm_motion=lambda *args: True)
    with pytest.raises(ArmError, match='get_inverse_kinematics returned 10') as exc:
        flow._go_to_observation([.6165, .3386], gripper_needed=True)

    assert arm.sdk.commands == []
    assert exc.value.code == 'OBSERVATION_IK_REJECTED'
    event = next(row for row in events if row['event'] == 'ended')
    assert event['stage'] == 'preflight'
    assert event['vendor_code'] == 10
    assert event['failed_pose_xyz_mm'][1] == pytest.approx(100., abs=5.)
    assert event['failed_pose_xyz_mm'][2] == pytest.approx(400.)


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


def test_moving_source_changes_yaw_when_fixed_observation_is_out_of_reach(monkeypatch):
    from arm.config import offline_config
    from arm.geometry import nominal_observation_pose
    from arm.offline import replay
    from arm.pick_place import PickPlace
    from arm.xarm import sdk_pose

    cfg = offline_config()
    cfg = cfg.model_copy(update={'motion': cfg.motion.model_copy(update={'adaptive_observation': True})})
    arm, camera = replay(cfg)
    arm.supervised = True
    start = transform(cfg.motion.observation_rotation, [.32, -.35, .45])
    arm.sdk.pose = sdk_pose(start)
    source = np.array([.5994, -.2652])
    fixed = nominal_observation_pose(start, cfg.tcp_from_camera, source, cfg.vision.observation_m)
    ceiling = 1000. * np.linalg.norm(fixed[:2, 3]) - 7.
    monkeypatch.setattr(arm.sdk, 'is_tcp_limit', lambda pose, **_: (0, bool(np.linalg.norm(pose[:2]) > ceiling)))
    events = []
    flow = PickPlace(cfg, arm, camera, events.append, confirm_motion=lambda *args: True)
    actual, _ = flow._go_to_observation(source, gripper_needed=False)
    aimed_at = actual @ cfg.tcp_from_camera @ np.array([0., 0., cfg.vision.observation_m, 1.])
    np.testing.assert_allclose(aimed_at[:2], source, atol=1e-9)
    assert np.linalg.norm(actual[:2, 3]) * 1000. < ceiling
    assert any(row.get('observation_yaw_deg') for row in events if row['stage'] == 'preflight')


def test_observation_detours_when_crossing_near_base_is_rejected(monkeypatch):
    from arm.config import offline_config
    from arm.offline import replay
    from arm.pick_place import PickPlace
    from arm.xarm import sdk_pose

    cfg = offline_config()
    cfg = cfg.model_copy(update={'motion': cfg.motion.model_copy(update={
        'adaptive_observation': True, 'combine_observation_motion': True,
    })})
    arm, camera = replay(cfg)
    arm.supervised = True
    start = transform(Rotation.from_euler('xyz', [180., 0., 90.], degrees=True).as_matrix(),
                      [.346, -.204, .26128])
    arm.sdk.pose = sdk_pose(start)
    source = [.132778, .293115]

    def tcp_limit(pose, **kwargs):
        return 0, bool(pose[2] >= 390. and np.linalg.norm(pose[:2]) < 260.)

    monkeypatch.setattr(arm.sdk, 'is_tcp_limit', tcp_limit)
    events = []
    flow = PickPlace(cfg, arm, camera, events.append, confirm_motion=lambda *args: True,
                     planned_observation_yaw=np.deg2rad(39.68))
    stopped, _ = flow._go_to_observation(source, gripper_needed=True)
    aim = stopped @ cfg.tcp_from_camera @ np.array([0., 0., cfg.vision.observation_m, 1.])
    np.testing.assert_allclose(aim[:2], source, atol=1e-9)
    commands = [row[1] for row in arm.sdk.commands if row[0] == 'set_position']
    assert len(commands) == 3
    np.testing.assert_allclose(commands[0][:3], [346., -204., 400.])
    np.testing.assert_allclose(commands[1][:3], [346., commands[-1][1], 400.])
    preflight = next(row for row in events if row['stage'] == 'preflight' and row['event'] == 'ended')
    assert preflight['rejected_observation_paths']
    assert 'TCP_LIMIT' in preflight['rejected_observation_paths'][0]['error']


def test_observation_passes_but_unreachable_pickup_is_rejected_before_movement(monkeypatch):
    from arm.config import offline_config
    from arm.offline import replay
    from arm.pick_place import PickPlace
    from arm.xarm import sdk_pose

    cfg = offline_config()
    cfg = cfg.model_copy(update={'motion': cfg.motion.model_copy(update={'adaptive_observation': True})})
    arm, camera = replay(cfg)
    arm.supervised = True
    arm.sdk.pose = sdk_pose(transform(cfg.motion.observation_rotation, [.381, -.364, .442]))
    source = np.array([.5993, -.2653])
    check_ik = arm.sdk.get_inverse_kinematics

    def reject_pickup_at_clearance(pose, **kwargs):
        if np.linalg.norm(np.asarray(pose[:2]) - source * 1000.) < 5.:
            monkeypatch.setattr(arm.sdk, 'get_err_warn_code', lambda: (0, [0, 14]))
            return 10, []
        return check_ik(pose, **kwargs)

    monkeypatch.setattr(arm.sdk, 'get_inverse_kinematics', reject_pickup_at_clearance)
    events = []
    flow = PickPlace(cfg, arm, camera, events.append, confirm_motion=lambda *args: True)
    with pytest.raises(ArmError, match=r'PICKUP_CLEARANCE_REJECTED.*400.*get_inverse_kinematics returned 10'):
        flow._go_to_observation(source, gripper_needed=True)

    assert arm.sdk.commands == []
    preflight = next(row for row in events if row['stage'] == 'preflight' and row['event'] == 'ended')
    assert preflight['failed_pose_xyz_mm'][2] == pytest.approx(400.)
    assert preflight['vendor_code'] == 10


@pytest.mark.parametrize('warning', [False, True])
def test_observation_replans_only_if_controller_stays_ready(monkeypatch, warning):
    from arm.config import offline_config
    from arm.offline import replay
    from arm.pick_place import PickPlace

    cfg = offline_config()
    cfg = cfg.model_copy(update={'motion': cfg.motion.model_copy(update={'adaptive_observation': True})})
    arm, camera = replay(cfg)
    arm.supervised = True
    events = []
    checks = []
    check_path = arm.check_path

    def fail_first_path(path, **kwargs):
        checks.append(path)
        if len(checks) == 1:
            if warning:
                monkeypatch.setattr(arm.sdk, 'get_err_warn_code', lambda: (0, [0, 14]))
            raise ArmError('TCP_LIMIT', 'mock rejected pose')
        return check_path(path, **kwargs)

    monkeypatch.setattr(arm, 'check_path', fail_first_path)
    flow = PickPlace(cfg, arm, camera, events.append, confirm_motion=lambda *args: True)
    if warning:
        with pytest.raises(ArmError, match='TCP_LIMIT'):
            flow._go_to_observation([.45, -.25], gripper_needed=False)
        assert len(checks) == 1
        assert not arm.sdk.commands
    else:
        flow._go_to_observation([.45, -.25], gripper_needed=False)
        assert len(checks) > 1
    result = next(row for row in events if row['stage'] == 'preflight' and row['event'] == 'ended')
    assert len(result['rejected_observation_paths']) == 1
    assert ('replan_controller_state' in result) is warning


@pytest.mark.parametrize('combined', [False, True])
def test_observation_avoids_controller_choosing_opposite_half_turn(monkeypatch, combined):
    from arm.config import offline_config
    from arm.geometry import nominal_observation_pose
    from arm.offline import replay
    from arm.pick_place import PickPlace
    from arm.xarm import sdk_pose

    cfg = offline_config()
    cfg = cfg.model_copy(update={'motion': cfg.motion.model_copy(update={'combine_observation_motion': combined})})
    arm, camera = replay(cfg)
    arm.supervised = True
    start = transform(Rotation.from_euler('xyz', [180., 0., 179.99996], degrees=True).as_matrix(),
                      [.550, 0., .26428])
    arm.sdk.pose = sdk_pose(start)
    source = [.375219, .263506]
    goal = nominal_observation_pose(start, cfg.tcp_from_camera, source, cfg.vision.observation_m)
    targets, confirmations = [], []
    sdk_move, wait = arm.sdk.set_position, arm.wait_until_motion_complete
    segment_start = start

    def record_start(*args, **kwargs):
        nonlocal segment_start
        segment_start = arm.read_tcp_pose()
        return sdk_move(*args, **kwargs)

    def sample_controller(*args, pose, path_monitor, **kwargs):
        # The logged controller advanced 0.5% along the line and picked the other turn at 180°.
        delta = Rotation.from_matrix(segment_start[:3, :3].T @ pose[:3, :3]).as_rotvec()
        fraction = .005 if combined else .007
        actual_rotation = -delta if np.linalg.norm(delta) >= np.deg2rad(179.) else delta
        path_monitor(transform(segment_start[:3, :3] @ Rotation.from_rotvec(fraction * actual_rotation).as_matrix(),
                               segment_start[:3, 3] + fraction * (pose[:3, 3] - segment_start[:3, 3])))
        targets.append(pose)
        return wait(*args, pose=pose, path_monitor=path_monitor, **kwargs)

    monkeypatch.setattr(arm.sdk, 'set_position', record_start)
    monkeypatch.setattr(arm, 'wait_until_motion_complete', sample_controller)
    flow = PickPlace(cfg, arm, camera, lambda _: None,
                     confirm_motion=lambda stage, *_: confirmations.append(stage) or True)
    actual, _ = flow._go_to_observation(source, gripper_needed=False)
    assert confirmations == ['observation']
    assert len(targets) == (3 if combined else 4)
    expected_xy = (start[:2, 3] + goal[:2, 3]) / 2 if combined else start[:2, 3]
    np.testing.assert_allclose(targets[1][:3, 3], [*expected_xy, .4], atol=1e-9)
    np.testing.assert_allclose(actual, goal, atol=1e-9)


def test_pick_does_not_open_a_gripper_already_holding_an_object(monkeypatch):
    from arm.config import offline_config
    from arm.offline import replay
    from arm.pick_place import PickPlace

    cfg = offline_config()
    arm, camera = replay(cfg)
    monkeypatch.setattr(arm, "gripper_status", lambda: {"fault": 0, "state": "grasping"})
    with pytest.raises(ArmError, match="GRIPPER_NOT_RELEASED"):
        PickPlace(cfg, arm, camera, lambda row: None).pick_test()
    assert not arm.sdk.commands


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


@pytest.mark.parametrize('combined_transfer', [False, True])
def test_supervised_pick_place_releases_at_pick_height_and_keeps_target_yaw(combined_transfer):
    from arm.config import offline_config
    from arm.geometry import marker_pose, yaw_of
    from arm.offline import replay
    from arm.pick_place import PickPlace

    original = offline_config()
    cfg = original.model_copy(update={
        'motion': original.motion.model_copy(update={
            'transfer_tcp_z_mm': 400., 'pregrasp_clearance_mm': 40., 'retreat_clearance_mm': 100.,
            'combine_transfer_motion': combined_transfer,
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
    assert ('rotate_at_transfer_height' in stages) is not combined_transfer
    assert stages.index('release_height') < stages.index('release') < stages.index('retreat')
    plan = next(row for row in events if row.get('stage') == 'plan_placement' and 'release_tcp_m' in row)
    release_z = plan['release_tcp_m'][2][3]
    assert release_z == pytest.approx(plan['actual_pick_tcp_z_m'])
    assert plan['planned_tcp_m'][1][2][3] == pytest.approx(.4)
    transfer = next(row for row in events if row['stage'] == 'transfer' and row['event'] == 'ended')
    expected = plan['planned_tcp_m'][1]
    np.testing.assert_allclose(transfer['target_tcp_m'], expected, atol=1e-9)
    assert plan['planned_tcp_m'][-2][2][3] - release_z == pytest.approx(.04)
    assert arm.read_tcp_pose()[2, 3] - release_z == pytest.approx(.1)
    np.testing.assert_allclose(arm.sdk.marker_on_table[:2, 3], cfg.task.target_xy_m, atol=.005)
    assert yaw_of(arm.sdk.marker_on_table) == pytest.approx(cfg.task.target_yaw_rad, abs=.01)


def test_combined_half_turn_transfer_checks_both_legs_at_carry_height(monkeypatch):
    from arm.config import Target, offline_config
    from arm.geometry import rotation_error, translated
    from arm.offline import replay
    from arm.pick_place import PickPlace

    cfg = offline_config()
    cfg = cfg.model_copy(update={
        'motion': cfg.motion.model_copy(update={'transfer_tcp_z_mm': 400., 'combine_transfer_motion': True}),
        'task': cfg.task.model_copy(update={'target': Target(x_mm=346., y_mm=-204., yaw_deg=0.)}),
        'placement': cfg.placement.model_copy(update={'z_offset_mm': 0.}),
    })
    arm, camera = replay(cfg)
    arm.supervised = True
    pick = transform(Rotation.from_euler('xyz', [180., 0., 180.], degrees=True).as_matrix(), [.31, .195, .2])
    lifted = translated(pick, [0., 0., .03])
    tcp_from_marker = transform(cfg.motion.observation_rotation)
    paths = []
    check_path = arm.check_path

    def record_checks(waypoints, **kwargs):
        paths.append(waypoints)
        return check_path(waypoints, **kwargs)

    monkeypatch.setattr(arm, 'check_path', record_checks)
    flow = PickPlace(cfg, arm, camera, lambda _: None)
    carry_start, travel, rotated, _, release = flow._place_path(lifted, pick, tcp_from_marker)
    midpoint, end = travel
    assert paths[0] == [lifted, carry_start, midpoint, end]
    np.testing.assert_allclose(midpoint[:3, 3], [.328, -.0045, .4], atol=1e-9)
    assert np.rad2deg(rotation_error(carry_start, midpoint)) == pytest.approx(90.)
    assert np.rad2deg(rotation_error(midpoint, end)) == pytest.approx(90.)
    np.testing.assert_allclose(end, rotated)
    np.testing.assert_allclose((release @ tcp_from_marker)[:3, :3], np.eye(3), atol=1e-9)


def test_rejected_placement_path_stops_before_grasp_confirmation(monkeypatch):
    from arm.config import Target, offline_config
    from arm.geometry import marker_pose
    from arm.offline import replay
    from arm.pick_place import PickPlace

    original = offline_config()
    cfg = original.model_copy(update={
        'motion': original.motion.model_copy(update={'transfer_tcp_z_mm': 400.}),
        'placement': original.placement.model_copy(update={'z_offset_mm': 0.}),
        'task': original.task.model_copy(update={'target': Target(x_mm=346., y_mm=-204., yaw_deg=90.)}),
        'grasp': original.grasp.model_copy(update={'symmetric_180': True, 'closing_axis_tcp': [0, 1, 0]}),
    })
    arm, camera = replay(cfg, object_pose=marker_pose([.31, .195, .06], np.deg2rad(122.43)))
    arm.supervised = True

    def is_tcp_limit(pose, **kwargs):
        return 0, bool(np.allclose(pose[:3], [346., -204., 400.], rtol=0., atol=.01)
                       and abs(np.rad2deg(pose[5]) + 57.57) < 1.)

    monkeypatch.setattr(arm.sdk, 'is_tcp_limit', is_tcp_limit)
    stages, events = [], []
    flow = PickPlace(cfg, arm, camera, events.append, confirm_lift=lambda: True,
                     confirm_motion=lambda stage, *_: stages.append(stage) or True)
    with pytest.raises(ArmError, match=r'TCP_LIMIT.*400\.0'):
        flow.pick_place()

    assert 'grasp_approach' not in stages
    assert all(row[1] == cfg.gripper.open_mm for row in arm.sdk.commands if row[0] == 'set_gripper_g2_position')
    assert not flow.object_gripped
    assert any(row.get('error_code') == 'TCP_LIMIT' and row['stage'] == 'placement_preflight' for row in events)
