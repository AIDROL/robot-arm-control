"""SDK and workspace checks based on the Platform ARM driver tests."""
from types import SimpleNamespace

import numpy as np
import pytest


def settings(**overrides):
    motion = dict(
        workspace_min_m=(-1., -1., -.1), workspace_max_m=(1., 1., 1.),
        corridor_min_m=(-.5, -.5, -.08), corridor_max_m=(.5, .5, .8),
        joint_min_rad=(-2.,) * 7, joint_max_rad=(2.,) * 7,
        minimum_tcp_z_m=.10, table_z_m=0., tool_envelope_radius_m=.03,
        tool_envelope_offset_m=(0., 0., 0.), contact_allowance_m=.003,
        path_step_m=.01, path_step_rad=.1, speed_m_s=.08, acceleration_m_s2=.2,
        timeout_s=2., position_tolerance_m=.001, rotation_tolerance_rad=.01,
        joint_tolerance_rad=.01, settle_speed_m_s=.005, settle_speed_rad_s=.015,
    )
    motion.update(overrides)
    return SimpleNamespace(
        motion=SimpleNamespace(**motion), sdk_tcp_offset_mm_rad=(0.,) * 6, tool_load_kg=1.0,
        tool_center_of_gravity_mm=(0., 0., 30.),
        gripper=SimpleNamespace(open_mm=75, close_mm=4, speed_mm_s=25, force=25,
                               verified_max_force=25, timeout_s=.5, tolerance_mm=2,
                               held_mm=(15, 50)),
    )


class SDK:
    connected = True
    axis = 7
    is_simulation_robot = False
    tcp_offset = (0.,) * 6
    world_offset = (0.,) * 6
    tcp_load = (1., (0., 0., 30.))
    mode = 0

    def __init__(self):
        self.state = 2
        self.pose = [0., 0., 400., 0., 0., 0.]
        self.joints = [0.] * 7
        self.writes = []
        self.gripper = 75

    def get_state(self):
        return 0, self.state

    def get_err_warn_code(self):
        return 0, [0, 0]

    def get_cmdnum(self):
        return 0, 0

    def get_position(self, **kwargs):
        return 0, self.pose

    def get_servo_angle(self, **kwargs):
        return 0, self.joints

    def is_tcp_limit(self, pose, **kwargs):
        return 0, False

    def is_joint_limit(self, joints, **kwargs):
        return 0, False

    def get_inverse_kinematics(self, pose, **kwargs):
        return 0, self.joints

    def motion_enable(self, **kwargs):
        self.writes.append(("motion_enable", kwargs))
        return 0

    def set_mode(self, mode):
        self.writes.append(("set_mode", mode))
        return 0

    def set_state(self, state):
        self.writes.append(("set_state", state))
        self.state = state
        return 0

    def set_position(self, *pose, **kwargs):
        self.writes.append(("set_position", pose, kwargs))
        self.pose = pose
        return 0

    def get_gripper_g2_position(self, **kwargs):
        return 0, self.gripper

    def get_gripper_err_code(self, **kwargs):
        return 0, 0

    def set_gripper_enable(self, **kwargs):
        self.writes.append(("set_gripper_enable", kwargs))
        return 0

    def set_gripper_g2_position(self, position, **kwargs):
        self.writes.append(("set_gripper_g2_position", position, kwargs))
        self.gripper = position
        return 0


def make_arm(sdk=None, config=None, *, authorize=None, gripper_authorize=None):
    from arm.xarm import XArm

    now = [0.]
    def pause(seconds):
        now[0] += seconds

    return XArm(sdk or SDK(), config or settings(), authorize, lambda: now[0], pause,
                gripper_authorize=gripper_authorize)


def test_motion_and_gripper_authorization_are_independent():
    from arm.geometry import ArmError

    gripper = make_arm(gripper_authorize=lambda: None)
    with pytest.raises(ArmError, match="MOTION_UNAUTHORIZED"):
        gripper.initialize_motion()
    gripper.initialize_gripper()
    gripper.grip_position(4)
    assert [row[0] for row in gripper.sdk.writes] == [
        "set_gripper_enable", "set_gripper_g2_position",
    ]
    arm = make_arm(authorize=lambda: None)
    arm.initialize_motion()
    with pytest.raises(ArmError, match="GRIPPER_MOTION_UNAUTHORIZED"):
        arm.initialize_gripper()
    assert [row[0] for row in arm.sdk.writes] == ["motion_enable", "set_mode", "set_state"]


def test_controller_setup_mismatch_and_unverified_force_precede_writes():
    from arm.geometry import ArmError

    arm = make_arm(authorize=lambda: None, gripper_authorize=lambda: None)
    arm.sdk.tcp_offset = (0., 0., 10., 0., 0., 0.)
    with pytest.raises(ArmError, match="TCP_OFFSET_MISMATCH"):
        arm.initialize_motion()
    arm.config.gripper.verified_max_force = 24
    with pytest.raises(ArmError, match="GRIPPER_FORCE_UNVERIFIED"):
        arm.initialize_gripper()
    assert arm.sdk.writes == []


def test_move_uses_sdk_mm_and_radians_then_confirms_latched_stop():
    from arm.geometry import transform

    arm = make_arm(authorize=lambda: None)
    arm.initialize_motion()
    goal = transform(translation=[.2, .1, .34])
    sample, _ = arm.move_pose(goal, .025)
    assert np.allclose(sample, goal)
    method, units, kwargs = arm.sdk.writes[-1]
    assert method == "set_position"
    assert units == (200., 100., 340., 0., 0., 0.)
    assert kwargs["speed"] == 25
    assert kwargs["is_radian"]
    assert arm.stop()
    assert arm.sdk.writes[-1] == ("set_state", 4)


@pytest.mark.parametrize('kind', ['slow_travel', 'rotation', 'rotation_deviation'])
def test_supervised_cartesian_motion_monitor(kind, monkeypatch):
    from scipy.spatial.transform import Rotation
    from arm.config import offline_config
    from arm.geometry import ArmError
    from arm.offline import replay
    from arm.xarm import sdk_pose

    arm, _ = replay(offline_config())
    arm.supervised = True
    arm.initialize_motion()
    goal = arm.read_tcp_pose()
    middle = goal.copy()
    if kind == 'slow_travel':
        goal[0, 3] += .13
        middle[0, 3] += .065
        duration = 26.
    else:
        goal[2, 3] += .000003
        middle[2, 3] = goal[2, 3]
        axis = 'x' if kind == 'rotation_deviation' else 'z'
        middle[:3, :3] = middle[:3, :3] @ Rotation.from_euler(axis, 20, degrees=True).as_matrix()
        goal[:3, :3] = goal[:3, :3] @ Rotation.from_euler('z', 60, degrees=True).as_matrix()
        duration = 25.

    def command(*pose, **kwargs):
        ends = arm.clock() + duration
        monkeypatch.setattr(arm.sdk, 'get_position',
                            lambda **kw: (0, sdk_pose(middle) if arm.clock() < ends else pose))
        return 0

    monkeypatch.setattr(arm.sdk, 'set_position', command)
    if kind == 'rotation_deviation':
        with pytest.raises(ArmError, match='UNEXPECTED_PATH_DEVIATION.*orientation=20'):
            arm.move_pose(goal, .005)
    else:
        actual, _ = arm.move_pose(goal, .005)
        np.testing.assert_allclose(actual, goal, atol=1e-9)


def test_read_only_settle_and_disconnect_stop_are_distinct():
    from arm.geometry import ArmError

    reader = make_arm()
    sample, _ = reader.read_settled_pose()
    assert sample[2, 3] == pytest.approx(.4)
    assert reader.sdk.writes == []
    arm = make_arm(authorize=lambda: None)
    arm.initialize_motion()
    arm.sdk.connected = False
    with pytest.raises(ArmError, match="ROBOT_DISCONNECTED"):
        arm.stop()


def test_path_checks_tool_rotation_between_safe_waypoints_and_vertical_contact():
    from scipy.spatial.transform import Rotation

    from arm.geometry import ArmError, transform
    from arm.safety import validate_path

    swing = settings(tool_envelope_offset_m=(0., 0., .15))
    horizontal = lambda pitch: transform(
        Rotation.from_euler("y", pitch, degrees=True).as_matrix(), [0, 0, .17])
    # The tip swings beneath the table between two endpoint poses that clear it.
    with pytest.raises(ArmError, match="TOOL_TABLE_LIMIT"):
        validate_path([horizontal(150), horizontal(210)], swing)
    contact = settings(tool_envelope_offset_m=(0., 0., -.12))
    above = transform(translation=[0., 0., .20])
    release = transform(translation=[0., 0., .148])
    with pytest.raises(ArmError, match="TOOL_TABLE_LIMIT"):
        validate_path([above, release], contact)
    validate_path([above, release], contact, contact_last=True)
    validate_path([release, above], contact, contact_first=True)
    shifted = transform(translation=[.01, 0., .148])
    with pytest.raises(ArmError, match="CONTACT_PATH_INVALID"):
        validate_path([above, shifted], contact, contact_last=True)


def test_controller_lock_is_exclusive_and_reusable(tmp_path):
    from arm.geometry import ArmError
    from arm.safety import controller_lock

    with controller_lock("192.0.2.1", root=tmp_path):
        with pytest.raises(ArmError, match="REAL_CONTROLLER_BUSY"):
            with controller_lock("192.0.2.1", root=tmp_path):
                raise AssertionError("second owner acquired lock")
        with controller_lock("192.0.2.2", root=tmp_path):
            pass
    with controller_lock("192.0.2.1", root=tmp_path):
        pass


def test_d435_configurable_stream_and_aligned_depth(monkeypatch):
    """Adapted from Platform tests/test_arm.py."""
    from arm import camera
    from arm.geometry import ArmError

    intrinsics = SimpleNamespace(fx=600., fy=601., ppx=160., ppy=120.,
                                 model="distortion.brown_conrady", coeffs=[0.] * 5)

    class RawFrame:
        def __init__(self, array, number):
            self.array, self.number = array, number
            self.profile = SimpleNamespace(as_video_stream_profile=lambda: self)
            self.intrinsics = intrinsics

        def get_frame_number(self):
            return self.number

        def get_frame_timestamp_domain(self):
            return "global"

        def get_timestamp(self):
            return 999980.

        def get_data(self):
            return self.array

    color = RawFrame(np.zeros((240, 320, 3), np.uint8), 10)
    raw = np.full((240, 320), 350, dtype=np.uint16)
    raw[0, 0] = 0
    depth = RawFrame(raw, 11)
    frames = SimpleNamespace(get_color_frame=lambda: color, get_depth_frame=lambda: depth)
    rs = SimpleNamespace(pipeline=lambda: SimpleNamespace(wait_for_frames=lambda _: frames),
                         timestamp_domain=SimpleNamespace(global_time="global"))
    monkeypatch.setattr(camera, "time", lambda: 1000.)
    monkeypatch.setattr(camera, "monotonic", lambda: 40.)
    device = camera.D435("test-device", rs, width=320, height=240, fps=15)
    device.profile = object()
    device.scale = .001
    device.align = SimpleNamespace(process=lambda pair: pair)
    sample = camera.FreshFrames(device).capture(39.90)
    assert sample.number == 10
    assert sample.captured_monotonic == pytest.approx(39.970)
    assert np.isnan(sample.depth_m[0, 0])
    assert sample.depth_m[1, 1] == pytest.approx(.350)
    assert sample.k[1, 1] == 601.
    assert sample.distortion_model == "brown_conrady"
    with pytest.raises(ArmError, match="STALE_FRAME"):
        device.capture(1.)
    device.profile = None
    with pytest.raises(ArmError, match="CAMERA_DISCONNECTED"):
        device.capture(1.)


def test_settling_logs_controller_speed_feedback_for_commanded_motion():
    arm = make_arm(authorize=lambda: None)
    arm.initialize_motion()
    rows = []
    arm.emit = rows.append
    arm.report_time = arm.clock()
    arm.sdk.realtime_tcp_speed = 999.
    arm.sdk.realtime_joint_speeds = [5.] * 7
    pose = arm.read_tcp_pose()
    pause = arm.pause

    def publish_report(seconds):
        pause(seconds)
        arm.report_time = arm.clock()
        arm.sdk.realtime_tcp_speed = 72.
        arm.sdk.realtime_joint_speeds = [0.] * 6 + [-.3]

    arm.pause = publish_report
    arm.wait_until_motion_complete(pose=pose)
    feedback, = [row for row in rows if row["event"] == "motion_speed_feedback"]
    assert feedback["samples"] == 1
    assert feedback["peak_tcp_mm_s"] == 72.
    assert feedback["peak_j7_deg_s"] == pytest.approx(np.rad2deg(.3))
    assert feedback["peak_joint_deg_s"] == pytest.approx([0.] * 6 + [np.rad2deg(.3)])


def test_monitor_samples_and_propagates_telemetry_write_failure():
    """Adapted from Platform tests/test_arm_monitor.py."""
    from threading import Event

    from arm.monitor import ArmMonitor, AsyncTelemetry

    rows = []
    monitor = ArmMonitor(rows.append, rate_hz=2, buffer_s=30)
    for moment in (0., .1, .5):
        monitor.sample(moment, {"target": [0, 0, 1]})
    assert len(rows) == 2
    assert len(monitor.recent) == 3
    monitor.sample(31., {"target": [0, 0, 2]})
    assert len(monitor.recent) == 1

    failed = Event()

    def broken(row):
        failed.set()
        raise OSError("disk full")

    sink = AsyncTelemetry(broken)
    sink.write({"position_m": .1})
    assert failed.wait(2)
    sink.thread.join(2)
    with pytest.raises(OSError, match="disk full"):
        sink.close()


def test_failed_gripper_wait_does_not_report_stop_confirmed():
    from arm.geometry import ArmError

    arm = make_arm(gripper_authorize=lambda: None)
    arm.initialize_gripper()
    arm.sdk.set_gripper_g2_position = lambda *args, **kwargs: -100
    with pytest.raises(ArmError, match="SDK_ERROR") as failure:
        arm.grip_position(4)
    assert failure.value.vendor_code == -100
    assert failure.value.vendor_method == "set_gripper_g2_position"
    assert not arm.stop()
    assert arm.sdk.writes[-1] == ("set_state", 4)


def test_contact_retreat_requires_successful_contact_descent():
    from arm.geometry import ArmError, transform

    config = settings(tool_envelope_offset_m=(0., 0., -.12))
    arm = make_arm(config=config, authorize=lambda: None)
    arm.initialize_motion()
    lifted = transform(translation=[0., 0., .42])
    with pytest.raises(ArmError, match="CONTACT_PATH_INVALID"):
        arm.move_pose(lifted, .025, contact_first=True)
    release = transform(translation=[0., 0., .148])
    with pytest.raises(ArmError, match="TOOL_TABLE_LIMIT"):
        arm.move_pose(release, .005)
    arm.move_pose(release, .005, contact=True)
    with pytest.raises(ArmError, match="CONTACT_PATH_INVALID"):
        arm.move_pose(lifted, .025)
    arm.move_pose(lifted, .025, contact_first=True)
