"""Deterministic Mock SDK and analytic RGB-D fixtures adapted from Platform 527c381."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .camera import Frame
from .geometry import ArmError, marker_pose, transform
from .xarm import XArm, sdk_pose


class OfflineClock:
    def __init__(self):
        self.now = 0.

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class OfflineSDK:
    connected = True
    is_simulation_robot = False
    axis = 7
    world_offset = (0.,) * 6
    mode = 0

    def __init__(self, config, object_pose, object_moves):
        self.config = config
        self.tcp_offset = config.sdk_tcp_offset_mm_rad
        self.tcp_load = [config.tool_load_kg, list(config.tool_center_of_gravity_mm)]
        start = np.r_[config.task.source_xy_m, config.motion.observation_tcp_z_m]
        self.pose = sdk_pose(transform(config.motion.observation_rotation, start))
        self.state = 2
        self.j7 = 0.
        self.grip = config.gripper.open_mm
        self.gripper_enabled = False
        self.object_moves = object_moves
        self.marker_on_table = object_pose.copy()
        self.tcp_from_marker = None
        self.commands = []

    def marker_transform(self, tcp):
        return self.marker_on_table if self.tcp_from_marker is None else tcp @ self.tcp_from_marker

    def get_state(self):
        return 0, self.state

    def get_err_warn_code(self):
        return 0, [0, 0]

    def get_cmdnum(self):
        return 0, 0

    def get_position(self, **kwargs):
        return 0, self.pose

    def get_servo_angle(self, **kwargs):
        return 0, [0.] * 6 + [self.j7]

    def get_forward_kinematics(self, joints, **kwargs):
        rotation = Rotation.from_euler("xyz", self.pose[3:]) * Rotation.from_rotvec([0, 0, joints[6] - self.j7])
        return 0, [*self.pose[:3], *rotation.as_euler("xyz")]

    def set_servo_angle(self, *, servo_id, angle, **kwargs):
        assert servo_id == 7
        _, self.pose = self.get_forward_kinematics([0.] * 6 + [angle])
        self.j7 = angle
        self.commands.append(("set_servo_angle", servo_id, angle))
        return 0

    def get_inverse_kinematics(self, pose, **kwargs):
        return 0, [0.] * 7

    def is_joint_limit(self, joints, **kwargs):
        return 0, False

    def is_tcp_limit(self, pose, **kwargs):
        return 0, False

    def set_state(self, state):
        self.commands.append(("set_state", state))
        self.state = state
        return 0

    def set_mode(self, mode):
        self.commands.append(("set_mode", mode))
        self.mode = mode
        return 0

    def motion_enable(self, *, enable):
        self.commands.append(("motion_enable", enable))
        return 0

    def set_position(self, *pose, **kwargs):
        self.commands.append(("set_position", pose))
        self.pose = list(pose)
        return 0

    def set_tcp_load(self, mass, center, **kwargs):
        self.commands.append(("set_tcp_load", mass, center))
        self.tcp_load = [mass, center]
        return 0

    def get_gripper_g2_position(self, **kwargs):
        return 0, self.grip

    def get_gripper_err_code(self, **kwargs):
        return 0, 0

    def get_gripper_version(self):
        return 0, "3.4.3"

    def get_gripper_status(self):
        return 0, (8 if self.gripper_enabled else 0) | (2 if self.gripper_enabled and self.grip != self.config.gripper.open_mm else 0)

    def set_gripper_enable(self, *, enable, check_baud):
        self.commands.append(("set_gripper_enable", enable))
        self.gripper_enabled = enable
        return 0

    def set_gripper_g2_position(self, position, **kwargs):
        if not self.gripper_enabled:
            return -1
        self.commands.append(("set_gripper_g2_position", position))
        limits = self.config.gripper
        tcp = self.arm.read_tcp_pose()
        closing = position == limits.close_mm
        if closing and self.object_moves:
            self.tcp_from_marker = np.linalg.solve(tcp, self.marker_on_table)
        elif not closing and self.tcp_from_marker is not None:
            self.marker_on_table = self.marker_transform(tcp)
            self.tcp_from_marker = None
        # Both a secure hold and a stationary object that blocks closure can
        # report the same opening. The depth test is what distinguishes them.
        held_range = limits.held_mm if limits.held_mm is not None else (limits.close_mm, limits.open_mm)
        self.grip = float(np.mean(held_range)) if closing else position
        return 0

    def disconnect(self):
        self.connected = False


class MarkerFrames:
    """Generate synchronized color, depth and pinhole intrinsics without hardware."""

    def __init__(self, config, arm, marker_id):
        self.config, self.arm = config, arm
        self.number = 0
        self.marker_id = marker_id
        self.dictionary = cv2.aruco.getPredefinedDictionary(
            getattr(cv2.aruco, config.vision.marker_dictionary))
        self.width, self.height = config.camera.width, config.camera.height
        self.k = np.array([[570. * self.width / 640., 0., self.width / 2.],
                           [0., 570. * self.height / 480., self.height / 2.], [0., 0., 1.]])

    def capture(self, timeout):
        if timeout < .04:
            self.arm.pause(timeout)
            raise ArmError("CAMERA_TIMEOUT")
        self.arm.pause(.04)
        tcp = self.arm.read_tcp_pose()
        camera = tcp @ self.config.tcp_from_camera
        body = self.arm.sdk.marker_transform(tcp)
        # +X points toward the marker's top edge, and +Y toward its left edge.
        local = .023 * np.array([[1, 1, 0, 0], [1, -1, 0, 0], [-1, -1, 0, 0], [-1, 1, 0, 0]])
        local[:, 3] = 1.
        camera_from_marker = np.linalg.solve(camera, body)
        points = (camera_from_marker @ local.T).T[:, :3]
        width, height = self.width, self.height
        if np.any(points[:, 2] <= 0):
            gray = np.full((height, width), 255, dtype=np.uint8)
            depth = np.full(gray.shape, np.nan)
        else:
            uv = (self.k @ (points / points[:, 2:3]).T).T[:, :2].astype(np.float32)
            marker = cv2.aruco.generateImageMarker(self.dictionary, self.marker_id, 96)
            source = np.array([[0, 0], [95, 0], [95, 95], [0, 95]], np.float32)
            gray = cv2.warpPerspective(marker, cv2.getPerspectiveTransform(source, uv), (width, height),
                                       flags=cv2.INTER_NEAREST, borderValue=255)
            yy, xx = np.indices(gray.shape)
            normal = camera_from_marker[:3, 2]
            denom = (normal[0] * (xx - self.k[0, 2]) / self.k[0, 0]
                     + normal[1] * (yy - self.k[1, 2]) / self.k[1, 1] + normal[2])
            depth = np.divide(normal @ points[0], denom, out=np.full(gray.shape, np.nan),
                              where=np.abs(denom) > 1e-8)
        self.number += 1
        capture_time = self.arm.clock()
        return Frame(np.repeat(gray[:, :, None], 3, axis=2), depth, self.k, (), "none",
                     self.number, capture_time, capture_time)

    def capture_rgb(self, timeout):
        return self.capture(timeout)


def replay(config, *, held=True, frames=None, object_pose=None, marker_id=None):
    clock = OfflineClock()
    if (config.task.source_xy_m is None or config.task.target_xy_m is None
            or config.motion.observation_tcp_z_m is None or config.motion.observation_reference_z_m is None
            or config.motion.observation_rotation is None or config.tool_load_kg is None
            or config.tool_center_of_gravity_mm is None):
        raise ArmError("OFFLINE_CONFIGURATION_INCOMPLETE", "task, observation and unloaded load required")
    config.tcp_from_camera
    if object_pose is None:
        xyz = np.r_[config.task.source_xy_m + [.008, -.006], config.motion.observation_reference_z_m]
        object_pose = marker_pose(xyz, np.deg2rad(27.))
    if marker_id is None:
        marker_id = config.vision.marker_id if config.vision.marker_id is not None else 7
    sdk = OfflineSDK(config, object_pose, held)
    arm = XArm(sdk, config, authorize=lambda: None, gripper_authorize=lambda: None,
               clock=clock, pause=clock.advance)
    sdk.arm = arm
    arm.confirm_lift = lambda: bool(sdk.object_moves)
    return arm, frames if frames is not None else MarkerFrames(config, arm, marker_id)
