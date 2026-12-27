"""YAML-facing schemas and conversion to metric driver and workflow settings."""
from ipaddress import IPv4Address
from math import pi, radians
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.spatial.transform import Rotation
import yaml

from .geometry import ArmError, OBSERVATION_TCP_Z_M, checked_transform

Vec3 = tuple[float, float, float]
Vec6 = tuple[float, float, float, float, float, float]
Vec7 = tuple[float, float, float, float, float, float, float]


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)


class XY(Settings):
    x_mm: float
    y_mm: float

    @property
    def xy_m(self):
        return np.array([self.x_mm, self.y_mm]) / 1000


class Target(XY):
    yaw_deg: float | None = None


class Task(Settings):
    source: XY | None = None
    target: Target | None = None

    @property
    def source_xy_m(self):
        return None if self.source is None else self.source.xy_m

    @property
    def target_xy_m(self):
        return None if self.target is None else self.target.xy_m

    @property
    def target_yaw_rad(self):
        yaw = None if self.target is None else self.target.yaw_deg
        return None if yaw is None else radians(yaw % 360)


class Load(Settings):
    verified: bool = False
    mass_kg: float | None = Field(None, ge=0)
    center_of_gravity_mm: Vec3 | None = None


class Robot(Settings):
    unloaded: Load = Load()
    loaded: Load = Load()
    ip: IPv4Address | None = None
    tcp_offset_mm_deg: Vec6 = (0.,) * 6
    tool_load_kg: float | None = Field(None, ge=0)
    tool_center_of_gravity_mm: Vec3 | None = None

class Camera(Settings):
    serial: str | None = Field(None, min_length=1)
    calibration_file: str = "calibration.yaml"
    width: int = Field(640, gt=0)
    height: int = Field(480, gt=0)
    fps: int = Field(30, gt=0)


class HandEye(Settings):
    parent_frame: Literal["tcp", "color_optical_frame"] = "tcp"
    child_frame: Literal["tcp", "color_optical_frame"] = "color_optical_frame"
    translation_unit: Literal["m", "mm"] = "m"
    T_tcp_from_camera: list[list[float]] | None = None
    T_camera_from_tcp: list[list[float]] | None = None

    @model_validator(mode="after")
    def validate_direction(self):
        forward = self.parent_frame == "tcp" and self.child_frame == "color_optical_frame"
        reverse = self.parent_frame == "color_optical_frame" and self.child_frame == "tcp"
        if not (forward or reverse) or (forward and self.T_camera_from_tcp is not None) or (
            reverse and self.T_tcp_from_camera is not None
        ):
            raise ValueError("matrix key and explicitly declared direction must agree")
        matrix = self.T_tcp_from_camera if forward else self.T_camera_from_tcp
        if matrix is not None:
            try:
                checked_transform(matrix)
            except (ArmError, ValueError) as error:
                raise ValueError(str(error)) from error
        return self

    def normalized_matrix(self):
        forward = self.parent_frame == "tcp"
        value = self.T_tcp_from_camera if forward else self.T_camera_from_tcp
        if value is None:
            return None
        result = checked_transform(value).copy()
        if self.translation_unit == "mm":
            result[:3, 3] /= 1000
        return result if forward else np.linalg.inv(result)


class Calibration(Settings):
    calibration_id: str | None = Field(None, min_length=1)
    calibration_status: Literal["unverified", "verified"] = "unverified"
    calibration_source: Literal["unmeasured", "measured", "synthetic"] = "unmeasured"
    controller_tcp_offset_mm_deg: Vec6 = (0.,) * 6
    hand_eye: HandEye = HandEye()

    @model_validator(mode="after")
    def verify_metadata(self):
        if self.calibration_status == "verified" and (
            not self.calibration_id or self.calibration_source == "unmeasured" or self.normalized_matrix() is None
        ):
            raise ValueError("verified calibration needs a source, ID and matrix")
        return self

    def normalized_matrix(self):
        return self.hand_eye.normalized_matrix()


class Depth(Settings):
    minimum_m: float = Field(.28, gt=0)
    maximum_m: float = Field(1., gt=0)
    minimum_pixels: int = Field(50, ge=3)
    valid_fraction: float = Field(.6, gt=0, le=1)

    @model_validator(mode="after")
    def ordered(self):
        if self.minimum_m >= self.maximum_m:
            raise ValueError("depth interval must be increasing")
        return self


class Vision(Settings):
    marker_dictionary: str = "DICT_4X4_50"
    marker_selection: Literal["auto_single", "specified_id"] = "auto_single"
    marker_id: int | None = Field(None, ge=0)
    marker_size_mm: float | None = Field(None, gt=0)
    refine_yaw: Literal[True] = True
    depth: Depth = Depth()
    center_depth: Depth = Depth(minimum_pixels=15, valid_fraction=.6)
    center_depth_mad_mm: float = Field(3., gt=0)
    center_depth_spread_mm: float = Field(5., gt=0)
    alignment_bands: tuple[tuple[float, float, float], ...] = ((30., .8, 50.), (10., .8, 25.), (0., .7, 8.))
    observation_distance_mm: float = Field(350., gt=0)
    plane_tolerance_mm: float = Field(2., gt=0)
    plane_inlier_fraction: float = Field(.8, gt=0, le=1)
    coarse_limit_mm: float = Field(20., gt=0)
    max_correction_mm: float = Field(5., gt=0, le=5)
    max_corrections: int = Field(8, ge=1, le=8)
    planar_tolerance_mm: float = Field(2., gt=0)
    pixel_tolerance: float = Field(4., gt=0)
    alignment_timeout_s: float = Field(45., gt=0)
    frame_timeout_s: float = Field(2., gt=0, le=10)
    max_tilt_deg: float | None = Field(None, gt=0, lt=90)

    @model_validator(mode="after")
    def validate_marker(self):
        import cv2

        bands = self.alignment_bands
        if (not bands or bands[-1][0] != 0 or any(a[0] <= b[0] for a, b in zip(bands, bands[1:]))
                or any(threshold < 0 or not 0 < gain <= 1 or not 0 < step <= 50
                       for threshold, gain, step in bands)):
            raise ValueError('invalid alignment bands')

        code = getattr(cv2.aruco, self.marker_dictionary, None)
        if not self.marker_dictionary.startswith("DICT_") or not isinstance(code, int):
            raise ValueError("unknown OpenCV ArUco dictionary")
        if self.marker_selection == "specified_id":
            size = cv2.aruco.getPredefinedDictionary(code).bytesList.shape[0]
            if self.marker_id is None or self.marker_id >= size:
                raise ValueError("specified_id requires an ID from the chosen dictionary")
        elif self.marker_id is not None:
            raise ValueError("auto_single discovers the ID")
        return self

    observation_m = property(lambda self: self.observation_distance_mm / 1000)
    plane_tolerance_m = property(lambda self: self.plane_tolerance_mm / 1000)
    coarse_limit_m = property(lambda self: self.coarse_limit_mm / 1000)
    max_correction_m = property(lambda self: self.max_correction_mm / 1000)
    planar_tolerance_m = property(lambda self: self.planar_tolerance_mm / 1000)
    timeout_s = property(lambda self: self.alignment_timeout_s)
    max_tilt_rad = property(lambda self: None if self.max_tilt_deg is None else radians(self.max_tilt_deg))


class Trial(Settings):
    verification_mode: Literal['manual', 'rgbd'] = 'manual'
    enabled: Literal[True] = True
    depth: Depth = Depth(minimum_m=.08)
    height_mm: float = Field(30., gt=0, le=40)
    held_tolerance_mm: float = Field(4., gt=0)
    stationary_tolerance_mm: float = Field(5., gt=0)
    minimum_projection_mm: float = Field(15., gt=0)
    attitude_tolerance_rad: float = Field(.01, gt=0, le=.025)
    slip_translation_mm: float | None = Field(None, gt=0)
    slip_rotation_deg: float | None = Field(None, gt=0, le=180)

    lift_m = property(lambda self: self.height_mm / 1000)
    held_tolerance_m = property(lambda self: self.held_tolerance_mm / 1000)
    stationary_tolerance_m = property(lambda self: self.stationary_tolerance_mm / 1000)
    minimum_projection_m = property(lambda self: self.minimum_projection_mm / 1000)


class Gripper(Settings):
    tcp_to_pinch_mm: float = Field(0., ge=0)
    tcp_to_pinch_verified: bool = False
    open_mm: int = Field(75, ge=0, le=84)
    close_mm: int = Field(4, ge=0, le=84)
    speed_mm_s: int = Field(25, ge=15, le=225)
    force: int = Field(25, ge=1, le=100)
    held_mm: tuple[float, float] | None = None
    tolerance_mm: float = Field(2., gt=0)
    timeout_s: float = Field(5., gt=0, le=10)
    verified_max_force: int | None = Field(None, ge=1, le=100)
    test_mode: Literal["empty", "object", "force_fixture"] = "empty"

    @model_validator(mode="after")
    def limits(self):
        if self.held_mm is not None:
            low, high = self.held_mm
            if not self.close_mm + self.tolerance_mm < low <= high < self.open_mm - self.tolerance_mm:
                raise ValueError("inconsistent G2 opening, closure and held range")
        if self.verified_max_force is not None and self.force > self.verified_max_force:
            raise ValueError("commanded force exceeds the reviewed limit")
        return self

    tcp_to_pinch_m = property(lambda self: self.tcp_to_pinch_mm / 1000)


class Grasp(Settings):
    marker_to_pinch_mm: Vec3 = (0., 0., -20.)
    closing_direction: Literal["left_right"] = "left_right"
    closing_axis_tcp: Vec3 | None = None
    yaw_adjustment_deg: float = 0.
    symmetric_180: bool = False

    @model_validator(mode="after")
    def closing_axis_planar(self):
        axis = self.closing_axis_tcp
        if axis is not None and (abs(axis[2]) > 1e-8 or not np.isclose(np.linalg.norm(axis), 1)):
            raise ValueError("G2 closing axis must be a unit vector in TCP XY")
        return self

    marker_to_pinch_m = property(lambda self: np.array(self.marker_to_pinch_mm) / 1000)
    yaw_adjustment_rad = property(lambda self: radians(self.yaw_adjustment_deg))


class Placement(Settings):
    height_mode: Literal["relative"] = "relative"
    z_offset_mm: float = -2.
    global_verification_enabled: Literal[False] = False
    candidate_xy_tolerance_mm: float = Field(3., gt=0)
    candidate_yaw_tolerance_deg: float = Field(2., gt=0, le=180)
    pick_record_max_age_s: float = Field(120., gt=0, le=600)

    offset_m = property(lambda self: self.z_offset_mm / 1000)


def meters(value):
    if value is None:
        return None
    return np.asarray(value) / 1000 if isinstance(value, tuple) else value / 1000


class PregraspProfile(Settings):
    observation_mm_s: float = Field(5, gt=0, le=80)
    approach_mm_s: float = Field(5, gt=0, le=30)
    trial_mm_s: float = Field(5, gt=0, le=30)
    lift_mm_s: float = Field(5, gt=0, le=150)
    retreat_mm_s: float | None = Field(None, gt=0, le=150)
    grasp_clearance_mm_s: float | None = Field(None, gt=0, le=150)
    grasp_entry_mm_s: float | None = Field(None, gt=0, le=150)
    lift_entry_mm_s: float | None = Field(None, gt=0, le=150)
    empty_entry_mm_s: float | None = Field(None, gt=0, le=150)
    split_long_moves: bool = False
    approach_acceleration_mm_s2: float = Field(20, gt=0, le=100)
    lift_acceleration_mm_s2: float = Field(20, gt=0, le=150)
    coarse_mm_s: float = Field(gt=0, le=100)
    fine_mm_s: float = Field(gt=0, le=30)
    transfer_mm_s: float = Field(gt=0, le=300)
    alignment_acceleration_mm_s2: float = Field(gt=0, le=100)
    transfer_acceleration_mm_s2: float = Field(gt=0, le=150)


class Mzi300Profile(PregraspProfile):
    # Keep the original PregraspProfile limits for all other tasks.
    approach_mm_s: Literal[40.]
    trial_mm_s: Literal[20.]
    lift_mm_s: Literal[200.]
    grasp_clearance_mm_s: Literal[200.]
    transfer_mm_s: Literal[300.]


class PregraspProfiles(Settings):
    conservative: PregraspProfile | Mzi300Profile = PregraspProfile(coarse_mm_s=5, fine_mm_s=5, transfer_mm_s=5, alignment_acceleration_mm_s2=20, transfer_acceleration_mm_s2=20)
    fast: PregraspProfile = PregraspProfile(observation_mm_s=25, coarse_mm_s=25, fine_mm_s=10, transfer_mm_s=25, approach_mm_s=10, trial_mm_s=10, lift_mm_s=25, alignment_acceleration_mm_s2=20, transfer_acceleration_mm_s2=20)
    candidate: PregraspProfile = PregraspProfile(observation_mm_s=80, coarse_mm_s=50, fine_mm_s=20, transfer_mm_s=80, approach_mm_s=30, trial_mm_s=30, lift_mm_s=80, approach_acceleration_mm_s2=100, lift_acceleration_mm_s2=150, alignment_acceleration_mm_s2=100, transfer_acceleration_mm_s2=150)


class Motion(Settings):
    # Only the USB MZI profile opts passive mounts into the ID05 firmware review.
    mzi_remote_review: bool = Field(False, strict=True)
    mzi_pickup_margin: bool = Field(False, strict=True)
    mzi_fast_empty: bool = Field(False, strict=True)
    mzi_sim_control: bool = Field(False, strict=True)
    mzi_cruise: bool = Field(False, strict=True)
    mzi_unified: bool = Field(False, strict=True)
    mzi_speed_200: bool = Field(False, strict=True)
    mzi_speed_300: bool = Field(False, strict=True)
    mzi_speed_adaptive: bool = Field(False, strict=True)
    mzi_speed_100: bool = Field(False, strict=True)
    mzi_speed_160: bool = Field(False, strict=True)
    native_fast_empty: bool = Field(False, strict=True)
    # Optional conservative rejection of downward J2 branches during IK only.
    ik_j2_floor_deg: float | None = Field(None, ge=-118, lt=0)
    approach_test_clearance_mm: float | None = Field(None, gt=0)
    workspace_min_mm: Vec3 | None = None
    workspace_max_mm: Vec3 | None = None
    corridor_min_mm: Vec3 | None = None
    corridor_max_mm: Vec3 | None = None
    joint_min_deg: Vec7 | None = None
    joint_max_deg: Vec7 | None = None
    table_z_mm: float | None = None
    minimum_tcp_z_mm: float | None = None
    observation_tcp_z_mm: float | None = None
    adaptive_observation: bool = False
    combine_observation_motion: bool = False
    observation_reference_z_mm: float | None = None
    observation_rpy_deg: Vec3 | None = None
    transfer_tcp_z_mm: float | None = None
    combine_transfer_motion: bool = False
    pregrasp_clearance_mm: float | None = Field(None, gt=0)
    clearance_transit_mm_s: float | None = Field(None, gt=0, le=200)
    retreat_clearance_mm: float | None = Field(None, gt=0)
    motion_test_delta_mm: Vec3 | None = None
    tool_envelope_radius_mm: float | None = Field(None, gt=0)
    tool_envelope_offset_mm: Vec3 | None = None
    carried_envelope_radius_mm: float | None = Field(None, gt=0)
    carried_envelope_offset_mm: Vec3 | None = None
    contact_allowance_mm: float = Field(0., ge=0)
    speed_mm_s: float | None = Field(None, gt=0, le=300)
    pregrasp_profile: Literal['conservative', 'fast', 'candidate'] = 'candidate'
    pregrasp_profiles: PregraspProfiles = PregraspProfiles()
    acceleration_mm_s2: float | None = Field(None, gt=0, le=500)
    approach_speed_mm_s: float | None = Field(None, gt=0, le=40)
    release_speed_mm_s: float | None = Field(None, gt=0, le=20)
    max_joint_speed_rad_s: float = Field(.25, gt=0, le=pi)
    joint_acceleration_rad_s2: float = Field(.5, gt=0, le=1.)
    position_tolerance_m: float = Field(.001, gt=0)
    rotation_tolerance_rad: float = Field(.012, gt=0)
    joint_tolerance_rad: float = Field(.025, gt=0)
    settle_speed_m_s: float = Field(.003, gt=0)
    settle_speed_rad_s: float = Field(.02, gt=0)
    timeout_s: float = Field(20., gt=0, le=120)
    path_step_m: float = Field(.005, gt=0, le=.005)
    path_step_rad: float = Field(.05, gt=0, le=.05)

    @model_validator(mode="after")
    def plausible_bounds(self):
        if self.native_fast_empty and not (self.mzi_speed_160 and self.acceleration_mm_s2 is not None
                and self.acceleration_mm_s2 >= 90. and self.joint_acceleration_rad_s2==.5
                and self.pregrasp_profiles.conservative.transfer_acceleration_mm_s2==30.):
            raise ValueError('空爪加速度档需要原生高位 160/45 和原有持件限值')
        p = self.pregrasp_profiles.conservative
        if self.mzi_speed_300:
            if not (self.mzi_speed_adaptive and self.mzi_speed_200
                    and isinstance(p, Mzi300Profile) and self.approach_speed_mm_s == 40.
                    and self.release_speed_mm_s == 20. and self.clearance_transit_mm_s == 200.):
                raise ValueError('300/100 要求完整的分段选速和近台速度配置')
        elif (isinstance(p, Mzi300Profile) or (self.approach_speed_mm_s or 0.) > 35.
              or (self.release_speed_mm_s or 0.) > 5. or (self.clearance_transit_mm_s or 0.) > 150.):
            raise ValueError('仅独立 300/100 档允许提高升降、接近和落台上限')
        if self.mzi_speed_adaptive and not self.mzi_speed_200:
            raise ValueError('分段选速要求原生 200/80 六件档')
        if self.mzi_speed_200 and self.acceleration_mm_s2 != 150.:
            raise ValueError('200/80 需要现场基础加速度配置 150 mm/s²')
        if self.mzi_speed_200 or self.mzi_speed_100:
            vertical_limit = 200. if self.mzi_speed_300 else 100. if self.mzi_speed_adaptive else 20.
            approach = 40. if self.mzi_speed_300 else 10.
            if self.mzi_speed_adaptive and not (
                    self.pregrasp_clearance_mm == 40. and self.approach_speed_mm_s is not None
                    and self.approach_speed_mm_s >= approach and p.approach_mm_s == approach
                    and p.approach_acceleration_mm_s2 == 20. and p.lift_acceleration_mm_s2 == 30.
                    and p.grasp_entry_mm_s is None and p.lift_entry_mm_s is None):
                raise ValueError(f'分段选速要求末段 40 mm、接近 {approach:g}/20 和升降加速度 30 mm/s²')
            if not (not (self.mzi_speed_200 and self.mzi_speed_100)
                    and not self.mzi_speed_160 and not self.native_fast_empty
                    and self.joint_acceleration_rad_s2 == .5 and p.transfer_acceleration_mm_s2 == (60. if self.mzi_speed_200 else 30.)
                    and p.observation_mm_s == p.retreat_mm_s == 40.
                    and self.clearance_transit_mm_s == p.lift_mm_s == p.grasp_clearance_mm_s == vertical_limit
                    and self.release_speed_mm_s is not None
                    and max(self.release_speed_mm_s, p.trial_mm_s) <= (20. if self.mzi_speed_300 else 5.)
                    and (self.mzi_speed_adaptive or p.approach_mm_s <= 5.)):
                raise ValueError('100/50、200/80、300/100 要求匹配各档近台速度和加速度，禁止叠加提速')
        tcp, joint = ((300., 100.) if self.mzi_speed_300 else
                      (200., 80.) if self.mzi_speed_200 else
                      (100., 50.) if self.mzi_speed_100 else (160., 45.))
        if self.high_transit and not (
                self.mzi_unified and self.mzi_sim_control and self.mzi_cruise and self.mzi_pickup_margin
                and not self.mzi_fast_empty and self.transfer_tcp_z_mm == 400.
                and self.combine_transfer_motion and self.combine_observation_motion
                and self.speed_mm_s == tcp and self.max_joint_speed_rad_s == radians(joint)
                and self.pregrasp_profile == 'conservative'
                and self.pregrasp_profiles.conservative.transfer_mm_s == tcp):
            raise ValueError(f'{tcp:g}/{joint:g} 仅适用于统一档 Z400 高位搬运')
        if self.clearance_transit_mm_s is not None and (
            self.speed_mm_s is None or self.clearance_transit_mm_s > self.speed_mm_s
            or self.pregrasp_clearance_mm is None
        ):
            raise ValueError("clearance transit requires a clearance and a sufficient TCP speed limit")
        if (self.carried_envelope_radius_mm is None) != (self.carried_envelope_offset_mm is None):
            raise ValueError("carried envelope radius and offset must be configured together")
        for low, high in ((self.workspace_min_mm, self.workspace_max_mm),
                          (self.corridor_min_mm, self.corridor_max_mm),
                          (self.joint_min_deg, self.joint_max_deg)):
            if low is not None and high is not None and not np.all(np.array(low) < high):
                raise ValueError("motion limits must be increasing")
        if self.observation_reference_z_mm is not None and self.table_z_mm is not None:
            if self.observation_reference_z_mm < self.table_z_mm:
                raise ValueError("observation reference is below the table")
        return self

    workspace_min_m = property(lambda self: meters(self.workspace_min_mm))
    workspace_max_m = property(lambda self: meters(self.workspace_max_mm))
    corridor_min_m = property(lambda self: meters(self.corridor_min_mm))
    corridor_max_m = property(lambda self: meters(self.corridor_max_mm))
    joint_min_rad = property(lambda self: None if self.joint_min_deg is None else np.deg2rad(self.joint_min_deg))
    joint_max_rad = property(lambda self: None if self.joint_max_deg is None else np.deg2rad(self.joint_max_deg))
    table_z_m = property(lambda self: meters(self.table_z_mm))
    minimum_tcp_z_m = property(lambda self: meters(self.minimum_tcp_z_mm))
    observation_tcp_z_m = property(lambda self: meters(self.observation_tcp_z_mm))
    observation_reference_z_m = property(lambda self: meters(self.observation_reference_z_mm))
    observation_rotation = property(lambda self: None if self.observation_rpy_deg is None else
                                    Rotation.from_euler("xyz", self.observation_rpy_deg, degrees=True).as_matrix())
    transfer_height_m = property(lambda self: meters(self.transfer_tcp_z_mm))
    pregrasp_clearance_m = property(lambda self: meters(self.pregrasp_clearance_mm))
    clearance_transit_m_s = property(lambda self: meters(self.clearance_transit_mm_s))

    @property
    def grasp_clearance_m_s(self):
        speed = self.clearance_transit_mm_s
        cap = getattr(self.pregrasp_profiles, self.pregrasp_profile).grasp_clearance_mm_s
        return meters(min(speed, cap) if speed is not None and cap is not None else speed)

    retreat_clearance_m = property(lambda self: meters(self.retreat_clearance_mm))
    motion_test_delta_m = property(lambda self: meters(self.motion_test_delta_mm))
    tool_envelope_radius_m = property(lambda self: meters(self.tool_envelope_radius_mm))
    tool_envelope_offset_m = property(lambda self: meters(self.tool_envelope_offset_mm))
    carried_envelope_radius_m = property(lambda self: meters(self.carried_envelope_radius_mm))
    carried_envelope_offset_m = property(lambda self: meters(self.carried_envelope_offset_mm))
    contact_allowance_m = property(lambda self: meters(self.contact_allowance_mm))
    speed_m_s = property(lambda self: meters(self.speed_mm_s))
    acceleration_m_s2 = property(lambda self: meters(self.acceleration_mm_s2))
    approach_speed_m_s = property(lambda self: meters(self.approach_speed_mm_s))
    release_speed_m_s = property(lambda self: meters(self.release_speed_mm_s))

    @property
    def high_transit(self):
        return self.mzi_speed_100 or self.mzi_speed_160 or self.mzi_speed_200

    def high_speed_profile(self, *, native=False, speed_100=False, speed_200=False, speed_adaptive=False, speed_300=False):
        """Apply the explicit Z400 session setting to a standard six-part job."""
        if speed_300 and (not native or speed_100 or speed_200 or speed_adaptive):
            raise ValueError('300/100 仅支持独立的原生高位档')
        if speed_adaptive and speed_200:
            raise ValueError('分段选速和固定 200/80 不能叠加')
        # Keep the high-plane gates shared. Only the measured vertical
        # planner may turn the three additional ceilings into motion rates.
        speed_adaptive = speed_adaptive or speed_300
        speed_200 = speed_200 or speed_adaptive
        if speed_200 and (not native or speed_100 or self.acceleration_mm_s2 != 150.):
            raise ValueError('200/80 仅支持独立的原生高位档，需现场 150 mm/s² 基础配置')
        if speed_100 and not native:
            raise ValueError('100/50 仅供方案 A 原生执行器使用')
        tcp, joint = ((300., 100.) if speed_300 else (200., 80.) if speed_200 else
                      (100., 50.) if speed_100 else (160., 45.))
        profile = self.pregrasp_profiles.conservative
        if not (self.speed_mm_s == profile.transfer_mm_s == profile.observation_mm_s == 40.
                and self.max_joint_speed_rad_s == radians(10.)
                and self.joint_acceleration_rad_s2 == .5 and profile.transfer_acceleration_mm_s2 == 30.
                and self.clearance_transit_mm_s == profile.lift_mm_s == profile.grasp_clearance_mm_s == 20.
                and self.release_speed_mm_s is not None
                and max(self.release_speed_mm_s, profile.approach_mm_s, profile.trial_mm_s) <= 5.):
            raise ValueError(f'{tcp:g}/{joint:g} 与原始任务速度或加速度配置不匹配')
        data = self.model_dump()
        data.update(mzi_speed_100=speed_100, mzi_speed_200=speed_200, mzi_speed_160=not (speed_100 or speed_200),
                    native_fast_empty=native and not (speed_100 or speed_200), speed_mm_s=tcp,
                    max_joint_speed_rad_s=radians(joint))
        data['pregrasp_profiles']['conservative']['transfer_mm_s'] = tcp
        if speed_200:
            data['pregrasp_profiles']['conservative']['transfer_acceleration_mm_s2'] = 60.
        if speed_300:
            data.update(mzi_speed_300=True, mzi_speed_adaptive=True, clearance_transit_mm_s=200.,
                        approach_speed_mm_s=40., release_speed_mm_s=20.)
            data['pregrasp_profiles']['conservative'].update(
                grasp_clearance_mm_s=200., lift_mm_s=200., approach_mm_s=40., trial_mm_s=20.)
        elif speed_adaptive:
            data.update(mzi_speed_adaptive=True, clearance_transit_mm_s=100.)
            data['pregrasp_profiles']['conservative'].update(
                grasp_clearance_mm_s=100., lift_mm_s=100., approach_mm_s=10.)
        return Motion.model_validate(data)

    def at_transit_height(self, start, goal):
        tol = min(.001, self.position_tolerance_m)
        return all(abs(p[2,3] - OBSERVATION_TCP_Z_M) <= tol for p in (start, goal))

    def empty_acceleration(self, speed):
        # empty_leg_speed grants the full rate only to Z400 XY moves.
        return .150 if self.mzi_speed_300 and speed == self.speed_m_s else .030

    def empty_leg_speed(self, stage, start, goal):
        """Only the high transit plane and vertical ascent after normal retreat."""
        profile = getattr(self.pregrasp_profiles, self.pregrasp_profile)
        if self.high_transit:
            if (stage in ('observation', 'observation_move', 'park', 'pregrasp_transfer')
                    and self.at_transit_height(start, goal)
                    and np.linalg.norm(goal[:2,3] - start[:2,3]) > .001):
                return profile.transfer_mm_s / 1000.
            return profile.observation_mm_s / 1000.
        base_m_s = (profile.transfer_mm_s if stage == 'pregrasp_transfer' else profile.observation_mm_s) / 1000.
        if not self.mzi_fast_empty or stage not in ('observation', 'observation_move', 'park', 'pregrasp_transfer'):
            return base_m_s
        tol = min(.001, self.position_tolerance_m)
        z0, z1 = start[2, 3], goal[2, 3]
        xy = np.linalg.norm(goal[:2, 3] - start[:2, 3])
        high = (xy > tol and abs(z0 - OBSERVATION_TCP_Z_M) <= tol
                and abs(z1 - OBSERVATION_TCP_Z_M) <= tol)
        rising = (stage != 'pregrasp_transfer' and .240 <= z0 and z1 - z0 > tol
                  and z1 <= OBSERVATION_TCP_Z_M + tol and xy <= tol)
        base_m_s = min(base_m_s, self.speed_m_s)
        return min(.050, 1.25 * base_m_s) if high or rising else base_m_s

    @property
    def empty_j7_rad_s(self):
        rate = self.max_joint_speed_rad_s
        return min(radians(14.), 1.4 * rate) if self.mzi_fast_empty else rate


class Safety(Settings):
    arm_motion_enabled: bool = False
    gripper_motion_enabled: bool = False
    negative_release_offset_verified: bool = False
    paths_verified: bool = False
    stop_and_watchdog_verified: bool = False
    gripper_fixture_verified: bool = False


class Hardware(Settings):
    robot: Robot = Robot()
    camera: Camera = Camera()
    gripper: Gripper = Gripper()
    grasp: Grasp = Grasp()
    vision: Vision = Vision()
    trial_lift: Trial = Trial()
    placement: Placement = Placement()
    motion: Motion = Motion()
    safety: Safety = Safety()


class Config(Hardware):
    task: Task
    calibration: Calibration

    @property
    def remote_review_part(self):
        marker = self.vision.marker_id
        return marker == 5 or (self.motion.mzi_remote_review and marker in (4, 21, 22))

    @property
    def screen_symmetric_transfer(self):
        return self.grasp.symmetric_180 and (self.vision.marker_id == 4 or self.remote_review_part)

    robot_ip = property(lambda self: None if self.robot.ip is None else str(self.robot.ip))
    tool_load_kg = property(lambda self: self.robot.unloaded.mass_kg if self.robot.unloaded.mass_kg is not None else self.robot.tool_load_kg)
    tool_center_of_gravity_mm = property(lambda self: self.robot.unloaded.center_of_gravity_mm if self.robot.unloaded.center_of_gravity_mm is not None else self.robot.tool_center_of_gravity_mm)
    trial = property(lambda self: self.trial_lift)

    @property
    def sdk_tcp_offset_mm_rad(self):
        offset = self.robot.tcp_offset_mm_deg
        return (*offset[:3], *(radians(x) for x in offset[3:]))

    @property
    def candidate_tcp_from_camera(self):
        """Inspect a recorded transform without asserting physical validation."""
        result = self.calibration.normalized_matrix()
        if result is None or (
            self.calibration.controller_tcp_offset_mm_deg != self.robot.tcp_offset_mm_deg
        ):
            raise ArmError("HAND_EYE_UNAVAILABLE")
        return result

    @property
    def tcp_from_camera(self):
        if self.calibration.calibration_status != "verified":
            raise ArmError("HAND_EYE_UNAVAILABLE")
        return self.candidate_tcp_from_camera

    def verify_measured_calibration(self):
        if self.calibration.calibration_source != "measured":
            raise ArmError("HAND_EYE_UNAVAILABLE", "verified measured calibration required")
        return self.tcp_from_camera


def _read_yaml(path, schema):
    with Path(path).open(encoding="utf-8") as file:
        value = yaml.safe_load(file)
    return schema.model_validate(value if value is not None else {})


def load_config(task_path, hardware_path, calibration_path=None):
    hardware = _read_yaml(hardware_path, Hardware)
    task = _read_yaml(task_path, Task)
    if calibration_path is None:
        calibration_path = Path(hardware_path).parent / hardware.camera.calibration_file
        calibration = _read_yaml(calibration_path, Calibration) if calibration_path.exists() else Calibration()
    else:
        calibration = _read_yaml(calibration_path, Calibration)
    return Config(**hardware.model_dump(), task=task, calibration=calibration)


def offline_config(task=None):
    """Deterministic synthetic fixture. Deliberately distinct from real templates."""
    return Config.model_validate({
        "task": task if task is not None else {
            "source": {"x_mm": 300, "y_mm": 200},
            "target": {"x_mm": 400, "y_mm": 100, "yaw_deg": 90},
        },
        "calibration": {
            "calibration_id": "synthetic-v1", "calibration_status": "verified", "calibration_source": "synthetic",
            "hand_eye": {"T_tcp_from_camera": [[1, 0, 0, .032], [0, 1, 0, -.014],
                                                [0, 0, 1, .030], [0, 0, 0, 1]]},
        },
        "robot": {"unloaded": {"verified": True, "mass_kg": 1., "center_of_gravity_mm": [0, 0, 80]}, "loaded": {"verified": True, "mass_kg": 1.2, "center_of_gravity_mm": [0, 0, 85]}},
        "grasp": {"closing_axis_tcp": [1, 0, 0]},
        "gripper": {"verified_max_force": 25, "tcp_to_pinch_mm": 173.5, "held_mm": [15, 50]},  # legacy synthetic fixture only
        "vision": {"max_tilt_deg": 10, "marker_size_mm": 46, "depth": {"minimum_m": .15},
                   "center_depth": {"minimum_m": .15, "minimum_pixels": 15}},
        "trial_lift": {"slip_translation_mm": 5., "slip_rotation_deg": 5.},
        "safety": {"arm_motion_enabled": True, "gripper_motion_enabled": True,
                   "negative_release_offset_verified": True, "paths_verified": True,
                   "stop_and_watchdog_verified": True, "gripper_fixture_verified": True},
        "motion": {
            "workspace_min_mm": [100, -100, -100], "workspace_max_mm": [650, 450, 750],
            "corridor_min_mm": [100, -100, -100], "corridor_max_mm": [650, 450, 750],
            "joint_min_deg": [-170] * 7, "joint_max_deg": [170] * 7,
            "observation_tcp_z_mm": 400., "observation_reference_z_mm": 60.,
            "observation_rpy_deg": [180, 0, 0], "transfer_tcp_z_mm": 490.,
            "pregrasp_clearance_mm": 70., "retreat_clearance_mm": 70.,
            "minimum_tcp_z_mm": 175., "table_z_mm": 0., "motion_test_delta_mm": [0, 0, 10],
            "tool_envelope_radius_mm": 100., "tool_envelope_offset_mm": [0, 0, 80],
            "carried_envelope_radius_mm": 25., "carried_envelope_offset_mm": [0, 0, 130],
            "contact_allowance_mm": 2., "speed_mm_s": 50., "acceleration_mm_s2": 150.,
            "pregrasp_profile": "conservative",
            "approach_speed_mm_s": 15., "release_speed_mm_s": 4.,
        },
    })
