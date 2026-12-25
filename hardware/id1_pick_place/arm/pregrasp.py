"""Shared RGB alignment and locked pregrasp geometry."""
from dataclasses import dataclass
import numpy as np

from .alignment import rgb_correction, level_marker_pose
from .geometry import ArmError, grasp_pose, rotation_error, OBSERVATION_TCP_Z_M, transform
from scipy.spatial.transform import Rotation
from .perception import DepthFusionOptions, MarkerObservation, rays
from .visual_debug import project_pixel


CENTER_FRAMES = 5


@dataclass(frozen=True)
class GraspTarget:
    marker_pose_base: np.ndarray
    observation_tcp: np.ndarray
    pregrasp_tcp: np.ndarray
    grasp_tcp: np.ndarray


def plan_target(marker, observation_tcp, marker_to_pinch, tcp_to_pinch, closing_axis, yaw_adjustment, *, flipped=False):
    grasp = grasp_pose(marker, marker_to_pinch, tcp_to_pinch, closing_axis, yaw_adjustment, flipped=flipped)
    pre = grasp.copy()
    pre[2, 3] = observation_tcp[2, 3]
    return GraspTarget(marker.copy(), observation_tcp.copy(), pre, grasp)


def select_target(arm, config, observation, sample):
    grasp = config.grasp
    target = plan_target(observation.pose, sample[0], grasp.marker_to_pinch_m,
                         config.gripper.tcp_to_pinch_m, grasp.closing_axis_tcp,
                         grasp.yaw_adjustment_rad)
    horizontal = sample[0].copy()
    horizontal[:2, 3] = target.pregrasp_tcp[:2, 3]
    if config.motion.mzi_pickup_margin:
        # Evaluate measured TCP XY before even sending a feasibility query
        # for the outstretched pose, and before any pregrasp transfer or turn.
        from .m02 import require_mzi_pickup_margin
        require_mzi_pickup_margin({config.vision.marker_id: {'xy_mm': horizontal[:2, 3]*1000.}}, 'D435 精定位')
    arm.check_path([sample[0], horizontal])
    return horizontal, target


def opposite_grasp(pose):
    """Reverse both horizontal tool axes, preserving the pinch point and tool Z."""
    alternate = pose.copy()
    alternate[:3, :2] *= -1
    return alternate


def rotate_target(arm, config, target, emit, monitor, *, manual=False, confirm=None, flipped=None):
    options = [target.pregrasp_tcp]
    if config.grasp.symmetric_180:
        options.append(opposite_grasp(target.pregrasp_tcp))
        if flipped is not None:
            options = [options[int(flipped)]]
    kwargs = {'empty_pregrasp': True} if config.motion.mzi_fast_empty else {}
    settled, chosen = arm.rotate_j7(options, emit, monitor, manual=manual, confirm=confirm, **kwargs)
    grasp = target.grasp_tcp.copy()
    grasp[:3, :3] = chosen[:3, :3]
    return settled, grasp


def measure_marker(frames, tracker, sample, hand_eye, vision):
    limits = vision.center_depth
    options = DepthFusionOptions(minimum_m=limits.minimum_m, maximum_m=limits.maximum_m,
        roi_radius_px=3, minimum_pixels=limits.minimum_pixels, valid_fraction=limits.valid_fraction,
        max_mad_m=vision.center_depth_mad_mm / 1000., max_temporal_range_m=vision.center_depth_spread_mm / 1000.,
        minimum_frames=CENTER_FRAMES, maximum_frames=CENTER_FRAMES, edge_margin_px=2.,
        inlier_radius_m=vision.center_depth_mad_mm / 1000.,
        minimum_inlier_fraction=.7)
    # Decode as frames arrive. A rejection stops acquisition immediately and
    # only the final accepted frame's intrinsics are needed for projection.
    frame = None
    def stream():
        nonlocal frame
        for frame in frames:
            yield frame
    quality = tracker.fuse_depth(stream(), options, settled_at=sample[1])
    detection = quality.detections[-1]
    centers = [item.center_px for item in quality.detections]
    if any(np.linalg.norm(center - centers[0]) > vision.pixel_tolerance for center in centers[1:]):
        raise ArmError('MARKER_UNSTABLE')
    camera = sample[0] @ hand_eye
    pose = level_marker_pose(frame, detection.corners_px, detection.center_px, quality.depth_m, camera)
    directions = rays(frame, detection.corners_px) @ camera[:3,:3].T
    factors = (pose[2,3] - camera[2,3]) / directions[:,2]
    corners = camera[:3,3] + directions * factors[:,None]
    lengths = np.linalg.norm(np.roll(corners,-1,axis=0)-corners, axis=1)
    if min(lengths) < 1e-6 or min(lengths) < .7 * max(lengths):
        raise ArmError('INVALID_MARKER_CORNERS')
    yaw = float(np.arctan2(pose[1,0], pose[0,0]))
    return MarkerObservation(quality.marker_id, pose, yaw, detection.corners_px, corners,
                             quality.depth_m, detection.center_px), quality


def _visible(frame, detection, camera, delta, depth):
    points = rays(frame, detection.corners_px) * depth
    h, w = frame.rgb.shape[:2]
    for fraction in (0., .5, 1.):
        displacement = camera[:3, :3].T @ np.r_[delta * fraction, 0.]
        for point in points:
            uv = project_pixel(frame, point - displacement)
            if uv is None or np.any(uv < 8) or np.any(uv >= [w-8, h-8]):
                return False
    return True


def align_rgb(sample, hand_eye, observe, move, clock, canceled, emit, *, distance=.35,
              tolerance_px=4., max_corrections=8, region_m=.2, timeout=180., observation_yaw=0.,
              bands=((30., .8, 50.), (10., .8, 25.), (0., .7, 8.))):
    reference = sample[0].copy()
    if abs(reference[2,3] - OBSERVATION_TCP_Z_M) > .001:
        raise ArmError('OBSERVATION_HEIGHT_MISMATCH')
    vertical = transform(Rotation.from_euler('xyz', [-np.pi, 0., observation_yaw]).as_matrix())
    if rotation_error(reference, vertical) > np.deg2rad(.5):
        raise ArmError('OBSERVATION_ORIENTATION_MISMATCH')
    deadline = clock() + timeout
    previous = []
    for iteration in range(max_corrections + 1):
        if canceled():
            raise ArmError('JOB_CANCELED')
        if clock() >= deadline:
            raise ArmError('ALIGNMENT_TIMEOUT')
        current = sample[0]
        if abs(current[2,3] - OBSERVATION_TCP_Z_M) > .001 or rotation_error(current, reference) > np.deg2rad(.5):
            raise ArmError('UNEXPECTED_Z_OR_ORIENTATION')
        while True:
            try:
                frame, detection = observe(sample)
                break
            except ArmError as error:
                if error.code not in {'MARKER_NOT_DETECTED', 'CAMERA_TIMEOUT', 'STALE_FRAME'}:
                    raise
                if clock() >= deadline:
                    raise ArmError('ALIGNMENT_TIMEOUT', error.code) from error
        error = detection.center_px - frame.k[:2,2]
        emit({'iteration': iteration, 'pixel_error_uv': error.tolist()})
        if np.linalg.norm(error) <= tolerance_px:
            return frame, detection, sample
        if iteration == max_corrections:
            raise ArmError('ALIGNMENT_NOT_CONVERGED')
        camera = current @ hand_eye
        delta = rgb_correction(frame, detection.center_px, camera, distance)
        magnitude = np.linalg.norm(delta)
        if len(previous) >= 2 and delta @ previous[-1] < 0 and previous[-1] @ previous[-2] < 0 and magnitude >= .8*np.linalg.norm(previous[-2]):
            raise ArmError('ALIGNMENT_OSCILLATION')
        previous.append(delta.copy())
        _, gain, limit_mm = next((band for band in bands if magnitude*1000 > band[0]), bands[-1])
        limit = limit_mm / 1000.
        delta *= min(gain, limit / max(magnitude, 1e-12))
        for scale in (1., .5, .25):
            step = delta * scale
            goal = current.copy()
            goal[:2,3] += step
            if (region_m is None or np.linalg.norm(goal[:2,3]-reference[:2,3]) <= region_m) and _visible(frame, detection, camera, step, distance):
                break
        else:
            raise ArmError('ALIGNMENT_PATH_NOT_CONFIRMED')
        sample = move(sample, goal, magnitude * 1000., deadline)
    raise ArmError('ALIGNMENT_NOT_CONVERGED')
