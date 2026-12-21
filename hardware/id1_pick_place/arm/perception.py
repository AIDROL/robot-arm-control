"""ArUco and RGB-D metrology in the D435 optical frame and arm Base frame."""
from dataclasses import dataclass, field
import logging
from numbers import Real
from time import monotonic, time

import cv2
import numpy as np

from .geometry import ArmError, checked_transform, transform, yaw_of

logger = logging.getLogger(__name__)
_MAX_FUSION_FRAMES = 1000


def _real_number(value):
    return isinstance(value, Real) and not isinstance(value, (bool, np.bool_))


def rays(frame, pixels):
    k = np.asarray(frame.k, dtype=float)
    if k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
        raise ArmError("INVALID_INTRINSICS")
    pixels = np.asarray(pixels, dtype=np.float64)
    xy = (pixels - k[:2, 2]) / np.diag(k)[:2]
    if frame.distortion_model != "none":
        coefficients = np.asarray(frame.distortion, dtype=float)
        if coefficients.shape != (5,) or not np.isfinite(coefficients).all():
            raise ArmError("INVALID_INTRINSICS")
        if frame.distortion_model == "brown_conrady":
            xy = cv2.undistortPoints(pixels.reshape(-1, 1, 2), k, coefficients).reshape(-1, 2)
        elif frame.distortion_model == "inverse_brown_conrady":
            # Match librealsense deprojection, including the D400 color lens model.
            source = xy.copy()
            k1, k2, p1, p2, k3 = coefficients
            for _ in range(10):
                radius_sq = np.sum(xy ** 2, axis=1)
                radial = 1 + radius_sq * (k1 + radius_sq * (k2 + radius_sq * k3))
                x, y = (xy * radial[:, None]).T
                tangential = np.column_stack((
                    2 * p1 * x * y + p2 * (radius_sq + 2 * x ** 2),
                    2 * p2 * x * y + p1 * (radius_sq + 2 * y ** 2),
                ))
                if np.any(radial <= 0) or not np.isfinite(radial).all():
                    raise ArmError("INVALID_INTRINSICS")
                xy = (source - tangential) / radial[:, None]
        else:
            raise ArmError("UNSUPPORTED_DISTORTION")
    if not np.isfinite(xy).all():
        raise ArmError("INVALID_INTRINSICS")
    return np.column_stack((xy, np.ones(len(xy))))


@dataclass(frozen=True)
class MarkerObservation:
    marker_id: int
    pose: np.ndarray
    yaw_rad: float
    corners_px: np.ndarray
    corners_base_m: np.ndarray
    depth_m: float
    center_px: np.ndarray


@dataclass(frozen=True)
class MarkerDetection:
    marker_id: int
    corners_px: np.ndarray
    center_px: np.ndarray
    wide_window: bool = False


@dataclass(frozen=True)
class DepthFusionOptions:
    """Explicit ROI and quality limits; suffixes specify metres or pixels."""
    minimum_m: float
    maximum_m: float
    roi_radius_px: int
    minimum_pixels: int
    valid_fraction: float
    max_mad_m: float
    max_temporal_range_m: float
    minimum_frames: int
    edge_margin_px: float
    inlier_radius_m: float
    minimum_inlier_fraction: float
    maximum_frames: int = 30

    def __post_init__(self):
        numbers = [self.minimum_m, self.maximum_m, self.valid_fraction,
                   self.max_mad_m, self.max_temporal_range_m, self.edge_margin_px,
                   self.inlier_radius_m, self.minimum_inlier_fraction]
        integers = [self.roi_radius_px, self.minimum_pixels, self.minimum_frames, self.maximum_frames]
        try:
            valid = (all(isinstance(n, (int, np.integer)) and not isinstance(n, (bool, np.bool_)) for n in integers)
                     and all(_real_number(n) for n in numbers)
                     and np.isfinite(numbers).all() and 0 < self.minimum_m < self.maximum_m
                     and self.roi_radius_px >= 0 and 1 <= self.minimum_pixels <= (2 * self.roi_radius_px + 1) ** 2
                     and 0 < self.valid_fraction <= 1 and self.max_mad_m >= 0
                     and self.max_temporal_range_m >= 0 and self.minimum_frames >= 2
                     and self.edge_margin_px > 0 and self.inlier_radius_m > 0
                     and 0 < self.minimum_inlier_fraction <= 1
                     and self.minimum_frames <= self.maximum_frames <= _MAX_FUSION_FRAMES)
        except (TypeError, ValueError, OverflowError):
            valid = False
        if not valid:
            raise ArmError("INVALID_DEPTH_FUSION_OPTIONS")


@dataclass(frozen=True)
class DepthFusionResult:
    marker_id: int
    depth_m: float
    frame_count: int
    valid_fractions: tuple[float, ...]
    mad_m: tuple[float, ...]
    inlier_fractions: tuple[float, ...]
    temporal_range_m: float
    # Use the exact corners that passed the depth checks for pose/stability.
    detections: tuple[MarkerDetection, ...] = field(default=(), compare=False, repr=False)


def _marker_center(quad):
    return cv2.perspectiveTransform(
        np.array([[[0.5, 0.5]]], np.float32),
        cv2.getPerspectiveTransform(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32), quad),
    ).reshape(2)


def _depth_array(frame, rgb_shape):
    data = getattr(frame, "depth_m", None)
    if data is None:
        raise ArmError("DEPTH_UNAVAILABLE")
    try:
        depth = np.asarray(data)
    except (TypeError, ValueError, OverflowError) as error:
        raise ArmError("INVALID_DEPTH", "invalid depth array") from error
    if not np.issubdtype(depth.dtype, np.floating):
        raise ArmError("INVALID_DEPTH", "depth must contain floating-point metres")
    if depth.shape != rgb_shape:
        raise ArmError("DEPTH_RGB_SIZE_MISMATCH")
    return depth


def marker_dictionary(name):
    if not isinstance(name, str) or not name.startswith("DICT_"):
        raise ArmError("INVALID_MARKER_DICTIONARY", name)
    code = getattr(cv2.aruco, name, None)
    if not isinstance(code, int):
        raise ArmError("INVALID_MARKER_DICTIONARY", name)
    try:
        return cv2.aruco.getPredefinedDictionary(code)
    except cv2.error as error:
        raise ArmError("INVALID_MARKER_DICTIONARY", name) from error


def _marker_interior(depth, quad, limits):
    if (quad.shape != (4, 2) or not np.isfinite(quad).all()
            or not cv2.isContourConvex(quad) or abs(cv2.contourArea(quad)) < 4.0):
        raise ArmError("INVALID_MARKER_CORNERS")
    mask = np.zeros(depth.shape, np.uint8)
    center = quad.mean(axis=0)
    cv2.fillConvexPoly(mask, np.rint(center + 0.6 * (quad - center)).astype(np.int32), 1)
    rows, columns = np.nonzero(mask)
    z = depth[rows, columns]
    valid = np.isfinite(z) & (z >= limits.minimum_m) & (z < limits.maximum_m)
    if valid.sum() < max(3, limits.minimum_pixels, limits.valid_fraction * len(z)):
        raise ArmError("INVALID_DEPTH")
    return np.column_stack((columns[valid], rows[valid])), z[valid]


def _plane_corners(frame, quad, pixels, depths, opts):
    # Fit and refit in optical coordinates as in Platform's wrist vision.
    points = rays(frame, pixels) * depths[:, None]
    centroid = np.median(points, axis=0)
    _, _, basis = np.linalg.svd(points - centroid, full_matrices=False)
    inliers = points[np.abs((points - centroid) @ basis[-1]) < opts.plane_tolerance_m]
    if len(inliers) < max(3, opts.plane_inlier_fraction * len(points)):
        raise ArmError("INCONSISTENT_DEPTH_PLANE")
    centroid = inliers.mean(axis=0)
    _, singular, basis = np.linalg.svd(inliers - centroid, full_matrices=False)
    corner_rays = rays(frame, quad)
    normal = basis[-1]
    denominator = corner_rays @ normal
    if singular[1] < 1e-8 or np.any(np.abs(denominator) < 1e-6):
        raise ArmError("INVALID_DEPTH_PLANE")
    corner_depths = (normal @ centroid) / denominator
    if not np.all((corner_depths >= opts.depth.minimum_m) & (corner_depths < opts.depth.maximum_m)):
        raise ArmError("INVALID_DEPTH")
    return corner_rays * corner_depths[:, None]


def _marker_pose_from_corners(corners, max_tilt_rad):
    center = corners.mean(axis=0)
    edges = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(edges, axis=1)
    if np.min(lengths) < 1e-6 or np.min(lengths) < 0.7 * np.max(lengths):
        raise ArmError("INVALID_MARKER_CORNERS", "inconsistent edge lengths")
    unit_edges = edges / lengths[:, None]
    cosines = np.sum(unit_edges * np.roll(unit_edges, -1, axis=0), axis=1)
    if np.max(np.abs(cosines)) > 0.3:
        raise ArmError("INVALID_MARKER_CORNERS", "adjacent edges are not close to orthogonal")

    forward = corners[:2].mean(axis=0) - center
    left = corners[[0, 3]].mean(axis=0) - center
    normal = np.cross(forward, left)
    length = np.linalg.norm(normal)
    if length < 1e-12:
        raise ArmError("INVALID_MARKER_CORNERS", "degenerate forward and left directions")
    normal /= length
    if normal[2] < np.cos(max_tilt_rad):
        raise ArmError("MARKER_TILTED", "marker normal is outside the permitted tilt")
    forward /= np.linalg.norm(forward)
    return transform(np.column_stack((forward, np.cross(normal, forward), normal)), center)


class MarkerTracker:
    """Decode and lock one marker for a complete task on the same wrist camera."""

    def __init__(self, dictionary, mode="auto_single", specified_id=None, *, locked_id=None,
                 clock=monotonic, wall_clock=time):
        aruco_dictionary = marker_dictionary(dictionary)
        if mode not in {"auto_single", "specified_id"}:
            raise ArmError("INVALID_MARKER_SELECTION")
        if mode == "specified_id" and specified_id is None:
            raise ArmError("MARKER_ID_REQUIRED")
        size = len(aruco_dictionary.bytesList)
        for marker_id in (specified_id, locked_id):
            if marker_id is not None and (isinstance(marker_id, bool)
                                         or not isinstance(marker_id, (int, np.integer))
                                         or not 0 <= marker_id < size):
                raise ArmError("INVALID_MARKER_ID")
        if mode == "specified_id" and locked_id is not None and locked_id != specified_id:
            raise ArmError("MARKER_ID_MISMATCH")
        self.mode = mode
        self.specified_id = specified_id
        self._locked_id = locked_id
        # Kept for compatibility; frame authenticity and current time belong to
        # the trusted acquisition pipeline, not to this tracker.
        # Persist even when a later quality gate rejects a partially consumed batch.
        self._last_number = -1
        self._last_timestamp = -np.inf
        self._last_capture = -np.inf
        settings = cv2.aruco.DetectorParameters()
        settings.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(aruco_dictionary, settings)
        # On the D435 a ~100 px dim tag can disappear at the default 3/13/23
        # pixel thresholds. Search larger neighborhoods on the SAME full image
        # only when no code was decoded. Require exact data and border bits.
        wide = cv2.aruco.DetectorParameters()
        wide.adaptiveThreshWinSizeMin = 33
        wide.adaptiveThreshWinSizeMax = 63
        wide.adaptiveThreshWinSizeStep = 10
        wide.adaptiveThreshConstant = 5.
        wide.errorCorrectionRate = 0.
        wide.maxErroneousBitsInBorderRate = 0.
        wide.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        wide.cornerRefinementWinSize = 7
        if hasattr(wide, 'relativeCornerRefinmentWinSize'):  # OpenCV binding spelling
            wide.relativeCornerRefinmentWinSize = .5
        self._wide_detector = cv2.aruco.ArucoDetector(aruco_dictionary, wide)

    @property
    def marker_id(self):
        return self._locked_id

    def _detect(self, frame, expected=None, *, pregrasp=False):
        try:
            rgb = np.asarray(frame.rgb)
        except (AttributeError, TypeError, ValueError, OverflowError) as error:
            raise ArmError("INVALID_RGB_FRAME") from error
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or not rgb.size:
            raise ArmError("INVALID_RGB_FRAME")
        if expected is None:
            expected = self.marker_id if self.marker_id is not None else self.specified_id
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        wide = pregrasp and expected is not None and (ids is None or not ids.size)
        if wide:
            corners, ids, _ = self._wide_detector.detectMarkers(gray)
        if ids is None or not ids.size:
            raise ArmError("MARKER_NOT_DETECTED")
        ids = ids.ravel()
        if self.mode == "auto_single" and len(ids) != 1:
            raise ArmError("MARKER_AMBIGUOUS", f"detected IDs {ids.tolist()}")
        matches = np.arange(len(ids)) if expected is None else np.flatnonzero(ids == expected)
        if not len(matches):
            code = "MARKER_ID_MISMATCH" if self.marker_id is not None or expected != self.specified_id else "MARKER_NOT_DETECTED"
            raise ArmError(code, f"expected ID {expected}, detected IDs {ids.tolist()}")
        if len(matches) > 1:
            raise ArmError("MARKER_AMBIGUOUS", f"duplicate marker ID {expected}")
        index = matches[0]
        quad = np.asarray(corners[index], dtype=np.float32).reshape(4, 2)
        if (not np.isfinite(quad).all() or not cv2.isContourConvex(quad)
                or abs(cv2.contourArea(quad)) < 4.):
            raise ArmError("INVALID_MARKER_CORNERS")
        return MarkerDetection(int(ids[index]), quad, _marker_center(quad), wide)

    def detect(self, frame):
        """Decode a trusted acquisition frame using RGB and freshness metadata."""
        self._consume_frame(frame)
        result = self._detect(frame, pregrasp=True)
        self._locked_id = result.marker_id
        return result

    def _samples(self, frame, limits):
        result = self._detect(frame)
        depth = _depth_array(frame, np.asarray(frame.rgb).shape[:2])
        quad = result.corners_px
        pixels, depths = _marker_interior(depth, quad, limits)
        return result.marker_id, quad, pixels, depths

    def _consume_frame(self, frame, *, settled_at=None):
        """Advance the shared RGB/depth watermark before processing a fresh frame."""
        try:
            number, timestamp, captured = frame.number, frame.timestamp_s, frame.captured_monotonic
            fresh = (isinstance(number, (int, np.integer)) and not isinstance(number, (bool, np.bool_))
                     and number >= 0 and all(_real_number(value) for value in (timestamp, captured))
                     and np.isfinite([timestamp, captured]).all()
                     and number > self._last_number and timestamp > self._last_timestamp
                     and captured > self._last_capture
                     and (settled_at is None or captured > settled_at))
        except (AttributeError, TypeError, ValueError, OverflowError):
            fresh = False
        if not fresh:
            raise ArmError("STALE_FRAME")
        self._last_number, self._last_timestamp, self._last_capture = number, timestamp, captured

    def fuse_depth(self, frames, options, *, settled_at):
        """Fuse trusted acquisition RGB-D frames after the monotonic settled_at barrier.

        A tracker shares its consumed-frame watermarks with detect(), including
        failed processing. Use one tracker for one camera stream; never reset its
        watermark automatically. The caller must supply aligned frames from a
        trusted acquisition pipeline (D435/FreshFrames) for current-clock and
        synchronization checks. The caller must establish frame provenance;
        metadata ordering here cannot authenticate arbitrary input.
        """
        if self.marker_id is None:
            raise ArmError("MARKER_ID_REQUIRED", "lock a marker before depth fusion")
        if not isinstance(options, DepthFusionOptions):
            raise ArmError("INVALID_DEPTH_FUSION_OPTIONS")
        try:
            barrier_valid = _real_number(settled_at) and bool(np.isfinite(settled_at))
        except (TypeError, ValueError):
            barrier_valid = False
        if not barrier_valid:
            raise ArmError("STALE_FRAME", "invalid settled barrier")
        medians, fractions, mads, inlier_fractions = [], [], [], []
        detections = []
        marker_id = self.marker_id
        for index, frame in enumerate(frames):
            if index >= options.maximum_frames:
                raise ArmError("TOO_MANY_DEPTH_FRAMES")
            self._consume_frame(frame, settled_at=settled_at)
            detection = self._detect(frame, marker_id, pregrasp=True)
            marker_id = detection.marker_id
            depth = _depth_array(frame, np.asarray(frame.rgb).shape[:2])
            x, y = np.rint(detection.center_px).astype(int)
            radius = options.roi_radius_px
            x0, x1, y0, y1 = x - radius, x + radius, y - radius, y + radius
            if (x0 < 0 or y0 < 0 or x1 >= depth.shape[1] or y1 >= depth.shape[0]
                    or any(cv2.pointPolygonTest(detection.corners_px, (float(px), float(py)), True)
                           < options.edge_margin_px
                           for px, py in ((x0 - .5, y0 - .5), (x0 - .5, y1 + .5),
                                          (x1 + .5, y0 - .5), (x1 + .5, y1 + .5)))):
                raise ArmError("INVALID_DEPTH_ROI")
            roi = depth[y0:y1 + 1, x0:x1 + 1]
            valid = roi[np.isfinite(roi) & (roi >= options.minimum_m) & (roi < options.maximum_m)]
            fraction = len(valid) / roi.size
            if len(valid) < options.minimum_pixels or fraction < options.valid_fraction:
                raise ArmError("INVALID_DEPTH", "center ROI has too few valid pixels")
            median = float(np.median(valid))
            mad = float(np.median(np.abs(valid - median)))
            inlier_fraction = float(np.mean(np.abs(valid - median) <= options.inlier_radius_m))
            logger.info("depth_roi marker_id=%s frame=%s valid_fraction=%.3f mad_m=%.6f "
                        "inlier_fraction=%.3f inlier_radius_m=%.6f minimum_inlier_fraction=%.3f",
                        marker_id, frame.number, fraction, mad, inlier_fraction,
                        options.inlier_radius_m, options.minimum_inlier_fraction)
            if mad > options.max_mad_m:
                raise ArmError("INCONSISTENT_DEPTH", "center ROI MAD exceeds limit")
            if inlier_fraction < options.minimum_inlier_fraction:
                logger.warning("depth_roi rejected marker_id=%s frame=%s inlier_fraction=%.3f threshold=%.3f",
                               marker_id, frame.number, inlier_fraction, options.minimum_inlier_fraction)
                raise ArmError("INCONSISTENT_DEPTH", "center ROI inlier fraction below limit")
            medians.append(median)
            fractions.append(fraction)
            mads.append(mad)
            inlier_fractions.append(inlier_fraction)
            detections.append(detection)
        if len(medians) < options.minimum_frames:
            raise ArmError("INSUFFICIENT_DEPTH_FRAMES")
        temporal_range = float(np.ptp(medians))
        if temporal_range > options.max_temporal_range_m:
            raise ArmError("INCONSISTENT_DEPTH", "temporal range exceeds limit")
        return DepthFusionResult(marker_id, float(np.median(medians)), len(medians),
                                 tuple(fractions), tuple(mads), tuple(inlier_fractions), temporal_range,
                                 tuple(detections))

    def estimate(self, frame, base_from_camera, coarse_xy, opts):
        max_tilt = opts.max_tilt_rad
        if max_tilt is None or not 0 < max_tilt < np.pi / 2:
            raise ArmError("MARKER_TILT_LIMIT_UNCONFIGURED")
        base_from_camera = checked_transform(base_from_camera)
        marker_id, quad, pixels, depths = self._samples(frame, opts.depth)
        optical_corners = _plane_corners(frame, quad, pixels, depths, opts)
        base_corners = optical_corners @ base_from_camera[:3, :3].T + base_from_camera[:3, 3]
        pose = _marker_pose_from_corners(base_corners, max_tilt)
        if coarse_xy is not None:
            coarse = np.asarray(coarse_xy, dtype=float)
            if coarse.shape != (2,) or not np.isfinite(coarse).all():
                raise ArmError("INVALID_SOURCE_XY")
            if np.linalg.norm(pose[:2, 3] - coarse) > opts.coarse_limit_m:
                raise ArmError("FINE_COARSE_CONFLICT")
        center = _marker_center(quad)
        self._locked_id = marker_id
        return MarkerObservation(marker_id, pose, yaw_of(pose), quad, base_corners,
                                 float(optical_corners[:, 2].mean()), center)

    def depth(self, frame, limits):
        if self.marker_id is None:
            raise ArmError("MARKER_ID_REQUIRED", "estimate must lock a marker before depth checks")
        _, _, _, depths = self._samples(frame, limits)
        return float(np.median(depths))
