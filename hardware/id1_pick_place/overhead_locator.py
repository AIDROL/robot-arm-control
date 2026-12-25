"""Fixed Hik camera coarse localization on a known marker-height plane."""

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import sleep

import cv2
import numpy as np

from arm.perception import marker_dictionary


@dataclass(frozen=True)
class OverheadCalibration:
    camera_k: np.ndarray
    distortion: np.ndarray
    image_size: tuple[int, int]
    base_from_camera_mm: np.ndarray

    @classmethod
    def load(cls, directory: Path, mounting_height_mm: float):
        registration = json.loads((directory / "hik_camera_to_base.json").read_text(encoding="utf-8"))
        intrinsics = directory / "hik_intrinsics.npz"
        if sha256(intrinsics.read_bytes()).hexdigest() != registration["source_intrinsics_sha256"]:
            raise ValueError("海康内参文件与基座外参记录不匹配")
        transform = np.asarray(registration["T_base_from_camera_mm"], dtype=float)
        original_table_z = float(registration["z_reference_mm"]["optical_table"])
        transform[2, 3] += -mounting_height_mm - original_table_z
        with np.load(intrinsics, allow_pickle=False) as data:
            return cls(data["K"], data["D"], tuple(map(int, data["image_size"])), transform)

    def points_on_plane(self, pixels: np.ndarray, z_mm: float) -> np.ndarray:
        directions = cv2.undistortPoints(np.asarray(pixels, dtype=np.float64).reshape(-1, 1, 2), self.camera_k, self.distortion)
        rays = np.c_[directions.reshape(-1, 2), np.ones(len(pixels))]
        rays = rays @ self.base_from_camera_mm[:3, :3].T
        origin = self.base_from_camera_mm[:3, 3]
        if np.any(np.abs(rays[:, 2]) < 1e-9):
            raise ValueError("海康观测射线与标签平面平行")
        distances = (z_mm - origin[2]) / rays[:, 2]
        if np.any(distances <= 0):
            raise ValueError("海康观测射线未射向标签平面")
        return origin + rays * distances[:, None]

    def project(self, points_mm):
        camera_from_base = np.linalg.inv(self.base_from_camera_mm)
        camera_points = np.asarray(points_mm) @ camera_from_base[:3, :3].T + camera_from_base[:3, 3]
        if np.any(camera_points[:, 2] <= 0):
            raise ValueError("布局点位于海康相机后方")
        pixels, _ = cv2.projectPoints(camera_points, np.zeros(3), np.zeros(3), self.camera_k, self.distortion)
        return pixels.reshape(-1, 2)


class OverheadMarker:
    def __init__(self, calibration: OverheadCalibration, dictionary: str, marker_id: int, z_mm: float,
                 *, marker_size_mm: float | None = None):
        self.calibration = calibration
        self.z_mm = z_mm
        self.marker_id = marker_id
        if marker_size_mm is not None and not (np.isfinite(marker_size_mm) and marker_size_mm > 0):
            raise ValueError("顶标边长必须是正数")
        self.marker_size_mm = marker_size_mm
        dictionary = marker_dictionary(dictionary)
        if not 0 <= marker_id < len(dictionary.bytesList):
            raise ValueError("标签 ID 超出字典范围")
        settings = cv2.aruco.DetectorParameters()
        settings.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(dictionary, settings)
        self.contrast = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def measure(self, frame):
        return measure_markers((self,), frame).get(self.marker_id)

    def top_tag(self, pixels):
        """Test the printed square on its known plane, independent of table position."""
        if self.marker_size_mm is None:
            # No size prior. Keep the original strict duplicate check.
            return True
        points = self.calibration.points_on_plane(pixels, self.z_mm)
        edges = np.roll(points, -1, axis=0) - points
        lengths = np.linalg.norm(edges, axis=1)
        # Six-tag surveys span 54–63 mm for nominal 60 mm top tags. Leave room
        # for corner refinement while excluding tiny side codes before selection.
        if not np.all(np.abs(lengths / self.marker_size_mm - 1.) <= .20):
            return False
        unit = edges / lengths[:, None]
        cosines = np.sum(unit * np.roll(unit, -1, axis=0), axis=1)
        return bool(lengths.min() >= .7 * lengths.max() and np.max(np.abs(cosines)) <= .3)

    def measure_corners(self, gray, corners):
        corners = np.ascontiguousarray(corners.reshape(4, 1, 2), dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, .005)
        corners = cv2.cornerSubPix(gray, corners, (7, 7), (-1, -1), criteria).reshape(4, 2)
        points = self.calibration.points_on_plane(corners, self.z_mm)
        center = points.mean(axis=0)
        positive_x = (points[0] + points[1]) / 2 - center
        yaw = np.degrees(np.arctan2(positive_x[1], positive_x[0]))
        return {"xy_mm": center[:2].tolist(), "yaw_deg": float(yaw), "corners_px": corners.tolist()}


def measure_markers(locators, frame, *, excluded=()):
    first = locators[0]
    height, width = frame.shape[:2]
    if (width, height) != first.calibration.image_size:
        raise ValueError(f"海康实际图像尺寸 {width}×{height} 与标定尺寸不符")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    preview = cv2.resize(gray, (1341, 1012), interpolation=cv2.INTER_AREA)
    pending = {locator.marker_id: locator for locator in locators}
    readings = {}
    for resolution in (preview, gray):
        if not pending:
            break
        scale = np.array([width / resolution.shape[1], height / resolution.shape[0]])
        for enhanced in (False, True):
            if not pending:
                break
            image = first.contrast.apply(resolution) if enhanced else resolution
            corners, ids, _ = first.detector.detectMarkers(image)
            if ids is None:
                continue
            # Inspect detections already available. Never wait or run a separate
            # detection pass for a cube the operator explicitly removed.
            for locator in excluded:
                for index in np.flatnonzero(ids.ravel() == locator.marker_id):
                    pixels = (corners[index].reshape(4, 2) + .5) * scale - .5
                    if locator.top_tag(pixels):
                        raise ValueError(f'五标模式检测到已声明移走的 ID{locator.marker_id:02d} 顶标，请核对现场')
            for marker_id in tuple(pending):
                locator = pending[marker_id]
                matches = np.flatnonzero(ids.ravel() == marker_id)
                candidates = []
                for index in matches:
                    pixels = (corners[index].reshape(4, 2) + .5) * scale - .5
                    if locator.top_tag(pixels):
                        candidates.append(pixels)
                if len(candidates) > 1:
                    centers = [np.round(p.mean(axis=0), 1).tolist() for p in candidates]
                    raise ValueError(f"海康画面里检测到多个 ID {marker_id} 顶标，原图像素中心 {centers}")
                if candidates:
                    reading = locator.measure_corners(gray, candidates[0])
                    if locator.top_tag(np.asarray(reading["corners_px"])):
                        readings[marker_id] = reading
                        del pending[marker_id]
    return readings


@contextmanager
def preserve_exposure(camera, call, params):
    exposure = camera.get_exposure_us()
    auto = params.MVCC_ENUMVALUE()
    call(camera._cam.MV_CC_GetEnumValue, "ExposureAuto", auto)
    try:
        yield
    finally:
        camera.set_exposure_us(exposure)
        call(camera._cam.MV_CC_SetEnumValue, "ExposureAuto", auto.nCurValue)


@contextmanager
def hik_preview_source(camera_index, exposure_us):
    from os import environ
    if url := environ.get('MZI_HIK_URL'):
        from contextlib import closing
        from arm.network_camera import hik_frames
        with closing(hik_frames(url)) as frames:
            yield lambda: next(frames)
        return
    from hik_capture import HikCapture, _call, params

    with HikCapture(camera_index, software_trigger=True) as camera, preserve_exposure(camera, _call, params):
        camera.set_exposure_us(exposure_us)

        def read():
            ok, image = camera.read(timeout_ms=400)
            return image if ok else None

        yield read


def capture_overhead(camera_index, exposures):
    from os import environ
    if url := environ.get('MZI_HIK_URL'):
        from contextlib import closing
        from arm.network_camera import hik_frames
        with closing(hik_frames(url)) as stream:
            for index, _ in enumerate(exposures, 1):
                yield next(stream), None, index
        return
    # Load the vendor SDK only for the commands that actually acquire a Hik image.
    from hik_capture import HikCapture, _call, params

    with HikCapture(camera_index) as camera, preserve_exposure(camera, _call, params):
        for exposure in exposures:
            camera.set_exposure_us(exposure)
            sleep(.35)
            _call(camera._cam.MV_CC_ClearImageBuffer)
            ok, frame, metadata = camera.read_with_info(timeout_ms=1800)
            if ok:
                yield frame, exposure, int(metadata.frame_id)


def locate_many(locators, camera_index, exposures, out, *, excluded=(), keep_full=False):
    readings = {locator.marker_id: [] for locator in locators}
    preview, full, best_count = None, None, 0
    for frame, exposure, frame_id in capture_overhead(camera_index, exposures):
        if keep_full and exposure is not None:
            name = out / f'hik-{exposure}.png'
            if not cv2.imwrite(str(name), frame, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise OSError(f"无法保存 {name}")
        try:
            measured = measure_markers(locators, frame, excluded=excluded) if excluded else measure_markers(locators, frame)
        except ValueError as error:
            # Preserve the failing exposure before unwinding the acquisition process.
            image = out / 'overhead-failed.png'
            if not cv2.imwrite(str(image), frame, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise OSError(f"{error}，无法保存海康诊断图") from error
            record = dict(error=str(error), exposure_us=exposure, frame_id=frame_id, image=image.name)
            (out / 'capture-error.json').write_text(json.dumps(record, ensure_ascii=False) + "\n")
            raise ValueError(f"{error}，采样 {frame_id}，原图 {image}") from error
        for marker_id, reading in measured.items():
            readings[marker_id].append(dict(reading, exposure_us=exposure, frame_id=frame_id))
        if len(measured) > best_count:
            best_count = len(measured)
            if keep_full:
                full = frame
            preview = cv2.resize(frame, (1341, 1012), interpolation=cv2.INTER_AREA)
            scale = np.asarray(preview.shape[1::-1]) / np.asarray(frame.shape[1::-1])
            for reading in measured.values():
                polygon = (np.asarray(reading["corners_px"]) + .5) * scale - .5
                cv2.polylines(preview, [np.rint(polygon).astype(np.int32)], True, (0, 255, 0), 2)
    results = {}
    for locator in locators:
        samples = readings[locator.marker_id]
        if samples:
            results[locator.marker_id] = summarize(locator, correct_single_corner(locator, samples))
    (out / "overhead.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    if preview is not None and not cv2.imwrite(str(out / "overhead.jpg"), preview):
        raise OSError("无法保存海康采图记录")
    if full is not None and not cv2.imwrite(str(out / "overhead-full.jpg"), full):
        raise OSError("无法保存全分辨率海康记录")
    return results


def correct_single_corner(locator, readings):
    """Use the intact diagonal and edge only when another exposure corroborates them.

    ID22 occasionally locks onto the edge of its backing at two exposures.
    Voting across three frames would prefer that repeated bad corner. Work in
    the calibrated tag plane, keeping the raw pixel measurements unchanged.
    """
    size = locator.marker_size_mm
    if (size is None or len(readings) != 3 or len({r['exposure_us'] for r in readings}) != 3
            or len({r['frame_id'] for r in readings}) != 3):
        return readings
    pixels = np.asarray([r['corners_px'] for r in readings], dtype=float)
    if (pixels.shape != (3, 4, 2) or not np.isfinite(pixels).all()
            or not all(locator.top_tag(q) for q in pixels)):
        return readings
    points = np.array([locator.calibration.points_on_plane(q, locator.z_mm)[:, :2] for q in pixels])
    spans = np.linalg.norm(points - np.roll(points, 1, axis=0), axis=2).max(axis=0)
    k = int(np.argmax(spans))
    if not (5. < spans[k] <= .2 * size and np.max(np.delete(spans, k)) <= .5):
        return readings

    # Opposite diagonals of a rectangle share their midpoint. Historical
    # good ID22 frames have ~1.5 mm closure error, the outliers exceeded 7 mm.
    closure = np.linalg.norm(points[:, 0] + points[:, 2] - points[:, 1] - points[:, 3], axis=1)
    trusted = closure <= 2.5
    if not trusted.any() or not np.all(trusted | (closure > 5.)):
        return readings
    corrected = []
    for sample, q, error in zip(readings, points, closure):
        if error <= 2.5:
            corrected.append(sample)
            continue
        center = (q[(k+1) % 4] + q[(k-1) % 4]) / 2.
        predicted = 2. * center - q[(k+2) % 4]
        if np.max(np.linalg.norm(points[trusted, k] - predicted, axis=1)) > 2.5:
            return readings
        # Match measure_corners' +X convention. Only use measured corners
        # from this frame, never a pixel or pose copied from the other frame.
        axis = q[1] - q[2] if k in (0, 3) else q[0] - q[3]
        yaw = float(np.degrees(np.arctan2(axis[1], axis[0])))
        corrected.append(dict(sample, excluded_corner=k, closure_error_mm=float(error),
                              raw_xy_mm=sample['xy_mm'], raw_yaw_deg=sample['yaw_deg'],
                              xy_mm=center.tolist(), yaw_deg=yaw))
    return corrected


def summarize(locator, readings):
    xy = np.median([sample["xy_mm"] for sample in readings], axis=0)
    yaws = np.unwrap(np.deg2rad([sample["yaw_deg"] for sample in readings]))
    yaw = (np.rad2deg(np.median(yaws)) + 180) % 360 - 180
    return {"marker_id": locator.marker_id, "xy_mm": xy.tolist(), "yaw_deg": float(yaw),
            "base_z_mm": locator.z_mm, "frames": readings}


def locate(locator, camera_index, exposures, out):
    results = locate_many((locator,), camera_index, exposures, out)
    if not results:
        raise ValueError(f"顶部海康未识别到 ID {locator.marker_id}，请检查画面、补光和遮挡")
    result = results[locator.marker_id]
    (out / "overhead.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
