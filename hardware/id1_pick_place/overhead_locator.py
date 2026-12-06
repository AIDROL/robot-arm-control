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


class OverheadMarker:
    def __init__(self, calibration: OverheadCalibration, dictionary: str, marker_id: int, z_mm: float):
        self.calibration = calibration
        self.z_mm = z_mm
        self.marker_id = marker_id
        dictionary = marker_dictionary(dictionary)
        if not 0 <= marker_id < len(dictionary.bytesList):
            raise ValueError("标签 ID 超出字典范围")
        settings = cv2.aruco.DetectorParameters()
        settings.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(dictionary, settings)
        self.contrast = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def _decode(self, gray):
        for image in (gray, self.contrast.apply(gray)):
            corners, ids, _ = self.detector.detectMarkers(image)
            matches = np.flatnonzero(ids.ravel() == self.marker_id) if ids is not None else []
            if len(matches) > 1:
                raise ValueError(f"海康画面里检测到多个 ID {self.marker_id}")
            if len(matches) == 1:
                return corners[matches[0]].reshape(4, 2)
        return None

    def measure(self, frame):
        height, width = frame.shape[:2]
        if (width, height) != self.calibration.image_size:
            raise ValueError(f"海康实际图像尺寸 {width}×{height} 与标定尺寸不符")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        preview = cv2.resize(gray, (1341, 1012), interpolation=cv2.INTER_AREA)
        corners = self._decode(preview)
        if corners is None:
            corners = self._decode(gray)
        else:
            corners = (corners + .5) * np.array([width / preview.shape[1], height / preview.shape[0]]) - .5
        if corners is None:
            return None
        corners = np.ascontiguousarray(corners.reshape(4, 1, 2), dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, .005)
        corners = cv2.cornerSubPix(gray, corners, (7, 7), (-1, -1), criteria).reshape(4, 2)
        points = self.calibration.points_on_plane(corners, self.z_mm)
        center = points.mean(axis=0)
        positive_x = (points[0] + points[1]) / 2 - center
        yaw = np.degrees(np.arctan2(positive_x[1], positive_x[0]))
        return {"xy_mm": center[:2].tolist(), "yaw_deg": float(yaw), "corners_px": corners.tolist()}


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
    from hik_capture import HikCapture, _call, params

    with HikCapture(camera_index, software_trigger=True) as camera, preserve_exposure(camera, _call, params):
        camera.set_exposure_us(exposure_us)

        def read():
            ok, image = camera.read(timeout_ms=400)
            return image if ok else None

        yield read


def locate(locator, camera_index, exposures, out):
    # Load the vendor SDK only for the commands that actually acquire a Hik image.
    from hik_capture import HikCapture, _call, params

    readings = []
    preview = None
    with HikCapture(camera_index) as camera, preserve_exposure(camera, _call, params):
        for exposure in exposures:
            camera.set_exposure_us(exposure)
            sleep(.35)
            _call(camera._cam.MV_CC_ClearImageBuffer)
            ok, frame, metadata = camera.read_with_info(timeout_ms=1800)
            if not ok:
                continue
            reading = locator.measure(frame)
            if reading is None:
                continue
            reading.update(exposure_us=exposure, frame_id=int(metadata.frame_id))
            readings.append(reading)
            if preview is None:
                preview = cv2.resize(frame, (1341, 1012), interpolation=cv2.INTER_AREA)
                scale = np.asarray(preview.shape[1::-1]) / np.asarray(frame.shape[1::-1])
                polygon = (np.array(reading["corners_px"]) + .5) * scale - .5
                cv2.polylines(preview, [np.rint(polygon).astype(np.int32)], True, (0, 255, 0), 2)
    if not readings:
        raise ValueError(f"顶部海康未识别到 ID {locator.marker_id}，请检查画面、补光和遮挡")
    xy = np.median([sample["xy_mm"] for sample in readings], axis=0)
    yaws = np.unwrap(np.deg2rad([sample["yaw_deg"] for sample in readings]))
    yaw = (np.rad2deg(np.median(yaws)) + 180) % 360 - 180
    result = {"marker_id": locator.marker_id, "xy_mm": xy.tolist(), "yaw_deg": float(yaw),
              "base_z_mm": locator.z_mm, "frames": readings}
    (out / "overhead.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if not cv2.imwrite(str(out / "overhead.jpg"), preview):
        raise OSError("无法保存海康采图记录")
    return result
