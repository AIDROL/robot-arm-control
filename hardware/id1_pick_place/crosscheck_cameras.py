"""Read both cameras and the stationary xArm pose without commanding motion."""

from datetime import datetime, timezone
import json
from pathlib import Path
from time import monotonic, sleep

import cv2
import numpy as np
import yaml

from arm.camera import D435
from arm.config import load_config
from arm.geometry import ArmError, rotation_error
from arm.perception import MarkerTracker, _marker_center, marker_dictionary, rays
from arm.pregrasp import measure_marker
from arm.safety import controller_lock
from arm.xarm import XArm
from overhead_locator import OverheadCalibration, OverheadMarker, preserve_exposure

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "config/local"


def marker_ids(detector, bgr):
    _, ids, _ = detector.detectMarkers(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    return [] if ids is None else sorted({int(value) for value in ids.ravel()})


def capture_hik(overhead, out, detector):
    from hik_capture import HikCapture, _call, params

    images = []
    with HikCapture(overhead["camera_index"]) as camera, preserve_exposure(camera, _call, params):
        for exposure in overhead["exposures_us"]:
            camera.set_exposure_us(exposure)
            sleep(.35)
            _call(camera._cam.MV_CC_ClearImageBuffer)
            ok, image = camera.read(timeout_ms=1800)
            if ok:
                preview = cv2.resize(image, (1341, 1012), interpolation=cv2.INTER_AREA)
                ids = sorted(set(marker_ids(detector, preview) + marker_ids(detector, image)))
                cv2.imwrite(str(out / f"hik-{int(exposure)}.jpg"), preview)
                images.append((image, ids))
    return images


def capture_wrist(cfg, out):
    camera = D435(cfg.camera.serial, width=cfg.camera.width, height=cfg.camera.height, fps=cfg.camera.fps)
    with controller_lock(cfg.robot_ip):
        try:
            arm = XArm.connect(cfg)
        except Exception as error:
            raise ArmError("ROBOT_READ_CONNECTION_FAILED", str(error)) from error
        try:
            setup = arm.read_controller_setup()
            if (not np.allclose(setup["tcp_offset_mm_rad"], cfg.sdk_tcp_offset_mm_rad, atol=.001, rtol=0)
                    or not np.allclose(setup["world_offset_mm_rad"], 0., atol=.001, rtol=0)):
                raise ArmError("CONTROLLER_FRAME_MISMATCH")
            start = arm.read_tcp_pose()
            joints = arm.read_joint_angles()
            if arm._call("get_state") == 1 or arm._call("get_cmdnum") != 0:
                raise ArmError("ROBOT_NOT_IDLE")
            stable_at = monotonic()
            frames = []
            for _ in range(2):
                camera.start()
                try:
                    for _ in range(15):
                        frames.append(camera.capture(cfg.vision.frame_timeout_s))
                except ArmError as error:
                    if len(frames) < 5 and error.code in {"CAMERA_TIMEOUT", "STALE_FRAME"}:
                        frames.clear()
                        continue
                    if len(frames) < 5:
                        raise
                finally:
                    camera.stop()
                break
            if len(frames) < 5:
                raise ArmError("CAMERA_TIMEOUT", "D435 did not deliver five RGB-D frames")
            end = arm.read_tcp_pose()
            if (np.linalg.norm(start[:3, 3] - end[:3, 3]) > .0005
                    or rotation_error(start, end) > np.deg2rad(.2)
                    or np.max(abs(joints - arm.read_joint_angles())) > np.deg2rad(.2)
                    or arm._call("get_state") == 1 or arm._call("get_cmdnum") != 0):
                raise ArmError("ROBOT_MOVED_DURING_CROSSCHECK")
            cv2.imwrite(str(out / "d435.jpg"), cv2.cvtColor(frames[-1].rgb, cv2.COLOR_RGB2BGR))
            return (end, stable_at), frames
        finally:
            arm.disconnect()


def triangulate(calibration, hik_readings, wrist_pose, wrist_frame, wrist_pixel):
    hik_pixels = np.array([_marker_center(np.asarray(row["corners_px"], dtype=np.float32))
                           for row in hik_readings])
    hik_xy = cv2.undistortPoints(hik_pixels.reshape(-1, 1, 2), calibration.camera_k,
                                 calibration.distortion).reshape(-1, 2)
    hik_transform = calibration.base_from_camera_mm
    u = hik_transform[:3, :3] @ np.r_[np.median(hik_xy, axis=0), 1.]
    v = wrist_pose[:3, :3] @ rays(wrist_frame, [wrist_pixel])[0]
    u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
    a, b = hik_transform[:3, 3], wrist_pose[:3, 3] * 1000.
    lengths, _, rank, _ = np.linalg.lstsq(np.column_stack((u, -v)), b - a, rcond=None)
    if rank != 2 or min(lengths) <= 0.:
        return None
    from_hik, from_wrist = a + u * lengths[0], b + v * lengths[1]
    return {"xyz_mm": ((from_hik + from_wrist) / 2.).tolist(),
            "ray_gap_mm": float(np.linalg.norm(from_hik - from_wrist)),
            "ray_angle_deg": float(np.degrees(np.arccos(np.clip(u @ v, -1., 1.))))}


def main():
    out = ROOT / "logs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-crosscheck")
    out.mkdir(parents=True, mode=0o700)
    print(f"本次记录 {out}", flush=True)
    cfg = load_config(LOCAL / "task-tcp172.yaml", LOCAL / "hardware-tcp172.yaml", LOCAL / "calibration-tcp172.yaml")
    cfg.verify_measured_calibration()
    overhead = yaml.safe_load((ROOT / "task-id1.yaml").read_text())["overhead"]
    calibration = OverheadCalibration.load(ROOT / "config/site", overhead["base_mounting_height_mm"])
    detector = cv2.aruco.ArucoDetector(marker_dictionary(cfg.vision.marker_dictionary))
    report = {"hik_ids": [], "d435_ids": [], "comparisons": [], "errors": {}}
    hik = []
    wrist_frames = []
    try:
        hik = capture_hik(overhead, out, detector)
        report["hik_ids"] = sorted({marker for _, ids in hik for marker in ids})
    except (ImportError, RuntimeError, ValueError, OSError) as error:
        report["errors"]["hik"] = str(error)
    try:
        sample, frames = capture_wrist(cfg, out)
        wrist_frames = [(frame, marker_ids(detector, cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)))
                        for frame in frames]
        report["d435_ids"] = sorted({marker for _, ids in wrist_frames for marker in ids})
    except (ImportError, RuntimeError, ValueError, OSError) as error:
        report["errors"]["d435"] = str(error)

    for marker in sorted(set(report["hik_ids"]) & set(report["d435_ids"])):
        frames = [frame for frame, ids in wrist_frames if marker in ids]
        observations = []
        for index in range(0, len(frames) - 4, 5):
            tracker = MarkerTracker(cfg.vision.marker_dictionary, "specified_id", marker, locked_id=marker)
            try:
                observation, _ = measure_marker(frames[index:index + 5], tracker, sample,
                                                cfg.tcp_from_camera, cfg.vision)
            except ArmError as error:
                report["errors"][f"d435_id_{marker}"] = str(error)
            else:
                observations.append(observation)
        if not observations:
            continue
        wrist_xyz = np.median([obs.pose[:3, 3] * 1000. for obs in observations], axis=0)
        wrist_yaw = float(np.degrees(np.median(np.unwrap([obs.yaw_rad for obs in observations]))))
        reference_height = overhead["marker_plane_z_mm"] if marker == 1 else float(wrist_xyz[2])
        locator = OverheadMarker(calibration, cfg.vision.marker_dictionary, marker, reference_height)
        try:
            readings = [reading for image, _ in hik if (reading := locator.measure(image)) is not None]
        except ValueError as error:
            report["errors"][f"hik_id_{marker}"] = str(error)
            continue
        if not readings:
            continue
        hik_xy = np.median([row["xy_mm"] for row in readings], axis=0)
        hik_yaw = float(np.degrees(np.median(np.unwrap(np.deg2rad([row["yaw_deg"] for row in readings])))))
        stereo = triangulate(calibration, readings, sample[0] @ cfg.tcp_from_camera, frames[-1],
                             np.median([obs.center_px for obs in observations], axis=0))
        report["comparisons"].append({
            "marker_id": marker, "d435_xyz_mm": wrist_xyz.tolist(), "d435_yaw_deg": wrist_yaw,
            "hik_xy_mm": hik_xy.tolist(), "hik_yaw_deg": hik_yaw,
            "height_source": "prior_measured_id1" if marker == 1 else "d435",
            "reference_z_mm": reference_height,
            "d435_minus_reference_z_mm": float(wrist_xyz[2] - reference_height) if marker == 1 else None,
            "d435_minus_hik_xy_mm": (wrist_xyz[:2] - hik_xy).tolist(),
            "d435_minus_hik_yaw_deg": (wrist_yaw - hik_yaw + 180.) % 360. - 180.,
            "hik_frames": len(readings), "d435_frames": len(observations) * 5,
            "rgb_ray_intersection": stereo,
        })
    (out / "result.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["comparisons"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
