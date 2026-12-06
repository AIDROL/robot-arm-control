"""Render and save synchronized RGB-D frames for laboratory inspection."""
import json
import cv2
import numpy as np

from .geometry import grasp_pose


def render(frame, observation=None, config=None):
    rgb = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
    valid = np.isfinite(frame.depth_m) & (frame.depth_m > 0)
    display = np.zeros(frame.depth_m.shape, dtype=np.uint8)
    if valid.any():
        low, high = np.percentile(frame.depth_m[valid], [5, 95])
        if high > low:
            display[valid] = np.clip((frame.depth_m[valid] - low) * 255 / (high - low), 0, 255).astype(np.uint8)
    depth = cv2.applyColorMap(display, cv2.COLORMAP_TURBO)
    depth[~valid] = 0
    metadata = {}
    if observation is not None:
        corners = np.rint(observation.corners_px).astype(np.int32)
        center = tuple(np.rint(observation.center_px).astype(int))
        cv2.polylines(rgb, [corners], True, (0, 255, 0), 2)
        for point in corners:
            cv2.circle(rgb, tuple(point), 3, (0, 0, 255), -1)
        endpoint = tuple(np.rint((corners[0] + corners[1]) / 2).astype(int))
        cv2.arrowedLine(rgb, center, endpoint, (0, 255, 255), 2)
        xyz = observation.pose[:3, 3]
        metadata.update(marker_id=observation.marker_id, marker_pose_m=observation.pose.tolist(),
                        yaw_deg=float(np.rad2deg(observation.yaw_rad)), depth_m=observation.depth_m)
        label = f"ID {observation.marker_id} XYZ mm {xyz[0]*1000:.1f} {xyz[1]*1000:.1f} {xyz[2]*1000:.1f}"
        cv2.putText(rgb, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 0), 1)
        cv2.putText(rgb, f"Yaw {metadata['yaw_deg']:.1f} deg  depth {observation.depth_m*1000:.1f} mm",
                    (8, 42), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 0), 1)
        if config is not None and config.grasp.closing_axis_tcp is not None:
            target = grasp_pose(observation.pose, config.grasp.marker_to_pinch_m,
                                config.gripper.tcp_to_pinch_m, config.grasp.closing_axis_tcp,
                                config.grasp.yaw_adjustment_rad)
            metadata["target_tcp_m"] = target.tolist()
            xyz = target[:3, 3]
            cv2.putText(rgb, f"TCP mm {xyz[0]*1000:.1f} {xyz[1]*1000:.1f} {xyz[2]*1000:.1f}",
                        (8, 62), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 0), 1)
    return rgb, depth, metadata


def save_frame(directory, frame, rgb, depth, metadata):
    directory.mkdir(parents=True, exist_ok=True)
    prefix = directory / f"frame-{frame.number:06d}"
    if not cv2.imwrite(str(prefix) + "-rgb.png", cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)):
        raise OSError("could not save RGB frame")
    if not cv2.imwrite(str(prefix) + "-overlay.png", rgb) or not cv2.imwrite(str(prefix) + "-depth-preview.png", depth):
        raise OSError("could not save preview")
    np.save(str(prefix) + "-depth-m.npy", frame.depth_m)
    data = dict(metadata, frame_number=frame.number, timestamp_s=frame.timestamp_s,
                captured_monotonic=frame.captured_monotonic, intrinsics=frame.k.tolist(),
                distortion=frame.distortion, distortion_model=frame.distortion_model)
    (directory / f"frame-{frame.number:06d}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


def project_pixel(frame, optical):
    from scipy.optimize import root
    from .perception import rays

    if optical[2] <= 0:
        return None
    normalized = optical[:2] / optical[2]
    guess = frame.k[:2, 2] + frame.k[:2, :2] @ normalized
    solution = root(lambda uv: rays(frame, [uv])[0, :2] - normalized, guess)
    return solution.x if solution.success and np.isfinite(solution.x).all() else None


def render_pregrasp(frame, marker, base_from_camera, tcp):
    """Overlay the image center references on the observation frame."""
    rgb, _, _ = render(frame, marker)
    principal = frame.k[:2, 2]
    projection_base = np.r_[tcp[:2, 3], marker.pose[2, 3]]
    optical = base_from_camera[:3, :3].T @ (projection_base - base_from_camera[:3, 3])
    points = [
        ("Marker", marker.center_px, (0, 255, 0)),
        ("Optical axis", principal, (255, 200, 0)),
    ]
    status = "TCP projection behind camera"
    if optical[2] > 0:
        pixel = project_pixel(frame, optical)
        height, width = rgb.shape[:2]
        if pixel is not None and np.all((pixel >= 0) & (pixel < [width, height])):
            points.append(("TCP projection", pixel, (255, 0, 255)))
            status = ""
        else:
            status = "TCP projection outside image / unavailable"
    for name, pixel, color in points:
        cv2.drawMarker(rgb, tuple(np.rint(pixel).astype(int)), color, cv2.MARKER_CROSS)
    for index, (name, _, color) in enumerate(points):
        cv2.putText(rgb, name, (8, 65 + 18 * index), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1)
    if status:
        cv2.putText(rgb, status, (8, 105), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 0, 255), 1)
    return rgb
