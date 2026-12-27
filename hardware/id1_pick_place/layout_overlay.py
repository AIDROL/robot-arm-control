"""Project Michelson target centers and directions onto the Hik image of the table."""

import cv2
import numpy as np


def render_layout(image, calibration, report, table_z_mm):
    width = min(1600, image.shape[1])
    height = round(image.shape[0] * width / image.shape[1])
    if abs(width / height - calibration.image_size[0] / calibration.image_size[1]) > .01:
        raise ValueError("海康图像的宽高比与标定不匹配")
    photo = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    scale = np.array([width, height]) / calibration.image_size

    def project(points):
        uv = calibration.project(np.c_[points, np.full(len(points), table_z_mm)])
        return np.rint((uv + .5) * scale - .5).astype(int)

    def text(value, origin, size, color=(245, 245, 245)):
        (text_width, text_height), _ = cv2.getTextSize(value, cv2.FONT_HERSHEY_SIMPLEX, size, 1)
        x, y = origin
        cv2.rectangle(photo, (x - 4, y - text_height - 4), (x + text_width + 4, y + 4), (24, 24, 24), -1)
        cv2.putText(photo, value, origin, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)

    components = report["components"]
    names = {"splitter": "Splitter", "reference_mirror": "Reference mirror",
             "adjustable_mirror": "Mirror", "laser": "Laser  RESERVED", "detector": "Screen  RESERVED"}
    centers = {role: np.array([row["target"]["x_mm"], row["target"]["y_mm"]]) if "target" in row
               else np.asarray(row["optical_center_base_xy_mm"]) for role, row in components.items()}
    direct_targets = report.get("frame") == "xarm_base"
    for role, row in components.items():
        if not direct_targets and role != "splitter":
            origin = components["splitter"]["optical_center_base_xy_mm"]
            a, b = project([origin, row["optical_center_base_xy_mm"]])
            cv2.line(photo, tuple(a), tuple(b), (55, 55, 55), 4, cv2.LINE_AA)
            cv2.line(photo, tuple(a), tuple(b), (210, 210, 210), 1, cv2.LINE_AA)
    outside = []
    for role, xy in centers.items():
        target = components[role].get("target")
        row_label = components[role].get("role", role)
        label = row_label.replace("_", " ").title() if direct_targets else names[role]
        if "marker_id" in components[role]:
            label = f"ID {components[role]['marker_id']:02d}  {label}"
        coordinates = f"({xy[0]:.0f}, {xy[1]:.0f}) mm"
        center = project([xy])[0]
        x, y = map(int, center)
        if not (8 <= x < width - 8 and 8 <= y < height - 8):
            outside.append(f"{label} {coordinates}")
            continue
        color = (85, 238, 255) if target else (220, 220, 220)
        cv2.drawMarker(photo, (x, y), (20, 20, 20), cv2.MARKER_CROSS, 26, 6, cv2.LINE_AA)
        cv2.drawMarker(photo, (x, y), color, cv2.MARKER_CROSS, 26, 2, cv2.LINE_AA)
        if target:
            yaw = np.deg2rad(target["yaw_deg"])
            end = project([xy + 37. * np.array([np.cos(yaw), np.sin(yaw)])])[0]
            cv2.arrowedLine(photo, (x, y), tuple(end), (20, 20, 20), 5, cv2.LINE_AA, tipLength=.25)
            cv2.arrowedLine(photo, (x, y), tuple(end), color, 2, cv2.LINE_AA, tipLength=.25)
            coordinates += f"  +X {target['yaw_deg'] % 360:.0f} deg"
        label_width = max(cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, .47, 1)[0][0]
                          for s in (label, coordinates))
        label_x = min(max(x + 14, 10), width - label_width - 10)
        label_y = y - 30 if y > 90 else y + 29
        text(label, (label_x, label_y), .47, color)
        text(coordinates, (label_x, label_y + 18), .47, color)
    title = "Assembly" if direct_targets else "Michelson"
    text(f"{title} targets projected onto tabletop | arrows show marker +X", (16, 26), .55)
    for i, label in enumerate(outside, 1):
        text(f"Outside camera frame: {label}", (16, height - 10 - (i - 1) * 19), .47)
    return photo
