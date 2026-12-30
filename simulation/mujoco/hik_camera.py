"""MV-CU120-10UC simulation profile, transcribed from the supplied 1718.PNG.

OpenCV pixels are indexed from the centre of the top-left pixel. The MJB
contains a pinhole camera. Rendering the raw sensor requires the remap below.
"""
from functools import lru_cache

import cv2
import mujoco as mj
import numpy as np

MODEL = 'MV-CU120-10UC'
PROFILE = 'hik_mv_cu120_10uc'
WIDTH, HEIGHT = 4024, 3036
K = np.array([[3917.327732, 0., 2069.558025],
              [0., 3916.462583, 1518.586659],
              [0., 0., 1.]])
D = np.array([-.393975467, .185806317, .000053775, .001760321, -.054249685])
FOV_Y = float(np.degrees(2 * np.arctan(HEIGHT / (2 * K[1, 1]))))
_CRITERIA = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 1e-7)


def add_camera(spec, pos, xyaxes):
    # MuJoCo principal_pixel describes the frustum displacement from centre
    # with opposite sign to the OpenCV principal point. Only the ratio of
    # sensor_size to focal_length matters. Use a normalized sensor width.
    spec.worldbody.add_camera(name='global_a', pos=pos, xyaxes=xyaxes,
                              resolution=[WIDTH, HEIGHT], sensor_size=[1., HEIGHT / WIDTH],
                              focal_pixel=[K[0, 0], K[1, 1]],
                              principal_pixel=[(WIDTH-1)/2 - K[0, 2], (HEIGHT-1)/2 - K[1, 2]])
    spec.add_numeric(name=PROFILE, data=[*K.ravel(), *D])
    spec.visual.global_.offwidth = WIDTH
    spec.visual.global_.offheight = HEIGHT
    spec.visual.quality.offsamples = 0


def enabled(model, name='global_a'):
    # Historical scenes also use global_a, but with different optics.
    return name == 'global_a' and mj.mj_name2id(model, mj.mjtObj.mjOBJ_NUMERIC, PROFILE) >= 0


def matrix(width=WIDTH, height=HEIGHT):
    """Isotropic full-frame resize followed by a centred crop for other aspects."""
    if width <= 0 or height <= 0:
        raise ValueError('Image dimensions must be positive')
    scale = max(width / WIDTH, height / HEIGHT)
    resize = np.array([[scale, 0., (width-1 - scale*(WIDTH-1))/2],
                       [0., scale, (height-1 - scale*(HEIGHT-1))/2],
                       [0., 0., 1.]])
    return resize @ K


def undistort_pixels(points, intrinsic, distortion):
    """Keep pixel units. OpenCV's default five iterations lose ~2 px at a corner."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if distortion is None or not np.any(distortion):
        return points
    return cv2.undistortPoints(points, intrinsic, distortion, P=intrinsic,
                               criteria=_CRITERIA).reshape(-1, 2)


def profile():
    cx, cy = K[:2, 2]
    edges = np.array([[-.5, cy], [WIDTH-.5, cy], [cx, -.5], [cx, HEIGHT-.5]])
    rays = cv2.undistortPoints(edges, K, D, criteria=_CRITERIA).reshape(-1, 2)
    angles = np.degrees(np.arctan(rays))
    return dict(model=MODEL, source='1718.PNG', reported_rms_px=.0685,
                resolution=[WIDTH, HEIGHT], K=K.tolist(), distortion=D.tolist(),
                distortion_order=['k1', 'k2', 'p1', 'p2', 'k3'],
                pinhole_fovy_deg=FOV_Y, raw_fov_at_principal_axes_deg=[
                    angles[1, 0]-angles[0, 0], angles[3, 1]-angles[2, 1]])


@lru_cache(maxsize=2)
def sensor_map(width, height):
    """Return the overscan pinhole and raw-pixel -> GL-pixel interpolation map.

    Each output pixel samples its undistorted ray. Include the corner rays
    beyond the nominal pinhole so barrel distortion never fills edges black.
    Build in strips to bound peak memory at the native 12 MP resolution.
    """
    intrinsic = matrix(width, height)
    corners = np.array([[0, 0], [width-1, 0], [0, height-1], [width-1, height-1]], float)
    rays = cv2.undistortPoints(corners, intrinsic, D, criteria=_CRITERIA).reshape(-1, 2)
    size = np.array([width, height])
    focal = float(np.min((size - 2) / np.ptp(rays, axis=0)))
    center = (size - 1)/2 - focal * (rays.max(0) + rays.min(0))/2
    source = np.array([[focal, 0., center[0]], [0., focal, center[1]], [0., 0., 1.]])
    lookup = np.empty((height, width, 2), np.float32)
    for first in range(0, height, 128):
        strip = lookup[first:first+128]
        strip[:, :, 0] = np.arange(width)
        strip[:, :, 1] = np.arange(first, first+len(strip))[:, None]
        strip[:] = cv2.undistortPoints(strip.reshape(-1, 2), intrinsic, D, P=source,
                                      criteria=_CRITERIA).reshape(strip.shape)
    return source, lookup


def render(renderer, data):
    """Render calibrated raw RGB using a temporary wider GL projection."""
    width, height = renderer.width, renderer.height
    source, lookup = sensor_map(width, height)
    renderer.update_scene(data, camera='global_a')
    for camera in renderer.scene.camera:
        pitch = camera.frustum_near / source[0, 0]
        camera.frustum_center = ((width-1)/2 - source[0, 2]) * pitch
        camera.frustum_width = width/2 * pitch
        camera.frustum_top = (source[1, 2] + .5) * pitch
        camera.frustum_bottom = (source[1, 2] + .5 - height) * pitch
    return cv2.remap(renderer.render(), lookup, None, cv2.INTER_LINEAR)
