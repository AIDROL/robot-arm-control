"""Recessed black plate and physical 1.5 mm ArUco relief on the lab carriers."""
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from .global_camera import DICTIONARY

ASSETS = Path(__file__).resolve().parents[2] / 'assets/fixed_carriers'
# The repository has ID01 (proxy) and STEP-derived ID04, ID21 and ID22.
# Other tags reuse a compatible shell only, never another marker's pattern.
PROXY_SHELL = {2: 4, 3: 4, 5: 4, 24: 22}
TOP = .054
TRAY = .060
RELIEF = .0015
BLACK = [.025, .026, .03, 1.]
WHITE = [.95, .95, .95, 1.]


def _raised_cells(marker_id, edge):
    """Generate solid white cells in the same frame as the stored ID01 mesh."""
    bits = cv2.aruco.generateImageMarker(DICTIONARY, marker_id, 6)
    row, col = np.nonzero(bits)
    pitch = edge / 6
    centers = np.column_stack(((col-2.5)*pitch, (2.5-row)*pitch, np.full(len(row), TOP-RELIEF/2)))
    corners = np.array([[x, y, z] for z in (-1, 1) for x, y in [(-1,-1), (1,-1), (1,1), (-1,1)]])
    points = centers[:, None, :] + corners * [pitch/2, pitch/2, RELIEF/2]
    triangles = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]]
    for i in range(4):
        j = (i+1) % 4
        triangles.extend([[i, j, j+4], [i, j+4, i+4]])
    faces = np.asarray(triangles) + 8 * np.arange(len(row))[:, None, None]
    return points.reshape(-1, 3), faces.reshape(-1, 3)


def add_fixed_carrier(spec, body, name, marker_id, edge=TRAY):
    """Replace only visuals. Keep the gripper contacts, support and optic sites."""
    if not 0 < edge <= TRAY:
        raise ValueError(f'ID{marker_id:02d} tag does not fit the 60 mm tray')
    original = spec.geom(name + '_visual')
    if original is not None:
        spec.delete(original)
    tag = f'ID{marker_id:02d}'
    label = f'{tag}_carrier' if name == tag else f'{name}_{tag}_carrier'
    visual = dict(contype=0, conaffinity=0, mass=0.)

    def mesh(suffix, points, faces, rgba):
        key = label + suffix
        spec.add_mesh(name=key, uservert=points.ravel(), userface=faces.ravel(), smoothnormal=False)
        body.add_geom(name=key, type=mj.mjtGeom.mjGEOM_MESH, meshname=key, rgba=rgba, **visual)

    shell_id = PROXY_SHELL.get(marker_id, marker_id)
    with np.load(ASSETS / f'ID{shell_id:02d}.npz', allow_pickle=False) as asset:
        shell, rim = asset['points'], asset['rim_points']
        # The archive stores the white paint as a thin overlapping layer.
        # Seat it flush on the identical shell footprint, with no shared
        # exterior faces, while keeping the original top datum at 54 mm.
        shell[shell[:, 2] > TOP - 1e-7, 2] = rim[:, 2].min()
        rim[rim[:, 2] > TOP, 2] = TOP
        mesh('', shell, asset['faces'], BLACK)
        mesh('_white_rim', rim, asset['rim_faces'], WHITE)
        if shell_id == marker_id and edge == TRAY:
            points, faces = asset['relief_points'], asset['relief_faces']
        else:
            points, faces = _raised_cells(marker_id, edge)
        mesh('_white_relief', points, faces, WHITE)

    body.add_geom(name=label+'_black_marker_plate', type=mj.mjtGeom.mjGEOM_BOX,
                  pos=[0., 0., TOP-RELIEF-.00025], size=[edge/2, edge/2, .00025],
                  rgba=BLACK, **visual)
    if edge < TRAY:
        # ID03 in the photograph has a narrower tag. Fill the remaining tray
        # with a white frame instead of enlarging the encoded square.
        offset, half = (TRAY+edge)/4, (TRAY-edge)/4
        for side in (-1, 1):
            for axis, (x, y, sx, sy) in enumerate(((side*offset, 0., half, edge/2),
                                                  (0., side*offset, TRAY/2, half))):
                body.add_geom(name=f'{label}_inset_{side}_{axis}', type=mj.mjtGeom.mjGEOM_BOX,
                              pos=[x, y, TOP-.001], size=[sx, sy, .001], rgba=WHITE, **visual)
