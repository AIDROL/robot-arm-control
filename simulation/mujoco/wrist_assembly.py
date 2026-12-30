"""Rigid lab wrist stack. Flange frame is link7, +Z toward the TCP."""
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .g2_gripper import configure_g2
from .wrist_camera import add_camera

ASSETS = Path(__file__).resolve().parents[2] / 'assets'
PLATE_M = .003
# Match the 45 mm screw pair to the D435 rear face. Its RGB end points toward -Y.
DAE_POS = np.array([.0675, 0., PLATE_M + .02505])
DAE_ROT = Rotation.from_euler('z', -90, degrees=True)
NOMINAL_RGB = DAE_POS + DAE_ROT.apply([.0325, 0., -.0043])
AD1100 = dict(plate=[.47, .49, .52], washers=[.16, .16, .17],
              contacts=[.90, .66, .24], insulator=[.08, .09, .10])
D435 = dict(case=[.78, .80, .82], bezel=[.043, .047, .053], optics=[.10, .16, .21])


def _visuals(spec, flange, model, colors, pos, quat):
    with np.load(ASSETS / model / 'meshes.npz', allow_pickle=False) as meshes:
        for part, rgb in colors.items():
            name = f'{model}_{part}'
            spec.add_mesh(name=name, uservert=meshes[part+'_vertices'].ravel(),
                          userface=meshes[part+'_faces'].ravel(),
                          inertia=mj.mjtMeshInertia.mjMESH_INERTIA_SHELL)
            flange.add_geom(name=name, type=mj.mjtGeom.mjGEOM_MESH, meshname=name,
                            pos=pos, quat=quat, material='', rgba=[*rgb, 1.],
                            mass=0., contype=0, conaffinity=0)


def _mount(spec):
    flange = spec.body('link7')
    _visuals(spec, flange, 'ad1100', AD1100, [0., 0., 0.], [1., 0., 0., 0.])
    _visuals(spec, flange, 'd435', D435, DAE_POS, DAE_ROT.as_quat()[[3, 0, 1, 2]])

    def contact(name, center, half):
        kind = mj.mjtGeom.mjGEOM_BOX if len(half) == 3 else mj.mjtGeom.mjGEOM_CYLINDER
        flange.add_geom(name=name, type=kind, pos=center, size=half, mass=0., group=3,
                        material='', rgba=[0., 0., 0., 0.], contype=1, conaffinity=1)

    # Pins inside the mating flange are covered by the existing end-tool body.
    contact('ad1100_flange', [0., 0., PLATE_M/2], [.0375, PLATE_M/2])
    contact('ad1100_extension', [.03775, 0., PLATE_M/2], [.03775, .0315, PLATE_M/2])
    # Include the small deviations from nominal in the tessellated case.
    contact('wrist_d435_envelope', [.0675, 0., PLATE_M + .012525], [.01251, .04501, .012535])


def configure_tool(spec, tool, *, mounted):
    """Share G2/TCP/hand-eye setup, retaining unmounted historic captures."""
    configure_g2(spec)
    hand = spec.body('xarm_gripper_base_link')
    if mounted:
        _mount(spec)
        hand.pos[2] = PLATE_M
    # The configured TCP is relative to link7, already including the adapter.
    pinch = np.array([0., 0., float(tool['tcp_offset_mm']) / 1000.]) - hand.pos
    if spec.site('pinch_center') is None:
        hand.add_site(name='pinch_center', size=[.001], rgba=[0., 0., 0., 0.])
    spec.site('pinch_center').pos = pinch
    if mounted:
        spec.site('link_tcp').pos = pinch
    if spec.camera('wrist_rgbd') is None:
        add_camera(spec)
    camera = spec.camera('wrist_rgbd')
    eye = np.asarray(tool['T_tcp_from_camera'], dtype=float)
    camera.pos = pinch + eye[:3, 3]
    camera.alt.type = mj.mjtOrientation.mjORIENTATION_QUAT
    camera.quat = Rotation.from_matrix(eye[:3, :3] @ np.diag([1., -1., -1.])).as_quat()[[3, 0, 1, 2]]


def survey(data):
    flange = data.body('link7')
    axes = flange.xmat.reshape(3, 3).T
    camera = data.camera('wrist_rgbd')
    rgb = axes @ (camera.xpos - flange.xpos)
    optical = axes @ camera.xmat.reshape(3, 3) @ np.diag([1., -1., -1.])
    delta = Rotation.from_euler('z', -90, degrees=True) * Rotation.from_matrix(optical)
    tcp = axes @ (data.site('pinch_center').xpos - flange.xpos)
    return dict(frame='link7', mount='AD1100V1', camera='RealSense D435',
                adapter_mm=1000 * PLATE_M, tcp_mm=(1000 * tcp).round(5).tolist(),
                nominal_rgb_mm=(1000 * NOMINAL_RGB).round(5).tolist(),
                hand_eye_status='unverified', candidate_rgb_mm=(1000 * rgb).round(5).tolist(),
                nominal_to_candidate_deg=round(float(np.degrees(delta.magnitude())), 5),
                nominal_to_candidate_mm=round(float(np.linalg.norm(rgb - NOMINAL_RGB) * 1000), 5))
