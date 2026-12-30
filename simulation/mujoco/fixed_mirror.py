"""CAD geometry and optical calibration for the v4 fixed FAT mirror assembly."""
import json
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[2] / 'assets/fixed_mirror'
MIRRORS = ('lens_2', 'mirror')
# CAD Y is vertical; the rod ends 154 mm below the housing origin. The
# existing 12 mm laboratory magnetic foot supports the bottom of the rod.
BODY_HEIGHT = .166
OPTICAL_CENTER = (0., .0093637085, -.0241004)


def uses_fixed_fat(config):
    return config.get('mirror_mechanism') == 'fixed_fat_v4'


def joint_names():
    return tuple(f'{mirror}_fat_{axis}' for mirror in MIRRORS for axis in ('yaw', 'pitch'))


def add_fixed_mirror(spec, body, name, alignment=None, *, body_height=BODY_HEIGHT, replace_carrier=False,
                     front_y=None):
    """Replace the source housing visuals and extend its contact model to the CAD assembly."""
    import mujoco
    import numpy as np

    spec.delete(spec.geom(f'{name}_visual'))
    spec.delete(spec.geom(f'{name}_support_post'))
    base = spec.geom(f'{name}_magnetic_base')
    base.pos[2] = .006 - body_height
    spec.site(f'{name}_support_bottom').pos[2] = -body_height
    rod_top, rod_bottom = -.054, .012 - body_height
    rod_length = rod_top - rod_bottom
    if rod_length <= 0.:
        raise ValueError(f'Support rod has no length for {name}')

    # The CAD outer housing has the same 72 x 64 mm planform and recessed
    # grip as the selected STL. Retain its decomposed wall and grip contacts.
    # Give the CAD support rod its own cylindrical collider.
    body.add_geom(name=f'{name}_cad_rod_contact', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                  pos=[0., 0., (rod_top + rod_bottom) / 2.], size=[.0063373, rod_length / 2.], group=3,
                  mass=.098 * rod_length / .100, friction=[1.5, .01, .0001], rgba=[0., 0., 0., 0.])
    optic = body
    optic_center = OPTICAL_CENTER
    half_thickness = .0002
    if front_y is not None:
        # The CAD has an empty Ø25.55 seat. For the ROE layout, fit a
        # Ø25.4 disk from that shoulder to the specified reflecting face.
        if alignment is not None or not OPTICAL_CENTER[1] < front_y <= .015864:
            raise ValueError('Mirror front must fit the rigid AMM seat')
        half_thickness = (front_y - OPTICAL_CENTER[1]) / 2
        optic_center = (0., front_y, OPTICAL_CENTER[2])
    if alignment is not None:
        limit = float(alignment['angle_limit_rad'])
        if not np.isfinite(limit) or not 0. < limit <= .05:
            raise ValueError('Invalid fixed FAT mirror angle limit')
        for axis, direction, mass, inertia in (
                ('yaw', [0., 0., 1.], .003, [1.e-7]*3),
                ('pitch', [1., 0., 0.], .0389, [6.e-6, 1.e-5, 6.e-6])):
            joint = f'{name}_fat_{axis}'
            optic = optic.add_body(name=joint + '_link', pos=optic_center,
                                   mass=mass, inertia=inertia, explicitinertial=True)
            optic_center = (0., 0., 0.)
            optic.add_joint(name=joint, type=mujoco.mjtJoint.mjJNT_HINGE,
                            axis=direction, range=[-limit, limit], limited=True, armature=2.e-5)
            spec.add_actuator(name=joint + '_drive', target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                              gaintype=mujoco.mjtGain.mjGAIN_FIXED, gainprm=[.3] + [0.]*9,
                              biastype=mujoco.mjtBias.mjBIAS_AFFINE, biasprm=[0., -.3, -.006] + [0.]*7,
                              ctrllimited=True, ctrlrange=[-limit, limit],
                              forcelimited=True, forcerange=[-.02, .02])
    profile = json.loads((ASSETS / 'v4.json').read_text())
    with np.load(ASSETS / 'v4_meshes.npz', allow_pickle=False) as meshes:
        for index, part in enumerate(profile['parts']):
            if replace_carrier and part['name'] == 'v4镜架model':
                continue
            label = f'{name}_cad_{index:02d}'
            vertices = meshes[f'points_{index}']
            if front_y is not None and part['name'] == 'v4GB__T79-2000____________________M4__6':
                # The loose CAD set screw protrudes into the empty seat to
                # r=12.50 mm. Back it out to the edge of the Ø25.4 insert.
                vertices = vertices + np.array([-1., 0., 1.]) * (.0002 / np.sqrt(2.))
            if part['name'] == 'v4rod' and body_height != BODY_HEIGHT:
                vertices = vertices.copy()
                vertices[:, 2] = rod_top + (vertices[:, 2] - rod_top) * rod_length / .100
            # The front AMM plate follows the optic. The motors and rear
            # housing remain part of the rigid carrier assembly.
            moving_plate = alignment is not None and part['name'] == 'v4AMM-1B-4'
            visual_body = optic if moving_plate else body
            if moving_plate:
                vertices = vertices - OPTICAL_CENTER
            faces = meshes[f'faces_{index}']
            spec.add_mesh(name=label, uservert=vertices.ravel(), userface=faces.ravel())
            collision = part['collision']
            visual_body.add_geom(name=label, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=label,
                          rgba=part['rgba'], mass=0., contype=0, conaffinity=0)
            if collision:
                body.add_geom(name=f'{label}_contact', type=mujoco.mjtGeom.mjGEOM_MESH, meshname=label,
                              group=3, rgba=[0., 0., 0., 0.], mass=part['mass_kg'],
                              friction=[1.5, .01, .0001])
            elif part['mass_kg'] and not moving_plate:
                # Represent the mass of the standard AMM-1B internals without
                # filling the optical opening with a convex collision hull.
                body.add_geom(name=f'{label}_inertia', type=mujoco.mjtGeom.mjGEOM_BOX,
                              pos=(vertices.max(axis=0) + vertices.min(axis=0))/2,
                              size=np.maximum(np.ptp(vertices, axis=0)/2, .0001),
                              contype=0, conaffinity=0, rgba=[0., 0., 0., 0.], mass=part['mass_kg'])
    # The STEP contains the standard mount and its optic seat. The ideal
    # reflective disk marks the calibrated optical plane used by LightPipes.
    half = np.sqrt(.5)
    optic.add_site(name=f'{name}_optical_axis', pos=optic_center,
                  quat=[half, -half, 0., 0.], size=[.0005], rgba=[0., 0., 0., 0.])
    disk = np.array(optic_center)
    if front_y is not None:
        disk[1] -= half_thickness
    optic.add_geom(name=f'{name}_reflective_surface', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                  pos=disk, quat=[half, -half, 0., 0.], size=[.0127, half_thickness],
                  rgba=[.8, .86, .92, 1.], contype=0, conaffinity=0, mass=0.)
