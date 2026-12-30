"""Assemble the supplied standard optics hardware in the robot's carrier."""
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


ASSETS = Path(__file__).resolve().parents[2] / 'assets/standard_optics'
CARRIER_FLOOR_BOTTOM = -.054
# The MBS seating face is 21.2 mm below its coated interface centre.
SPLITTER_OFFSET = (0., .004, -.0288)
OPTICAL_SITE_ROTATION = (2**-.5, -2**-.5, 0., 0.)


def splitter_geometry(yaw_deg):
    turn = Rotation.from_euler('z', yaw_deg, degrees=True)
    return turn, turn.apply(SPLITTER_OFFSET)


def add_standard_module(spec, body, name, role, body_height, *, splitter_optics_yaw_deg=0.,
                        splitter_normal=None, external_screen=False):
    """Fit PR-1S, PH-75A and OP-75 to the carrier and seat the optics above it."""
    spec.delete(spec.geom(f'{name}_magnetic_base'))
    spec.delete(spec.geom(f'{name}_support_post'))
    spec.site(f'{name}_support_bottom').pos[2] = -body_height
    base_seat = -body_height + .0047
    holder_top = base_seat + .075
    rod_top = CARRIER_FLOOR_BOTTOM
    rod_bottom = rod_top - .075
    if not base_seat < rod_bottom < holder_top < rod_top:
        raise ValueError(f'Standard post does not fit the holder for {name}')
    offset, optical_quat = (0., .004, -.014), OPTICAL_SITE_ROTATION
    if role == 'splitter':
        splitter_turn, offset = splitter_geometry(splitter_optics_yaw_deg)
        if splitter_normal is not None:
            # MBS1455-A glass halves meet at x+y=0 in the STEP. A ROE
            # diagonal (-1,+1) needs the entire mount turned by 90 degrees.
            # The legacy Michelson fixture has a separate eccentric mount.
            x, y, z = splitter_normal
            if not np.isfinite([x, y, z]).all() or abs(z) > 1e-8 or abs(np.hypot(x, y)-1) > 1e-5:
                raise ValueError('Expected a horizontal unit splitting-plane normal')
            splitter_turn = Rotation.from_euler('z', np.arctan2(-x, y))
            offset = (0., 0., SPLITTER_OFFSET[2])
        site_rotation = Rotation.from_quat(np.asarray(OPTICAL_SITE_ROTATION)[[1, 2, 3, 0]])
        optical_quat = (splitter_turn * site_rotation).as_quat()[[3, 0, 1, 2]]
    elif role == 'detector' and external_screen:
        offset = (0., .037, -.004)
    body.add_site(name=f'{name}_optical_axis', pos=offset, quat=optical_quat,
                  size=[.0005], rgba=[0., 0., 0., 0.])

    # The supplied holder seats on the PR base shoulder. Its threaded boss
    # extends into the holder recess. The rod's M4 stud fits the carrier slot.
    assemblies = [('base', [0., 0., -body_height], np.eye(3)),
                  ('holder', [0., 0., base_seat], np.eye(3)),
                  ('post', [0., 0., rod_top], np.eye(3))]
    if role == 'splitter':
        # Align the bonded diagonal with the carrier's optical site normal.
        block_rotation = splitter_turn * Rotation.from_euler('z', 45., degrees=True)
        assemblies.append(('splitter', offset, block_rotation.as_matrix()))
    profile = json.loads((ASSETS / 'models.json').read_text())
    with np.load(ASSETS / 'meshes.npz', allow_pickle=False) as data:
        for model, translation, rotation in assemblies:
            for part in profile['models'][model]['parts']:
                key = part['mesh']
                label = f'{name}_standard_{key}'
                if part['glass']:
                    label += '_glass'
                vertices = data[key + '_points'] @ rotation.T + translation
                spec.add_mesh(name=label, uservert=vertices.ravel(), userface=data[key + '_faces'].ravel())
                body.add_geom(name=label, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=label,
                              rgba=part['rgba'], contype=0, conaffinity=0, mass=0.)
                # Approximate each part's inertia independently of its visual
                # mesh, preserving openings in the mount and holder.
                low, high = vertices.min(axis=0), vertices.max(axis=0)
                body.add_geom(name=label + '_inertia', type=mujoco.mjtGeom.mjGEOM_BOX,
                              pos=(low + high) / 2, size=(high - low) / 2,
                              contype=0, conaffinity=0, mass=part['mass_kg'], rgba=[0., 0., 0., 0.])

    # Transport contacts use simple envelopes on the exposed supports. The
    # cube and its mount sit inside the carrier, clear of the grasp surfaces.
    for geom, radius, lower, upper in (
            ('magnetic_base', .016, -body_height, base_seat),
            ('standard_holder_contact', .0125, base_seat, holder_top),
            ('standard_post_contact', .00634, holder_top, rod_top)):
        body.add_geom(name=f'{name}_{geom}', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                      pos=[0., 0., (lower + upper) / 2], size=[radius, (upper - lower) / 2],
                      mass=0., friction=[1.5, .01, .0001], rgba=[0., 0., 0., 0.])
    body.add_geom(name=f'{name}_standard_holder_knob_contact', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                  pos=[0., -.017, base_seat + .0625], quat=OPTICAL_SITE_ROTATION,
                  size=[.007, .0049], mass=0., friction=[1.5, .01, .0001], rgba=[0., 0., 0., 0.])
