"""Convert the supplied AD1100V1 contact plate AP214 assembly to wrist-frame meshes.

Read the verified SolidWorks export directly from its zip or as a STEP file.
Only the existing offline AFT2012 converter dependencies are needed.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

if __package__:
    from .convert_aft2012 import Step, check_solid, indexed, numbers
else:
    from convert_aft2012 import Step, check_solid, indexed, numbers


MEMBER = 'AD1100V1 Camera Stand 20250717.STEP'
SOURCE_SHA256 = '15e0268ac8920be0bdbd7010990ca6d370e7c53e5e268ce27248167f6d4e0c34'
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / 'assets/ad1100'
PLATE = 6729
PARTS = {PLATE: 'plate', 4359: 'contacts', 4227: 'insulator', 6627: 'washers'}


class Assembly(Step):
    def __init__(self, source):
        if source.suffix.lower() == '.zip':
            with ZipFile(source) as archive:
                data = archive.read(MEMBER)
        else:
            data = source.read_bytes()
        if sha256(data).hexdigest() != SOURCE_SHA256:
            raise ValueError('Expected the verified AD1100V1 Camera Stand 20250717 STEP')
        text = data.decode('gbk')
        self.raw = {int(i): s.strip() for i, s in re.findall(r'#(\d+)\s*=\s*\(?\s*([^;]+);', text)}
        self.kind = {i: s.split(' ', 1)[0] for i, s in self.raw.items()}
        self.refs = {i: list(map(int, re.findall(r'#(\d+)', s))) for i, s in self.raw.items()}
        self.xyz = {i: numbers(s.split('(', 2)[-1].split(')')[0]) for i, s in self.raw.items()
                    if self.kind[i] in ('CARTESIAN_POINT', 'DIRECTION')}
        self.solids = {ref[0]: self.refs[ref[1]][0] for i, ref in self.refs.items()
                       if self.kind[i] == 'SHAPE_REPRESENTATION_RELATIONSHIP'}
        if set(self.solids.values()) != set(PARTS) or 'SI_UNIT ( .MILLI., .METRE. )' not in text:
            raise ValueError('Unexpected assembly or length unit')

    def pose(self, placement):
        origin, z, x = [self.xyz[i] for i in self.refs[placement]]
        return np.column_stack((x, np.cross(z, x), z)), origin

    def instances(self):
        for entity, refs in self.refs.items():
            if self.kind[entity] != 'REPRESENTATION_RELATIONSHIP':
                continue
            parent, child, relation = refs
            if parent != 1545:
                raise ValueError('Unexpected nested assembly')
            p, c = self.refs[relation]
            Rp, op = self.pose(p)
            Rc, oc = self.pose(c)
            R = Rp @ Rc.T
            yield self.solids[child], R, op - R @ oc

    def face(self, face):
        *bounds, surface = self.refs[face]
        if self.kind[surface] != 'SPHERICAL_SURFACE':
            return super().face(face)
        # Each contact tip consists of two symmetric spherical patches. Sweep
        # the sampled equator to the pole, sharing its exact meridian samples.
        ring = self.ring(bounds[0])
        first = max(range(len(ring)), key=lambda k: len(ring[k]))
        equator = ring[first]
        meridian = ring[(first + 1) % len(ring)]
        center = self.frame(surface)[0]
        radius = np.linalg.norm(equator[0] - center)
        axis = (meridian[-1] - center) / radius
        height = (meridian[:-1] - center) @ axis
        scale = np.sqrt(1 - (height/radius)**2)
        samples = (center + scale[:, None, None]*(equator-center)
                   + height[:, None, None]*axis).reshape(-1, 3)
        width = len(equator)
        j = (np.arange(len(height)-1)[:, None]*width + np.arange(width-1)).ravel()
        last = np.arange(len(samples)-width, len(samples)-1)
        pole = np.full_like(last, len(samples))
        triangles = np.vstack((np.c_[j, j+1, j+width], np.c_[j+width, j+1, j+width+1],
                               np.c_[last, last+1, pole]))
        return np.vstack((samples, meridian[-1])), triangles


def convert(source, output):
    step = Assembly(source)
    instances = list(step.instances())
    # Plate local X points to the camera, Y is the plate normal toward the
    # gripper. Map those axes to X and Z in the UFACTORY wrist frame.
    (plate_pose,) = [(R, t) for i, R, t in instances if i == PLATE]
    R, center = plate_pose
    wrist_from_step = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]]) @ R.T
    geometry = {}
    for solid in PARTS:
        triangles, _ = step.solid(solid)
        check_solid(solid, triangles)
        geometry[solid] = triangles
    groups = defaultdict(list)
    for solid, rotation, origin in instances:
        points = geometry[solid] @ rotation.T + (origin - center)
        groups[PARTS[solid]].append(points @ wrist_from_step.T)

    arrays, report = {}, {}
    for name, chunks in groups.items():
        vertices, faces = indexed(np.concatenate(chunks))
        arrays[name+'_vertices'] = (vertices/1000).astype(np.float32)
        arrays[name+'_faces'] = faces
        report[name] = dict(instances=len(chunks), triangles=len(faces),
                            bounds_mm=[vertices.min(0).tolist(), vertices.max(0).tolist()])
    output.mkdir(parents=True, exist_ok=True)
    asset = output / 'meshes.npz'
    np.savez_compressed(asset, **arrays)
    profile = dict(model='AD1100V1', source=MEMBER, source_sha256=SOURCE_SHA256,
                   mesh_sha256=sha256(asset.read_bytes()).hexdigest(), length_unit='m',
                   frame='Flange origin at arm-side plate surface, +X toward camera, +Z toward TCP',
                   origin_step_mm=center.round(9).tolist(), R_wrist_from_step=wrist_from_step.round(9).tolist(),
                   flange_hole_pcd_mm=50., locating_pin_xy_mm=[0., -25.],
                   camera_holes_xy_mm=[[67.5, -22.5], [67.5, 22.5]], parts=report)
    (output / 'model.json').write_text(json.dumps(profile, indent=2) + '\n')
    print(json.dumps(profile, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    convert(args.source, args.output)
