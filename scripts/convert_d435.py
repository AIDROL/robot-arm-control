"""Convert the RealSense ROS D435 COLLADA (metres, front face at z=0) for MuJoCo."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

SOURCE = 'https://github.com/realsenseai/realsense-ros/blob/ros2-master/realsense2_description/meshes/d435.dae'
DIGEST = '42f3b66f47a1f8f425a2e4dc07c1d9c283183167d8441f520a15623d98f9bf78'
OUTPUT = Path(__file__).resolve().parents[1] / 'assets/d435'


def read_dae(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError('Expected the reviewed D435 mesh, check version and units before converting')
    tree = ET.fromstring(raw)
    for node in tree.iter():
        node.tag = node.tag.split('}')[-1]
    # This export instances each geometry exactly once without node transforms.
    vertices, faces, offset = [], [], 0
    for mesh in tree.findall('library_geometries/geometry/mesh'):
        positions = mesh.find('vertices/input').get('source')[1:]
        xyz = mesh.find(f"source[@id='{positions}']/float_array")
        v = np.fromstring(xyz.text, sep=' ', dtype=np.float32).reshape(-1, 3)
        tri = mesh.find('triangles')
        index = int(tri.find("input[@semantic='VERTEX']").get('offset'))
        stride = 1 + max(int(i.get('offset')) for i in tri.findall('input'))
        f = np.fromstring(tri.find('p').text, dtype=np.int32, sep=' ').reshape(-1, stride)
        vertices.append(v)
        faces.append(f[:, index].reshape(-1, 3) + offset)
        offset += len(v)
    return np.vstack(vertices), np.vstack(faces)


def convert(path, output):
    vertices, faces = read_dae(path)
    mm = vertices.astype(float) * 1000.
    bounds = np.array([mm.min(axis=0), mm.max(axis=0)])
    np.testing.assert_allclose(bounds, [[-44.914, -12.5, -25.055], [45, 12.5, 0]], atol=.001)
    rear = mm[np.abs(mm[:, 2] + 25.05) < .01, :2]
    holes = [[-22.5, 0.], [22.5, 0.]]
    for center in holes:
        ring = rear[np.abs(np.linalg.norm(rear - center, axis=1) - 1.25) < .002]
        if len(ring) < 40:
            raise ValueError('Rear mounting hole not found')
        np.testing.assert_allclose(np.ptp(ring, axis=0), 2.5, atol=.01)

    # Original single grey material. Split the front trim, lenses and case
    # on existing triangle boundaries, without moving or filling any surfaces.
    a, b, c = mm[faces].transpose(1, 0, 2)
    good = np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-10
    faces = faces[good]
    x, y, z = ((a[good] + b[good] + c[good]) / 3.).T
    front = (np.hypot(np.maximum(abs(x) - 32.5, 0.), y) < 9.64) & (z > -7.)
    glass = np.zeros(len(z), dtype=bool)
    for center, radius, depth in [(-32.5, 4.35, -.96), (17.5, 4.35, -.96),
                                  (-11.5, 3.4, -3.), (32.5, 3.75, -3.1)]:
        glass |= front & (np.hypot(x - center, y) < radius) & (z < depth)
    parts, counts = {}, {}
    for group, mask in [('case', ~front), ('bezel', front & ~glass), ('optics', glass)]:
        points, indices = np.unique(vertices[faces[mask].ravel()], axis=0, return_inverse=True)
        parts[group + '_vertices'] = points
        parts[group + '_faces'] = indices.astype(np.int32).reshape(-1, 3)
        counts[group] = int(mask.sum())
    output.mkdir(exist_ok=True, parents=True)
    mesh = output / 'meshes.npz'
    np.savez_compressed(mesh, **parts)
    report = dict(model='RealSense D435', source=SOURCE, source_sha256=DIGEST,
                  mesh_sha256=sha256(mesh.read_bytes()).hexdigest(), length_unit='m',
                  frame='DAE, origin at front center, +Z outward, RGB lens at +X',
                  bounds_mm=bounds.round(5).tolist(), rear_holes_xy_mm=holes,
                  dropped_degenerate_faces=int((~good).sum()), triangles=counts)
    (output / 'model.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dae', type=Path)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    convert(args.dae, args.output)
