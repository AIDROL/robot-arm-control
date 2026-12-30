"""Tessellate the specific LBTEK AFT2012 AP203 export, offline.

Requires NumPy, SciPy and PyOpenGL from the simulation environment. This is deliberately
tied to one file, whose 25 solids share one frame and forward edge curves.
An arbitrary STEP assembly requires a general CAD kernel.
"""
import argparse
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from scipy.interpolate import BSpline
from scipy.spatial import Delaunay, cKDTree

SOURCE_SHA256 = '087f0813a0375656024a3bee4749c950995945770dd0249fd0ebb8c203a5e570'
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / 'assets/aft2012'
# ADVANCED_BREP_SHAPE_REPRESENTATION #289802, top solid and upper plane
ASSEMBLY, TABLE, TOP = 289802, 42037, 142223


def numbers(string):
    return np.fromstring(string, sep=',')


def knots(multiplicities, values):
    return np.repeat(numbers(values), numbers(multiplicities).astype(int))


def inside(points, loop):
    """Even-odd test on a small polygon."""
    x, y = points.T
    mask = np.zeros(len(x), bool)
    for (a, b), (c, d) in zip(loop, np.roll(loop, 1, axis=0)):
        if b != d:
            mask ^= ((b > y) != (d > y)) & (x < a + (y-b)*(c-a)/(d-b))
    return mask


def tessellate_trims(uv, sizes):
    """Constrained polygon triangulation for concave bracket and caster faces."""
    from OpenGL import GLU
    tess = GLU.gluNewTess()
    # Keep long collinear runs on caster outlines off the GLU sweep axis.
    uv = uv @ np.array([[.8, -.6], [.6, .8]])
    indices = []
    GLU.gluTessCallback(tess, GLU.GLU_TESS_EDGE_FLAG, lambda flag: None)
    GLU.gluTessCallback(tess, GLU.GLU_TESS_VERTEX, indices.append)
    GLU.gluTessNormal(tess, 0., 0., 1.)
    GLU.gluTessBeginPolygon(tess, None)
    start = 0
    for n in sizes:
        GLU.gluTessBeginContour(tess)
        for i in range(start, start + n):
            GLU.gluTessVertex(tess, [*uv[i], 0.], i)
        GLU.gluTessEndContour(tess)
        start += n
    GLU.gluTessEndPolygon(tess)
    GLU.gluDeleteTess(tess)
    return np.reshape(indices, (-1, 3))


def triangulate(uv, sizes):
    """Triangulate oriented trims. All boundaries are checked on the final solid."""
    uv = uv.round(8)
    tri = Delaunay(uv).simplices
    if len(sizes) > 1000:
        # The top is convex. Each disjoint circular cutout contains only its
        # own vertices. Remove its internal triangles without rasterization.
        group = np.repeat(np.arange(len(sizes)), sizes)[tri]
        tri = tri[(group[:, 0] == 0) | (group.min(axis=1) != group.max(axis=1))]
    else:
        center = uv[tri].mean(axis=1)
        mask = np.zeros(len(tri), bool)
        start = 0
        for n in sizes:
            mask ^= inside(center, uv[start:start+n])
            start += n
        tri = tri[mask]
    if len(uv) == sum(sizes) and len(tri) != len(uv) + 2*len(sizes) - 4:
        tri = tessellate_trims(uv, sizes)
    outer = uv[:sizes[0]]
    area = np.linalg.det(np.stack([outer, np.roll(outer, -1, axis=0)], axis=1)).sum()
    return tri if area > 0 else tri[:, ::-1]


def caster_surface(text, controls, boundary):
    """Evaluate the rational bicubic wheel blends and invert their trimmed edges."""
    spec = text.split('B_SPLINE_SURFACE_WITH_KNOTS')[1].split('.UNSPECIFIED.')[0]
    u, v, x, y = re.findall(r'\(\s*([\d][\d.,\s]*)\)', spec)
    weights = text.split('RATIONAL_B_SPLINE_SURFACE')[1].split('REPRESENTATION_ITEM')[0]
    w = np.array([numbers(r) for r in re.findall(r'\(\s*([\d][\d.,\s]*)\)', weights)])
    net = np.column_stack([controls, np.ones(len(controls))]).reshape(*w.shape, 4) * w[:, :, None]
    bu = BSpline(knots(u, x), np.eye(w.shape[0]), 3)
    bv = BSpline(knots(v, y), np.eye(w.shape[1]), 3)

    def evaluate(uv):
        h = np.einsum('ni,nj,ijk->nk', bu(uv[:, 0]), bv(uv[:, 1]), net)
        return h[:, :3] / h[:, 3:]

    grid = np.stack(np.meshgrid(np.linspace(0., 1., 25), np.linspace(0., 1., 41)), -1).reshape(-1, 2)
    params = grid[cKDTree(evaluate(grid)).query(boundary)[1]]
    for _ in range(12):
        pos = evaluate(params)
        jac = np.stack([(evaluate(params + d) - pos) / 1.e-6 for d in 1.e-6 * np.eye(2)], axis=2)
        params += (np.linalg.pinv(jac) @ (boundary-pos)[..., None])[..., 0]
        np.clip(params, 0., 1., out=params)
    errors = np.linalg.norm(evaluate(params) - boundary, axis=1)
    if errors.max() > .01:
        raise ValueError(f'Spline trim residual {errors.max()} mm')
    grid = grid[((grid > 0.) & (grid < 1.)).all(axis=1)]
    extra = grid[inside(grid, params) & (cKDTree(params).query(grid)[0] > .018)]
    return np.vstack([boundary, evaluate(extra)]), np.vstack([params, extra])


class Step:
    def __init__(self, filename):
        data = filename.read_bytes()
        if sha256(data).hexdigest() != SOURCE_SHA256:
            raise ValueError('Expected the verified STL-AFT2012.step revision')
        text = data.decode('latin1')
        self.raw = {int(i): s.strip() for i, s in re.findall(r'#(\d+)\s*=\s*\(?\s*([^;]+);', text)}
        self.kind = {i: s.split(' ', 1)[0] for i, s in self.raw.items()}
        self.refs = {i: list(map(int, re.findall(r'#(\d+)', s))) for i, s in self.raw.items()}
        self.xyz = {i: numbers(s.split('(', 2)[-1].split(')')[0]) for i, s in self.raw.items()
                    if self.kind[i] in ('CARTESIAN_POINT', 'DIRECTION')}
        self.solids = [i for i in self.refs[ASSEMBLY] if self.kind[i] == 'MANIFOLD_SOLID_BREP']
        if len(self.solids) != 25 or 'SI_UNIT ( .MILLI., .METRE. )' not in text:
            raise ValueError('Unexpected assembly or length unit')

    def frame(self, surface):
        return [self.xyz[i] for i in self.refs[self.refs[surface][0]]]

    @lru_cache(None)
    def edge(self, edge):
        a, b, geom = self.refs[edge]
        start, end = [self.xyz[self.refs[v][0]] for v in (a, b)]
        kind = self.kind[geom]
        if kind == 'LINE':
            return np.array([start, end])
        if kind == 'CIRCLE':
            center, axis, _ = self.frame(geom)
            x = start - center
            y = np.cross(axis, x)
            angle = np.arctan2((end-center) @ y, (end-center) @ x) % (2*np.pi)
            sides = 16 if np.linalg.norm(x) < 3.01 else 48
            n = max(1, int(np.ceil(angle * sides / (2*np.pi) - 1.e-7)))
            t = np.linspace(0, angle, n+1)[:, None]
            points = center + np.cos(t)*x + np.sin(t)*y
        else:
            text = self.raw[geom]
            controls = np.array([self.xyz[i] for i in self.refs[geom]])
            if kind == 'B_SPLINE_CURVE_WITH_KNOTS':
                multi, values = re.findall(r'\(\s*([\d][\d.,\s]*)\)', text)
                points = BSpline(knots(multi, values), controls, 3)(np.linspace(0., 1., 25))
            elif kind == 'BOUNDED_CURVE':
                multi, values, weights = re.findall(r'\(\s*([\d][\d.,\s]*)\)', text)
                h = np.column_stack([controls, np.ones(len(controls))]) * numbers(weights)[:, None]
                pts = BSpline(knots(multi, values), h, 3)(np.linspace(0., 1., 25))
                points = pts[:, :3] / pts[:, 3:]
            else:
                raise ValueError(kind)
        if not np.allclose(points[[0, -1]], [start, end], atol=1.e-5, rtol=0.):
            raise ValueError(f'Unmatched edge #{edge}')
        points[[0, -1]] = [start, end]
        return points

    def ring(self, bound):
        curves = []
        for oriented in self.refs[self.refs[bound][0]]:
            points = self.edge(self.refs[oriented][0])
            curves.append(points if self.raw[oriented].endswith('.T. )') else points[::-1])
        return curves

    def face(self, face):
        *bounds, surface = self.refs[face]
        kind = self.kind[surface]
        bounds.sort(key=lambda i: self.kind[i] != 'FACE_OUTER_BOUND')
        rings = [self.ring(i) for i in bounds]
        edges = rings[0]
        # Ruled cylinders and cones with two equal-length arc samples.
        if kind in ('CYLINDRICAL_SURFACE', 'CONICAL_SURFACE') and len(edges) == 4:
            if len(edges[0]) == 2:
                edges = edges[1:] + edges[:1]
            a, _, b, _ = edges
            if len(a) == len(b):
                j = np.arange(len(a)-1)
                k = j + len(a)
                return np.vstack([a, b[::-1]]), np.vstack([np.c_[j, j+1, k], np.c_[k, j+1, k+1]])
        loops = [np.vstack([arc[:-1] for arc in ring]) for ring in rings]
        xyz = np.vstack(loops)
        if kind == 'PLANE' and len(bounds) == 1 and len(edges) == 2:
            j = np.arange(1, len(xyz)-1)
            return xyz, np.c_[j*0, j, j+1]
        if kind == 'BOUNDED_SURFACE':
            controls = np.array([self.xyz[i] for i in self.refs[surface]])
            xyz, uv = caster_surface(self.raw[surface], controls, xyz)
        else:
            origin, z, x = self.frame(surface)
            local = xyz - origin
            u, v = local @ x, local @ np.cross(z, x)
            if kind == 'PLANE':
                uv = np.c_[u, v]
            elif kind in ('CYLINDRICAL_SURFACE', 'CONICAL_SURFACE'):
                uv = np.c_[np.unwrap(np.arctan2(v, u)), local @ z]
            else:
                raise ValueError(kind)
        return xyz, triangulate(uv, list(map(len, loops)))

    def solid(self, solid):
        chunks = []
        ids = []
        for face in self.refs[self.refs[solid][0]]:
            xyz, triangles = self.face(face)
            chunks.append(xyz[triangles])
            ids.extend([face] * len(triangles))
        triangles = np.vstack(chunks)
        return triangles, np.array(ids)


def indexed(triangles):
    # Join shared STEP edges to 10 nm in the millimetre coordinate frame.
    v, inv = np.unique(triangles.reshape(-1, 3).round(5), axis=0, return_inverse=True)
    return v, inv.reshape(-1, 3).astype(np.int32)


def check_solid(solid, triangles):
    """A closed, consistently wound two-manifold has one edge in each direction."""
    v, ids = indexed(triangles)
    edges = (ids.astype(np.int64)*len(v) + np.roll(ids, -1, axis=1)).ravel()
    reverse = (edges % len(v))*len(v) + edges//len(v)
    if len(np.unique(edges)) != len(edges) or not np.array_equal(np.sort(edges), np.sort(reverse)):
        raise ValueError(f'Open or inconsistently oriented edges in solid #{solid}')
    a, b, c = v[ids].transpose(1, 0, 2)
    normals = np.cross(b-a, c-a)
    if (np.linalg.norm(normals, axis=1) < 1.e-6).any() or (normals*a).sum() <= 0:
        raise ValueError(f'Degenerate triangles or inverted volume in #{solid}')


def regions(solid, triangles, face_ids):
    """Split by material only after checking each original shell."""
    lo, hi = triangles.min((0, 1)), triangles.max((0, 1))
    if solid == TABLE:
        z = triangles[:, :, 2]
        # Inset vertical core between the 5 mm steel skins.
        core = (np.ptp(z, axis=1) > 180.)
        bores = (face_ids != TOP) & (z.min(axis=1) > hi[2]-3.01)
        yield 'skin', triangles[~(core | bores)]
        yield 'core', triangles[core]
        yield 'bores', triangles[bores]
    elif hi[2]-lo[2] > 500:
        feet = triangles[:, :, 2].max(axis=1) < lo[2] + 80.01
        yield 'legs', triangles[~feet]
        yield 'feet', triangles[feet]
    elif hi[2]-lo[2] < 60:
        yield 'pads', triangles
    elif hi[2]-lo[2] > 120:
        yield 'rails', triangles
    else:
        yield 'casters', triangles


def survey(step, deck):
    lo, hi = deck.min((0, 1)), deck.max((0, 1))
    origin = (lo + hi) / 2
    origin[2] = hi[2]
    centers = []
    for bound in step.refs[TOP][:-1]:
        if step.kind[bound] == 'FACE_BOUND':
            arc = step.refs[step.refs[step.refs[bound][0]][0]][0]
            center = step.frame(step.refs[arc][2])[0]
            edge = step.edge(arc)
            if not np.allclose(np.linalg.norm(edge - center, axis=1), 3.):
                raise ValueError('Unexpected aperture radius')
            centers.append(center)
    grid = np.unique(np.round(centers - origin, 6), axis=0)
    x, y = (np.unique(axis) for axis in grid.T[:2])
    if (len(centers) != len(grid) or len(grid) != len(x)*len(y)
            or not np.allclose(np.r_[np.diff(x), np.diff(y)], 25.)
            or not np.allclose(grid[:, 2], 0.)):
        raise ValueError('Incomplete or irregular STEP aperture array')
    return origin, dict(top_center_step_mm=origin.round(9).tolist(),
                        deck_size_mm=(hi-lo).round(6).tolist(),
                        grid_xy=[len(x), len(y)], pitch_mm=25.,
                        edge_xy_mm=(grid[0, :2]+origin[:2]-lo[:2]).round(6).tolist(),
                        bore_diameter_mm=6., bore_depth_mm=3.)


def convert(filename, output, obj=None):
    step = Step(filename)
    groups = defaultdict(list)
    for solid in step.solids:
        triangles, faces = step.solid(solid)
        check_solid(solid, triangles)
        if solid == TABLE:
            origin, metadata = survey(step, triangles)
        for name, part in regions(solid, triangles, faces):
            groups[name].append(part)
    arrays = {}
    counts = {}
    for name, chunks in groups.items():
        vertices, faces = indexed(np.concatenate(chunks)-origin)
        arrays[name+'_vertices'] = (vertices / 1000.).astype(np.float32)
        arrays[name+'_faces'] = faces
        counts[name] = len(faces)
    height = -min(v[:, 2].min() for k, v in arrays.items() if k.endswith('_vertices'))
    depths = np.unique(arrays['bores_vertices'][:, 2])
    if len(depths) != 2 or not np.allclose(depths, [-.003, 0.]):
        raise ValueError('Inconsistent bore depths')
    output.mkdir(parents=True, exist_ok=True)
    target = output / 'meshes.npz'
    np.savez_compressed(target, **arrays)
    report = dict(model='LBTEK AFT2012', source_sha256=SOURCE_SHA256,
                  mesh_sha256=sha256(target.read_bytes()).hexdigest(),
                  length_unit='m', frame='top center, STEP axes', solids=len(step.solids),
                  triangles=counts, height_mm=round(float(height)*1000, 4), **metadata)
    (output / 'model.json').write_text(json.dumps(report, indent=2)+'\n')
    if obj:
        # MuJoCo imports only the first OBJ object. Keep a single index space.
        with obj.open('w') as stream:
            stream.write('# AFT2012, metres, origin at top center\no AFT2012\n')
            for name in groups:
                np.savetxt(stream, arrays[name+'_vertices'], fmt='v %.8f %.8f %.8f')
            start = 1
            for name in groups:
                stream.write('# '+name+'\n')
                np.savetxt(stream, arrays[name+'_faces']+start, fmt='f %d %d %d')
                start += len(arrays[name+'_vertices'])
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', type=Path)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--obj', type=Path, help='Optional single OBJ in metres')
    args = parser.parse_args()
    convert(args.step, args.output, args.obj)
