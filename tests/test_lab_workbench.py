"""Offline checks for the surveyed bench, independent of OpenGL and hardware."""
from hashlib import sha256
import json
import unittest

import cv2
import mujoco as mj
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from hardware.id1_pick_place.arm import bench_geometry as bench
from simulation.mujoco import bench_scene, lab_workbench as lab, line_assembly as line
from simulation.mujoco.michelson_experiment import load_layout, make_scene
from simulation.mujoco.task_space_control import CartesianController
from simulation.mujoco import fixed_carrier, global_camera, wrist_assembly, wrist_camera
from simulation.michelson_assembly_optics import from_state


def home(model):
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, model.key('home').id)
    mj.mj_forward(model, data)
    return data


def world_vertices(model, part):
    return body_vertices(model, 'aft2012_' + part)


def body_vertices(model, name):
    """Undo MuJoCo's automatic mesh principal-axis transform in the parent body."""
    geom = model.geom(name)
    mesh = geom.dataid[0]
    start = model.mesh_vertadr[mesh]
    local = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
    return Rotation.from_quat(geom.quat[[1, 2, 3, 0]]).apply(local) + geom.pos


def check_relief(test, model, data, marker, edge):
    name = f'ID{marker:02d}'
    body = data.body(name)
    label = name + '_carrier'
    for obsolete in ('_visual', '_cad_24', '_top_aruco_white'):
        test.assertEqual(mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, name+obsolete), -1)
    for suffix in ('', '_white_rim', '_black_marker_plate', '_white_relief'):
        geom = model.geom(label+suffix)
        test.assertFalse(geom.contype[0] or geom.conaffinity[0])
    shell = body_vertices(model, label)
    rim = body_vertices(model, label+'_white_rim')
    np.testing.assert_allclose(np.ptp(shell[:, :2], axis=0), [.072, .064], atol=1e-7)
    np.testing.assert_allclose(rim[:, :2].min(0), shell[:, :2].min(0), atol=1e-7)
    np.testing.assert_allclose(rim[:, :2].max(0), shell[:, :2].max(0), atol=1e-7)
    test.assertAlmostEqual(shell[:, 2].max(), rim[:, 2].min(), places=7)
    test.assertAlmostEqual(rim[:, 2].max(), .054, places=7)
    # Cast into the compiled meshes. Points are at cell centres, with row zero
    # on local +Y. This also catches any old full-width sheet above the code.
    pattern = cv2.aruco.generateImageMarker(global_camera.DICTIONARY, marker, 6)
    axes = body.xmat.reshape(3, 3)
    for row, col in np.ndindex(pattern.shape):
        origin = body.xpos + axes @ [(col-2.5)*edge/6, (2.5-row)*edge/6, .060]
        hit = np.array([-1], dtype=np.int32)
        distance = mj.mj_ray(model, data, origin, -axes[:, 2], None, True, -1, hit)
        raised = bool(pattern[row, col])
        expected = '_white_relief' if raised else '_black_marker_plate'
        test.assertEqual(hit[0], model.geom(label+expected).id, (name, row, col))
        test.assertAlmostEqual(distance, .006 if raised else .0075, places=7)


class PhotoSceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = bench_scene.make_scene()

    def test_table_top_bottom_base_and_grid(self):
        m = self.model
        table = m.geom('workbench')
        np.testing.assert_allclose(2 * table.size, [2., 1.2, .2])
        self.assertEqual(m.geom('floor').matid[0], m.material('groundplane').id)
        self.assertIn(mj.mjtTexture.mjTEXTURE_SKYBOX, m.tex_type)
        self.assertAlmostEqual(table.pos[2] + table.size[2] - m.geom('floor').pos[2], .800)
        np.testing.assert_allclose(m.body('link_base').pos, [0., 0., .808])
        np.testing.assert_allclose(lab.hole_xy(*bench.ARM_HOLE), 0.)
        np.testing.assert_allclose(lab.hole_xy(1, 1), [.5875, -.550])
        np.testing.assert_allclose(lab.hole_xy(46, 78), [-1.3375, .575])
        np.testing.assert_allclose(table.pos, [-.375, .0125, .700])
        self.assertTrue(table.contype[0] and table.conaffinity[0])
        self.assertEqual(table.rgba[3], 0.)
        for name in ('optical_table_pattern', 'steel_skin'):
            self.assertEqual(mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, name), -1)

    def test_converted_assembly_matches_support_and_ground(self):
        m = self.model
        profile = lab.platform_profile()
        self.assertEqual(profile['solids'], 25)
        self.assertEqual(sha256((lab.AFT_ASSETS / 'meshes.npz').read_bytes()).hexdigest(),
                         profile['mesh_sha256'])
        for part, count in profile['triangles'].items():
            geom = m.geom('aft2012_' + part)
            self.assertEqual(geom.type[0], mj.mjtGeom.mjGEOM_MESH)
            self.assertEqual(m.mesh_facenum[geom.dataid[0]], count)
            self.assertFalse(geom.contype[0] or geom.conaffinity[0])
        skin = world_vertices(m, 'skin')
        table = m.geom('workbench')
        np.testing.assert_allclose(skin.min(0), table.pos - table.size, atol=1e-7)
        np.testing.assert_allclose(skin.max(0), table.pos + table.size, atol=1e-7)
        floor = m.geom('floor').pos[2]
        self.assertAlmostEqual(world_vertices(m, 'feet')[:, 2].min(), floor, places=6)
        self.assertAlmostEqual(world_vertices(m, 'casters')[:, 2].min(), floor + .011, places=6)
        step_base = np.array(profile['top_center_step_mm']) + (
            m.body('link_base').pos - [*lab.TABLE_CENTER, lab.TABLE_Z]) * 1000.
        np.testing.assert_allclose(step_base, [1167.671428571, -362.55, 498.], atol=1.e-6)

    def test_all_bore_rims_and_bottoms_register_to_planner_holes(self):
        vertices = world_vertices(self.model, 'bores')
        expected = lab.hole_xy(*np.meshgrid(np.arange(1, 47), np.arange(1, 79))).reshape(-1, 2)
        distances, index = cKDTree(expected).query(vertices[:, :2])
        np.testing.assert_allclose(distances, .003, atol=1.e-7)
        for z in (.800, .797):
            ids = index[np.isclose(vertices[:, 2], z, atol=1.e-7, rtol=0.)]
            self.assertEqual(len(ids), len(expected) * 16)
            np.testing.assert_array_equal(np.bincount(ids, minlength=len(expected)), 16)

    def test_lower_frame_proxies_cover_cad_including_wheel_curvature(self):
        m = self.model
        parts = ('pads', 'legs', 'feet', 'rails', 'casters')
        vertices = np.vstack([world_vertices(m, part) for part in parts])
        covered = np.zeros(len(vertices), dtype=bool)
        for i in range(m.ngeom):
            geom = m.geom(i)
            if not geom.name.startswith('aft_contact_'):
                continue
            self.assertTrue(geom.contype[0] and geom.conaffinity[0])
            self.assertEqual(geom.rgba[3], 0.)
            delta = np.abs(vertices - geom.pos)
            size = geom.size + 1e-7
            if geom.type[0] == mj.mjtGeom.mjGEOM_CYLINDER:
                covered |= (np.linalg.norm(delta[:, :2], axis=1) <= size[0]) & (delta[:, 2] <= size[1])
            else:
                covered |= (delta <= size).all(axis=1)
        self.assertTrue(covered.all(), f'{(~covered).sum()} uncovered frame vertices')

    def test_one_camera_looks_down_from_measured_lens_face(self):
        m, d = self.model, home(self.model)
        self.assertEqual(m.ncam, 2)  # one Hik, one D435
        self.assertEqual(mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, 'global_b'), -1)
        camera, lens = d.camera('global_a'), m.geom('gantry_camera_lens')
        np.testing.assert_allclose(camera.xmat.reshape(3, 3)[:, 2], [0., 0., 1.])
        np.testing.assert_allclose(camera.xpos[:2], lens.pos[:2])
        self.assertAlmostEqual(camera.xpos[2], lens.pos[2] - lens.size[1])
        self.assertAlmostEqual(camera.xpos[2] - lab.TABLE_Z, 1.090)
        np.testing.assert_allclose(lab.base_xyz_mm(camera.xpos), [8., -65., 1082.])

    def test_wrist_mesh_registration_and_collision_coverage(self):
        m = self.model
        for family, parts in [('d435', wrist_assembly.D435), ('ad1100', wrist_assembly.AD1100)]:
            path = wrist_assembly.ASSETS / family
            profile = json.loads((path / 'model.json').read_text())
            self.assertEqual(sha256((path / 'meshes.npz').read_bytes()).hexdigest(), profile['mesh_sha256'])
            for part in parts:
                geom = m.geom(f'{family}_{part}')
                self.assertEqual(geom.bodyid[0], m.body('link7').id)
                self.assertFalse(geom.contype[0] or geom.conaffinity[0])
        camera = np.vstack([body_vertices(m, 'd435_'+part) for part in wrist_assembly.D435])
        box = m.geom('wrist_d435_envelope')
        self.assertTrue((abs(camera - box.pos) <= box.size).all())
        self.assertLess(np.linalg.norm(abs(box.pos[:2]) + box.size[:2]), .100)
        np.testing.assert_allclose(np.ptp(camera, axis=0)*1000., [25., 89.9143, 25.0547], atol=.001)

        plate = body_vertices(m, 'ad1100_plate')
        disk, tab = m.geom('ad1100_flange'), m.geom('ad1100_extension')
        inside = (np.linalg.norm(plate[:, :2], axis=1) <= disk.size[0]+1e-7) & (
            abs(plate[:, 2]-disk.pos[2]) <= disk.size[1]+1e-7)
        self.assertTrue((inside | (abs(plate-tab.pos) <= tab.size+1e-7).all(axis=1)).all())
        np.testing.assert_allclose([plate[:, 2].min(), plate[:, 2].max()], [0., .003], atol=1e-7)
        # Check both independent meshes at the mating surface, including
        # the D435 tapped bore vs the larger clearance hole in the plate.
        rear = camera[abs(camera[:, 2]-.003) < .00001]
        for y in (-.0225, .0225):
            for mesh, radius in [(rear, .00125), (plate, .00160)]:
                delta = mesh[:, :2] - [.0675, y]
                hole = delta[abs(np.linalg.norm(delta, axis=1)-radius) < .000002]
                self.assertGreater(len(hole), 16)
                np.testing.assert_allclose(np.ptp(hole, axis=0), 2*radius, atol=1e-5)

    def test_g2_spacer_preserves_tcp_and_hand_eye_on_motion(self):
        m, d = self.model, home(self.model)
        tool = json.loads(bench_scene.MICHELSON.read_text())['simulation_tool']
        eye = np.asarray(tool['T_tcp_from_camera'])
        for q in (0., .7):
            d.joint('joint7').qpos[0] += q
            mj.mj_forward(m, d)
            flange, hand = d.body('link7'), d.body('xarm_gripper_base_link')
            camera, tcp = d.camera('wrist_rgbd'), d.site('pinch_center')
            axes = flange.xmat.reshape(3, 3).T
            np.testing.assert_allclose(axes @ (hand.xpos-flange.xpos), [0, 0, .003], atol=1e-9)
            np.testing.assert_allclose(axes @ (tcp.xpos-flange.xpos), [0, 0, .172], atol=1e-9)
            np.testing.assert_allclose(d.site('link_tcp').xpos, tcp.xpos, atol=1e-9)
            np.testing.assert_allclose(axes @ (camera.xpos-tcp.xpos), eye[:3, 3], atol=1e-9)
            np.testing.assert_allclose(axes @ camera.xmat.reshape(3, 3) @ np.diag([1, -1, -1]),
                                       eye[:3, :3], atol=1e-9)
            np.testing.assert_allclose(wrist_camera.hand_from_camera(m)[:3, 3],
                                       axes @ (camera.xpos-hand.xpos), atol=1e-9)
            self.assertAlmostEqual(wrist_assembly.survey(d)['nominal_to_candidate_mm'], 3.04, places=3)

    def test_wrist_clearance_rejected_before_post_contact(self):
        m, guard = self.model, lab.GantryGuard(self.model)
        for name in ('ad1100_flange', 'ad1100_extension', 'wrist_d435_envelope'):
            self.assertIn(m.geom(name).id, guard.moving)
        post = m.geom('gantry_right_post').id
        camera = m.geom('wrist_d435_envelope').id
        for offset, hit in ((.18, False), (.28, True)):
            data = home(m)
            for joint in ('joint2', 'joint4'):
                data.joint(joint).qpos[0] += offset
            mj.mj_forward(m, data)
            message = guard.violation(data)
            self.assertIn('gantry_right_post', message)
            if not hit:
                self.assertIn('wrist_d435_envelope', message)
                self.assertEqual(data.ncon, 0)
            self.assertEqual(any(set(c.geom) == {post, camera} for c in data.contact), hit)

    def test_planner_boxes_enclose_physical_collision_shapes_in_base(self):
        data = home(self.model)
        base = data.body('link_base')
        for fixture in (*bench.FIXTURES, bench.BASE_PLATE):
            with self.subTest(fixture=fixture.name):
                geom = self.model.geom(fixture.name)
                self.assertTrue(geom.contype[0] and geom.conaffinity[0])
                axes = base.xmat.reshape(3, 3).T
                center = axes @ (data.geom(geom.id).xpos - base.xpos) * 1000
                extent = abs(axes @ data.geom(geom.id).xmat.reshape(3, 3)) @ self.model.geom_aabb[geom.id, 3:] * 1000
                np.testing.assert_allclose(center - extent, fixture.lo_mm, atol=1.e-5)
                np.testing.assert_allclose(center + extent, fixture.hi_mm, atol=1.e-5)

    def test_photo_uses_repository_reliefs_and_matching_proxy_codes(self):
        sources = json.loads((fixed_carrier.ASSETS / 'sources.json').read_text())
        for key, part in sources['parts'].items():
            path = fixed_carrier.ASSETS / f'ID{key}.npz'
            self.assertEqual(sha256(path.read_bytes()).hexdigest(), part['mesh_sha256'])
        data = home(self.model)
        for marker in bench_scene.PHOTO:
            check_relief(self, self.model, data, marker, .050 if marker == 3 else .060)
        self.assertTrue(self.model.geom('screen_card').contype[0])

    def test_photo_is_not_six_target_data_and_settles_on_table(self):
        m, data = self.model, home(self.model)
        self.assertEqual(mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, 'ID01'), -1)
        for i, (x, y, _) in bench_scene.PHOTO.items():
            np.testing.assert_allclose(lab.base_xyz_mm(data.site(f'ID{i:02d}_top_marker').xpos)[:2],
                                       [x, y], atol=1e-6)
        mj.mj_step(m, data, nstep=200)
        self.assertIsNone(lab.GantryGuard(m).violation(data))
        self.assertGreater(data.ncon, 0)
        self.assertTrue(all(m.geom('workbench').id in c.geom for c in data.contact))

    def test_carrier_margin_then_contact_on_real_post(self):
        m, data = self.model, home(self.model)
        post = m.geom('gantry_right_post')
        guard = lab.GantryGuard(m)
        for offset, hit in ((.066, False), (0., True)):
            data.joint('ID04_free').qpos[:3] = post.pos + [offset, 0., 0.]
            mj.mj_forward(m, data)
            self.assertIn('gantry_right_post', guard.violation(data))
            self.assertEqual(any(post.id in c.geom for c in data.contact), hit)


class PlanningTests(unittest.TestCase):
    def test_checked_six_component_scene(self):
        model = bench_scene.make_scene('mzi')
        data = home(model)
        self.assertIsNone(lab.GantryGuard(model).violation(data))
        self.assertIn(model.geom('wrist_d435_envelope').id, lab.GantryGuard(model).moving)
        for marker in (1, 2, 4, 5, 21, 22):
            check_relief(self, model, data, marker, .060)
            self.assertAlmostEqual(data.site(f'ID{marker:02d}_support_bottom').xpos[2], .800)
        for a, b in bench_scene.MZI_LEGS:
            self.assertFalse(model.geom(f'layout_{a}_{b}').contype[0])

    def test_blocked_transit_routes_inward_and_blocked_pick_is_rejected(self):
        start, end = [.09, .35, 1.05], [-.163, .503, .97]
        via = lab.post_waypoint(start, end)
        np.testing.assert_allclose(via, [-.163, .35, 1.05])
        self.assertIsNone(lab.post_waypoint(start, via))
        self.assertIsNone(lab.post_waypoint(via, end))
        with self.assertRaisesRegex(ValueError, 'gantry_right_post'):
            lab.post_waypoint(start, [0., .55, .97])

    def test_cartesian_guard_stops_on_unsafe_payload_proximity(self):
        model = line.make_scene(seed=7)
        self.assertAlmostEqual(world_vertices(model, 'skin')[:, 2].max(), line.TABLE_Z)
        self.assertAlmostEqual(world_vertices(model, 'feet')[:, 2].min(), model.geom('floor').pos[2])
        data = home(model)
        controller = CartesianController(model, data)
        self.assertTrue(any('via gantry' in phase.label for phase in controller.phases))
        data.joint('mirror_free').qpos[:3] = [0., .575, 1.05]
        mj.mj_forward(model, data)
        controller(model, data)
        self.assertIn('gantry_right_post', controller.failed)
        self.assertTrue(controller.unsafe_contacts)

    def test_design_only_michelson_rays_and_legacy_target(self):
        config, targets = load_layout(bench_scene.MICHELSON)
        self.assertTrue(config['design_only'])
        model = make_scene(config, targets)
        data = home(model)
        self.assertIn(model.geom('wrist_d435_envelope').id, lab.GantryGuard(model).moving)
        # Evaluate the design, never substitute design coordinates during a run.
        for name, pose in targets.items():
            if name not in config['fixed_components']:
                q = data.joint(name + '_free').qpos
                q[:3] = pose[:3, 3]
                q[3:] = Rotation.from_matrix(pose[:3, :3]).as_quat()[[3, 0, 1, 2]]
        mj.mj_forward(model, data)
        report, _ = from_state(model, data, n=128, config=config)
        self.assertTrue(report['valid'], report)
        self.assertEqual(len(report['paths']), 2)
        for path in report['paths']:
            np.testing.assert_allclose(path['offset_m'], [0., 0.], atol=1.e-7)
        targets['mirror'][:2, 3] = [0., .55]
        with self.assertRaisesRegex(ValueError, 'mirror'):
            make_scene(config, targets)
        with self.assertRaisesRegex(ValueError, 'gantry_right_post'):
            lab.check_beam_paths([{'points_m': [[-.1, .575, .93], [.1, .575, .93]]}])
