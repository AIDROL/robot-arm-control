"""ROE optical-node inversion and compiled MBS1455 mounting checks."""
from copy import deepcopy
import json
import unittest

import mujoco as mj
import numpy as np

from hardware.id1_pick_place.arm import mzi_optics as optics
from simulation.mujoco import bench_scene as scene
from simulation.mujoco.mzi_alignment import alignment


class OpticalPlanTests(unittest.TestCase):
    def setUp(self):
        self.problem = json.loads(scene.MZI.read_text())
        self.protocol = optics.load_protocol()
        self.parts = self.protocol['parts']

    def test_inverse_and_path_closure_both_directions(self):
        for filename in ('mzi-left-screen.json', 'mzi.json'):
            for screen, length in [('near', 670), ('far', 820)]:
                original = json.loads(scene.MZI.with_name(filename).read_text())
                before = deepcopy(original)
                design, plan = optics.plan(original, self.protocol, screen=screen)
                self.assertEqual(original, before)
                self.assertFalse(plan['hardware_authorized'])
                self.assertEqual(design['markers']['2']['target'], design['screen_positions'][screen])
                for i, row in plan['poses'].items():
                    t = row['target']
                    forward = [t['x_mm'], t['y_mm'], 0.] + optics.offset(self.parts[i], t['yaw_deg'])
                    np.testing.assert_allclose(forward, row['optical_center_mm'], atol=1e-6)
                    self.assertEqual(forward[2], 135.)
                    self.assertTrue(163 <= row['radius_mm'] <= 533)
                self.assertTrue(plan['trace']['valid'])
                self.assertLess(plan['trace']['screen_separation_mm'], 1e-8)
                for arm in ('transmitted_first', 'reflected_first'):
                    r = plan['trace'][arm]
                    self.assertAlmostEqual(r['length_mm'], length)
                    self.assertGreater(min(h['aperture_margin_mm'] for h in r['hits']), 8.)

    def test_3d_and_planar_misalignment_are_distinct(self):
        _, p = optics.plan(self.problem)
        r = p['original_tags_with_corrected_mounts']['transmitted_first']
        self.assertEqual((r['reason'], r['failed_id']), ('aperture', 4))
        self.assertAlmostEqual(r['hits'][0]['miss_mm'], 17.748888)
        for arm in ('transmitted_first', 'reflected_first'):
            r = p['height_only_correction'][arm]
            self.assertEqual(r['reason'], 'aperture')
            self.assertAlmostEqual(r['hits'][-1]['miss_mm'], 12.)
        np.testing.assert_allclose(optics.offset(self.parts[21], -135), [-np.sqrt(72)]*2 + [135])
        self.assertAlmostEqual(p['poses'][4]['support_delta_mm'], 20.47)
        self.assertAlmostEqual(p['poses'][2]['support_delta_mm'], -8.31588)
        self.assertEqual(p['poses'][1]['local_offset_mm'], [0, 4, 135])
        self.assertEqual(p['poses'][2]['local_offset_mm'], [0, 37, 135])
        self.assertAlmostEqual(p['poses'][22]['target']['y_mm'], -370 - np.sqrt(72))

    def test_bad_yaw_is_not_repaired_by_drawing_a_line(self):
        for marker, delta in [('21', 1.), ('4', 45.), ('2', 180.)]:
            d = deepcopy(self.problem)
            d['markers'][marker]['target']['yaw_deg'] += delta
            if marker == '2':
                d['screen_positions']['near']['yaw_deg'] += delta
            with self.assertRaisesRegex(optics.LayoutBlocked, 'principal rays'):
                optics.plan(d)

    def test_protocol_guards_and_usb_envelope(self):
        with self.assertRaisesRegex(optics.LayoutBlocked, 'annulus'):
            optics.plan(self.problem, shift_mm=(0., 0.))
        with self.assertRaisesRegex(optics.LayoutBlocked, 'USB workspace'):
            optics.plan(self.problem, usb=True, shift_mm=(25., 110.))
        self.assertFalse(optics.plan(self.problem, usb=True)[1]['outside_usb_workspace'])
        with self.assertRaisesRegex(optics.LayoutBlocked, 'FZ-01'):
            optics.check_protocol(self.protocol, {4: [-245., 0., 0.]})
        with self.assertRaisesRegex(optics.LayoutBlocked, 'ROE clearance'):
            optics.check_protocol(self.protocol, {21: [20., -300., 45.], 4: [90., -300., 0.]})
        _, p = optics.plan(self.problem)
        poses = {i: list(v['target'].values()) for i, v in p['poses'].items()}
        centers = optics.centers_for(self.parts, poses)
        centers[1], centers[4] = [-300., 0., 135.], [-180., 0., 135.]
        centers[21], centers[22] = [-180., -300., 135.], [-280., -300., 135.]
        optics.check_protocol(self.protocol, poses, centers)
        centers[4] = [100., 0., 135.]
        with self.assertRaisesRegex(optics.LayoutBlocked, 'FZ-02'):
            optics.check_protocol(self.protocol, poses, centers)

    def test_actual_glass_diagonal_sites_and_opaque_obstacle(self):
        model = scene.make_scene('mzi')
        data = mj.MjData(model)
        mj.mj_resetDataKeyframe(model, data, model.key('home').id)
        mj.mj_forward(model, data)
        _, p = optics.plan(self.problem)
        for marker in ('ID04', 'ID05'):
            site = data.site(marker + '_optical_axis')
            self.assertAlmostEqual(site.xpos[2], .935)
            axis = site.xmat.reshape(3, 3)[:, 2]
            np.testing.assert_allclose(axis, [-2**-.5, 2**-.5, 0.], atol=1e-7)
            for part in ('06', '07'):
                name = f'{marker}_standard_splitter_{part}_glass'
                mesh = model.geom(name).dataid[0]
                start = model.mesh_vertadr[mesh]
                local = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
                geom = data.geom(name)
                vertices = local @ geom.xmat.reshape(3, 3).T + geom.xpos - site.xpos
                np.testing.assert_allclose(np.ptp(vertices, axis=0)[:2], [.02526]*2, atol=1e-5)
                dist = vertices @ axis
                self.assertLess(min(abs(dist.min()), abs(dist.max())), 1e-6)
                self.assertGreater(max(abs(dist.min()), abs(dist.max())), .017)
        saved = model.geom_group.copy()
        self.assertEqual(len(scene.verify_rays(model, data, p)), 6)
        data.geom('screen_card').xpos[:] = (data.site('ID04_optical_axis').xpos +
                                           data.site('ID21_optical_axis').xpos) / 2
        with self.assertRaisesRegex(ValueError, 'obstructed'):
            scene.verify_rays(model, data, p)
        np.testing.assert_array_equal(model.geom_group, saved)

        # A small yaw error passes geometric grasp tolerances but deflects
        # the output by double the angle. Retain 3D sites after release.
        half = np.deg2rad(-134.8) / 2.
        data.joint('ID21_free').qpos[3:] = [np.cos(half), 0., 0., np.sin(half)]
        mj.mj_forward(model, data)
        result = alignment(data, self.parts)
        self.assertFalse(result['before']['valid'])
        self.assertGreater(result['before']['screen_separation_mm'], 2.)
        self.assertAlmostEqual(result['before']['angular_separation_mrad'], np.deg2rad(.4)*1000)
        self.assertTrue(result['after']['valid'])
        self.assertAlmostEqual(result['ideal_tip_tilt_deg'][21]['yaw'], -.2, places=3)
