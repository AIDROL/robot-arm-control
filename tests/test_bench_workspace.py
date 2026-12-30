"""Test the offline workspace sampler against the compiled bench."""
from itertools import groupby
import unittest

import mujoco as mj
import numpy as np

from simulation.mujoco import bench_scene, bench_workspace as workspace, lab_workbench as lab


class WorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = workspace.make_model()

    def test_ordered_pick_lift_transfer_place(self):
        model = self.model
        source = (0., -360.)
        result = workspace.plan_cycle(model, source, yaw_deg=45.)
        self.assertTrue(result['success'], result['reason'])
        self.assertIsNone(workspace.protocol_error(model, result))
        self.assertAlmostEqual(result['height_mm'], 197.33)
        path = result['path']
        self.assertEqual([s for s, points in groupby(path, lambda item: item['stage'])],
                         ['home', 'approach', 'descend', 'close', 'test_lift',
                          'transfer', 'place', 'release', 'retreat', 'return_home'])
        np.testing.assert_allclose(path[0]['q_rad'], model.key('home').qpos[:7])
        np.testing.assert_allclose(path[-1]['q_rad'], path[0]['q_rad'])
        last = {p['stage']: p for p in path}
        self.assertLess(last['close']['opening_mm'], last['descend']['opening_mm'])
        self.assertEqual(last['release']['opening_mm'], last['descend']['opening_mm'])
        grip_z = 197.33 - 40. - 8.
        np.testing.assert_allclose(last['close']['tcp_base_mm'], [*source, grip_z], atol=.011)
        np.testing.assert_allclose(last['test_lift']['tcp_base_mm'], [*source, grip_z+40.], atol=.011)
        np.testing.assert_allclose(last['transfer']['tcp_base_mm'], [0., -335., grip_z+40.], atol=.011)
        np.testing.assert_allclose(last['place']['tcp_base_mm'], [0., -335., grip_z], atol=.011)
        data = mj.MjData(model)
        mj.mj_resetDataKeyframe(model, data, model.key('home').id)
        data.qpos[:7] = last['close']['q_rad']
        mj.mj_forward(model, data)
        orientation = data.site('pinch_center').xmat.reshape(3, 3)
        np.testing.assert_allclose(orientation[:, 2], [0., 0., -1.], atol=.0001)
        self.assertAlmostEqual(abs(orientation[:, 1] @ [2**-.5, 2**-.5, 0.]), 1., places=5)

    def test_sample_limits_not_nominal_annulus(self):
        for xy in [(125., 0.), (0., 650.)]:
            result = workspace._pair(self.model, xy, 0., 4)
            self.assertTrue(result['success'], result)
            self.assertEqual(result['pick']['xy_mm'], result['place']['target_xy_mm'])
            self.assertIn('CROB annulus', workspace.protocol_error(self.model, result['pick']))
        result = workspace.plan_cycle(self.model, (0., 800.))
        self.assertFalse(result['success'])
        self.assertIn('IK', result['reason'])
        self.assertFalse(result['path'])

    def test_table_leads_post_and_transfer_crossing(self):
        for src, dst, obstacle in [((0., -600.), None, '台面'),
                                   ((-350., 0.), None, 'arm_base_leads'),
                                   ((520., 0.), None, 'gantry_right'),
                                   ((0., -350.), (0., 350.), 'arm_base_plate')]:
            result = workspace.plan_cycle(self.model, src, target_xy_mm=dst)
            self.assertFalse(result['success'])
            self.assertEqual(result['stage'], 'footprint')
            self.assertIn(obstacle, result['reason'])

    def test_height_override_requires_matching_model(self):
        with self.assertRaisesRegex(ValueError, 'Recompile'):
            workspace.plan_cycle(self.model, (0., 300.), height_mm=217.8)
        with self.assertRaises(ValueError):
            workspace.plan_cycle(self.model, (np.nan, 300.))

    def test_failures_split_intervals(self):
        rows = [dict(success=ok, radius_mm=r, protocol_error='too near' if r < 163. else None) for ok, r in
                [(False, 100.), (True, 125.), (False, 150.), (True, 175.), (True, 200.)]]
        self.assertEqual(workspace._runs(rows), [[125., 125.], [175., 200.]])
        self.assertEqual(workspace._runs(rows, require_protocol=True), [[175., 200.]])
        with self.assertRaisesRegex(ValueError, 'six MZI carriers'):
            workspace.probe_mzi(model=self.model)

    def test_raised_splitter_and_other_carrier_footprint(self):
        model = bench_scene.make_scene('mzi')
        data = mj.MjData(model)
        mj.mj_resetDataKeyframe(model, data, model.key('home').id)
        mj.mj_forward(model, data)
        x, y, z = lab.base_xyz_mm(data.site('ID04_top_marker').xpos)
        self.assertAlmostEqual(z+8., 217.8)
        result = workspace._pair(model, (x, y), 0., 4)
        self.assertTrue(result['success'], result)
        self.assertAlmostEqual(result['pick']['height_mm'], z+8.)
        obstacle = lab.base_xyz_mm(data.site('ID01_top_marker').xpos)[:2]
        blocked = workspace.plan_cycle(model, (x, y), target_xy_mm=obstacle)
        self.assertEqual(blocked['stage'], 'footprint')
        self.assertIn('ID01', blocked['reason'])
        self.assertIn('ROE clearance', workspace.protocol_error(model, blocked))

    def test_mzi_changes_direction_for_roe_clearance(self):
        probes = workspace.probe_mzi()
        self.assertEqual(set(probes), {'ID01', 'ID02', 'ID04', 'ID05', 'ID21', 'ID22'})
        for pair in probes.values():
            self.assertTrue(pair['success'])
            pick, place = pair['pick'], pair['place']
            self.assertEqual(pick['target_xy_mm'], place['xy_mm'])
            self.assertEqual(pick['xy_mm'], place['target_xy_mm'])
            self.assertAlmostEqual(np.linalg.norm(np.subtract(pick['xy_mm'], pick['target_xy_mm'])), 25.)
        for name in ('ID05', 'ID21'):
            rejected = probes[name]['rejected_moves'][0]
            self.assertIn('ROE clearance', rejected['reason'])
            self.assertNotEqual(rejected['target_xy_mm'], probes[name]['pick']['target_xy_mm'])


if __name__ == '__main__':
    unittest.main()
