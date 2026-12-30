"""Offline xArm7 + G2 contact tests on one free, magnetically retained splitter."""
import unittest

import mujoco as mj
import numpy as np

from simulation.mujoco import bench_grasp_test as grasp, bench_scene, bench_workspace as workspace


class DynamicGraspTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = workspace.make_model(height_mm=217.8)

    def test_boundary_pick_and_place(self):
        model = self.model
        self.assertEqual(model.joint('ID04_free').type[0], mj.mjtJoint.mjJNT_FREE)
        home = model.key('home').qpos.copy()
        solver = model.opt.cone, model.opt.impratio
        for source, target in (((125., 0.), (150., 0.)), ((0., 645.), (0., 670.))):
            with self.subTest(source=source):
                trial = grasp.run_trial(model, source, target_xy_mm=target)
                self.assertTrue(trial['success'], trial['reason'])
                self.assertTrue(trial['dynamic'])
                self.assertIn('annulus', trial['protocol_error'])
                self.assertEqual(trial['magnet_n'], 20.)
                phases = trial['phases']
                self.assertGreater(phases['home']['support_n'], 20.)
                self.assertGreater(phases['test_lift']['gap_mm'], 35.)
                self.assertGreater(min(phases['transfer']['min_pad_n']), .5)
                self.assertEqual(phases['transfer']['support_n'], 0.)
                self.assertGreater(phases['place']['support_n'], .5)
                self.assertEqual(phases['release']['pad_n'], [0., 0.])
                self.assertLess(trial['xy_error_mm'], 2.)
                self.assertEqual(solver, (model.opt.cone, model.opt.impratio))
                np.testing.assert_array_equal(model.key('home').qpos, home)

    def test_open_gripper_does_not_pick_free_module(self):
        trial = grasp.run_trial(self.model, (163., 0.), close_mm=75.)
        self.assertTrue(trial['dynamic'])
        self.assertIsNone(trial['protocol_error'])
        self.assertFalse(trial['success'])
        self.assertEqual(trial['reason'], 'bilateral_grasp')
        self.assertNotIn('transfer', trial['phases'])
        self.assertGreater(trial['phases']['close']['support_n'], 20.)

    def test_blocked_path_never_runs_dynamics(self):
        trial = grasp.run_trial(self.model, (120., 0.))
        self.assertFalse(trial['success'])
        self.assertFalse(trial['dynamic'])
        self.assertIn('arm_base_plate', trial['reason'])
        with self.assertRaises(ValueError):
            grasp.run_trial(self.model, (200., 0.), magnet_n=-1.)


class FullBenchTests(unittest.TestCase):
    def test_protocol_and_settled_poses(self):
        model = bench_scene.make_scene('mzi')
        target = (-220., -220.)
        blocked = grasp.run_trial(model, (-220., -245.), target_xy_mm=target)
        self.assertFalse(blocked['dynamic'])
        self.assertEqual(blocked['stage'], 'protocol')
        self.assertIn('ID22', blocked['reason'])

        placed = grasp.run_trial(model, (-220., -195.), target_xy_mm=target)
        self.assertTrue(placed['success'], placed['reason'])
        self.assertIsNone(placed['protocol_error'])
        self.assertEqual(len(placed['settled_poses']), 6)
        data = mj.MjData(model)
        data.qpos[:] = placed['settled_qpos']
        mj.mj_forward(model, data)
        for name, pose in placed['settled_poses'].items():
            bottom = bench_scene.lab.base_xyz_mm(data.site(name + '_support_bottom').xpos)
            np.testing.assert_allclose(pose['bottom_base_xyz_mm'], bottom)

    def test_continuous_assembly_and_final_alignment(self):
        report = grasp.assemble()
        self.assertTrue(report['mechanical_success'])
        self.assertFalse(report['hardware_authorized'])
        self.assertEqual(len(report['trials']), 6)
        elapsed = 0.
        for row in report['trials']:
            self.assertTrue(row['success'])
            self.assertGreater(row['phases']['home']['time_s'], elapsed)
            elapsed = row['phases']['return_home']['time_s']
            self.assertGreaterEqual(row['phases']['transfer']['min_gap_mm'], grasp.MIN_LIFT_MM)
        diagnostic = report['optics']
        self.assertFalse(report['aligned_at_release'])
        self.assertGreater(diagnostic['before']['screen_separation_mm'], .1)
        self.assertTrue(diagnostic['after']['valid'])
        for stage in ('before', 'after'):
            self.assertEqual(len(diagnostic[stage]['mesh_rays']), 8)
