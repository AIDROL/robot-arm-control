import json
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from simulation.mujoco.michelson_experiment import load_layout,make_scene,latch_base
from simulation.michelson_assembly_optics import trace,from_state,PhaseGradientSearch
from simulation.mujoco.scene_recording import StateRecorder,draw_paths
from simulation.mujoco.task_space_control import phases_for_scene
from simulation.isaac.isaac_michelson_control import bench_grasp
from scripts.plan_michelson_hardware import isaac_capture_config, plan, write_tasks


class FullMichelsonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config,cls.targets=load_layout();cls.model=make_scene(cls.config,cls.targets)

    def data(self):
        data=mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model,data,self.model.key('home').id)
        mujoco.mj_forward(self.model,data)
        return data

    def test_problem_drives_real_tasks_and_isaac_layout(self):
        problem_path = Path(__file__).resolve().parents[1] / 'configs/probe/michelson.json'
        problem = json.loads(problem_path.read_text())
        marker = problem['markers'].pop('22')
        marker['target'].update(x_mm=520., y_mm=10., yaw_deg=165.)
        marker['marker_size_mm'] = 24.
        marker['grasp']['close_mm'] = 48
        problem['markers']['19'] = marker
        problem['assembly_order'] = [19, 4, 21]
        report = plan(site=problem)
        with TemporaryDirectory() as temporary:
            tasks = Path(temporary) / 'tasks'
            write_tasks(tasks, report, problem, selected=problem['assembly_order'])
            job = json.loads((tasks / 'task-id19.json').read_text())
            self.assertEqual(job['target'], marker['target'])
            self.assertEqual(job['marker_size_mm'], 24.)
            self.assertEqual(job['part_grasp']['close_mm'], 48)
            self.assertEqual(job['source']['mode'], 'hik')

            config = isaac_capture_config(None, report, problem)
            self.assertEqual(config['bench_capture']['marker_ids']['mirror'], 19)
            self.assertEqual(config['bench_capture']['assembly_order'], ['mirror', 'pinhole', 'lens_2'])
            self.assertEqual(config['bench_capture']['observations']['19']['xy_mm'], marker['initial_pose']['xy_mm'])
            layout = Path(temporary) / 'configuration.json'
            layout.write_text(json.dumps(config))
            _, targets = load_layout(layout)
            mirror_target = targets['mirror']
            marker, _, _ = bench_grasp(mirror_target, config['bench_capture']['part_geometry']['mirror'])
            np.testing.assert_allclose(marker[:2], [-.01, .52], atol=1e-6)

            capture = Path(temporary) / 'overhead.json'
            capture.write_text(json.dumps({'19': {'marker_id': 19, 'xy_mm': [380., 56.], 'yaw_deg': 144., 'base_z_mm': 199.}}))
            updated = isaac_capture_config(capture, report, problem, selected=[19])
            self.assertEqual(updated['bench_capture']['observations']['19']['xy_mm'], [380., 56.])

    def test_isaac_bench_matches_label_height_tool_and_grasp(self):
        problem_path = Path(__file__).resolve().parents[1] / 'configs/probe/michelson.json'
        problem = json.loads(problem_path.read_text())
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / 'configuration.json'
            path.write_text(json.dumps(isaac_capture_config(None, plan(site=problem), problem)))
            config, targets = load_layout(path)
        model = make_scene(config, targets)
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key('home').id)
        mujoco.mj_kinematics(model, data)
        mujoco.mj_camlight(model, data)
        table = model.geom('workbench').pos[2] + model.geom('workbench').size[2]
        base = data.body('link_base')
        base_R = Rotation.from_quat(base.xquat[[1, 2, 3, 0]])
        self.assertAlmostEqual(base.xpos[2] - table, .008)
        tcp, camera = data.site('pinch_center'), data.camera('wrist_rgbd')
        tcp_R = tcp.xmat.reshape(3, 3)
        eye = np.asarray(config['bench_capture']['simulation_tool']['T_tcp_from_camera'])
        np.testing.assert_allclose(tcp_R.T @ (camera.xpos - tcp.xpos), eye[:3, 3], atol=1e-8)
        np.testing.assert_allclose(tcp_R.T @ camera.xmat.reshape(3, 3) @ np.diag([1, -1, -1]), eye[:3, :3], atol=1e-8)
        self.assertAlmostEqual(np.linalg.norm(data.body('link7').xpos - tcp.xpos), .172)
        for name, geometry in config['bench_capture']['part_geometry'].items():
            marker_id = config['bench_capture']['marker_ids'][name]
            measured = problem['markers'][str(marker_id)]['initial_pose']
            site = data.site(name + '_top_marker')
            np.testing.assert_allclose(base_R.inv().apply(site.xpos - base.xpos),
                                       [*(np.asarray(measured['xy_mm']) / 1000.), .199], atol=2e-6)
            self.assertAlmostEqual(data.site(name + '_support_bottom').xpos[2], table)
            body = data.body(name)
            pose = np.eye(4)
            pose[:3, :3], pose[:3, 3] = body.xmat.reshape(3, 3), body.xpos
            marker, grasp, _ = bench_grasp(pose, geometry)
            np.testing.assert_allclose(marker, site.xpos)
            np.testing.assert_allclose(grasp - marker, [0., 0., -.04])

    def test_captured_parts_outside_vertical_tcp_reach_are_reported_together(self):
        root = Path(__file__).resolve().parents[1]
        problem = json.loads((root / 'configs/probe/michelson.json').read_text())
        observations = json.loads((root / 'configs/examples/overhead.json').read_text())
        observations['22']['xy_mm'] = [391.090, -441.204]
        observations['4']['xy_mm'] = [536.286, -361.023]
        report = plan(site=problem)
        with TemporaryDirectory() as temporary:
            capture = Path(temporary) / 'overhead.json'
            capture.write_text(json.dumps(observations))
            with self.assertRaisesRegex(ValueError, r'PICKUP_OUTSIDE_VERTICAL_REACH.*ID 22.*ID 04'):
                isaac_capture_config(capture, report, problem)

    def test_splitter_marker_aligned_with_carrier_and_keeps_optical_heading(self):
        problem_path = Path(__file__).resolve().parents[1] / 'configs/probe/michelson.json'
        problem = json.loads(problem_path.read_text())
        config = isaac_capture_config(None, plan(site=problem), problem)
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / 'configuration.json'
            path.write_text(json.dumps(config))
            config, targets = load_layout(path)
        model = make_scene(config, targets)
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        self.assertEqual(config['bench_capture']['marker_ids']['pinhole'], 4)
        body_rotation = data.body('pinhole').xmat.reshape(3, 3)
        marker_rotation = data.site('pinhole_top_marker').xmat.reshape(3, 3)
        tile_rotation = data.geom('pinhole_top_aruco_white').xmat.reshape(3, 3)
        np.testing.assert_allclose(abs(body_rotation.T @ tile_rotation), np.eye(3), atol=1e-8)
        base_rotation = data.body('link_base').xmat.reshape(3, 3)
        base_marker_x = base_rotation.T @ marker_rotation[:, 0]
        self.assertAlmostEqual(np.rad2deg(np.arctan2(base_marker_x[1], base_marker_x[0])),
                               problem['markers']['4']['initial_pose']['yaw_deg'])
        normal = data.site('pinhole_optical_axis').xmat.reshape(3, 3)[:, 2]
        optical_line_in_marker = marker_rotation.T @ np.cross([0., 0., 1.], normal)
        self.assertAlmostEqual(np.rad2deg(np.arctan2(optical_line_in_marker[1], optical_line_in_marker[0])) % 180., 45.)
        marker_in_body = body_rotation.T @ marker_rotation
        target_marker_x = (base_rotation.T @ targets['pinhole'][:3, :3] @ marker_in_body)[:, 0]
        self.assertAlmostEqual(np.rad2deg(np.arctan2(target_marker_x[1], target_marker_x[0])), 90.)

    def design_data(self):
        data=self.data()
        # A unit-test fixture, not a runtime assembly shortcut.
        for name,T in self.targets.items():
            data.joint(name+'_free').qpos[:3]=T[:3,3]
            data.joint(name+'_free').qpos[3:]=Rotation.from_matrix(T[:3,:3]).as_quat()[[3,0,1,2]]
        mujoco.mj_forward(self.model,data)
        return data

    def test_nonrow_target_controls_transfer_and_orientation(self):
        data=self.data();name='pinhole';observed=np.eye(4);observed[:3,3]=data.body(name).xpos
        phases=phases_for_scene(self.model,data,tuple(self.targets[n][0,3] for n in self.targets),
            object_poses={name:observed},target_poses={name:self.targets[name]},components=tuple((n,None) for n in self.targets))
        lower=next(p for p in phases if p.label==name+': lower')
        np.testing.assert_allclose(lower.position[:2],self.targets[name][:2,3])
        expected=Rotation.from_euler('z',-3*np.pi/4)*Rotation.from_matrix([[0,-1,0],[-1,0,0],[0,0,-1]])
        self.assertLess((lower.orientation*expected.inv()).magnitude(),1e-9)

    def test_pixel_phase_gradient_has_correct_feedback_direction(self):
        obs,_=from_state(self.model,self.design_data(),n=512,config=self.config)
        self.assertTrue(obs['valid'])
        error=obs['relative_tilt_from_pixels_rad']
        self.assertLess(error[0],0);self.assertLess(error[1],0)
        state,command=PhaseGradientSearch().decide(obs)
        self.assertEqual(state,'move');self.assertLess(command[0],0);self.assertGreater(command[1],0)

    def test_other_achieved_module_pose_changes_optics(self):
        data=self.design_data();before,_=from_state(self.model,data,n=128,config=self.config)
        T=self.targets['lens_2'];data.joint('lens_2_free').qpos[3:]=(Rotation.from_euler('z',.01)*Rotation.from_matrix(T[:3,:3])).as_quat()[[3,0,1,2]]
        mujoco.mj_forward(self.model,data);after,_=from_state(self.model,data,n=128,config=self.config)
        self.assertNotEqual(before.get('paths'),after.get('paths'))

    def test_latch_cannot_fix_an_airborne_module(self):
        data=self.data();data.joint('lens_1_free').qpos[2]+=.1;mujoco.mj_forward(self.model,data)
        before=data.qpos.copy()
        with self.assertRaisesRegex(RuntimeError,'SUPPORT'):latch_base(self.model,data,'lens_1')
        np.testing.assert_array_equal(data.qpos,before)

    def test_recording_refuses_hidden_time_reset(self):
        data=self.data();recorder=StateRecorder();recorder.capture(self.model,data,'start')
        data.time=1.;recorder.capture(self.model,data,'later');data.time=0.
        with self.assertRaisesRegex(RuntimeError,'time reset'):recorder.capture(self.model,data,'reset')

    def test_paths_can_be_appended_without_erasing_physical_scene(self):
        scene=mujoco.MjvScene(self.model,maxgeom=20)
        scene.ngeom=1
        paths=[{'points_m':[[0,0,0],[.1,0,0],[.1,.1,0]]}]
        draw_paths(scene,paths,clear=False)
        self.assertEqual(scene.ngeom,3)



class ReplayDetectorTests(unittest.TestCase):
    def test_full_layout_sensor_fields_are_mapped_and_raw_counts_preserved(self):
        import cv2
        from simulation.mujoco.scene_recording import publish_recorded_detector
        config,_=load_layout()
        with TemporaryDirectory() as temporary:
            root=Path(temporary);counts=np.zeros((32,32),np.uint16);counts[12:20,12:20]=1000
            cv2.imwrite(str(root/'phase-00-detector16.png'),counts)
            obs=publish_recorded_detector(root/'display',config,root,{'visibility':.98},200.)
            actual=cv2.imread(str(root/'display/detector16.png'),cv2.IMREAD_UNCHANGED)
            np.testing.assert_array_equal(actual,counts)
            self.assertEqual(obs['window_m'],config['detector_window_m'])
            self.assertEqual(obs['frame_id'],'michelson_detector_xz')

if __name__=='__main__':unittest.main()
