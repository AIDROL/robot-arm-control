"""Projection, distortion and detection checks for the simulated overhead sensor."""
import unittest
from unittest.mock import patch

import cv2
import mujoco as mj
import numpy as np

from simulation.mujoco import global_camera as vision, hik_camera as hik


def camera_scene():
    spec = mj.MjSpec()
    hik.add_camera(spec, [0., 0., 1.09], [1., 0., 0., 0., 1., 0.])
    spec.worldbody.add_camera(name='wrist_rgbd', fovy=42.5)
    model = spec.compile()
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    return model, data


class HikTests(unittest.TestCase):
    def test_native_pinhole_projection_and_principal_sign(self):
        model, data = camera_scene()
        self.assertEqual(vision.resolution(model), (4024, 3036))
        np.testing.assert_array_equal(model.cam_resolution[model.camera('global_a').id], [4024, 3036])
        K, pose = vision.calibration(model, data, 'global_a', 4024, 3036)
        np.testing.assert_array_equal(K, [[3917.327732, 0., 2069.558025],
                                          [0., 3916.462583, 1518.586659], [0., 0., 1.]])
        np.testing.assert_array_equal(vision.distortion(model, 'global_a'),
                                     [-.393975467, .185806317, .000053775, .001760321, -.054249685])
        np.testing.assert_allclose(pose[:3, 3], [0., 0., 1.09])
        camera = mj.MjvCamera()
        camera.type = mj.mjtCamera.mjCAMERA_FIXED
        camera.fixedcamid = model.camera('global_a').id
        scene = mj.MjvScene(model, maxgeom=10)
        mj.mjv_updateScene(model, data, mj.MjvOption(), None, camera, mj.mjtCatBit.mjCAT_ALL, scene)
        gl = scene.camera[0]
        fx = 4024 * gl.frustum_near / (2*gl.frustum_width)
        fy = 3036 * gl.frustum_near / (gl.frustum_top-gl.frustum_bottom)
        cx = 2011.5 - gl.frustum_center * fx / gl.frustum_near
        cy = gl.frustum_top * fy / gl.frustum_near - .5
        np.testing.assert_allclose([[fx, 0, cx], [0, fy, cy]], K[:2], atol=.001, rtol=0.)
        self.assertAlmostEqual(model.camera('global_a').fovy[0], 42.37213, places=4)
        np.testing.assert_allclose(hik.profile()['raw_fov_at_principal_axes_deg'], [60.189, 44.908], atol=.001)

    def test_wrist_and_historical_global_are_not_overridden(self):
        model, data = camera_scene()
        np.testing.assert_array_equal(vision.distortion(model, 'wrist_rgbd'), 0.)
        wrist, _ = vision.calibration(model, data, 'wrist_rgbd', 1280, 720)
        np.testing.assert_allclose(wrist[:2, 2], [639.5, 359.5])
        self.assertAlmostEqual(wrist[1, 1], 360 / np.tan(np.radians(42.5/2)))
        old = mj.MjModel.from_xml_string('<mujoco><worldbody><camera name="global_a"/></worldbody></mujoco>')
        self.assertEqual(vision.resolution(old), (3840, 2160))
        np.testing.assert_array_equal(vision.distortion(old, 'global_a'), 0.)

    def test_scaled_and_cropped_pixel_centres(self):
        quarter = hik.matrix(1006, 759)
        np.testing.assert_allclose(quarter[:2, :2], hik.K[:2, :2]/4)
        np.testing.assert_allclose(quarter[:2, 2], (hik.K[:2, 2]+.5)/4-.5)
        cropped = hik.matrix(2012, 1080)
        np.testing.assert_allclose(cropped[:2, :2], hik.K[:2, :2]/2)
        np.testing.assert_allclose(cropped[:2, 2], (hik.K[:2, 2]+.5)/2-.5-[0., 219.])

    def test_sensor_remap_including_corners_round_trips_without_black_border(self):
        for width, height in [(1006, 759), (640, 360)]:
            source, lookup = hik.sensor_map(width, height)
            self.assertTrue(np.all((lookup >= 0.) & (lookup <= [width-1, height-1])))
            pixels = np.array([[0, 0], [width-1, 0], [0, height-1], [width-1, height-1],
                               [width//2, height//2], [width//8, height//3]])
            sample = lookup[pixels[:, 1], pixels[:, 0]]
            rays = (np.linalg.inv(source) @ np.c_[sample, np.ones(len(sample))].T).T
            projected = cv2.projectPoints(rays, np.zeros(3), np.zeros(3),
                                          hik.matrix(width, height), hik.D)[0]
            np.testing.assert_allclose(projected.reshape(-1, 2), pixels, atol=.0002)

    def test_edge_marker_plane_and_reprojection_use_distortion(self):
        # Near the corner, a linear K inverse alone would miss by over 100 mm.
        _, pose = vision.calibration(*camera_scene(), 'global_a', 4024, 3036)
        center = np.array([-.489, .344, .200])
        corners = center + np.array([[-.03, .03, 0.], [.03, .03, 0.],
                                     [.03, -.03, 0.], [-.03, -.03, 0.]])
        camera_points = (corners - pose[:3, 3]) @ pose[:3, :3]
        pixels = cv2.projectPoints(camera_points, np.zeros(3), np.zeros(3), hik.K, hik.D)[0]
        with patch.object(cv2.aruco, 'ArucoDetector') as detector, \
             patch.object(cv2.aruco, 'drawDetectedMarkers'):
            detector.return_value.detectMarkers.return_value = ([pixels], np.array([[21]]), [])
            estimates, _, _ = vision.locate(np.zeros((480, 640, 3), np.uint8), hik.K, pose, 0.,
                                             hik.D, markers={21: (np.float64(.060), .200)})
        self.assertEqual(len(estimates), 1)
        self.assertIs(estimates[0]['valid'], True)  # JSON-serializable frame report
        self.assertLess(estimates[0]['reprojection_error_px'], .001)
        np.testing.assert_allclose(np.asarray(estimates[0]['T_world_marker'])[:3, 3], center, atol=1e-8)


if __name__ == '__main__':
    unittest.main()
