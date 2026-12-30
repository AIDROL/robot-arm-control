import unittest
from unittest.mock import patch
import cv2
import numpy as np
from simulation.mujoco.vision_overlay import annotate
from simulation.mujoco.global_camera import DICTIONARY


class VisionOverlayTests(unittest.TestCase):
    def fixture(self):
        rgb=np.full((480,640,3),255,np.uint8)
        rgb[140:260,240:360]=cv2.aruco.generateImageMarker(DICTIONARY,2,120)[:,:,None]
        return rgb,np.array([[600.,0,319.5],[0,600.,239.5],[0,0,1.]])

    def test_detection_is_image_derived_and_input_is_unchanged(self):
        rgb,K=self.fixture();before=rgb.copy()
        overlay,records=annotate(rgb,K,'test')
        self.assertEqual([r['id'] for r in records],[2])
        self.assertEqual(np.array(records[0]['corners_px']).shape,(4,2))
        self.assertTrue(records[0]['pose_valid'])
        self.assertLess(records[0]['reprojection_error_px'],1.)
        np.testing.assert_array_equal(rgb,before)
        self.assertEqual(overlay.shape,(360,640,3))

    def test_missing_marker_never_gets_a_box(self):
        _,records=annotate(np.full((480,640,3),255,np.uint8),np.eye(3),'test')
        self.assertEqual(records,[])

    def test_distorted_edge_marker_and_preview_axes(self):
        # Isolate projection from detector noise at the upper-left edge.
        rgb = np.full((759, 1006, 3), 255, np.uint8)
        K = np.array([[979.332, 0., 517.015], [0., 979.116, 379.272], [0., 0., 1.]])
        D = np.array([-.393975467, .185806317, .000053775, .001760321, -.054249685])
        h = .012
        square = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])
        t = np.array([-.49, -.34, .85])
        points = cv2.projectPoints(square, np.array([3., .08, .5]), t, K, D)[0].reshape(4, 2)
        with patch.object(cv2.aruco, 'ArucoDetector') as detector, \
             patch.object(cv2, 'drawFrameAxes', wraps=cv2.drawFrameAxes) as draw:
            detector.return_value.detectMarkers.return_value = ([points], np.array([[2]]), [])
            _, records = annotate(rgb, K, 'global_a', size=(640, 483), distortion=D)
        np.testing.assert_allclose(records[0]['tvec_m'], t, atol=1.e-7)
        np.testing.assert_allclose(records[0]['corners_px'], points)
        self.assertLess(records[0]['reprojection_error_px'], 1.e-5)
        _, preview_K, preview_D, rv, tv, *_ = draw.call_args.args
        preview = cv2.projectPoints(square, rv, tv, preview_K, preview_D)[0].reshape(4, 2)
        np.testing.assert_allclose(preview, (points + .5) * [640/1006, 483/759] - .5, atol=1.e-5)

    def test_depth_reuses_rgb_corner_coordinates(self):
        rgb,K=self.fixture();_,records=annotate(rgb,K,'rgb')
        depth=np.zeros_like(rgb)
        overlay,reused=annotate(rgb,K,'depth',detections=records,background=depth)
        self.assertIs(reused,records)
        x,y=np.rint((np.array(records[0]['corners_px'][0]) + .5)*[1.,.75] - .5).astype(int)
        self.assertTrue(overlay[y-3:y+4,x-3:x+4].any())
        self.assertFalse(depth.any())


if __name__=='__main__':unittest.main()
