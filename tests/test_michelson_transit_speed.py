"""Task export only, without a scene, controller, or camera."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.plan_michelson_hardware import write_tasks


class TransitSpeedTest(unittest.TestCase):
    def test_only_long_moves_are_faster(self):
        site = dict(camera_crosscheck_verified=True, registration_status='confirmed',
                    overhead={'base_mounting_height_mm': 8.},
                    markers={'21': dict(height_above_table_mm=200., grasp_yaw_adjustment_deg=0.,
                                       grasp=dict(open_mm=75, close_mm=50, marker_to_pinch_mm=[0., 0., -40.]))})
        report = {'components': {'mirror': {'marker_id': 21, 'target': {'x_mm': 350., 'y_mm': 120., 'yaw_deg': 0.}}}}
        with TemporaryDirectory() as tmp:
            def export(key, **options):
                folder = Path(tmp) / key
                write_tasks(folder, report, site, smooth=True, **options)
                return json.loads((folder/'task-id21.json').read_text())

            base = export('base')
            fast = export('fast', speed_scale=2., transit_only=True)
            expected = dict(base, motion_speed_limit_mm_s=40.,
                            profile=dict(base['profile'], observation_mm_s=40., transfer_mm_s=40., lift_mm_s=20.,
                                         retreat_mm_s=40., grasp_clearance_mm_s=20.,
                                         split_long_moves=True))
            self.assertEqual(fast, expected)
            original = export('all', speed_scale=2.)
            self.assertEqual(original['profile']['trial_mm_s'], 10.)
            self.assertEqual(original['clearance_transit_mm_s'], 40.)
