"""Offline C02/M02 profile checks without local calibration or device access."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from hardware.id1_pick_place import bench_profiles
from scripts.build_bench_profiles import enable_screen
from scripts.plan_michelson_hardware import plan, write_tasks


class ScreenProfileTest(unittest.TestCase):
    def setUp(self):
        roles = {1: 'laser', 4: 'splitter', 21: 'reference_mirror', 22: 'adjustable_mirror'}
        self.problem = dict(
            schema_version='michelson-problem-v1', marker_dictionary='DICT_4X4_50',
            registration_status='confirmed', camera_crosscheck_verified=True,
            splitter_optical_xy_mm=[0., 0.], layout_yaw_in_base_deg=0.,
            overhead=dict(base_mounting_height_mm=8.), assembly_order=list(roles),
            markers={str(i): dict(role=role) for i, role in roles.items()},
            fixed_screen=dict(marker_id=2, xy_mm=[100., 200.], yaw_deg=90., base_z_mm=200.),
            spare_marker=dict(marker_id=5))
        self.geometry = dict(height_above_table_m=.208, marker_size_mm=60.,
                             marker_in_body_m=[0., 0., .05], marker_yaw_in_body_deg=90.,
                             marker_to_pinch_m=[0., 0., -.01425], grasp_yaw_adjustment_deg=0.,
                             open_mm=75, close_mm=50)
        self.layout = dict(components=[dict(id='screen', role='detector')], marker_ids={'screen': 2},
                           part_geometry={'screen': self.geometry}, fixed_components=['screen'],
                           description='fixed screen', fixed_screen_position_source='test')
        targets = {role: (np.zeros(3), np.zeros(3), 0.) for role in [*roles.values(), 'detector']}
        mock = patch('scripts.plan_michelson_hardware.simulation_targets', return_value=(targets, 45.))
        mock.start()
        self.addCleanup(mock.stop)

    def test_fifth_target_uses_the_saved_datum_and_upper_edge_normal(self):
        self.assertNotIn('marker_id', plan(site=self.problem)['components']['detector'])
        enable_screen(self.problem, self.layout)
        self.assertNotIn('fixed_screen', self.problem)
        self.assertEqual(self.layout['fixed_components'], [])
        self.assertFalse(self.problem['markers']['2']['loaded_grasp_verified'])
        self.assertEqual(self.geometry['marker_to_pinch_m'], [0., 0., -.040])
        report = plan(site=self.problem)
        row = report['components']['detector']
        self.assertEqual(row['marker_id'], 2)
        self.assertEqual(row['target'], dict(x_mm=100., y_mm=200., yaw_deg=90.))
        np.testing.assert_allclose(row['optical_center_base_xy_mm'], [100., 204.])
        self.problem['workflow'] = dict(entry_limits_mm_s=dict(vertical=40./3., empty=80./3.))
        for rate, empty in ((2., 80./3.), (1., 20.)):
            with self.subTest(rate=rate), TemporaryDirectory() as tmp:
                out = Path(tmp)/'batch'
                write_tasks(out, report, self.problem, [2], rate, smooth=True, transit_only=True)
                task = json.loads((out/'task-id02.json').read_text())
                self.assertEqual(task['overhead']['marker_plane_z_mm'], 200.)
                self.assertEqual(task['part_grasp']['marker_to_pinch_mm'], [0., 0., -40.])
                self.assertEqual(task['profile']['grasp_entry_mm_s'], 40./3.)
                self.assertEqual(task['profile']['lift_entry_mm_s'], 40./3.)
                self.assertEqual(task['profile']['empty_entry_mm_s'], empty)
                self.assertEqual(task['profile']['transfer_mm_s'], 20. * rate)

    def test_bench_profile_does_not_split_straight_moves(self):
        enable_screen(self.problem, self.layout)
        self.problem['workflow'] = dict(split_long_moves=False)
        report = plan(site=self.problem)
        with TemporaryDirectory() as tmp:
            out = Path(tmp)/'batch'
            write_tasks(out, report, self.problem, [2], 2., smooth=True, transit_only=True)
            task = json.loads((out/'task-id02.json').read_text())
            profile = task['profile']
            self.assertFalse(profile['split_long_moves'])
            self.assertTrue(task['combine_transfer_motion'])
            self.assertEqual((profile['lift_mm_s'], profile['transfer_mm_s']), (20., 40.))
            self.assertEqual(task['part_grasp']['marker_to_pinch_mm'], [0., 0., -40.])

    def test_incompatible_geometry_cannot_be_used_for_screen(self):
        self.geometry['marker_to_pinch_m'][2] = -.04
        with self.assertRaisesRegex(ValueError, 'ID02 geometry'):
            enable_screen(self.problem, self.layout)

    def test_exports_match_legacy_and_movable_manifests(self):
        for fixed in (True, False):
            if not fixed:
                enable_screen(self.problem, self.layout)
            with self.subTest(fixed=fixed), TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                folder = root/'C02'
                folder.mkdir()
                path = folder/'problem.json'
                path.write_text(json.dumps(self.problem))
                for filename in ('report.json', 'layout.json', 'reference.json'):
                    (folder/filename).write_text('{}')
                names = {f'task-id{i:02d}.json' for i in self.problem['assembly_order']}
                for kind in ('batch', 'locate'):
                    (folder/kind).mkdir()
                    for name in names:
                        (folder/kind/name).write_text(kind)
                manifest = {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in folder.rglob('*.json')}
                (folder/'manifest.json').write_text(json.dumps(manifest))
                with patch.object(bench_profiles, 'PROFILES', root):
                    bench_profiles.export(path, ['--write-tasks', str(root/'jobs'), '--speed-scale', '1.0'])
                self.assertEqual({p.name for p in (root/'jobs').iterdir()}, names)
                if not fixed:
                    (folder/'batch/task-id02.json').write_text('changed')
                    with self.assertRaisesRegex(ValueError, 'task-id02'):
                        bench_profiles.verify(folder)
                    del manifest['batch/task-id02.json']
                    (folder/'manifest.json').write_text(json.dumps(manifest))
                    with self.assertRaisesRegex(ValueError, '清单'):
                        bench_profiles.verify(folder)
