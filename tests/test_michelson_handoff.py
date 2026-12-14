import json
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hardware.id1_pick_place.bench_handoff import check_scene, verified_routes, write_json


class HandoffTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.problem_path = self.root / "problem.json"
        self.problem = {
            "assembly_order": [3],
            "markers": {"3": {"simulation_body": "pinhole"}},
            "workflow": {"scene_match_xy_mm": 4., "scene_match_yaw_deg": 3.},
        }
        self.initial = {"3": {"marker_id": 3, "xy_mm": [400., -100.], "base_z_mm": 199., "yaw_deg": 179.}}
        write_json(self.problem_path, self.problem)
        write_json(self.root / "input-problem.json", self.problem)
        write_json(self.root / "input-overhead.json", self.initial)
        pose = [[1., 0., 0., .4], [0., -1., 0., -.1], [0., 0., -1., .4], [0., 0., 0., 1.]]
        self.route = {"observation_tcp_m": pose, "lift_tcp_m": pose, "transfer_tcp_m": pose,
                      "transfer_turn_rad": 0.}
        self.result = {
            "engine": "Isaac Sim 5.1 / PhysX", "stage": "assembly", "success": True,
            "scene_gate_passed": True, "unsafe_contacts": [],
            "placements": [{"id": "pinhole", "success": True, "route": self.route}],
            "bench_capture": {"assembly_order": ["pinhole"], "marker_ids": {"pinhole": 3},
                              "observations": {"3": {"xy_mm": [400., -100.], "tag_z_mm": 199., "yaw_deg": 179.}}},
        }

    def test_handoff_requires_current_input_and_completed_collision_free_assembly(self):
        result_path = self.root / "result.json"
        write_json(result_path, self.result)
        self.assertEqual(verified_routes(self.root, self.problem_path), (self.initial, {3: self.route}))
        for key, value in (("unsafe_contacts", ["contact"]), ("success", False), ("placements", [])):
            with self.subTest(key=key):
                write_json(result_path, {**self.result, key: value})
                with self.assertRaises(ValueError):
                    verified_routes(self.root, self.problem_path)
        write_json(result_path, self.result)
        captured = self.root / "overhead.json"
        captured.write_text(json.dumps({"wrong": True}))
        with self.assertRaisesRegex(ValueError, "初扫不一致"):
            verified_routes(self.root, self.problem_path, captured)

    def test_scene_checks_fixed_screen_and_spare_without_dispatching_them(self):
        self.problem.update(fixed_screen={"marker_id": 2}, spare_marker={"marker_id": 5})
        for marker in (2, 5):
            self.initial[str(marker)] = dict(self.initial["3"], marker_id=marker)
        current = {int(key): dict(value) for key, value in self.initial.items()}
        self.assertEqual(set(check_scene(self.problem, self.initial, current)), {2, 3, 5})
        for marker in (2, 5):
            with self.assertRaisesRegex(ValueError, f"ID {marker:02d}"):
                check_scene(self.problem, self.initial, {**current, marker: dict(current[marker], xy_mm=[420., -100.])})
        self.assertEqual(self.problem["assembly_order"], [3])

    def test_scene_change_is_checked_with_wrapped_angles(self):
        observation = {**self.initial["3"], "xy_mm": [401., -100.], "yaw_deg": -179.}
        self.assertEqual(check_scene(self.problem, self.initial, {3: observation}),
                         {3: {"xy_mm": 1., "yaw_deg": 2.}})
        observation["xy_mm"] = [405., -100.]
        with self.assertRaisesRegex(ValueError, "ID 03"):
            check_scene(self.problem, self.initial, {3: observation})

    def test_failed_simulation_never_dispatches_hardware_motion(self):
        runner = Path(__file__).resolve().parents[1] / "run-michelson"
        (self.root / "layout.json").write_text("{}")
        self.problem.update(simulation_layout="layout.json")
        self.problem["workflow"]["speed_scale"] = 1.0
        write_json(self.problem_path, self.problem)
        args = SimpleNamespace(execute=True, output=self.root / "out", problem=self.problem_path, offline=None)
        calls = []

        def run_command(command, **options):
            calls.append(command)
            if command[1] != "locate":
                raise subprocess.CalledProcessError(1, command)

        with patch("sys.stdin.isatty", return_value=True), patch("subprocess.run", side_effect=run_command):
            with self.assertRaisesRegex(ValueError, "Isaac 摆放中止"):
                runpy.run_path(str(runner))["run"](args)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][1], "locate")
        self.assertEqual(Path(calls[1][1]).name, "run_isaac_michelson.sh")
