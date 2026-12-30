"""Isaac / PhysX Michelson migration and staged physical acceptance."""
import argparse
import hashlib
import json
import os
import signal
import subprocess
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--view", action="store_true", help="Independent smooth live renderer and continuous preview cameras")
parser.add_argument("--view-fps", type=float, default=60., help="Live viewport frame rate target")
parser.add_argument("--camera-fps", type=float, default=15., help="Live camera preview publication rate")
parser.add_argument("--preview-width", type=int, default=480, help="Live camera preview width")
parser.add_argument("--stage", choices=("settle", "grip", "pick", "assembly", "full", "fat-bench"))
layout_source = parser.add_mutually_exclusive_group()
layout_source.add_argument('--config', type=Path)
layout_source.add_argument('--problem', type=Path, help='Shared Michelson problem JSON')
parser.add_argument('--snapshot', type=Path, help='Use a grouped Hik overhead.json with --problem')
parser.add_argument('--part', type=int, action='append', help='Select an ID with --problem, repeat for multiple IDs')
parser.add_argument("--component", choices=("lens_1", "pinhole", "lens_2", "beam_splitter", "mirror"), default="lens_1")
parser.add_argument("--seconds", type=float, default=1.)
parser.add_argument("--dt", type=float, default=.002)
parser.add_argument("--resume", type=Path, help="Explicit development resume of a saved native five-component assembly")
parser.add_argument("--feedback-actions", type=int, default=60, help="Bounded development feedback probe; default retains the original 60-action limit")
args = parser.parse_args()
args.stage = args.stage or ('assembly' if args.problem is not None else 'full')
if (args.snapshot is not None or args.part) and args.problem is None:
    parser.error('--snapshot and --part require --problem')
if not 0 < args.dt <= 1 / 120:
    parser.error("--dt must be positive and no larger than 1/120 s")
if not 1 <= args.feedback_actions <= 60:
    parser.error("--feedback-actions must be between 1 and 60")
if args.view_fps <= 0 or args.camera_fps <= 0 or args.preview_width < 160:
    parser.error("--view-fps and --camera-fps must be positive")
from simulation.mujoco.fixed_mirror import ASSETS as FIXED_MIRROR_ASSETS, uses_fixed_fat

if args.problem is not None:
    with TemporaryDirectory(prefix='isaac-michelson-') as temporary:
        generated = Path(temporary) / 'configuration.json'
        sim_python = os.environ.get('ROBOT_ARM_SIM_PYTHON') or str(ROOT / '.venv/bin/python')
        command = [sim_python, '-m', 'scripts.plan_michelson_hardware', '--problem', str(args.problem.resolve()),
                   '--write-isaac-config', str(generated)]
        if args.snapshot is not None:
            command.extend(('--snapshot', str(args.snapshot.resolve())))
        for part in args.part or ():
            command.extend(('--part', str(part)))
        compiled = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        if compiled.returncode:
            errors = compiled.stderr.strip().splitlines()
            parser.error(errors[-1].removeprefix('plan_michelson_hardware.py: error: ')
                         if errors else 'Michelson scene compilation failed')
        configuration = generated.read_bytes()
else:
    configuration = (args.config or ROOT / 'configs/optical_setups/michelson_full.json').read_bytes()
requested_layout = json.loads(configuration)
bench_capture = requested_layout.get('bench_capture')
if bench_capture is not None and args.stage not in {'settle', 'assembly'}:
    parser.error('A bench capture supports --stage settle or --stage assembly')
fixed_fat = uses_fixed_fat(requested_layout)
standard_optics = fixed_fat and requested_layout.get('standard_optics_hardware')
fixed_alignment = fixed_fat and requested_layout.get('fixed_fat_alignment') is not None
if fixed_fat and (args.stage == 'fat-bench' or args.resume is not None):
    parser.error('The fixed FAT layout supports fresh assembly runs only')
args.output = args.output.resolve()
args.output.mkdir(parents=True, exist_ok=False)
sources = (("isaac_michelson.py", "isaac"), ("isaac_michelson_backend.py", "isaac"),
           ("cad_fat.py", "isaac"),
           ("fat_interface_audit.py", "isaac"),
           ("checkpoint_io.py", "isaac"),
           ("isaac_michelson_control.py", "isaac"), ("michelson_assembly_optics.py", ""),
           ("michelson_experiment.py", "mujoco"), ("fat_mechanics.py", "mujoco"),
           ("fat_cad_mechanics.py", "mujoco"),
           ("live_stream.py", "isaac"), ("isaac_michelson_live.py", "isaac"),
           ("display_rendering.py", "isaac"), ("optical_device_visuals.py", ""),
           ("fixed_mirror.py", "mujoco"))
if requested_layout.get('workbench_profile'):
    sources += (('lab_workbench.py', 'mujoco'), ('fixed_carrier.py', 'mujoco'),
                ('bench_geometry.py', '../hardware/id1_pick_place/arm'),
                ('bench_layout.py', '../hardware/id1_pick_place/arm'))
if fixed_alignment:
    sources += (("fixed_fat_feedback.py", "isaac"),)
if standard_optics:
    sources += (("standard_optics.py", "mujoco"),)
if (bench_capture or requested_layout).get('simulation_tool') is not None:
    sources += (('g2_gripper.py', 'mujoco'),)
(args.output / "source").mkdir()
for name, backend in sources:
    (args.output / "source" / name).write_bytes((ROOT / "simulation" / backend / name).read_bytes())
fat_assets = FIXED_MIRROR_ASSETS if fixed_fat else ROOT / "assets/fat"
asset_names = ("v4.json", "v4_meshes.npz") if fixed_fat else (
    "fat_mobile_v1.step", "fat_mobile_v1.usd", "fat_mobile_v1.json", "fat_mobile_v1_geometry.json")
for name in asset_names:
    (args.output / "source" / name).write_bytes((fat_assets / name).read_bytes())
standard_assets = {}
if standard_optics:
    for name in ('models.json', 'meshes.npz'):
        data = (ROOT / 'assets/standard_optics' / name).read_bytes()
        (args.output / 'source' / name).write_bytes(data)
        standard_assets[name] = hashlib.sha256(data).hexdigest()
carrier_assets = {}
carrier_ids = {**requested_layout.get('carrier_step_ids', {}), **requested_layout.get('carrier_proxy_ids', {})}
if carrier_ids:
    carrier_folder = ROOT / 'assets/fixed_carriers'
    parts = sorted(set(carrier_ids.values()))
    for name in ('sources.json', *(f'ID{marker:02d}.npz' for marker in parts)):
        data = (carrier_folder / name).read_bytes()
        (args.output / 'source' / name).write_bytes(data)
        carrier_assets[name] = hashlib.sha256(data).hexdigest()
config_path = args.output / 'configuration.json'
config_path.write_bytes(configuration)
if args.problem is not None:
    (args.output / 'input-problem.json').write_bytes(args.problem.read_bytes())
    if args.snapshot is not None:
        (args.output / 'input-overhead.json').write_bytes(args.snapshot.read_bytes())
        image = args.snapshot.with_name('overhead.jpg')
        if image.is_file():
            (args.output / 'input-overhead.jpg').write_bytes(image.read_bytes())
(args.output / "provenance.json").write_text(json.dumps({
    "source_sha256": {name: hashlib.sha256((ROOT / "simulation" / backend / name).read_bytes()).hexdigest() for name, backend in sources},
    "fat_asset_sha256": {name: hashlib.sha256((fat_assets / name).read_bytes()).hexdigest()
                         for name in asset_names},
    "standard_optics_asset_sha256": standard_assets,
    "carrier_asset_sha256": carrier_assets,
    "configuration_sha256": hashlib.sha256(configuration).hexdigest(),
    "source_roles": "MuJoCo asset compiler / kinematics only; native PhysX dynamics, contacts, state and Isaac images",
    "mechanics": ("v4 fixed FAT CAD with four driven mirror axes" if fixed_alignment else
                   "v4 fixed FAT CAD assemblies with passive optics" if fixed_fat else
                   "source geometry/inertia and finite-force drives; PhysX mimic screw-lever; passive elasto-plastic knob friction"),
    "argv": sys.argv}, indent=2))

from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "renderer": "RaytracedLighting", "anti_aliasing": 0})
signal.signal(signal.SIGINT, signal.default_int_handler)
# Append project wheels after Isaac's own packages: its NumPy / OpenCV / SciPy
# stay authoritative. MuJoCo supplies the asset compiler and kinematics only.
sys.path.append(str(ROOT / ".venv/lib/python3.11/site-packages"))
if os.environ.get('AIDROL_BACKEND_SITE_PACKAGES'):
    sys.path.append(os.environ['AIDROL_BACKEND_SITE_PACKAGES'])
import numpy as np
from simulation.isaac.isaac_michelson_backend import IsaacMechanics
from simulation.isaac.isaac_michelson_control import Experiment, DOWN
from simulation.mujoco.michelson_experiment import BASE_ATTRACTION_FORCE_N, load_layout

result = {"success": False, "engine": "Isaac Sim 5.1 / PhysX", "stage": args.stage,
          "started_from_empty_area": bench_capture is None and args.resume is None and args.stage != 'fat-bench',
          "scope": "stage-specific acceptance; only stage=full includes assembly, FAT and fresh post-return optics",
          "base_holding": f"{BASE_ATTRACTION_FORCE_N:g} N contact-supported release attraction proxy, then ideal fixed joint at attained pose; no magnetic field simulation"}
if fixed_fat:
    result['mirror_mechanism'] = 'fixed_fat_v4'
    result['scope'] = 'Fixed FAT assembly, stage-specific acceptance'
    if args.stage == 'full':
        result['scope'] = ('Five-component assembly followed by four-axis fixed FAT detector feedback'
                           if fixed_alignment else 'Five-component assembly and as-placed optical measurement')
if bench_capture is not None:
    result.update(scope='Bench placement with measured staging poses and simulated geometry',
                  bench_capture=bench_capture)
started = time.monotonic()
experiment = None
live_process = None
try:
    config, targets = load_layout(config_path)
    if args.stage == 'fat-bench':
        config['staging_poses']={name:{'position_m':T[:3,3].tolist(),'quaternion_wxyz':__import__('scipy').spatial.transform.Rotation.from_matrix(T[:3,:3]).as_quat()[[3,0,1,2]].tolist()} for name,T in targets.items()}
        (args.output/'configuration.json').write_text(json.dumps(config,indent=2))
        provenance=json.loads((args.output/'provenance.json').read_text())
        provenance['configuration_sha256']=hashlib.sha256((args.output/'configuration.json').read_bytes()).hexdigest()
        (args.output/'provenance.json').write_text(json.dumps(provenance,indent=2))
        result['scope']='Preassembled matching virtual fixture; FAT closed-loop bench only, no new assembly acceptance'
    mechanics = IsaacMechanics(app, args.output, False, dt=args.dt, config=config, targets=targets)
    mechanics.start_live_stream()
    result["physics_dt_s"] = args.dt
    experiment = Experiment(mechanics, feedback_action_limit=args.feedback_actions)
    if args.view:
        launcher = next((p / "python.sh" for p in Path(sys.executable).resolve().parents
                         if (p / "python.sh").is_file() and (p / "setup_python_env.sh").is_file()
                         and (p / "apps").is_dir()), None)
        if launcher is None:
            raise RuntimeError("ISAAC_PYTHON_LAUNCHER_NOT_FOUND")
        live_log = (args.output / "live-view.log").open("w")
        live_process = subprocess.Popen([str(launcher), str(ROOT / "simulation/isaac/isaac_michelson_live.py"),
                                         "--folder", str(args.output), "--fps", str(args.view_fps),
                                         "--camera-fps", str(args.camera_fps), "--preview-width", str(args.preview_width)], stdout=live_log, stderr=subprocess.STDOUT,
                                        start_new_session=True)
        deadline = time.monotonic() + 90.
        while not (mechanics.live_folder / "ready.json").exists():
            if live_process.poll() is not None:
                raise RuntimeError("LIVE_VIEW_START_FAILED: see live-view.log")
            if time.monotonic() > deadline:
                raise RuntimeError("LIVE_VIEW_FIRST_FRAMES_TIMEOUT: see live-view.log")
            time.sleep(.05)
        result["live_display"] = "separate renderer; 100 ms display interpolation; native dynamics and control captures unchanged"
    if bench_capture is not None:
        experiment.event('MEASURED_BENCH_STAGING', marker_ids=mechanics.component_markers)
    else:
        experiment.event("PREASSEMBLED_SIMULATION_BENCH" if args.stage == 'fat-bench' else "EMPTY_EXPERIMENT_AREA")
    initial = {name: mechanics.site_pose(name + "_optical_axis")[:3, 3].tolist()
               for name in mechanics.component_markers}
    contacts = 0
    for i in range(round(args.seconds / mechanics.dt)):
        experiment.tick()
        contacts += len(mechanics.contacts)
    clear_rotation = DOWN
    if (bench_capture or requested_layout).get('simulation_tool') is not None:
        from scipy.spatial.transform import Rotation
        current_R = Rotation.from_matrix(mechanics.site_pose('pinch_center')[:3, :3])
        clear_rotation = min((DOWN, Rotation.from_euler('z', np.pi) * DOWN),
                             key=lambda pose: (pose * current_R.inv()).magnitude())
    experiment.move("clear staging view", np.array([0., .15, 1.12]), clear_rotation, 3.)
    observed = mechanics.capture("settled-global")
    positions = {name: mechanics.site_pose(name + "_optical_axis")[:3, 3].tolist()
                 for name in initial}
    result.update(initial_optical_centers_m=initial, settled_optical_centers_m=positions,
                  contact_samples=contacts, detected_ids=sorted(observed), time_s=mechanics.time,
                  tcp_pose=mechanics.site_pose("pinch_center").tolist())
    # This accepts only the scene/settling gate, never assembly or optics.
    scene_gate = bool(contacts and set(mechanics.component_markers.values()).issubset(observed)
                      and all(np.linalg.norm(np.array(initial[n]) - positions[n]) < .005 for n in initial))
    result["scene_gate_passed"] = scene_gate
    result["success"] = scene_gate if args.stage == "settle" else False
    if args.stage == 'fat-bench':
        for component in config['components']:
            mechanics.latch(component['id'])
        result['fat']=experiment.fat()
        result['success']=result['fat']['success']
    elif args.resume is not None:
        if args.stage != "full":
            raise ValueError("Resume is only for full-stage FAT development")
        resumed_placements = mechanics.restore_assembly(args.resume)
        experiment = Experiment(mechanics, feedback_action_limit=args.feedback_actions)
        experiment.placements = resumed_placements
        experiment.event("RESUMED_NATIVE_ASSEMBLY", source=str(args.resume.resolve()))
        result["resume_scope"] = "saved PhysX accepted placement prefix; only remaining placements are newly executed"
        placed = {row["id"] for row in resumed_placements}
        for marker, component in enumerate(mechanics.config["components"]):
            if component["id"] in placed:
                continue
            experiment.placement(component["id"], marker)
            experiment.active = None
            experiment.move("clear staging view", np.array([0., .15, 1.12]), DOWN, 3.)
        experiment.event("ASSEMBLY_GATE_COMPLETE", components=5)
        result["success"] = False
        result["fat"] = experiment.fat()
        result["success"] = result["fat"]["success"]
    elif args.stage in ("grip", "pick", "assembly", "full"):
        if not scene_gate:
            raise RuntimeError("SCENE_GATE_FAILED")
        inventory = mechanics.config["components"]
        if bench_capture is not None:
            assembly_order = bench_capture['assembly_order']
        elif args.stage in ('grip', 'pick'):
            assembly_order = [args.component]
        else:
            assembly_order = [item['id'] for item in inventory]
        fixed_components = set(config.get('fixed_components', ()))
        if args.stage in ('grip', 'pick') and fixed_components.intersection(assembly_order):
            raise ValueError('The selected component is fixed in this layout')
        assembly_order = [name for name in assembly_order if name not in fixed_components]
        for name in assembly_order:
            experiment.placement(name, mechanics.component_markers[name], grip_only=args.stage == 'grip',
                                 staged_observations=observed if bench_capture is not None else None)
            if args.stage != "grip":
                experiment.active = None
                if bench_capture is None:
                    experiment.move("clear staging view", np.array([0., .15, 1.12]), DOWN, 3.)
        experiment.event("GRIP_GATE_COMPLETE" if args.stage == "grip" else "ASSEMBLY_GATE_COMPLETE", components=len(assembly_order))
        result["success"] = all(p["success"] for p in experiment.placements)
        if args.stage == "full" and result["success"]:
            result["success"] = False
            if fixed_fat:
                experiment.event("AS_PLACED_OPTICAL_MEASUREMENT")
                result["optics"] = experiment.optical_sample("as-placed", n=1024)
                result["alignment_performed"] = False
                if fixed_alignment:
                    result['alignment'] = experiment.align_fixed_fat(result['optics'])
                    result['alignment_performed'] = True
                    result['success'] = result['alignment']['success']
                    if not result['success']:
                        result['failure'] = result['alignment']['stop_reason'] or 'FIXED_FAT_OPTICAL_ACCEPTANCE_FAILED'
                    experiment.event('FIXED_FAT_ALIGNMENT_COMPLETE', passed=result['success'])
                else:
                    result["success"] = True
                    experiment.event("ASSEMBLY_AND_MEASUREMENT_COMPLETE", optical_signal_valid=result["optics"]["valid"])
            else:
                result["fat"] = experiment.fat()
                result["success"] = result["fat"]["success"]
except KeyboardInterrupt:
    result["success"] = False
    result["failure"] = "INTERRUPTED"
except Exception as error:
    import traceback
    traceback.print_exc()
    result["success"] = False
    result["failure"] = str(error)
    if experiment is not None:
        (args.output / "last-native-contacts.json").write_text(json.dumps(experiment.sim.contact_records(), indent=2))
        try:
            experiment.sim.capture("failure-global")
        except Exception:
            pass
finally:
    if experiment is not None:
        experiment.save()
        result.update(placements=experiment.placements, unsafe_contacts=experiment.unsafe,
                      max_native_fk_error_m=experiment.max_fk_error, active_metrics=experiment.metrics,
                      max_screw_lever_error_rad=experiment.max_transmission_error)
        if hasattr(experiment, "fat_result"):
            result["fat"] = experiment.fat_result
            (args.output / "fat-result.json").write_text(json.dumps(experiment.fat_result, indent=2))
        result["time_s"] = experiment.sim.time
    result["wall_seconds"] = time.monotonic() - started
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    if experiment is not None and hasattr(experiment.sim, "live_folder"):
        from simulation.isaac.live_stream import write_json
        experiment.sim.publish_live(force=True, check_stop=False)
        write_json(experiment.sim.live_folder / "worker-done.json", {"success": result["success"], "time_s": result["time_s"]})
    summary = {key: result[key] for key in ("success", "stage", "started_from_empty_area", "time_s", "failure") if key in result}
    summary["output_directory"] = str(args.output)
    if "fat" in result:
        summary["fat_return_error_m"] = result["fat"].get("fat_return_error_m")
        summary["post_return_visibility"] = [result["fat"].get(key, {}).get("visibility")
                                               for key in ("after_release", "released_grid_check")]
    print("ISAAC_RESULT", json.dumps(summary), flush=True)
    app.close()
    if live_process is not None:
        try:
            live_process.wait(timeout=12.)
        except subprocess.TimeoutExpired:
            os.killpg(live_process.pid, signal.SIGTERM)
            live_process.wait(timeout=5.)
raise SystemExit(0 if result["success"] else 1)
