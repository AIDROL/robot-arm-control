"""View a saved native PhysX trajectory; never counts as a new validation."""
import argparse
import json
import math
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--folder", type=Path, required=True)
parser.add_argument("--state-dir", type=Path, help="Workbench clock/control sidecars; outside native evidence")
parser.add_argument("--aruco", action="store_true", help="Show actual OpenCV ArUco detections inside Isaac")
parser.add_argument("--wrist-depth", action="store_true", help="Show synchronized wrist RGB and metric depth")
parser.add_argument("--speed", type=float, default=4., help="Initial playback speed (display only; default: 4x)")
parser.add_argument("--start-seconds", type=float)
parser.add_argument("--max-frames", type=int, default=0, help="Bounded viewer smoke test")
parser.add_argument("--snapshot", type=Path)
parser.add_argument("--fps", type=float, default=60., help="Display frame rate target")
parser.add_argument("--freeze", action="store_true", help="Hold the recorded start pose for render diagnostics")
parser.add_argument("--render-probe-dir", type=Path, help="Capture 30 frozen viewport frames and timing")
parser.add_argument("--camera", choices=("overview", "global", "wrist", "fat", "laser", "detector", "splitter", "reference_mirror", "mirror"), default="overview")
parser.add_argument("--exit-after", type=float, default=0., help="Exit this many seconds after the end; 0 keeps the viewer open")
args = parser.parse_args()
if not all(math.isfinite(x) and x > 0 for x in (args.speed, args.fps)):
    parser.error("--speed and --fps must be positive")
if not math.isfinite(args.exit_after) or args.exit_after < 0:
    parser.error("--exit-after must be finite and nonnegative")
folder = args.folder.resolve()
for name in ('physx-trajectory.npz', 'scene.usda'):
    if not (folder / name).is_file():
        parser.error(f'Missing {name} in {folder}. Choose a run that saved its trajectory and scene.')
result_path = folder / 'result.json'
if not result_path.is_file():
    result_path = folder.parent / 'result.json'  # HTTP toolkit stores result beside native/.
if not result_path.is_file():
    parser.error(f'Missing result.json for {folder}. Wait for the simulation to finish.')
from isaacsim import SimulationApp
app = SimulationApp({"headless": False, "renderer": "RaytracedLighting", "anti_aliasing": 2,
                     "width": 1440, "height": 810})
signal.signal(signal.SIGINT, signal.default_int_handler)
import numpy as np
from scipy.spatial.transform import Rotation
import omni.usd
import omni.timeline
import omni.ui as ui
from isaacsim.core.utils.stage import open_stage, is_stage_loading
from isaacsim.core.utils.viewports import set_camera_view
from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file
from pxr import Gf, UsdGeom, UsdPhysics
from simulation.isaac.display_rendering import configure, settings_snapshot, PoseWriter, ViewportProbe, add_cameras
from simulation.isaac.replay_clock import ReplayClock
from simulation.isaac.replay_sync import ReplaySync

trajectory = np.load(folder / "physx-trajectory.npz")
times, poses = trajectory["time_s"], trajectory["body_poses"]
if len(times) < 2 or np.any(np.diff(times) <= 0):
    raise ValueError("Replay requires a monotonic recorded trajectory")
result = json.loads(result_path.read_text())
phases = trajectory["phase"].tolist()
fixed_fat = result.get("mirror_mechanism") == "fixed_fat_v4"
alignment = result.get('alignment')
sample_label = 'aligned-1024' if alignment else 'as-placed' if fixed_fat else 'released-1024'
final_state = folder / 'optics' / sample_label / 'native-state.npz'
if result["time_s"] > times[-1] + 1e-9 and final_state.is_file():
    with np.load(final_state) as final:
        if final["body_names"].tolist() != trajectory["body_names"].tolist() or abs(float(final["time_s"])-result["time_s"]) > 1e-9:
            raise ValueError("Final detector state does not match the recorded replay")
        times = np.r_[times, float(final["time_s"])]
        poses = np.concatenate([poses, final["body_poses"][None]], axis=0)
        phases.append("aligned detector measurement" if alignment else "as-placed optical measurement" if fixed_fat else "verified after tool return")
elif result.get('scope') == 'assembly_only' and result['time_s'] > times[-1]:
    # Sampling can finish a fraction of a frame before the completion event.
    # Hold the last measured sample; never manufacture a new physical sample.
    times = np.r_[times, float(result['time_s'])]
    poses = np.concatenate([poses, poses[-1:]], axis=0)
    phases.append('assembly complete (last sampled pose held)')
open_stage(str(folder / "scene.usda"))
while is_stage_loading():
    app.update()
stage = omni.usd.get_context().get_stage()
omni.timeline.get_timeline_interface().stop()
for prim in stage.Traverse():
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Set(False)
    if prim.IsA(UsdPhysics.Joint):
        UsdPhysics.Joint(prim).GetJointEnabledAttr().Set(False)
camera = UsdGeom.Camera.Define(stage, "/World/ReplayCamera")
camera.CreateClippingRangeAttr(Gf.Vec2f(.01, 100.))
camera.CreateFocalLengthAttr(18.)
viewport = get_active_viewport()
viewport.set_active_camera(str(camera.GetPath()))
set_camera_view(eye=np.array([1.4, -1.1, 1.7]), target=np.array([0., .28, .85]),
                camera_prim_path=str(camera.GetPath()))
device_cameras = {}
if result.get('scope') != 'assembly_only':
    from simulation.optical_device_visuals import upgrade_isaac_display
    device_cameras = upgrade_isaac_display(stage, json.loads((folder/"configuration.json").read_text()))
configure(viewport, stage=stage, ground_grid=True, opaque_splitter_glass=True)
probe = ViewportProbe(args.render_probe_dir, viewport)
camera_paths = {"overview": str(camera.GetPath()), "global": "/World/GlobalCamera", **device_cameras}
calibration_path = folder / "cameras.json"
if not calibration_path.is_file():
    calibration_path = folder / "live/cameras.json"
if calibration_path.is_file():
    calibrated = add_cameras(stage, json.loads(calibration_path.read_text()))
    camera_paths["wrist"] = calibrated["wrist"]
    if "side" in calibrated:
        camera_paths["fat"] = calibrated["side"]
elif (folder/"fat-side-000.json").is_file():
    sys.path.append(str(ROOT/".venv/lib/python3.11/site-packages"))
    from simulation.isaac.presentation_data import camera_calibration
    descriptors, _ = camera_calibration(folder, trajectory["body_names"].tolist())
    calibrated = add_cameras(stage, descriptors)
    camera_paths["wrist"] = calibrated["wrist"]
    if "side" in calibrated:
        camera_paths["fat"] = calibrated["side"]
if args.camera not in camera_paths:
    raise ValueError("This run has no recorded calibration for camera " + args.camera)
viewport.set_active_camera(camera_paths[args.camera])
start = float(times[0]) if args.start_seconds is None else max(float(times[0]), args.start_seconds)
start = min(start, float(times[-1]))
clock = ReplayClock(start, float(times[-1]), args.speed, paused=args.freeze)
sync = ReplaySync(args.state_dir, folder=folder)
window = ui.Window("Recorded PhysX trajectory / ROSi", width=700, height=410)
with window.frame:
    with ui.VStack(spacing=5):
        ui.Label("RECORDED PHYSX - display only; no new control jobs")
        ui.Label("Source: " + ("measured bench staging" if result.get('bench_capture') is not None else
                 "verified toolkit assembly" if result.get('scope') == 'assembly_only' else
                 "preassembled matching virtual FAT fixture" if result.get('stage') == 'fat-bench' else
                 "empty-area execution" if result.get("started_from_empty_area") else "explicit development resume"))
        status = ui.Label("")
        protocol = ui.Label("Workflow: Sim | recorded ROSi; no HTTP resubmission")
        command_text = ui.Label("", word_wrap=True, height=130, style={"font_size":14})
        with ui.HStack(height=26):
            for label, path in camera_paths.items():
                ui.Button(label.replace('_', ' ').title(), clicked_fn=lambda path=path: viewport.set_active_camera(path))
        with ui.HStack(height=26):
            pause = ui.Button("Resume" if clock.paused else "Pause")
            def toggle_pause():
                clock.set_paused(not clock.paused)
            pause.set_clicked_fn(toggle_pause)
            ui.Button("Restart", clicked_fn=clock.restart)
            ui.Button("-10 s", clicked_fn=lambda: clock.seek(clock.advance()-10.))
            ui.Button("+10 s", clicked_fn=lambda: clock.seek(clock.advance()+10.))
        with ui.HStack(height=26):
            ui.Label("Playback speed", width=115)
            for speed in (1., 2., 4., 8.):
                ui.Button(f"{speed:g}x", clicked_fn=lambda speed=speed: clock.set_speed(speed))
        ui.Label("End: holds the final scene. Restart to play again.", height=22)
aruco = None
if args.aruco:
    from simulation.isaac.aruco_view import ArucoView, component_labels
    config = json.loads((folder/'configuration.json').read_text())
    snapshot_file = folder.parent/'input-snapshot.json'
    bindings = json.loads(snapshot_file.read_text())['bundle']['profile']['bindings'] if snapshot_file.is_file() else []
    aruco = ArucoView(viewport, component_labels(config, bindings), args.state_dir)
    # Keep both native panels visible without hiding them behind each other.
    window.position_x, window.position_y = 15, 70
    aruco.window.position_x, aruco.window.position_y = 735, 70
wrist_depth = None
if args.wrist_depth:
    if "wrist" not in camera_paths:
        raise ValueError("This archive has no wrist mount calibration; use --no-wrist-depth")
    from simulation.isaac.wrist_depth_view import WristDepthView
    wrist_depth = WristDepthView(camera_paths["wrist"], args.state_dir)
    # Run render annotators on normal app frames. Every rigid body and joint
    # above is disabled; body poses still come exclusively from the archive.
    import omni.replicator.core as rep
    rep.orchestrator.set_capture_on_play(True)
    omni.timeline.get_timeline_interface().play()
    window.width, window.height = 700, 340
    window.position_x, window.position_y = 10, 490
    wrist_depth.window.width, wrist_depth.window.height = 620, 330
    wrist_depth.window.position_x, wrist_depth.window.position_y = 790, 430
    if aruco:
        aruco.window.width, aruco.window.height = 620, 350
        aruco.window.position_x, aruco.window.position_y = 790, 40
prims = [stage.GetPrimAtPath("/World/Bodies/" + name) for name in trajectory["body_names"]]
pose_writer = PoseWriter(prims)
quaternions = Rotation.from_matrix(poses[:, :, :3, :3].reshape(-1, 3, 3)).as_quat().reshape(len(times), len(prims), 4)
frames = 0
capture = None
intervals = []
last_frame_wall = None
visited_phases = set()


def show_time(t):
    i = min(max(int(np.searchsorted(times, t, side="right") - 1), 0), len(times)-2)
    alpha = float(np.clip((t-times[i])/(times[i+1]-times[i]), 0., 1.))
    position = poses[i, :, :3, 3]*(1-alpha) + poses[i+1, :, :3, 3]*alpha
    q0, q1 = quaternions[i], quaternions[i+1].copy()
    q1[np.sum(q0*q1, axis=1) < 0] *= -1
    qs = q0*(1-alpha) + q1*alpha
    qs /= np.linalg.norm(qs, axis=1)[:, None]
    pose_writer.update(position, qs)
    return phases[-1] if t >= times[-1] else phases[i]


# Warm the real viewport at the starting pose before starting the replay clock.
show_time(start)
for _ in range(12):
    app.update()
if wrist_depth:
    import carb.settings
    carb.settings.get_settings().set_bool("/app/viewport/grid/enabled", True)
wall_start = next_frame = time.monotonic()
clock.seek(start, wall_start)
ended_wall = None
t = start
previous_camera_time = start
failure = None
try:
    while app.is_running():
        wall = time.monotonic()
        if last_frame_wall is not None:
            intervals.append(wall-last_frame_wall)
        last_frame_wall = wall
        sync.command(clock, lambda name: viewport.set_active_camera(camera_paths[name]))
        t = clock.advance(wall)
        phase = show_time(t)
        visited_phases.add(phase)
        fps = 1/max(np.median(intervals[-60:]), 1e-6) if intervals else 0.
        status.text = f"t={t:.2f} / {times[-1]:.2f} s | {phase} | {clock.speed:g}x | {fps:.1f} FPS"
        sync.write(clock, phase, str(viewport.camera_path), wall=wall)
        active = [e for e in sync.events if e['time_s'] <= t and e['stage'] == 'ROSI_STEP_STARTED']
        step = active[-1] if active else None
        protocol.text = (f"Workflow: Sim | ROSi #{step['i']} {step['op']} {step['component']} (recorded)"
                         if step else "Workflow: Sim | before ROSi step (recorded)")
        primitive = next((s for s in sync.timeline.get('steps',[]) if step and s['i']==step['i']), None)
        command_text.text = ('rosi/1.0 | plan_id: '+result.get('plan_id','legacy')+'\n'+json.dumps(primitive,indent=2)
                             if primitive else 'Before first ROSi step. Initial PROB / ROC and HTTP history are printed by replay_isaac.py.')
        if fixed_fat:
            protocol.text = 'Fixed FAT v4 | ' + ('recorded detector feedback' if alignment else 'recorded assembly and optical measurement')
            command_text.text = f'Recorded phase: {phase}'
            measurement = result.get('optics', {})
            if t >= measurement.get('time_s', math.inf):
                if measurement['valid']:
                    command_text.text += f"\nAs-placed visibility: {measurement['visibility']:.2%}"
                else:
                    command_text.text += '\nOptical measurement: ' + measurement.get('reason', 'invalid signal')
            if alignment:
                readings = [row for row in alignment['history'] if row['time_s'] <= t]
                if readings:
                    reading = readings[-1]
                    command_text.text += f"\nDetector ({reading['operation']}): {reading['visibility']:.4%}"
                    for index in (0, 2):
                        name = 'Reference' if index == 0 else 'Adjustable'
                        yaw, pitch = reading['measured_rad'][index:index+2]
                        command_text.text += f'\n{name} mirror yaw / pitch: {yaw*1000:+.3f} / {pitch*1000:+.3f} mrad'
        elif not sync.timeline.get('steps'):
            protocol.text='Local FAT controller | native PhysX / camera / optical feedback (recorded)'
            recent=[e for e in sync.events if e['time_s']<=t]
            event=recent[-1] if recent else {}
            samples=[o for o in result.get('fat',{}).get('history',[]) if o['time_s']<=t]
            text=f"Recorded phase: {event.get('stage',phase)}\n"
            if phase=='fat: drive':
                text='Local calls: optical_sample -> PhaseGradientSearch.decide -> IsaacMechanics.command\n'
            if samples:
                sample=samples[-1]
                text+=f"Detector @ {sample['time_s']:.3f}s: visibility={sample['visibility']:.6f}, {sample.get('decision','initial')}\n"
                if 'motor_commands_rad' in sample:
                    text+='Motor targets [lower, upper] rad: '+json.dumps(sample['motor_commands_rad'])+'\n'
            command_text.text=text+'FAT bench uses local calls; no ROSi adjustment wire operation.'
        pause.text = "Resume" if clock.paused else "Pause"
        app.update()
        if aruco:
            aruco.update(t)
        if wrist_depth:
            # Hydra's host annotators deliver the preceding render frame.
            # Stamp those pixels with their pose time, especially after seeks.
            wrist_depth.update(previous_camera_time)
            previous_camera_time = t
        frames += 1
        if frames == 20:
            probe.save("render-settings.json", settings_snapshot(viewport))
        probe.update(frames)
        if args.snapshot and frames == 5:
            args.snapshot.parent.mkdir(parents=True, exist_ok=True)
            capture = capture_viewport_to_file(viewport, str(args.snapshot.resolve()))
        if args.max_frames and frames >= args.max_frames:
            break
        ended_wall = (wall if ended_wall is None else ended_wall) if t >= times[-1] and not clock.paused else None
        if args.exit_after and ended_wall is not None and wall-ended_wall >= args.exit_after:
            break
        next_frame += 1/args.fps
        now = time.monotonic()
        if now-next_frame > 1/args.fps:
            next_frame = now
        time.sleep(max(0., next_frame-now))
    for _ in range(5):
        app.update()
except KeyboardInterrupt:
    pass
except Exception as error:
    import traceback
    failure = str(error)
    traceback.print_exc()
finally:
    if wrist_depth:
        wrist_depth.close()
    if aruco:
        aruco.close()
    warm = np.array(intervals[30:] if len(intervals) > 60 else intervals)
    report = {"frames": frames, "error": failure, "frozen": args.freeze, "source_time_s": float(t), "playback_speed": clock.speed,
        "playback_wall_s": time.monotonic()-wall_start,
        "source_start_s": start, "source_end_s": float(times[-1]), "reached_end": bool(t >= times[-1]),
        "visited_phases": sorted(visited_phases),
        "median_fps": float(1/np.median(warm)) if len(warm) else 0.,
        "average_fps": float(1/np.mean(warm)) if len(warm) else 0.,
        "p95_frame_interval_s": float(np.percentile(warm, 95)) if len(warm) else None}
    probe.save("viewer-performance.json", report)
    if args.state_dir:
        (args.state_dir / "viewer-performance.json").write_text(json.dumps(report, indent=2))
    print("REPLAY_PERFORMANCE", json.dumps(report), flush=True)
    print(f"REPLAY_ONLY frames={frames} source={folder}", flush=True)
    app.close()
