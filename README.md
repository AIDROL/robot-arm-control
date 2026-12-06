# Robot Arm Control for Optical Experiments

This repository contains the xArm 7 workflow for assembling a Michelson interferometer. Simulation uses Isaac Sim, MuJoCo, and LightPipes. The physical setup uses an overhead Hikrobot camera for coarse localization, a wrist D435 for refinement, and a G2 gripper.

| Workflow | Entry point | Evidence |
| --- | --- | --- |
| Physical ID 1 pick and place | [Hardware task guide](hardware/id1_pick_place/README.md) | Single-object grasp, 30 mm trial lift, and placement exercised on the bench |
| Michelson assembly and fixed FAT alignment | [Isaac run and replay](#run-and-replay-the-latest-workflow) | Five simulated placements and closed-loop optical alignment |
| Alternate physics backend | [MuJoCo Michelson workflow](docs/michelson-full-process.md) | Physical simulation, recorded trajectory, and optical measurements |

## Sim-to-real milestones

1. **Single tagged mount.** The ID 1 task establishes hardware grasp and transfer using measured camera calibration. The automated arm sequence and independent placement measurement are separate checks.
2. **Multiple tagged mounts in a row.** Print mounts with distinct IDs. Record each marker-to-mount transform and use measured base-frame poses for the row slots. Validate each slot individually before running a sequence, then use an overhead capture to measure the final XY and yaw of every mount.
3. **Michelson assembly and alignment.** Map the simulated component poses into the calibrated bench frame. Verify placement and retention of the source, splitter, mirrors, and detector, then commission the physical FAT axes and close the loop on measured detector images.

The current hardware result covers the first milestone. The five-component assembly and fringe visibility below come from simulation.

## Latest replay: assembly and fixed FAT alignment

https://github.com/user-attachments/assets/5f3dc832-1cb3-4535-929f-a1f73c66e750

The video follows all five placements and the fixed FAT alignment from the same recorded Isaac Sim run. Assembly plays at 5× and alignment at 1×. The overhead camera, wrist RGB-D, and splitter close-up are rendered from the saved trajectory. The detector images and motor angles come from the run records.

| Simulation measurement | Result |
| --- | ---: |
| Placement | 5/5, maximum planar error 0.83 mm |
| Unintended contacts | 0 |
| Interference visibility after assembly | 0.00016% |
| Visibility after the first feedback correction | 98.22% |
| Final visibility on 768 and 1024 grids | 100% on both, the model’s display ceiling |

![Recorded detector phase scans before and after fixed FAT alignment](docs/media/fixed-fat-phase-scan.png)

The xArm7 places all five components and parks. The two v4 fixed FAT units then adjust each mirror’s yaw and pitch from detector images. A bounded scan acquires the fringes, and the controller uses the spot centroid and relative fringe slope for feedback. In this run, two capture moves and four axis probes were followed by two feedback corrections.

The experiment uses two AMM-1B mirror assemblies with integrated FAT motors and a standard MBS1455-A splitter on a PR-1S base, PH-75A holder, and OP-75 rod. The splitter uses an ideal 50:50 power ratio over 400–700 nm, at a simulated source wavelength of 632.8 nm. The replay gives the splitter prisms a glossy opaque preview so the carrier lid correctly occludes them from above while the side opening still shows the glass.

The video and plot report simulated results for `fixed-fat-closed-20261129`. The run bundle is generated locally. Real motor response, camera calibration, and detector phase stepping require hardware validation.

For the initial xArm 7 and G2 bench checks, see the [hardware bring-up guide](hardware/README.md).

## Setup

The Isaac workflow below has run on Ubuntu 22.04 with Isaac Sim 5.1 and Python 3.11. From the repository root, create the Python environment and install the optical dependencies:

```bash
python3.11 -m venv .venv
./.venv/bin/python -m pip install -r requirements-optics.txt
```

Isaac Sim uses its own `python.sh`. The script looks by default for `~/Documents/isaacsim/isaac-sim-standalone-5.1.0-linux-x86_64/python.sh`. If Isaac is installed elsewhere, set:

```bash
export ISAAC_SIM_PYTHON=/path/to/isaac-sim/python.sh
```

For environment and migration background, see the [Isaac Sim handoff](docs/isaac-sim-5.1-handoff.md). Its branch names and migration plans are historical; use the current entry points on this page.

## Run and replay the latest workflow

Run all commands from the repository root. A new experiment requires an **output directory that does not already exist**, preserving any previous evidence:

```bash
# Assemble five components and align the mirrors from detector feedback.
env -u PYTHONPATH .venv/bin/python scripts/fat_closed_loop.py run --fixed-fat \
  --folder runs/fixed-fat-v4-demo
```

Check progress and validate the completed evidence:

```bash
# Show the current phase and log location.
env -u PYTHONPATH .venv/bin/python scripts/fat_closed_loop.py status \
  --folder runs/fixed-fat-v4-demo

# Check the evidence manifest and acceptance results after the run completes.
env -u PYTHONPATH .venv/bin/python scripts/fat_closed_loop.py verify \
  --folder runs/fixed-fat-v4-demo
```

Open the Isaac 3D replay with ArUco detection and a wrist depth view:

```bash
env -u PYTHONPATH .venv/bin/python scripts/fat_closed_loop.py replay \
  --folder runs/fixed-fat-v4-demo --camera overview --speed 4
```

Replace `overview` with `global`, `wrist`, `splitter`, `reference_mirror`, or `mirror` to choose the starting camera; cameras can also be changed in the replay window. Add `--wait` if the experiment is still running to wait for the run and evidence sealing to finish. Replay reads a saved trajectory and does not rerun the physics.

The evidence package includes the recorded trajectory, placements, ArUco and wrist captures, and `fixed-fat-alignment.json`. Detector measurements are saved under `optics/as-placed/`, `optics/aligned-768/`, and `optics/aligned-1024/`. The final checks require visibility of at least 95% on both grids.

The two angular drives per mirror are a provisional model of the fixed FAT output. The physical screw pitch, backlash, cross-axis coupling, and motor calibration still need measurement. The detector model uses ideal phase stepping to estimate fringe slope and visibility.

The simulated top markers use `DICT_4X4_50` with a 24 mm outer black square. For physical commissioning, record the actual marker dictionary, ID, side length, and transform from marker to part. Calibrate the camera and verify the marker plane or wrist depth before using image estimates for robot motion.

## Other experiments

| Experiment | Description and entry point |
| --- | --- |
| Mobile FAT workflow | The earlier tool pickup and contact adjustment demo is available as a [historical replay](docs/media/fat-cad-michelson-replay.mp4?raw=true). Use `run --assembly` to reproduce it. |
| Earlier Isaac workflow | Five-component assembly, FAT contact adjustment, and optical validation. The [validation report](docs/isaac-michelson-validation-2026-11-03.md) records the historical results. |
| MuJoCo Michelson workflow | Vision-based assembly, contact adjustment, and optical feedback: `./.venv/bin/python -m simulation.michelson_experiment --output runs/michelson-live --view`. See the [workflow documentation](docs/michelson-full-process.md). |
| MuJoCo FAT contact test | Standalone alignment on a preassembled mount: `./.venv/bin/python -m simulation.fat_mechanics --michelson --output runs/michelson-demo --view`. See the [FAT contact validation](docs/fat-contact-michelson.md). |
| Single-object visual grasp | Global-camera localization and wrist RGB-D grasp refinement: `./.venv/bin/python -m simulation.vision_pick_place --seed 7 --output runs/visual-grasp-demo --view`. See [visual pick and place](docs/vision-pick-place.md). |
| Basic five-object handling | Online Cartesian control demonstration: `./.venv/bin/python simulation/line_assembly.py --seed 7`. See the [controller documentation](docs/task-space-control.md). |

These entry points cover different scenes and validation scopes. For example, the earlier geometric FAT demonstration does not include physical contact adjustment, while the standalone FAT contact test starts with a preassembled mount. Refer to each experiment's documentation when interpreting its results.

## Repository structure and documentation

| Path | Contents |
| --- | --- |
| `hardware/id1_pick_place/` | ID 1 task, calibrated camera interfaces, control, and offline tests |
| `simulation/isaac/` | Isaac Sim physics, cameras, and replay |
| `simulation/mujoco/` | MuJoCo backend; shared optics and experiment code lives in `simulation/` |
| `scripts/` | Entry point for the latest FAT workflow, status, verification, and replay |
| `assets/`, `configs/` | Robot, FAT, and optical component models and scene configuration |
| `docs/` | Experiment, validation, camera, and interface documentation |
| `runs/` | Generated local run records and replay evidence |

- [Isaac cameras and optical viewer](docs/isaac-camera-optics-view.md): camera views, detector measurements, and replay options.
- [Camera detection overlays](docs/camera-detection-overlay.md): ArUco boxes, corners, IDs, and coordinate axes.
- [Earlier Isaac Michelson validation](docs/isaac-michelson-validation-2026-11-03.md): trajectory, results, and acceptance scope.
- [Optical model](docs/lightpipes-integration.md) and [optical detector](docs/optical-detector.md): LightPipes propagation and measurements.
- [Project coordination](docs/project-management.md): repository responsibilities and contribution workflow.

The robot model is based on the [UFACTORY xArm7 in MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/ufactory_xarm7).
