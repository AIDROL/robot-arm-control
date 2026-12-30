## MuJoCo · LBTEK AFT2012 table

The [WDIT2012 site profile](docs/wdit2012.md) uses the supplied AFT2012 STEP mesh. The MV-CU120-10UC lens is 1090 mm above the tabletop. The calibrated 4024 × 3036 simulation exports raw `hik.png` and rectified `hik_rectified.png`. All six markers fit in the simulated near and far views. The older USB workspace still leaves tags 02, 05 and 22 outside the frame. The three bench scenes also include the D435 and AD1100V1 wrist plate with separate collision shapes. The wrist hand-eye transform remains unverified. Gantry, Base and cable positions remain photo estimates. The MZI planner uses the same obstacles. The previous Michelson probe puts ID22 at the right post. **Keep the historical `run-michelson --execute` workflow off this bench.**

```bash
.venv/bin/python -m simulation.mujoco.bench_scene --mode photo --output runs/bench-preview --render
```

For Isaac Sim alignment, use the [MZI optical layout and frame conventions](docs/mzi-optical-layout.md) and the [near and far MuJoCo reference exports](docs/reference/mzi). These references describe the nominal six-component design before grasping and settling.

## MZI USB control · six components

See the [MZI developer guide](docs/mzi-usb-development.md) for the current six-part layout, offline regression suite and site prerequisites. The Michelson workflow below uses a separate layout and entry point.

# Michelson Sim-to-Real

This project uses an xArm 7, a G2 gripper, an overhead Hikrobot camera, and a wrist-mounted D435 to assemble a Michelson interferometer. The probe workflow places mirror mounts 22 and 21 and beam splitter 04. The local [C02 and M02 bench profiles](hardware/id1_pick_place/CONTROL.md) also support laser 01 and screen 02. The updated screen grasp is 40 mm below the measured top tag and awaits supervised verification. The Isaac simulation includes the complete optical layout and fixed FAT alignment.

## Project Demo

https://github.com/user-attachments/assets/3afca19e-4936-44ed-b955-cf63ea71131b

[Download the repository copy of the replay](docs/media/fixed-fat-michelson-replay.mp4?raw=true)

The video shows the simulated robot picking and placing all five optical components, then using detector images to adjust both mirror mounts through their fixed FAT units. Assembly plays at 5× speed and optical alignment at normal speed.

| Simulation validation | Result |
| --- | --- |
| Five-component assembly | All five placements succeeded, with a maximum XY error of 0.83 mm and no unintended contacts |
| Fringe visibility | 0.00016% after assembly, 98.22% after the first feedback correction, and 100% at both final simulation resolutions, reaching the model's display limit |
| Offline validation of the three-component sim-to-real workflow | The scene was reconstructed from an overhead Hikrobot capture. All three simulated placements succeeded, with a maximum XY error of 1.26 mm and no unintended contacts |

![Simulated detector phase scans after assembly and after fixed FAT alignment](docs/media/fixed-fat-phase-scan.png)

## Run the historical Michelson workflow

Run these commands from the repository root.

```bash
./run-michelson --offline configs/examples/overhead.json  # Validate offline with example poses
./run-michelson                                         # Scan with the Hikrobot camera and simulate
./run-michelson --execute                               # Simulate, preflight, and place on hardware
```

Once hardware setup and calibration are complete, connect the Hikrobot camera, D435, and xArm. Confirm that xArm Studio shows Ready, the gripper is empty, the workspace is clear, and all three tags are visible to the overhead camera. Run `./run-michelson --execute` from an interactive terminal. Hardware motion starts after the simulation, second overhead scan, and controller preflight pass. Enter `GRASP` once per component before the gripper descends. The Hikrobot camera measures the pickup positions afresh on every run.

| Path | Purpose |
| --- | --- |
| [configs/probe/michelson.json](configs/probe/michelson.json) | Probe task configuration for component state, placement order, target poses, tags, grasp settings, and speeds |
| [simulation/isaac/](simulation/isaac/) | PhysX assembly simulation, vision, and replay |
| [simulation/mujoco/](simulation/mujoco/) and [assets/](assets/) | Scenes, kinematics, and physical models for the xArm, G2, and optical components |
| [hardware/id1_pick_place/](hardware/id1_pick_place/) | Camera interfaces, xArm SDK integration, diagnostics, and supervised execution |
| `runs/` | Per-run overhead captures, configuration snapshots, simulation results, and waypoint handoff files |

The [handoff guide](docs/handoff.md) covers installation, task fields, replay, and troubleshooting. The [hardware diagnostics guide](hardware/id1_pick_place/README.md) covers camera cross-checks and controller recovery.
