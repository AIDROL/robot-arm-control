# Michelson Hardware Diagnostics

For routine placement, run `./run-michelson --execute` from the repository root. The [sim-to-real handoff guide](../../docs/handoff.md) covers the device environment, calibration, and task settings. Use this directory for diagnostics, controller preflight, and single-component validation.

## Cameras and Controller

Run these commands from this directory.

| Command | Purpose |
| --- | --- |
| `./run-id1 check` | Validate task and calibration files offline |
| `./run-id1 locate` | Locate all components in one overhead Hikrobot scan |
| `./run-id1 layout` | Mark placement targets and the tag +X axis on the overhead image. Use `--image` to load a saved image |
| `./run-id1 crosscheck` | Observe the same tag with both cameras while the arm is stationary and record the difference in the robot base frame |
| `./run-id1 status` | Read the controller state, mode, fault codes, and command queue |
| `./run-id1 plan --smooth` | Preflight the nominal batch route using the live overhead scan and the controller's check-only mode |

The overhead Hikrobot camera provides coarse localization. At the observation pose, the D435 uses depth and tag corners to refine the grasp pose in the robot base frame. `ready: true` corresponds to controller state 2. For state 5, check the controller in Studio, restore Ready, and verify it with `status`. For state 4, identify what caused the stop and check whether the gripper is holding an object. `./run-id1 ready` attempts recovery only when the logs confirm a software-initiated stop with no held object, the operator confirms at the terminal, and the controller checks pass.

## Single-Component Validation and Preview

```bash
./run-id1 check --part 22 --smooth
./run-id1 run --part 22 --smooth --step-by-step --preview
```

Enter `MOVE` at each step prompt. After the 30 mm trial lift, visually confirm that the object has cleared the table and is held securely, then enter `CONFIRM LIFTED`. Select the original ID 1 fixture with `--task task-id1.yaml`. Set the target and speeds for a standalone task in its YAML file.

When running with `--preview`, open separate terminals and run `./run-id1 view-hik` and `./run-id1 view-d435` to display the latest frames from the pick-and-place process in local OpenCV windows.

Each run is saved under `logs/`. Find batch preflight results in `*-batch-plan/plan.json`. If the controller rejects a move, check the phase, target TCP pose, and speed. When the speed check returns code 24, the program retries the affected phase at a lower speed. Other rejection codes stop the task. The pick-and-place `events.jsonl` records confirmations, measured speeds, grip checks, and trial-lift results.

- [Control engine and offline self-test](ENGINE.md)
- [Bench commissioning](docs/commissioning.md)
- [Calibration import and coordinate conventions](docs/calibration_import.md)
