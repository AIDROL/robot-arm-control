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
| `./run-id1 status` | Read the controller state, mode, faults, queue, offsets and tool load |
| `./run-id1 plan --smooth` | Preflight the nominal batch route using the live overhead scan and the controller's check-only mode |

The overhead Hikrobot camera provides coarse localization. At the observation pose, the D435 uses depth and tag corners to refine the grasp pose in the robot base frame. The status report separates `controller_ready` (idle and settled in mode 0) from `ready` (also matches configured TCP, base frame, mass and centre of gravity). Neither field authorizes motion. For state 5 (MODE_CHANGED), verify the configuration change and confirm an empty, stationary arm with a clear workspace. Run `./run-id1 ready` and then `./run-id1 status`. The guarded command requires enabled motors, mode 0, no queued commands, a stationary pose, matching tool setup and no faults or warnings. It requests state 0 once and waits for feedback 2. For state 4, identify what caused the stop and check whether the gripper is holding an object. For state 4, `./run-id1 ready` attempts recovery only when the logs confirm a software-initiated stop with no held object, the operator confirms at the terminal, and the controller checks pass.

## Batch preflight

The supervised batch planner seeds the first inverse solution with measured joints. It uses each solution as the reference for the next sample, checks joint limits, rejects jumps above 0.17 rad and verifies each pose with forward kinematics. The controller must support reference joints (firmware 2.7.103 or newer) and accept the entire check-only route.

In the batch plan, `segments[].static_tcp_limits` counts warnings for future legs queried from the initial posture. The first leg and each live segment keep hard TCP checks. Planned moves resample from measured joints and stop on changed setup or drift. A successful plan still requires the applicable scene, contact, grasp and trial-lift checks.

### Supervised batch without a physics replay

Use `plan --scene-reference <baseline.json>` to compare a complete overhead scan with a reviewed site baseline and preflight the measured route. With the same problem and baseline, `run --batch-auto --scene-reference <baseline.json>` repeats preflight and requires one local `START`. After another scene check it automatically grasps, trial lifts, transfers and releases each part. The operator must supervise throughout. G2 active hold and measured TCP displacement do not independently verify that the part cleared the table or settled on its base.

For either command, `--resume-after <marker ID>` requires all parts through that ID to be at their design targets and all remaining parts at the reviewed pickup positions. It never resumes a suspended load or restores controller readiness. Inspect the actual scene after a stop before selecting the remaining work.

With `--measured-pickups`, the first scan supplies the pending parts' XY and yaw for this batch. The reference still supplies heights, fixed poses and identities. Completed parts are checked at their targets. The operator must review external clearance, including cables, before START. The next scan must match the pinned scan before dispatch. If `static_tcp_queried` is false for a future segment, its static count carries no measurement. The continuous joint checks, chained firmware preview and live TCP veto still apply.

For multi-leg observation travel in a supervised planned batch, preview the route again from the actual posture before motion. The independent static TCP query uses the current posture and cannot take a virtual predecessor. Querying a remote endpoint this way can reject reachable cross-table paths. Every live segment still requires a checked start, TCP checks and the continuous joint and forward-kinematics checks. A count of rejected paths is distinct from a firmware check result.

For the Michelson `--smooth --speed-scale 2 --transit-only` profile, observation, transfer and empty retreat request 40 mm/s. Upper pickup descent, lift and upper placement descent request 20 mm/s. Final approach, trial and release remain at 5 mm/s or slower. The exporter no longer presets pickup entry speeds. A first-leg speed rejection on split pickup, observation or parking travel retimes the entry and triggers a complete new check. Later legs keep their rates only when that check accepts them.

### M02 automatic batch

Run `bash hardware/id1_pick_place/run-m02 check` from the repository root to validate the local archive and task files offline. Use `plan` to acquire a fresh multi-exposure Hik scan and request a controller preview without motion. Use `auto` for a new scan, planning and supervised execution with one local `START`. This workflow uses the local M02 problem and baseline in `runs/michelson-1213`. It does not need a previous plan or a physics replay.

The site override in `hardware/id1_pick_place/config/site/sources/michelson-1213/measured-id21` uses a base-frame ID21 top-tag height of 192.27 mm (200.27 mm above the table). `m02_tag21.py` reconstructs the median from six recorded D435 pregrasp measurements using the verified tool setup and the 40 mm tag-to-pinch offset. The archived nominal plane was 205.43 mm. The original survey and design targets remain unchanged. If the fixture or tag height changes, measure it again before using this profile. The 4 mm and 3° scene checks are independent of optical alignment.

The planner evaluates all 24 orders using the current pickup locations, the fixed ID02 screen and the spare ID05 position from this batch’s first scan. ID05 may move between batches. It must remain at the scanned location throughout the batch and is never picked up. Its occupancy filter approximates the bases by disks centered on the tags, with a 5 mm gap and an assumed 100 × 100 mm footprint for ID05. It ranks candidates by estimated empty XY travel, including the return. Review the printed order, cable slack and tool clearance on site. This calculation cannot detect snags, swept-volume collisions or unstable placement. The scan after START must still match and the selected order must remain clear. Use `./run-m02 resume-plan` for a fresh preview when only ID21 has been placed. Use `./run-m02 resume-preview` for the corresponding supervised batch with shared camera previews, or `./run-m02 resume` without previews. These modes verify ID21 at its target and treat its measured location as an obstacle. They plan only ID01, ID04 and ID22. A mismatch stops the batch. The command cannot restore a controller stop or resume a suspended load.

For vertical pickup at 400 mm with a 172 mm tool offset, the nominal xArm7 link dimensions give a radial upper bound of about 585 mm. The M02 planner warns within 15 mm of this bound because observed wrist-camera refinements have shifted estimated XY by up to about 14 mm. The warning is advisory. Actual reach depends on the controller model, joint configuration and approach path. The refined transfer gets continuous IK from measured joints, FK and limits checks and its own firmware preview. See the `plan_grasp` event for both camera positions and their difference. A rejected IK solution cannot authorize motion.

After the last successful release and retreat, the tool checks G2 and the unloaded setup, previews the return from the measured pose, then parks the TCP at (−159, −386, 400) mm in the base frame. This is a waiting pose based on a prior six-tag view. No automatic return runs on cancellation or failed placement. The final scan checks the four targets, the fixed screen and the spare as observed at the start. Exit code 3 means that moves and parking completed but the final scan failed verification. Inspect the scene before another run.

## Single-Component Validation and Preview

```bash
./run-id1 check --part 22 --smooth
./run-id1 run --part 22 --smooth --step-by-step --preview
```

Enter `MOVE` at each step prompt. After the 30 mm trial lift, visually confirm that the object has cleared the table and is held securely, then enter `CONFIRM LIFTED`. Select the original ID 1 fixture with `--task task-id1.yaml`. Set the target and speeds for a standalone task in its YAML file.

For M02 use `./run-m02 auto-preview` from this directory to run a full batch with previews enabled. Standard `auto` keeps previews off. Open separate terminals for `./run-id1 view-hik` and `./run-id1 view-d435`. Both viewers read fresh JPEGs from the active run without opening any camera. While a pick-and-place task is active, a separate worker acquires the overhead images and D435 shares its existing RGB callback. Expect a waiting screen before START, between jobs, and after execution. Press Q or Esc to close a viewer.

Each run is saved under `logs/`. Find batch preflight results in `*-batch-plan/plan.json`. If the controller rejects a move, check the phase, target TCP pose, and speed. When the speed check returns code 24, the program retries the affected phase at a lower speed. Other rejection codes stop the task. The pick-and-place `events.jsonl` records confirmations, measured speeds, grip checks, and trial-lift results.

- [Control engine and offline self-test](ENGINE.md)
- [Bench commissioning](docs/commissioning.md)
- [Calibration import and coordinate conventions](docs/calibration_import.md)

### Interpreting a speed retry

For split vertical pickup paths, a speed rejection (24) on the first measured-start leg triggers a slower entry and a fresh check of the entire refined path. Later legs retain their requested rate only if the full check passes. Further speed rejections can lower the stage rate. The execution log records the retry scope, waypoint speeds and sampled peaks for all seven joints. A rejected preview has no actual motion speed. Its initial joint angles and sampled IK step are diagnostic data only.

The number of rejected observation paths is a count. Inspect the per-path TCP and joint-limit reasons in the preflight event separately from the SDK preview subcode.
