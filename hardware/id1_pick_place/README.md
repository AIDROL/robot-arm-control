# Michelson Hardware Diagnostics

For the three-part probe workflow, run `./run-michelson --execute` from the repository root. The [sim-to-real handoff guide](../../docs/handoff.md) covers the device environment, calibration, and task settings. Use this directory for diagnostics, controller preflight, and single-component validation.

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

The optional `--fast-z` flag applies only to the current C02 or M02 batch. For example, `./run-c02 direct-preview --fast-z` requests 30 mm/s for upper pickup descent, post-trial lift and upper placement descent on IDs 01, 04, 21 and 22. The screen retains 20 mm/s. Final approach, trial lift and release retain 5 mm/s. The option leaves acceleration, horizontal speed and the 40 mm/s task ceiling unchanged. This profile has been checked offline only. See [the bench guide](CONTROL.md) for supervision and mode selection.

The supervised batch planner seeds the first inverse solution with measured joints. It uses each solution as the reference for the next sample, checks joint limits, rejects jumps above 0.17 rad and verifies each pose with forward kinematics. The controller must support reference joints (firmware 2.7.103 or newer). The standalone plan checks the full route with the controller. Automatic batches check the entry before START.

In the batch plan, `segments[].static_tcp_limits` counts warnings for future legs queried from the initial posture. The first leg and each live segment keep hard TCP checks. Planned moves resample from measured joints and stop on changed setup or drift. A successful plan still requires the applicable scene, contact, grasp and trial-lift checks.

### Supervised batch without a physics replay

Use `plan --scene-reference <baseline.json>` to compare a complete overhead scan with a reviewed site baseline and preflight the measured route. With the same problem and baseline, `run --batch-auto --scene-reference <baseline.json>` repeats preflight and requires one local `START`. After another scene check it automatically grasps, trial lifts, transfers and releases each part. The operator must supervise throughout. G2 active hold and measured TCP displacement do not independently verify that the part cleared the table or settled on its base.

For either command, `--resume-after <marker ID>` requires all parts through that ID to be at their design targets and all remaining parts at the reviewed pickup positions. It never resumes a suspended load or restores controller readiness. Inspect the actual scene after a stop before selecting the remaining work.

With `--measured-pickups`, the first scan supplies the pending parts' XY and yaw for this batch. The reference still supplies heights, fixed poses and identities. Completed parts are checked at their targets. The operator must review external clearance, including cables, before START. The next scan must match the pinned scan before dispatch. If `static_tcp_queried` is false for a future segment, its static count carries no measurement. The continuous joint checks and live TCP veto apply in both execution modes.

For automatic observation, the coarse pickup is a kinematic estimate. The actual transfer is planned after wrist-camera measurement. The independent static TCP query uses the current posture and cannot take a virtual predecessor. Querying a remote endpoint this way can reject reachable cross-table paths. Every live segment still requires a checked start, TCP checks and continuous joint and forward-kinematics checks.

On a seeded IK error 10 or a branch jump, adaptive continuous paths can refine up to three separate intervals per leg, with one computational midpoint per interval. If the SDK still fails, the planner tries the seven-joint tangent where available, then two nearby references along the null space of the controller's numerical FK Jacobian when well conditioned. All solutions must satisfy the joint limits, forward pose and original 0.17 rad step bound. The planner never commands these reference angles or midpoints. The firmware chooses the actual joint configuration during Cartesian motion.

Automatic measured batches screen the whole camera entry, including lateral motion after vertical clearance. A sampled geometric veto can trigger a fresh calibrated view of the same tag. At clearance height, the executor can change views once more only if the rejected stroke has sent no commands and the open gripper, pose, joints and controller checks pass. The new camera pose still requires fresh D435 measurement. The `observation_route_selected` event identifies each replacement. See [camera entry](CONTROL.md#空爪观察位选路).

For the Michelson `--smooth --speed-scale 2 --transit-only` profile, observation, transfer and empty retreat request 40 mm/s. Upper pickup descent, lift and upper placement descent request 20 mm/s. Final approach, trial and release remain at 5 mm/s or slower. C02 and M02 automatic runs check the full nominal IK/FK chain once per candidate. In `auto` and `auto-preview`, the controller previews the initial entry before START and each measured path during execution, including the loaded path after the trial lift.

Measured automatic batches screen long transfers, large turns and large sampled joint excursions before grasping. The planner tries synchronous rotation first, then earlier or later rotation and a bounded outward bend when a transfer point is rejected. For the active beam splitter it can combine different offsets and turn timing or take the opposite arc on a near half turn. The opposite arc requires a stop at the corner and preserves the desired final orientation. Check overhead clearance for up to 40 mm of additional lateral travel and rotation in either direction up to 195°. The planner has no full 3D model of the bench. Each trial lift starts a fresh solve. The selected stroke boundaries apply to firmware preview and dispatch alike. See [transfer planning](CONTROL.md#持件搬运选路) and the `transfer_route_selected` events. The new policy has only been tested offline.

For a supervised batch, `./run-c02 direct-preview` or `./run-m02 direct-preview` requests direct execution with camera previews. Use `direct` to omit the camera previews. Before START the read-only planner queries TCP limits along every leg of the first entry and verifies the collision settings and measured start. The batch report records `kinematics_checked`, `entry_tcp_steps` and zero `controller_steps`. After START and the matching rescan, each new path is sampled from measured joints, including a fresh loaded path after the verified trial lift. The controller may reject an actual command while carrying the part. The executor requests a stop on failure and does not retry the move or open the gripper. See [the bench guide](CONTROL.md) for the required protection settings and supervision.

Direct execution uses [firmware check-only requests](https://github.com/xArm-Developer/xArm-Python-SDK/blob/master/xarm/wrapper/xarm_api.py#L3862-L3904) for ID05 if a remote transfer or drop point fails the static TCP query. Prefer a grip that passes all static checks, then one that only needs a drop review. A remote transfer veto requires two complete firmware checks, one before pickup descent and another from the measured trial lift, even if the second static query clears. For this transfer the arm stops at the existing short waypoints (at most 220 mm apart) and verifies each leg from measured joints. A drop-only veto requires a second firmware check if the loaded path also encounters a veto. Live TCP checks remain mandatory. If the loaded chain cannot pass the checks below, the cycle stops with the part held.

The [continuous Cartesian path](https://github.com/xArm-Developer/ufactory_docs/blob/main/en/user_manual/ufactoryStudio/8.motion_characteristics.md) uses nonblocking commands. The planner uses radius zero at internal collinear points with matching rates and proportional rotation. It requests a full stop at the stroke endpoint. Execution uses the interpolation parameters frozen by the planner. The executor retains explicit corners, changes of rate, near-half turns, trial lift and unloading boundaries. Inspect `through_point_feedback` for sampled speeds near internal targets. Physical continuity still needs bench verification.

### C02 and M02 automatic batches

For a fresh five-tag run that must start with ID05, use `./run-c02 direct-preview --no-id04 --fast-z --staged-view --first-id05` under the supervision and clearance conditions in [CONTROL.md](CONTROL.md). This selects only feasible orders starting with ID05. It stops before START if ID05 already meets the tolerances or no such order passes. Other pending parts are still included. Never use this option to resume a suspended load.

From this directory run `./run-c02 check` or `./run-m02 check` for offline validation. Use `plan` to acquire a fresh six-tag scan and request a controller preview without motion. Use `auto-preview` for a fresh scan, planning and supervised execution with one local `START`. See [the bench guide](CONTROL.md) for setup and supervision. These commands use private files in `config/site/profiles`. To rebuild from the repository root with the local calibration and survey sources present, run `.venv/bin/python -B scripts/build_bench_profiles.py`, then `python3 -B scripts/package_control.py`. Keep the deployment archive private.

ID02 returns to the original top-tag target. Its receiving face points along ArUco +Y. The 4 mm optical offset is provisional. The operator specified a grip 40 mm below the wrist-measured top tag. The original 14.25 mm offset was too shallow. The new grip needs a supervised trial with the physical screen. Historical profiles with a fixed screen retain the four-part workflow.

The site override in `hardware/id1_pick_place/config/site/sources/michelson-1213/measured-id21` uses a base-frame ID21 top-tag height of 192.27 mm (200.27 mm above the table). `m02_tag21.py` reconstructs the median from six recorded D435 pregrasp measurements using the verified tool setup and the 40 mm tag-to-pinch offset. The archived nominal plane was 205.43 mm. The original survey and design targets remain unchanged. If the fixture or tag height changes, measure it again before using this profile. The 4 mm and 3° scene checks are independent of optical alignment.

On five-part profiles, the planner skips each part within both the 4 mm XY and 3° yaw tolerances and keeps its measured footprint as an obstacle. If all five qualify, it records a target check and exits without motion. Otherwise it considers up to 120 orders and ranks feasible candidates by estimated empty XY travel including the return. The spare cube may move between batches but stays at its first scanned position throughout the batch. The ordering model uses measured base occupancy and travel distance. When ID01 occupies the ID22 destination, the planner moves ID01 first. Cables are outside the model.

When ID04 has been removed from the work area, use `./run-c02 check --no-id04 --fast-z` for offline validation and `./run-c02 direct-preview --no-id04 --fast-z` for a supervised run. This selects ID05 and requires tags 01, 02, 05, 21 and 22 at all three scans. Detection of the removed cube stops the batch.

When both cubes are present, use `./run-c02 check --splitter-05 --fast-z` for offline validation and `./run-c02 direct-preview --splitter-05 --fast-z` for a supervised batch with ID05 as the beam splitter. ID04 remains a stationary obstacle. The original C02 profile and M02 are unchanged. The operator confirmed matching 80 × 80 mm bases, tag alignment and grip. This option preserves the separate tag planes for overhead localization and uses the D435 measurement for the 40 mm grip depth. Loaded operation of ID05 still needs bench verification.

The occupancy filter keeps a 5 mm gap. For the substitution it uses a 57 mm disk radius for each cube. The original profiles retain the larger allowance for the spare ID05. Check cable slack and tool clearance on site. The filter cannot detect snags, swept-volume collisions or unstable placement. The scan after START must still match, including skipped targets and the pending set. The resume commands also require ID21 at its target. They cannot restore a controller stop or resume a suspended load.

For vertical pickup at 400 mm with a 172 mm tool offset, the nominal xArm7 link dimensions give a radial upper bound of about 585 mm. The M02 planner warns within 15 mm of this bound because observed wrist-camera refinements have shifted estimated XY by up to about 14 mm. The warning is advisory. Actual reach depends on the controller model, joint configuration and approach path. The refined transfer gets continuous IK from measured joints, FK and limits checks and a separate firmware preview in the default mode. See the `plan_grasp` event for both camera positions and their difference. A rejected IK solution cannot authorize motion.

After the last successful release and retreat, the tool checks G2 and the unloaded setup, plans the return from the measured pose, then parks the TCP at (−159, −386, 400) mm in the base frame. This is a waiting pose based on a prior six-tag view. No automatic return runs on cancellation or failed placement. The final scan checks all five targets and, if present, the spare as observed at the start. Exit code 3 means that moves and parking completed but the final scan failed verification. Inspect the scene before another run.

## Single-Component Validation and Preview

```bash
./run-id1 check --part 22 --smooth
./run-id1 run --part 22 --smooth --step-by-step --preview
```

Enter `MOVE` at each step prompt. After the 30 mm trial lift, visually confirm that the object has cleared the table and is held securely, then enter `CONFIRM LIFTED`. Select the original ID 1 fixture with `--task task-id1.yaml`. Set the target and speeds for a standalone task in its YAML file.

For M02 use `./run-m02 auto-preview` from this directory to run a full batch with previews enabled. Standard `auto` keeps previews off. Open separate terminals for `./run-id1 view-hik` and `./run-id1 view-d435`. Both viewers read fresh JPEGs from the active run without opening any camera. While a pick-and-place task is active, a separate worker acquires the overhead images and D435 shares its existing RGB callback. Expect a waiting screen before START, between jobs, and after execution. Press Q or Esc to close a viewer.

Each run is saved under `logs/`. Find batch preflight results in `*-batch-plan/plan.json`. If the controller rejects a move, check the phase, target TCP pose, and speed. The pick-and-place `events.jsonl` records confirmations, measured speeds, grip checks, and trial-lift results.

- [Control engine and offline self-test](ENGINE.md)
- [Bench commissioning](docs/commissioning.md)
- [Calibration import and coordinate conventions](docs/calibration_import.md)

### Interpreting a speed retry

For an adaptive measured batch, a first-leg speed rejection (24) permits one identical check-only request after verifying the start pose, joint seed, controller readiness and tool setup. In direct mode this applies to the first clearance descent or the first lift after ID05's verified trial. While holding the part, the planner checks G2 status, current and opening against the trial grip. If 30 mm/s fails twice, the affected vertical stage can switch to 20 mm/s and the full review must restart from step one. Each speed allows only one identical recheck. A timeout, a later rejection, a change of state or a failed motion command stops execution. The controller never receives a retry of an actual motion command. The loaded entry retry has only been tested offline.

The number of rejected observation paths is a count. Inspect the per-path TCP and joint-limit reasons in the preflight event separately from the SDK preview subcode.

### MZI USB development

See the [six-part development guide](../../docs/mzi-usb-development.md) for the current layout, offline tests and deployment prerequisites.
