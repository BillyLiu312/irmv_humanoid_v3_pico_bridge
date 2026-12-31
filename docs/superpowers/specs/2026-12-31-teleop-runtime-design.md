# IRMV teleoperation runtime and ONNX contract

Design for the fixed-neck, 25-joint IRMV V3. The bridge turns a motion reference and measured state into policy targets. It does not train a policy, authorize robot execution or replace the SDK watchdog. An operator should need one terminal for the bridge, not a separate publisher terminal. The SDK application and runtime remain separate.

## Operator interface

```sh
irmv-teleop producer --config run.json --policy policy.onnx
irmv-teleop producer --config run.json --policy policy.onnx --stand-only
irmv-teleop sim --policy policy.onnx
irmv-teleop sim --policy policy.onnx --stand-only
irmv-teleop sim --policy policy.onnx --motion walk.npz --no-viewer
irmv-teleop calibrate [--height METERS]
```

`producer` and `sim` default to live PICO. `--stand-only` never starts XR, reads calibration or opens a motion subscriber. It supplies a stationary reference to a running feedback policy, not constant motor commands. `--motion` is exclusive with `--stand-only` and is local to `sim`. Keep timed runs (`--seconds`), optional simulation viewing and machine-readable diagnostics. Do not auto-select an installed hardware deployment.

## Ownership and approaches

- **Selected:** one `producer` with two modes, one independent lockstep `sim`, and explicit `calibrate`. No old aliases. Use a supervised local publisher process for live input only. An operator-managed publisher supports remote hosts but complicates routine startup; inline IK would put capture jitter on the inference thread. Remote publisher management is outside this CLI.
- **Selected:** the SDK deployment, ONNX and description repository each own separate data. No duplicate layout file, training checkout, frozen model download or implicit YAML. A bundled training snapshot was convenient for replay but tied model changes to bridge releases.
- **Selected:** retain CPU MuJoCo. SDK-only simulation reduces code but mixes policy errors with DDS timing and asynchronous execution. Bridge replay is the numerical baseline; SDK simulation tests realistic integration. Neither validates real-world safety.

## Description and physics

Use `tianzong-cheng/irmv-humanoid-v3-description` as a pinned source dependency independent of an SDK installation. Initial candidate: `f1df30881991ddc33ce5fae8efd7ece7370d271f`, the inspected SDK submodule checkout. Resolve `irmv_v3_fixed_neck.urdf` and referenced meshes relative to that dependency. Never edit it or silently fall back to `artifacts/robot`. Build the MuJoCo scene reproducibly, preserve named links for GMR, and key generated caches by description content, conversion profile and MuJoCo version. Calibration requires no policy. Simulation requires no SDK.

**New baseline, not a historical equivalence claim.** The inspected URDF declares only foot collisions. The previous training snapshot retained separate full-body collision meshes, rubber hands and hip frames. Matching joint names is insufficient. Proposed `fixed-neck-v1` uses the description's inertias, axes, limits and declared collisions, a floating pelvis, floor, gravity -9.81 m/s², 2 mm initial foot clearance for standing and 5 ms implicitfast physics. Use the existing nominal position PD semantics, 50 Nm actuator saturation, zero passive damping/friction loss, armature 0.0358060596 kg·m² for arms, 0.0716121192 for ankles and 0.125579552 for waist/hips/knees. Preserve current scene solver and unit sliding friction. No external support. These are simulation settings, not SDK limits. Version any physics change. Record model, profile, policy and motion identities with results. A training exporter must attest to the same profile before a run can be called matched sim2sim; do not relabel an old policy to pass the check.

The reference scene is the authority for this profile. Training can use the generated scene or show equivalence against its named transforms, inertia, meshes, collision masks, joint/actuator properties and integration settings. Do not infer physical equivalence from `description_commit` alone. Keep visual meshes available for calibration even when rendering is disabled: measure robot height from the full posed visual envelope in the calibration stance and ground the feet using their collision meshes. Foot collision height is **not** robot height.

## ONNX deployment format v1

One self-contained ONNX file. Use ONNX Runtime CPU, fixed shapes, rank-one `float32` tensors without batch dimensions. Reject missing, extra, dynamic or incompatible graph I/O. Match by name.

| Tensor | Shape | Order and meaning |
| --- | --- | --- |
| `proprio` | `[810]` | 10 × 81: `q - q0` (25), `dq` (25), angular velocity in pelvis frame (3), unit downward gravity in pelvis frame (3), previous raw action (25) |
| `root_quat_hist` | `[80]` | 10 × 8: measured root orientation yaw-aligned to the reference, then corresponding reference root orientation at step -1 |
| `ref_joint_pos` | `[300]` | 12 × 25 absolute reference joint angles |
| `ref_root` | `[84]` | 12 × 7 reference pelvis world position XYZ and world orientation |
| output `action` | `[25]` | Raw dimensionless action in policy order; reference branch already in graph |

Use SI units, radians, right-handed Z-up world, unit quaternions `wxyz`, oldest frame first, frame-major flattening. Reset fills histories with the first observation, zero previous action and the yaw offset from measured to reference pelvis. Keep that offset fixed until the next reset. Do not advance history twice on the first tick. At 50 Hz, step -1 is current and step 0 is the next target. Live sampling uses 40 ms tolerance, hence a nominal 260 ms delay at step -1. No prediction. Compute `q_target = q0 + action_scale * action` elementwise exactly once. Reject non-finite observations, actions or targets.

Match the pinned `supermimic` yaw convention: project the local X axis onto XY when its projected norm exceeds 0.1, otherwise project local Z (negate if the world Z component of local X is nonnegative). Left-multiply measured orientation by reference yaw times inverse measured yaw at reset. Do not force positive quaternion scalar parts. Exported policies must handle equivalent signs of unit quaternions; check sign-equivalent inputs in exporter parity tests.

Store a single UTF-8 JSON object in the string-valued ONNX `metadata_props` key `irmv.teleop`. Other unrelated ONNX metadata is allowed. Required JSON fields:

| Field | Type and constraints |
| --- | --- |
| `version` | Integer `1` |
| `description_commit` | Full pinned description commit, 40 lowercase hex characters |
| `physics_profile` | String `fixed-neck-v1` |
| `root_body` | String `pelvis` |
| `joint_names` | Array of 25 unique active joint names; defines **policy** order |
| `q0` | 25 finite default angles in rad, within model limits |
| `action_scale` | 25 positive finite scales in rad per unit action |
| `kp`, `kd` | Each 25 finite nonnegative gains in Nm/rad and Nm·s/rad respectively |
| `policy_dt_us` | Integer `20000` |
| `history_steps` | Integer `10` |
| `future_steps` | Integer array `[-1,0,1,2,3,4,5,6,7,8,9,10]` |

All per-joint arrays follow `joint_names`; map explicitly by name to model and SDK order in both directions. No sign inference or aliases. Reject invalid schema, mismatched embodiment, incompatible periods and unsupported versions before starting capture or DDS output. Identify the file and failing field. Old ONNX files without metadata require re-export, not a guessed YAML fallback. Exporter example (the training side supplies the validated dictionary and `ModelProto`):

```python
import json
import onnx

props = {p.key: p.value for p in model.metadata_props}
props['irmv.teleop'] = json.dumps(contract, allow_nan=False, separators=(',', ':'))
onnx.helper.set_model_props(model, props)
onnx.checker.check_model(model)
onnx.save_model(model, 'policy.onnx', save_as_external_data=False)
```

## Live startup and recovery

1. Validate all static inputs first. Resolve `run.json` → `robot_instance` → `robot_model` relative to each declaring file. Only `producer` reads these. Derive DDS domain/interface, layout, model limits narrowed by deployment limits, initialization target and supervision period. Require logical joint coordinates for every parallel binding and respect binding order. Check units, joint sets, period and received `layout_id`; reject direct-motor layouts and conflicting DDS interface overrides. No manual domain or layout arguments. Require pelvis-frame XYZ angular velocity and XYZ roll/pitch/yaw in radians; a declared `imu_link` must be `pelvis`. SDK driver axes cannot be verified from link names. Independent IMU verification is a prerequisite for hardware use, not a claim of this software.
2. For live mode, read the current user's `$XDG_CONFIG_HOME/irmv-teleop/calibration.json` (default `~/.config/irmv-teleop/calibration.json`). Reject synthetic, corrupt, obsolete or wrong-geometry data. Bind calibration to geometry and calibration method, not policy weights. Preserve the straight-leg, arms-down capture instructions and existing stillness checks. Prompt for height in metres and readiness, count down and collect 60 distinct frames. `calibrate` forces the same workflow. Replace atomically only on success. Cancellation, timeout or missing interactive input must leave previous data intact and explain how to retry. Different operators must recalibrate.
3. Start one owned XR/GMR child and a private local ZMQ connection. Require a bounded handshake confirming XR binding initialization, IK setup and IPC readiness, not a connected headset, live skeleton or X press. Keep X initially paused. Loss of XR data while the child is healthy is recoverable body loss. Do not refresh sensor freshness merely by restamping a repeated pose. Keep capture and diagnostics off the policy timing path. On child failure stop publishing targets, report the cause and exit; always reap the child on cancellation, failure or parent shutdown.
4. With healthy feedback, `producer` first tracks the SDK initialization pose repeated over 12 frames, keeping ONNX `q0` independent. Offer fresh first actions until selected. Accept a new X activation after startup only, fill the complete window, reset history and align yaw. PICO X is not SDK authorization. Do not return to stand automatically after live tracking.
5. Preserve the strict reference checks (150 ms transport age/gap, monotonic freshness, ordering, retirement and complete interpolation coverage), feedback checks (100 ms), inference-time revalidation, process-lifetime target sequence and runtime identity. Explicit pause stops live targets immediately. Only a transient reference gap while owned in the same runtime/session/epoch with healthy feedback allows active position hold, bounded to 350 ms from the last live target. Never extend the deadline with holds. Stop on context change, lost feedback or expiry. Recovery needs a fresh window and never requests takeover. Write only `ExternalTarget`; SDK owns execution and damping.

For same-host SDK development, run both processes in the current namespace. For the packaged isolated SDK, keep XR in the host namespace and place only the DDS producer in the existing `irmv-dds` namespace through a deployment-provided authorized launcher. Use a private filesystem-backed IPC socket across namespaces, not TCP loopback. No implicit privilege escalation, network changes or fallback to host DDS. This requires launch support from the deployment, not a second user-managed publisher.

Preserve the current handoff rule: a new X after bridge startup can prepare live targets before SDK selection; operators should select standing first. Do not confuse ownership with reference selection. Reset policy history on runtime replacement or a new motion segment. Ownership loss invalidates holds but does not itself toggle X. With fresh live data, unarmed publication can resume without another X; after explicit pause a new X is required. Only SDK operator selection can restore execution after disengagement.

## Runtime health and event log

Design from the operator's two questions: is fresh motion arriving, and are control targets completing on time? `health.py` evaluates those two streams. `events.py` delivers sparse events. Neither module commands the robot, changes a deadline or decides whether to hold. No new service, command or threshold flags.

| Stream | Successful progress | Warn when either condition holds |
| --- | --- | --- |
| `INPUT` | First local observation of a distinct XR body sample | At least 5 completed intervals **over 30 ms** ending in the last second, or **80 ms or more** without a fresh sample |
| `CONTROL` | A policy tick completes with a successful target write to DDS or local simulation | At least 5 completed intervals **over 25 ms** ending in the last second, or a single interval **over 50 ms**, including unfinished work |

Use host monotonic timestamps, the rolling interval `(now - 1 s, now]` and bounded counters. Evaluate open gaps independently of the next completion. Start input timing after the first sample, control timing when regular inference is expected. Reset on intentional suspension or source change. Do not expect PICO during stand-only or replay. Do not score wall-time cadence in unpaced simulation, while waiting for prerequisites, during intentional pauses or while replaying a held target. Still report actual faults and state transitions.

The XR binding returns the latest body snapshot, not a packet counter. A repeated timestamp is not progress. Reset on timestamp rollback. With no reliable sample identity, state the limitation once and report explicit tracking loss; never infer loss from a stationary pose. These are observed gaps, not headset network loss or one-way latency. Control cadence includes scheduling and write time; do not label it ONNX execution time.

**Localize without adding timers.** Track only the current operation and last successful checkpoint. The capture process identifies XR read, IK and reference publication; the consumer identifies reference availability, SDK feedback, inference and target write. Tag explicit failures at their source. On a stall give the last observed checkpoint or outstanding operation, not a guessed root cause. If only the output is late, do not accuse the network or policy. A failure of an upstream prerequisite should not also produce a downstream missing-output warning. A successful DDS write is not proof of execution.

**Alert contract.** Print `[WARNING]` or `[ERROR]` followed by a space and one short sentence naming the affected operation and the specific fault or measured threshold violation. Keep the prefix even without color. No separate heading, impact statement or troubleshooting advice. Mirror the line in an open viewer. Alert once on entry, escalate immediately on actual failure, and report recovery with duration after two healthy seconds. No per-tick repeats. Ending a mode is not recovery.

```text
[WARNING] No new PICO body frame for 86 ms (limit: 80 ms).
[ERROR] IK returned non-finite joint positions.
[WARNING] 6 control cycles exceeded 25 ms in the last second.
[ERROR] Failed to publish ExternalTarget: DDS writer closed.
```

Record the same severity, component, operation and confirmed effects in the structured event. A threshold crossing alone does not prove disconnection. Log requests separately from outcomes; never infer a remote operator's key press from SDK feedback.

**Event-only evidence.** Write one private JSONL file per run under `$XDG_STATE_HOME/irmv-teleop/events/` (default `~/.local/state/irmv-teleop/events/`); show the path once. Each event has UTC time, monotonic elapsed time, run ID, category (`SYSTEM`, `REQUEST`, `STATE`, `HEALTH`), component, operation, level and reason. Add only relevant scalar context, such as mode, model identity, transition, threshold, observed value, effect or duration. Include startup/shutdown, calibration outcomes, requests, rejected or completed switches, ownership and hold transitions, faults and recovery. No healthy heartbeats, periodic summaries, per-frame arrays, motion files or target dumps. Calibration is application state, not a log. A quiet hour adds zero rows. Use one bounded asynchronous writer outside control locks. Surface overflow or disk failure once via stderr, count dropped events and bound shutdown drain time.

## Lockstep simulation and acceptance

Local `sim` uses the same observation, policy and target math, but writes MuJoCo PD directly. Each tick consumes one observation and advances exactly four 5 ms physics steps with one target. Viewer and pacing cannot skip or add simulated ticks. `--stand-only` uses ONNX `q0` as the fixed reference. Live starts standing and switches on X; freeze local physics on explicit live pause, loss of usable input or tracking failure. Resume with valid input and reset history; a fall requires explicit reset. No SDK authority semantics in this backend.

`--motion` takes an external NPZ in the existing `fps`, `joint_names`, `joint_pos`, `body_pos_w`, `body_quat_w` format (pelvis first). Resample by index at 50 Hz with quaternion SLERP, initialize pose and velocity from the clip and use consecutive 12-frame windows. Stop before incomplete windows. No live buffer, DDS, wall-time indexing or PICO. Compare reference, state, action and target traces in the test harness only, not in normal event logs or automatic captures. Compare repeated runs on the same CPU/software stack, with and without rendering. Separately check FK, joint signs, foot contacts, PD saturation and a training-supplied numerical reference before declaring a baseline validated.

Use an external training-supplied v1 policy, matched model profile, golden observation/action arrays and an NPZ long enough for 10 seconds plus lookahead (at least 512 resampled frames including the final comparison window). Compare actions with `atol=2e-4, rtol=1e-4`. Require 500 policy ticks and 2,000 physics steps, finite state, no tracking failure under existing height/tilt thresholds and repeatable action, target and state traces for that clip. Without matched inputs, report numerical acceptance as unverified, not passed.

Keep deterministic tests for schema, layout permutations, calibration lifecycle, child failures, mode isolation, yaw, pause, hold and recovery. Migrate opt-in SDK Fake tests to the new entry point and current schema. Use a controlled test input to interrupt body samples without killing the publisher, observe command timeout, same-process feed recovery and manual reselection. Test child death separately. Do not distribute a trained model, relax production checks or imply physical tracking from Fake adoption.

Keep a single English operator README linking to the ONNX contract. Remove duplicate language/deployment guides, historical reports, personal calibration snapshots from version control, stale layouts, bundle/download scripts and old CLI paths. Preserve local user assets. Internal module boundaries, private IPC addresses and cache layout are implementation choices.
