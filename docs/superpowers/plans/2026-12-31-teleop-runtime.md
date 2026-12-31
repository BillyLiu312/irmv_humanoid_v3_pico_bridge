# IRMV Teleoperation Runtime Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run standing, live PICO tracking or deterministic replay from one terminal without a bundled training snapshot.

**Architecture:** Use one description-derived model and one validated ONNX interface. Local MuJoCo owns a synchronous policy/physics loop; the external producer reads SDK feedback and offers unarmed targets. Only live modes supervise a local capture process.

**Tech Stack:** Python 3.10–3.12, NumPy, SciPy, MuJoCo 3.11.0, ONNX Runtime 1.23.2 CPU, pinned GMR and sim2real, ZMQ, optional XRoboToolkit and SDK CycloneDDS 11.0.1.

**Spec:** [Approved runtime design and ONNX v1 contract](../specs/2026-12-31-teleop-runtime-design.md)

## Global Constraints

- Only `irmv-teleop producer`, `sim` and `calibrate`. No compatibility aliases or implicit model/YAML selection.
- Fixed-neck IRMV V3, 25 logical joints, `pelvis`, SI units, `wxyz`. No hip correction, hand replacements or additional robot collision geometry. Armature belongs to Bridge Sim.
- Keep the SDK independent. Never write `JointCommand`, acquire authority or change SDK safety checks. Do not launch hardware as a test.
- No committed policies, generated scenes, user captures or private calibration data. Preserve local data and external checkouts. English operator documentation only.
- Each task is a scoped test/commit unit. Use `uv run --frozen python -m pytest -q` for the test paths below. Add the named cases before implementing; run the indicated checks after the task edits. Use selective commits only.

## Review Focus

1. A reordered policy or SDK joint array must not swap controls even when dimensions match.
2. A foot-only collision model must not turn calibration height into foot thickness.
3. Cancelling recalibration must not destroy an existing calibration or start tracking.
4. An XR data gap and a dead publisher must not be treated as the same event.
5. A slow viewer must not change the reference indices, action history or physics trace.

---

## File boundaries

Under `src/irmv_teleop/`, `description.py` builds the model; `robot.py` owns geometry and MuJoCo IO; `contract.py` validates the external policy; `policy.py` owns inference. `deployment.py` resolves SDK files. `retarget.py`, `publish.py` and `motion.py` own XR/IK, the supervised source and reference windows respectively. `sdk_producer.py` and `runtime.py` are the only policy drivers. Keep CLI parsing in `cli.py` and DDS wire handling in `sdk_dds.py`. Tests live under `tests/`. No new generic backend or plugin layer.

### Task 1: Reproducible description-based geometry

**Files:** Create `src/irmv_teleop/description.py`, `tests/test_description.py`; modify `scripts/setup.sh`, `configs/project.json`, `src/irmv_teleop/{paths,robot,retarget}.py`.

**Interface:** `description.scene_path() -> Path`, `RobotModel()` with `names`, `bodies`, `model`, `cfg`, `limits`, `calibration_fingerprint`, `fk()` and policy-independent neutral pose.

- [ ] Add `test_left_hip_axis_in_pelvis` with `assert_allclose(axis, [0, sqrt(3)/2, -0.5], atol=1e-9)` at zero and check the hip-roll origin relative to pitch is `[0.0002, 0.0201339745962154, -0.0710025773880711]` m in pelvis axes. Check nonzero downstream FK against the source URDF. `test_height_uses_visual_envelope` asserts `height > 1.0` and `abs(lowest_foot_z - 0.002) < 1e-6` in the calibration stance.
- [ ] Pin `tianzong-cheng/irmv-humanoid-v3-description` at `f1df30881991ddc33ce5fae8efd7ece7370d271f` alongside existing dependencies. Reuse an exact local checkout, reject a mismatch. Generate the `fixed-neck-v1` scene from `irmv_v3_fixed_neck.urdf` and referenced meshes; retain named frames and visual meshes. Key the cache by source content, profile and MuJoCo version, publish atomically. Load this scene in both GMR and MuJoCo.
- [ ] Set armature by joint name: arms `0.0358060596`, ankles `0.0716121192`, waist/hips/knees `0.125579552` kg·m². Preserve the spec's implicit PD, 50 Nm cap, solver and ground settings. Test all 25 assignments, `assert (m.nq, m.nv, m.nu) == (32, 31, 25)`, the unmodified hip frames and no added robot collision links. Check geometry works with no policy or SDK.
- [ ] Run `tests/test_description.py`; require all geometry, contact and actuator checks to pass. Commit `feat: derive the fixed-neck reference scene from robot description`.

### Task 2: External ONNX contract and policy state

**Files:** Create `src/irmv_teleop/contract.py`, `tests/test_policy_contract.py`, `tests/conftest.py`; modify `src/irmv_teleop/{policy,robot,paths,motion,cli,runtime,sdk_producer}.py`, `tests/{test_contract_and_control,test_sdk_reference,test_sdk_producer}.py`, `pyproject.toml`, `uv.lock`.

**Interface:** `load_policy(path: Path, robot: RobotModel) -> PolicyModel` holds one CPU session and validated v1 metadata in policy order. `TrackingPolicy(robot, io, reference, *, policy: PolicyModel).target(reference)` returns `(raw_action, q_target)` in policy and robot order respectively. `step()` writes robot-order targets and gains only to simulation.

- [ ] Generate a small input-dependent ONNX in a temporary test directory with `onnx` as a test-only dependency. `test_permuted_policy` compares `q_target` by name against `q0 + action_scale * action`, including a non-identity permutation, and asserts second-tick previous action equals the original raw action. Verify zero history on reset, yaw alignment and all four observation arrays.
- [ ] Add rejection cases for absent/malformed `irmv.teleop`, unknown version, mismatched model/profile, duplicate names, bad lengths, non-finite values, invalid bounds, wrong I/O types, extra inputs and dynamic or batched shapes. Ensure an adjacent YAML cannot rescue an invalid model.
- [ ] Validate all rows of the spec's metadata and tensor tables explicitly, not via `assert`. Precompute joint maps. Use policy `q0`, gains and scales, never SDK initialization values as training offsets. Keep the pinned observation semantics; reject bad outputs before writing. Remove frozen-policy constants and YAML fallback, migrating consumers to explicit policy loading as part of the cutover.
- [ ] Switch all inference call sites to require the explicit model in this task, before merging CLI modes. Move geometry-only fixtures to `RobotModel` and share the temporary policy fixture via `tests/conftest.py`. Run `tests/test_policy_contract.py tests/test_contract_and_control.py tests/test_sdk_reference.py tests/test_sdk_producer.py`; require numerical, schema and time-window checks to pass. Commit `feat: validate and run self-contained ONNX v1 policies`.

### Task 3: Automatic calibration and owned live input

**Files:** Modify `src/irmv_teleop/{paths,publish,retarget,motion}.py`; create `tests/test_live_input.py`.

**Interface:** `ensure_calibration(robot, *, force=False, height=None) -> Path`; `live_reference(robot)` is a context manager yielding a supervised `MotionStream` with startup activation cutoff and health checks.

- [ ] Test missing, corrupt, synthetic, incompatible and valid calibration under a temporary XDG directory. `test_cancel_preserves_calibration` asserts `path.read_bytes() == original` after cancellation, timeout or movement. A policy-only change must not prompt. Noninteractive missing data must return an actionable error.
- [ ] Implement the prompt and forced calibration workflow. Validate height in metres, confirm readiness, wait three seconds, collect 60 distinct still frames and atomically replace only validated data. Use the full visual height from Task 1. Keep raw measurements out of version control.
- [ ] Use private ZMQ `ipc://` in a user-only temporary directory. Start a child without inheriting DDS entities. Require initialization acknowledgement within a finite deadline, not an X press. Suppress repeats using the XR sample identity; keep preview, pause and first-frame markers. No standalone public publisher command.
- [ ] `test_gap_vs_child_exit` checks live child with missing frames can recover, child failure stops the parent with a diagnostic, Ctrl+C reaps the child and removes IPC. Cover initialization failure and a lost first X packet. Run `tests/test_live_input.py tests/test_sdk_reference.py`; require all lifecycle and segment tests to pass. Commit `feat: supervise PICO capture and prompt for compatible calibration`.

### Task 4: Unified SDK producer

**Files:** Create `src/irmv_teleop/deployment.py`, `tests/test_deployment.py`; modify `src/irmv_teleop/{cli,sdk_producer,sdk_dds}.py`, `tests/{test_sdk_producer,test_sdk_dds}.py`.

**Interface:** `load_deployment(config: Path, robot: RobotModel) -> Deployment`; `run_producer(*, config: Path, policy: Path, stand_only: bool, seconds: float, log_format: str) -> dict`.

- [ ] Test paths relative to each declaring JSON, nonidentity joint and binding order, narrowed position bounds, bad IMU link, direct-motor bindings, DDS conflicts and non-20000 µs periods. `test_stand_only_without_xr` asserts repeated SDK reference angles while measured feedback changes the inferred target. No XR, calibration or subscriber dependency in this mode.
- [ ] Resolve the SDK schema and bind `domain` and `interface` before DDS initialization. Validate feedback layout and logical joint axes. Preserve the deployment namespace boundary: host XR and private filesystem IPC, DDS worker launched in the deployment's authorized namespace when configured. Fail clearly if selected isolation cannot be established; no automatic privilege escalation or host fallback.
- [ ] Replace both SDK entry points with `producer`. Start from `StandReference`, reuse one session, reset history for new segments/runtime and pre-ownership predictions. Use Task 3 only for live mode. Retain 50 Hz cadence, 100 ms feedback and 150 ms reference checks, atomic pre-write guard and active hold strictly below 350 ms since the last live target. Explicit pause, lost ownership or stale feedback cannot prolong hold. Preserve process ID and sequence rules.
- [ ] Run `tests/test_deployment.py tests/test_sdk_producer.py tests/test_sdk_dds.py tests/test_sdk_reference.py`; require the relevant unit checks to pass, reporting native opt-in results separately. Commit `feat: unify standing and live external targets under producer`.

### Task 5: Independent lockstep simulation and CLI cutover

**Files:** Modify `src/irmv_teleop/{runtime,cli,robot,motion,publish}.py`; create `tests/test_lockstep.py`, `tests/test_cli.py`.

**Interface:** `run_sim(*, policy: Path, motion: Path | None, stand_only: bool, viewer: bool, seconds: float, output: Path | None) -> dict`. `sim` never opens the SDK.

- [ ] `test_slow_viewer_does_not_change_trace` compares state, target, action and reference arrays for identical input across viewer pacing. Assert `physics_steps == 4 * policy_steps` and step -1 advances exactly one frame per tick. Test short clips, final complete comparison window, `--motion` versus `--stand-only` exclusion and no XR in either mode.
- [ ] Consolidate local replay and streaming around one tick: sample, infer, write PD, advance four 5 ms physics steps, compare and record. Use `q0` for standing. Select external NPZ by index with SLERP and clip initial velocities, never by elapsed wall time. Live uses Task 3; freeze on pause, unavailable live window or tracking failure. Require explicit reset after falling. Do not let viewer or pacing skip physics.
- [ ] Register only the six invocation forms in the spec, including forced `calibrate`. Check help, clean cancellation, timed termination and failure exit codes. Keep numerical trace comparison inside the test harness. Run `tests/test_lockstep.py tests/test_cli.py tests/test_contract_and_control.py tests/test_fps.py` and exercise the real viewer using a local simulation. Commit `feat: consolidate deterministic and live simulation under sim`.

### Task 6: Two health signals and actionable events

**Files:** Create `src/irmv_teleop/{health,events}.py` and `tests/{test_health,test_events}.py`. Replace `src/irmv_teleop/fps.py` and `tests/test_fps.py`. Modify `src/irmv_teleop/{cli,publish,retarget,motion,runtime,sdk_producer}.py` and `tests/{test_live_input,test_lockstep,test_sdk_producer}.py`.

**Interface:** `HealthMonitor.observe(stream: str, now_ns: int) -> None` for `INPUT` or `CONTROL`, `HealthMonitor.poll(now_ns: int) -> None`, `EventLog.emit(category: str, component: str, operation: str, level: str, reason: str, **context) -> None`. Use the spec's two timing rules only. Keep operation names for attribution, not additional metrics.

- [ ] `test_input_gap` checks duplicates, stationary fresh samples, absent timestamps, clock regression and a missing next frame at 79/80 ms. In `(now - 1 s, now]`, four delayed arrivals do not warn; five do. Exactly 30 ms is not late. Never report device packet loss or absolute latency from local polling.
- [ ] `test_control_tick` counts only completed policy ticks with successful writes. Check 25 and 50 ms boundaries, five intervals over 25 ms in a second, and an unfinished tick over 50 ms. Exercise windows crossing one second, replay, stand-only, intentional pause, hold and waiting for upstream data. Poll independently from the timed work. No cascaded output alarms when control is intentionally suspended.
- [ ] `test_actionable_incident` injects XR loss, IK rejection, missing reference, invalid SDK feedback, inference failure and a failed write separately. Assert the terminal and viewer show `[WARNING] ` or `[ERROR] ` even without color, followed on the same line by one short sentence with the operation and specific fault or measurement. No separate heading, consequences or advice. Keep matching severity and confirmed effects in JSONL. Test one warning, immediate escalation, no repeated spam, one recovery after two healthy seconds, and no false recovery on mode exit.
- [ ] `test_sparse_events` uses a virtual hour at 50 Hz with zero extra rows. Check `SYSTEM`, `REQUEST`, `STATE`, `HEALTH` records, request/outcome order and bounded writer failure handling. Replace periodic console and file reports; remove automatic body and trajectory capture. Keep numerical comparison in the test harness and use independent DDS observations for Fake acceptance.
- [ ] Run `tests/test_health.py tests/test_events.py tests/test_live_input.py tests/test_lockstep.py tests/test_sdk_producer.py`. Verify visible alerts in a terminal and local simulation viewer. Commit `feat: localize input and control incidents with sparse events`.

### Task 7: Evidence, migration and English documentation

**Files:** Modify `tests/{sdk_fake,test_sdk_replay_e2e}.py`, `scripts/{setup,setup_sdk_dds,setup_pico_sdk}.sh`, `README.md`, `.gitignore`, `pyproject.toml`, `uv.lock`, `configs/project.json`; remove obsolete `src/irmv_teleop/bundle.py`, `scripts/{demo.sh,irmv_humanoid_v3_artifacts.py,irmv_humanoid_v3_download_artifacts.sh,render_bridge_validation.py,validate.py,verify_standalone_release.py}`, `README.zh-CN.md` and both `irmv_humanoid_v3_DEPLOYMENT*.md` guides.

**Interface:** `README.md` is the sole operator guide. Link the v1 format and exporter example; list external prerequisites, exact commands, calibration, ownership, active hold, isolation, health thresholds, event log location and measurement limitations.

- [ ] Replace bundled manifest/held-clip dependencies in Fake tests with a controlled, physically bounded 25-joint fixture using the installed SDK Fake schema, private domain and reversed logical order. Use test-only XR input through the child. Prove unarmed standing, manual selection, X handoff, input loss without child death, timeout to Damping, recovery without takeover and explicit reselection. Check a distinct child-death case. Do not widen real limits.
- [ ] Remove all frozen training-run and release wiring. Retire `configs/irmv_fixed_neck.layout.json`, `configs/xrobot_to_irmv.synthetic.json`, `configs/xrobot_to_irmv.before-knee30.json` and the six tracked historical report files from version control. Preserve private captures, calibration snapshots and local weights on disk. Update setup and dependency locks, keep the two upstream patches, and document the absence of implicit policy downloads. No `prepare`, `replay`, `publish`, `sdk-stand`, `sdk-producer` or `calibrate-pico` aliases.
- [ ] Run `tests/test_sdk_dds.py tests/test_sdk_replay_e2e.py` with `IRMV_SDK_SOURCE` and `IRMV_SDK_BUILD` set for Fake only. Require observed feed/adoption equality and timeout evidence. Check `uv run --frozen irmv-teleop --help` and the three subcommand help screens against the README.
- [ ] With a matched training export and golden data, compare action parity (`atol=2e-4`, `rtol=1e-4`) and run `uv run --frozen irmv-teleop sim --policy "$POLICY" --motion "$MOTION" --seconds 10 --no-viewer` with at least 512 resampled frames. Require 500 policy ticks, 2,000 physics steps and no failure. Record missing external inputs as unverified, never substitute old weights or claim hardware validation. Commit `refactor: retire frozen deployment tooling and document the three commands`.
