# IRMV V3 PICO bridge

The bridge turns a standing pose, PICO skeleton or motion clip into policy targets for the fixed-neck 25-joint IRMV V3. It does not train policies, select a robot deployment or authorize execution.

## Install

Linux, Git, `uv`, Python 3.10 and access to the [robot description](https://github.com/tianzong-cheng/irmv-humanoid-v3-description) over SSH are required. Run from this checkout:

```sh
bash scripts/setup.sh
source .venv/bin/activate
```

Setup fetches the three revisions in `configs/project.json` under `external/` and applies the local GMR and sim2real patches. No training checkout or automatic policy download. The generated MuJoCo scene lives under `artifacts/fixed-neck-v1/`. Calibration and the local simulator do not require the SDK.

**Live input only:** install and start [XRoboToolkit PC Service](https://github.com/XR-Robotics/XRoboToolkit-PC-Service), install the headset client and enable full-body tracking. Run `bash scripts/setup_pico_sdk.sh` on the receiver to build the Python binding (CMake and a C++ compiler required). The bridge starts and stops its own local capture process.

**Producer only:** use a matching [SDK](../irmv_humanoid_sdk) source and build with the CycloneDDS 11.0.1 prefix and IDL tools:

```sh
export IRMV_SDK_SOURCE=/absolute/path/to/irmv_humanoid_sdk
export IRMV_SDK_BUILD="$IRMV_SDK_SOURCE/build/sim"
bash scripts/setup_sdk_dds.sh
```

Use the activated environment; avoid exact dependency sync after installing the optional native bindings. Rebuild the bindings when changing SDK versions.

## Policy input

Supply a **self-contained ONNX v1** file from training. See the [full format, observation order, yaw alignment and exporter example](docs/superpowers/specs/2026-12-31-teleop-runtime-design.md#onnx-deployment-format-v1). There is no YAML fallback. Re-export older models. Do not commit weights.

- CPU, rank-one float32 inputs `proprio[810]`, `root_quat_hist[80]`, `ref_joint_pos[300]`, `ref_root[84]`; output `action[25]`.
- `metadata_props['irmv.teleop']` is JSON: `version=1`, `description_commit` matching the pinned revision, `physics_profile="fixed-neck-v1"`, `root_body="pelvis"`, `policy_dt_us=20000`, `history_steps=10`, `future_steps=[-1,0,1,2,3,4,5,6,7,8,9,10]`.
- `joint_names` defines the unique policy order for all 25 entries of `q0`, `action_scale`, `kp` and `kd`. Use finite values, valid default angles, positive scales and nonnegative gains. The bridge maps by name and applies `q0 + action_scale * action` once.

## Operator commands

```sh
irmv-teleop sim --policy policy.onnx --stand-only
irmv-teleop sim --policy policy.onnx --motion walk.npz --show-reference
irmv-teleop sim --policy policy.onnx --motion walk.npz --seconds 10 --no-viewer
irmv-teleop sim --policy policy.onnx
irmv-teleop producer --config run.json --policy policy.onnx --stand-only
irmv-teleop producer --config run.json --policy policy.onnx
irmv-teleop producer --real --policy policy.onnx
irmv-teleop calibrate --height 1.75
```

`--stand-only` bypasses XR and calibration entirely. Without it or `--motion`, the bridge starts standing and waits for a fresh **X** press. Allow the reference window to fill (nominally 260 ms). X toggles tracking, not SDK authority. Pausing after live tracking does not switch back to stand. Ctrl+C exits. `--seconds` bounds runs; `--log-format json` writes structured events to stderr and the result to stdout.

**Calibration:** on first use or incompatible geometry, enter your height in metres and confirm readiness. Stand still, legs straight, arms down, for the countdown and 60 fresh samples. Run `irmv-teleop calibrate` again when changing operators. Only successful capture replaces `$XDG_CONFIG_HOME/irmv-teleop/calibration.json` (default `~/.config/irmv-teleop/calibration.json`). No raw poses are saved.

**Local sim:** open the printed viewer URL (port 8080). Add `--show-reference` to overlay the reference in translucent blue for replay, live tracking or standing. Its pelvis follows the simulated pelvis in XYZ every frame, so you can compare joint poses and orientation without translation drift. This only affects the viewer.

The reference physics profile uses four 5 ms steps per action, description inertias and foot collisions, explicit armature and a 50 Nm actuator cap. It is not assumed equivalent to older training scenes. Live loss freezes physics; after a fall use **Reset simulation**. Headless tracking failures exit nonzero. Offline input is a numeric NPZ with scalar `fps`, string `joint_names[25]`, `joint_pos[T,25]`, `body_pos_w[T,B,3]`, `body_quat_w[T,B,4]` (pelvis first; SI, Z up, wxyz). Sampling uses simulation ticks, not wall time. Provide 512 resampled frames for a 10-second comparison. The viewer does not skip physics.

**Producer:** start the SDK runtime and application separately, first using the SDK simulation backend. Pass their `run.json`; relative `robot_instance` and `robot_model` paths resolve from their declaring files. DDS domain/interface, logical layout, limits, initialization target and 20 ms supervision period come from that deployment. Use logical joint control for parallel axes. Check pelvis-frame XYZ gyro and roll/pitch/yaw conventions independently before hardware use. The standing reference is the SDK initialization target, not the policy offset. A successful `ExternalTarget` write is not evidence of execution. Initialize and explicitly select the external feed in the SDK while standing, then press X. Only the SDK may authorize or reselect it.

On transient reference loss, only a currently owned, healthy live session may repeat its last position target for up to 350 ms from that live target. Explicit pause, ownership changes or invalid feedback invalidate the hold. The bridge never requests takeover. The SDK simulation exercises the same asynchronous path as hardware; it is not the local lockstep baseline.

**Installed Real SDK:** from a normal user terminal on the host, use `producer --real` instead of wrapping the bridge in `sudo ip netns exec`. It reads `/opt/irmv/etc/irmv/run.json` by default. For a different installation, `--config` takes precedence over `IRMV_CONFIG`, then `$IRMV_PREFIX/etc/irmv/run.json`. Use the same configuration as the running SDK. Add `--stand-only` to check standing without PICO.

`--real` uses `sudo` and `ip netns exec` to enter the existing `irmv-dds` namespace for the DDS worker, then runs it as the invoking user with the same Python interpreter. XR and calibration stay on the host. The bridge does not create the namespace, fall back to host DDS on failure, or arm the SDK. Without `--real`, `producer` requires `--config` and normally runs on the host.

If your deployment provides an authorized launcher, set `IRMV_DDS_LAUNCHER` to its executable path. With or without `--real`, it replaces the built-in sudo path and must enter `irmv-dds` and `exec` its arguments, preserving environment and filesystem access.

## Experiments and diagnostics

- `[WARNING]` PICO: no fresh frame for 80 ms, or five arrival intervals over 30 ms in one second. The binding exposes latest samples, not network packet counters or absolute latency.
- `[WARNING]` Control: one interval over 50 ms, or five over 25 ms in one second. This measures successful control ticks including target writes, not isolated ONNX runtime. Offline replay has no wall-clock deadline.
- `[ERROR]` identifies a failed operation. Persistent warnings are not repeated; recovery follows two healthy seconds. Private JSONL logs under `$XDG_STATE_HOME/irmv-teleop/events/` (default `~/.local/state/irmv-teleop/events/`) contain lifecycle, requests, state transitions and incidents, not frame dumps.

Run `python -m pytest -q` locally. The native DDS and Fake tests opt in via both SDK variables above; they never start hardware. For exporter parity set `POLICY` and `GOLDEN` to a matched v1 file and NPZ with the named inputs and `action`. Check parity, the simulation profile and ten seconds of matched motion before accepting a training baseline. Temporary test policies are not deployment evidence.
