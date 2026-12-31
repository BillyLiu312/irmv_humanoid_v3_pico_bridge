# IRMV Pico / PartyMimic MuJoCo sandbox

GitHub package: [`irmv_humanoid_v3_pico_bridge`](https://github.com/BillyLiu312/irmv_humanoid_v3_pico_bridge).
See [standalone installation and hardware integration](irmv_humanoid_v3_DEPLOYMENT.md).
The bridge plus its Release bundle runs independently of the PartyMimic training repository.
The implemented robot backend is currently MuJoCo; an IRMV hardware SDK adapter is still required.

See [the Chinese runbook](README.zh-CN.md) for the full setup, controls, timing contract, and validation scope.

This directory reuses pinned EGalahad/sim2real motion buffering and `supermimic` observations, GMR IK, and the existing IRMV 25-joint ONNX. A CPU MuJoCo `RobotIO` replaces hardware. Policy: 50 Hz; physics: 200 Hz. Frozen assets and policy are installed from the Release bundle or copied from the original training checkout; the original training run is never edited.

Current version: `description_aligned_rubber_hands_s0_20261210`, release [`irmv_humanoid_v3_description_20261210`](https://github.com/BillyLiu312/irmv_humanoid_v3_pico_bridge/releases/tag/irmv_humanoid_v3_description_20261210). Joint/link names and three wrist signs follow description commit `42c884a`; the existing IRMV connectors, G1 rubber palms, collision meshes, inertia, hip frames, limits and gains are retained. Root body is `pelvis`; joints use the upstream `_joint` names. The ONNX and robot hashes are pinned together. Validation evidence is in `reports/validation.json`; live Pico and hardware capture remain unvalidated.

The same 40 complete IRMV motions are converted by exact name/sign mapping, with zero body-FK error over 441140 frames and identical contact distances on 902 samples. The policy is trained fresh with unchanged hyperparameters. Use the matching bundle, reference names and calibration fingerprint; old joint conventions or human calibrations cannot be mixed with this version. Keep or back up an existing `artifacts/` directory before installing the new bundle. Historical releases remain available.

```bash
bash scripts/setup.sh
bash scripts/demo.sh replay
# Or test synthetic body poses -> GMR -> ZMQ -> ONNX -> MuJoCo:
bash scripts/demo.sh synthetic
```

Open the printed browser URL on port 8080 (forward the port when remote). Both demos start the simulated policy automatically. The browser provides Reset, Start policy and Freeze simulation. Stop with Ctrl+C.

Separate processes:

```bash
uv run --frozen irmv-teleop publish --source replay --hz 50
uv run --frozen irmv-teleop sim --autostart --viewer --port 8080
```

For real Pico input on a Linux receiver, install XRoboToolkit PC Service, its Python binding, and calibrate full body tracking with leg trackers. `scripts/setup_pico_sdk.sh` is an optional local binding installer; it has not been run against a connected Pico. Then:

```bash
uv run --frozen irmv-teleop calibrate-pico --height 1.75
uv run --frozen irmv-teleop publish --source pico --hz 50 --viewer --port 8081
uv run --frozen irmv-teleop sim --viewer --port 8080
```

Use the operator's measured height. Recalibrate with straight legs and both arms hanging straight down. The 8081 preview follows live tracking even while the reference stream is paused. X toggles the stream; A initializes the virtual robot; A+B starts the policy; B freezes this sandbox. For a remote publisher add `--connect tcp://<publisher-ip>:28701 --controller-connect tcp://<publisher-ip>:5592` to the simulator. The fixed rubber hands have no trigger-controlled DOF.

The synthetic input derives human body targets from robot FK and is a numerical self-consistency test, not a human teleoperation validation. Synthetic calibration is rejected in live Pico mode. Live calibration uses height scaling and per-body offsets; human tracking and contact feasibility still require verification. IK has no contact/dynamics constraints.

Reference buffering intentionally delays execution to obtain future frames: 240 ms for motion step 0 and 260 ms for the policy's current reference f, before additional acquisition/network/compute overhead. No future motion prediction is used. Disconnects hold the last reference; this does not guarantee continued balance. Simulation initialization resets directly onto the reference, which cannot be assumed for hardware.

```bash
uv run --frozen python scripts/validate.py --video
```

Results: `reports/validation.json`. Preview: `reports/walk_preview.mp4`. Checks cover the ONNX golden sample, history/action feedback, timestamp slicing, torque saturation, malformed input, disconnect hold, synthetic IK, short unassisted MuJoCo rollouts, actual TCP ZMQ transport and viewer HTTP. These checks do not establish live Pico or hardware readiness.

`configs/project.json` pins the run and upstream revisions. `patches/` records small lazy-import changes to upstream dependencies. `artifacts/` holds frozen local assets and the floor scene; `uv.lock` pins the isolated Python environment. No motor SDK is installed or called by the simulator.

## SDK stand and PICO handoff

Start the SDK's `config/irmv_fixed_neck/pico_teleop_sim` simulation. From the
bridge directory, with the SDK DDS bindings [set up](README.zh-CN.md#作为-sdk-外部-producer-运行可选), run

```bash
.venv/bin/irmv-teleop sdk-stand \
  --config ../irmv_humanoid_sdk/config/irmv_fixed_neck/pico_teleop_sim/run.json
```

The frozen teleop policy runs at 50 Hz with the SDK's `application.initialization.target_position`
from `--config` repeated across all 12 reference frames. Joint angles are matched
by name. The policy keeps its trained `q0` for observations and action scaling. It uses live SDK joint and IMU feedback and
sends `q0 + action_scale * action` with policy PD gains in SDK joint order.
The stand reference stays fixed until handoff, but the targets change. The pinned
ONNX bundle is required by default. Standing works without a PICO publisher.
Each pre-takeover prediction
starts with fresh history. Once the SDK reports this producer as owner, the
policy retains action history. Invalid or stale feedback pauses publication.

For live tracking, run the updated `irmv-teleop publish --source pico --hz 50`
in another terminal after calibration. The default publisher address is
`tcp://127.0.0.1:28701`. Use `sdk-stand --connect tcp://<publisher-ip>:28701`
for a remote publisher with a synchronized clock. Wait for SDK takeover and
stand upright, then press **X** from PREVIEW ONLY. If the publisher was already
live when you started the bridge, press X to pause it first.

Stand targets continue while the first complete motion window fills (about
260 ms at 50 Hz). Before the first live prediction, the policy aligns the SDK
IMU yaw with the PICO root yaw in its observations. Subsequent turns are tracked
relative to that heading. Pressing X again pauses publication immediately.
A fresh segment realigns yaw before resuming.

During live SDK tracking, a brief PICO reference interruption triggers a
warning. While feedback stays fresh and healthy and the same producer owns
the same runtime, session and epoch, `sdk-stand` sends the last live joint
positions at 50 Hz with zero velocity and feed-forward torque and the same
PD gains. This is an active position hold. It can exert torque and cannot
guarantee balance. The hold expires 350 ms after the last live target.
Repeated resets cannot extend it. On expiry publication stops and the SDK
watchdog remains in effect. SDK takeover and shutdown remain separate controls.

Compare `reports/sdk-stand-*.jsonl` with the publisher capture using
`wall_ns` and `publish_t_ns`, or use `monotonic_ns` for SDK timing on the
same host. Look for `hold_started`, `hold_recovered`, `target_gap` and
`stream_paused`. Publisher captures include the raw body timestamp,
unchanged-body age in ms and the reason and duration of a gap on recovery.
The raw body timestamp may use a different clock.

To evaluate another ONNX policy with the same `proprio[810]`,
`root_quat_hist[80]`, `ref_joint_pos[300]`, `ref_root[84]` inputs and
`action[25]` output, pass `--policy /path/to/policy.onnx`. A same-stem `.yaml`
beside the selected ONNX is used when present; otherwise the frozen
`artifacts/policy/irmv_wbc.yaml` supplies the joint names and action scales.
An explicit `--policy` skips the pinned frozen-policy digest check but still
validates the robot assets and ONNX input/output contract.

The simulation profile uses domain 225. Use `--domain` for a launcher override.
In the SDK application, press `d` for Damping, then `i` and wait for Ready.
Once the bridge reports STREAMING, press `t` to select External. Check for
`external=owned`. Switch back to Damping before stopping the bridge with
Ctrl+C. For a timed feed test, add `--seconds 10`. Test in simulation first. The policy can
command substantial joint corrections even with a stationary reference.

### Packaged SDK with isolated DDS

The packaged real SDK runs in the `irmv-dds` network namespace. Its loopback
interface is separate from the host's, even on the same DDS domain. For an
approved, supported bench test, use the **installed** configuration of the
active SDK session. From the bridge directory, stop any previous producer and run

```bash
sudo ip netns exec irmv-dds sudo -u "$(id -un)" -- \
  "$PWD/.venv/bin/irmv-teleop" sdk-stand --config /opt/irmv/etc/irmv/run.json
```

The inner sudo runs the bridge as your regular user. This starts publishing
targets when feedback is valid. Check for STREAMING and a single eligible
producer before requesting External from Ready. The SDK defaults to lowercase
`g` when `input.bindings.start_external` is omitted. Follow the SDK's bench
procedure for takeover and shutdown. The simulation profile uses different
positions, limits and bindings.
