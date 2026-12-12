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
