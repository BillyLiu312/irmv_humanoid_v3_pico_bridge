# irmv_humanoid_v3 standalone deployment

The two repositories preserve training/controller sources and the online bridge separately. A runtime machine needs this bridge and its matching Release bundle. The PartyMimic repository maintains training, retargeting, export and robot asset provenance.

| Component | Location |
| --- | --- |
| Training and controller sources | https://github.com/BillyLiu312/irmv_humanoid_v3_partymimic |
| Pico, IK, buffering, ONNX inference and MuJoCo backend | https://github.com/BillyLiu312/irmv_humanoid_v3_pico_bridge |
| Frozen runtime bundle | This repository's `irmv_humanoid_v3_description_20261210` Release |

## Install on a new machine

Requirements: Linux, Git, Python 3.10 through 3.12, uv and GitHub access to the repositories and Release.

```bash
gh auth login
gh auth setup-git
gh repo clone BillyLiu312/irmv_humanoid_v3_pico_bridge
cd irmv_humanoid_v3_pico_bridge
bash scripts/setup.sh
uv run --frozen python scripts/validate.py
bash scripts/demo.sh replay
```

Setup checks out pinned sim2real/GMR revisions, applies the recorded patches and installs locked Python dependencies. When the original training run is absent, it downloads the bundle. Installation checks the archive SHA256 pinned in `configs/project.json` and every bundled file. `artifacts/` stays outside Git; the default replay is loaded from `artifacts/motions/`.

Alternatively, download `irmv_humanoid_v3_description_20261210_deploy.tar.gz` from the versioned Release using a browser and copy it to the target machine:

```bash
python3 scripts/irmv_humanoid_v3_artifacts.py install /path/to/irmv_humanoid_v3_description_20261210_deploy.tar.gz
bash scripts/setup.sh
```

The bundle includes the ONNX, YAML, numerical sample, SDK manifest, frozen URDF/MJCF, meshes, parameters, scene and one default walk replay. ONNX alone is insufficient for this bridge. Use `--motion /path/to/clip.npz` for other clips. Live Pico input does not need the training motion library.

## Real Pico and robot integration

See the [main runbook](README.md) for Pico PC Service, Python binding, full body calibration and networking. Run `calibrate-pico` before `publish --source pico`. The `sim` command always controls MuJoCo.

An IRMV hardware backend has not been implemented. Implement `RobotIO.read_state()` and `RobotIO.write_command(q_target, dq_target, tau_ff, kp, kd)` to connect `TrackingPolicy` to real motors. Simulation reset/start/freeze cannot be assumed to work on hardware. SDK joint order, signs, zero offsets, units, IMU installation transforms and lower-level control frequency must come from the actual hardware interface; this package does not supply those values.

The policy joint order and training parameters are in `artifacts/policy/irmv_wbc.sdk_manifest.json`. Inputs are one-dimensional float32 `proprio[810]`, `root_quat_hist[80]`, `ref_joint_pos[300]`, `ref_root[84]`; output is `action[25]`. Run inference at 50 Hz and compute targets as `q0 + scale * action`; the reference branch is already inside the graph. Buffering delays the current reference by 260 ms; disconnects hold the final reference. Hardware integration must provide startup transitions, emergency stopping, limits and disconnect handling.

## Optional SDK external producer

The frozen policy can also run as an independent SDK producer: `irmv-teleop sdk-producer` reads RobotState and the ZMQ reference, runs ONNX and publishes unarmed `ExternalTarget` samples on `irmv/v1/external_target` whenever both inputs are fresh. It holds no session or epoch and never writes `joint_command`. Start the SDK first or the producer first; after the SDK reaches Ready, the operator's `g` key makes one selection among currently eligible sources and asks the runtime to enter External. A reference-only loss stops new samples and lets the runtime fall back to Damping on its command timeout; recovery resumes the same process-lifetime sequence but never re-enters External without another `g`. See the Chinese runbook's SDK producer section and `tests/test_sdk_replay_e2e.py` for the exact setup, controls and evidence.

Pass the shipped `configs/irmv_fixed_neck.layout.json` to `--layout`: it carries the 25 SDK joint names in the order of `config/irmv_fixed_neck/model.json`, with `layout_id` `e7b40c9a716e3e478f5705d6e86162600d8c4cace38dd3c0a0c285ec6b916033`. The current policy (`description_aligned_rubber_hands_s0_20261210`) is trained with the same description, so its `policy_joint_names` are identical and in the same order: the producer only reorders by name and checks `layout_id`, with no alias or sign mapping. Any new robot or policy must still present the same name set and `layout_id`, or the producer refuses to start.

## Provenance and validation scope

Frozen run: `description_aligned_rubber_hands_s0_20261210`. ONNX and robot hashes are pinned in `configs/project.json` and the bundle manifest. Names and three wrist signs follow description `42c884a`, rooted at `pelvis`. The existing 25 active joints, fixed neck, IRMV connectors, G1 rubber palms, collision meshes, inertia, hip frames and gains are retained. Back up old artifacts before upgrading and regenerate human calibration for the new model fingerprint.

Numerical, short physics rollout, TCP ZMQ, synthetic IK and viewer checks are recorded in `reports/validation.json`. They do not validate live Pico or hardware. Training evaluation evidence is under `deploy/irmv_humanoid_v3_description_20261210/` in the controller repository.

The standalone installation check is recorded in `reports/irmv_humanoid_v3_standalone_validation.json`: an isolated Python environment, installed Release archive and no sibling PartyMimic training directory. Pinned upstream dependency checkouts were reused from the local cache.

The default replay derives from LAFAN1 through G1 and IRMV retargeting: https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset , CC BY-NC-ND 4.0 source terms. It receives no new license from this repository. Robot and G1 components retain their provenance; this research snapshot does not relicense meshes or weights.
