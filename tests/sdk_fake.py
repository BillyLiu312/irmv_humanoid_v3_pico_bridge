"""Deterministic 25-joint Fake deployment for the external-producer acceptance.

The fixture is derived from the frozen PartyMimic policy assets, not from the
SDK's two-joint demonstration: the ordered joint names, default angles, gains,
limits and action scales come from ``artifacts/policy/irmv_wbc.sdk_manifest.json``
and the reference start state comes from the frozen motion clip.  The SDK
deployment is written in a private directory so a test never touches a shipped
configuration.

The joint layout is deliberately not the identity: ``layout.json`` names the
SDK's logical joints in reverse policy order, and the model, scenario and
initialization maps use that order.  A producer that assumes the policy order
therefore cannot pass the acceptance; it has to map by name.

The initial pose is the first frame of the frozen replay.  The first ONNX frame
is evaluated here, from that same measured state, to check that the deployment's
continuity bounds accept the policy's first command instead of silently
rejecting it.  Bounds are derived per joint from that measured command, never
relaxed below the SDK's demonstration values.
"""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

import numpy as np

POLICY_JOINT_COUNT = 25
# The Fake backend's feedback is the frozen replay's first pose and stays still.
# The reference publisher therefore plays that same first frame as a held clip:
# a moving walk would leave the static feedback far behind before the first
# authorization, and its later frames would be outside any honest continuity
# bound.  The clip keeps the frozen names, order, frame rate, root pose and
# timestamps; only its joint trajectory is held.
REFERENCE_FRAMES = 4000


def sdk_environment() -> tuple[Path, Path]:
    """The explicit SDK source and build/prefix the acceptance runs against."""

    source = os.environ.get("IRMV_SDK_SOURCE")
    build = os.environ.get("IRMV_SDK_BUILD")
    if not source or not build:
        raise RuntimeError(
            "The end-to-end acceptance is opt-in: set IRMV_SDK_SOURCE and "
            "IRMV_SDK_BUILD to an SDK checkout and its built binaries."
        )
    source_path = Path(source).resolve()
    build_path = Path(build).resolve()
    if not (source_path / "protocol" / "execution.idl").is_file():
        raise RuntimeError(f"IRMV_SDK_SOURCE is not an SDK checkout: {source_path}")
    if not build_path.is_dir():
        raise RuntimeError(f"IRMV_SDK_BUILD does not exist: {build_path}")
    return source_path, build_path


def sdk_binaries(build: Path) -> dict[str, Path]:
    """Resolve the two SDK peers from a build tree or an install prefix."""

    candidates = (build / "bin", build)
    result: dict[str, Path] = {}
    for name in ("application", "robot_runtime"):
        for directory in candidates:
            path = directory / name
            if path.is_file() and os.access(path, os.X_OK):
                result[name] = path
                break
        else:
            raise RuntimeError(
                f"IRMV_SDK_BUILD does not contain an executable {name}: {build}"
            )
    return result


def _finite(values, note: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (POLICY_JOINT_COUNT,) or not np.isfinite(array).all():
        raise ValueError(f"{note} must be {POLICY_JOINT_COUNT} finite values")
    return array


def _manifest() -> dict:
    from irmv_teleop.paths import CONFIG, ROOT, require_artifacts

    # Verifies the frozen policy digest and the configured embodiment before
    # anything is derived from them.
    require_artifacts()
    path = ROOT / "artifacts/policy/irmv_wbc.sdk_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["model"]["sha256"] != CONFIG["policy_sha256"]:
        raise ValueError("The policy manifest is not the configured frozen policy")
    if len(manifest["joints"]) != POLICY_JOINT_COUNT:
        raise ValueError("The frozen policy does not command 25 joints")
    return manifest


def _held_reference(source_motion: Path, destination: Path) -> Path:
    """The frozen replay's first frame as a long, valid replay clip."""

    with np.load(source_motion, allow_pickle=False) as clip:
        names = clip["joint_names"]
        fps = clip["fps"].reshape(-1)
        if fps.size != 1 or float(fps[0]) <= 0:
            raise ValueError("The frozen motion does not declare one frame rate")
        document = {
            "fps": np.asarray(fps, dtype=np.float64),
            "joint_names": np.array(names, copy=True),
            "joint_pos": np.repeat(clip["joint_pos"][:1], REFERENCE_FRAMES, axis=0),
            "body_pos_w": np.repeat(clip["body_pos_w"][:1], REFERENCE_FRAMES, axis=0),
            "body_quat_w": np.repeat(clip["body_quat_w"][:1], REFERENCE_FRAMES, axis=0),
        }
    np.savez(destination, **document)
    return destination


def _policy_probe(manifest: dict, motion_path: Path):
    """The frozen policy's first command and its bounded static-feedback envelope.

    This uses the bridge's own asset loader, reference clip and ONNX session, so
    the fixture is checked against the same code the producer calls instead of a
    second observation implementation.  The envelope is what the policy commands
    while the Fake backend holds the initial state: it is the support range the
    fixture has to declare for adoption, not a real-hardware limit.
    """

    from types import SimpleNamespace

    from irmv_teleop.motion import MotionClip
    from irmv_teleop.policy import TrackingPolicy
    from irmv_teleop.robot import Robot

    robot = Robot()
    names = [joint["name"] for joint in manifest["joints"]]
    if robot.names != names:
        raise ValueError("The policy manifest and the resolved robot disagree")
    clip = MotionClip(robot, motion_path)
    qpos0, qvel0 = clip.state(0)
    initial_q = np.asarray(qpos0[7:], dtype=np.float64)
    # The Fake backend holds still: joint velocity is zero while the IMU carries
    # the reference's base angular velocity.  That is the state the policy sees
    # on its first tick.
    measured_qvel = np.array(qvel0, copy=True)
    measured_qvel[6:] = 0.0
    state = SimpleNamespace(qpos=np.array(qpos0, copy=True), qvel=measured_qvel)
    reference = clip.window(0)
    policy = TrackingPolicy(robot, _NullRobotIO(state), reference)
    _, first_target = policy.step(reference)
    first_target = np.asarray(first_target, dtype=np.float64)
    envelope_low = first_target.copy()
    envelope_high = first_target.copy()
    for _ in range(120):
        _, target = policy.step(reference)
        target = np.asarray(target, dtype=np.float64)
        envelope_low = np.minimum(envelope_low, target)
        envelope_high = np.maximum(envelope_high, target)
    return initial_q, clip, first_target, envelope_low, envelope_high


class _NullRobotIO:
    """A read-only RobotIO for the fixture-feasibility inference."""

    def __init__(self, state):
        self.state = state

    def read_state(self):
        return self.state

    def write_command(self, *_args):
        return None


@dataclasses.dataclass(frozen=True)
class FakeFixture:
    directory: Path
    config: Path
    model: Path
    scenario: Path
    layout: Path
    reference_motion: Path
    policy_names: tuple[str, ...]
    layout_names: tuple[str, ...]
    initial_q: np.ndarray
    first_target: np.ndarray
    continuity: np.ndarray
    domain: int

    @property
    def policy_joint_names(self) -> list[str]:
        return list(self.policy_names)

    @property
    def sdk_joint_names(self) -> list[str]:
        return list(self.layout_names)


def _joint_maps(names, value) -> dict:
    return {name: float(value) for name in names}


def write_fixture(
    directory: Path,
    *,
    sdk_source: Path,
    domain: int,
    motion_path: Path | None = None,
) -> FakeFixture:
    """Writes a complete 25-joint Fake deployment under ``directory``."""

    from irmv_teleop.paths import CONFIG, ROOT

    manifest = _manifest()
    joints = {joint["name"]: joint for joint in manifest["joints"]}
    policy_names = tuple(joint["name"] for joint in manifest["joints"])
    layout_names = tuple(reversed(policy_names))
    motion = (
        Path(motion_path)
        if motion_path is not None
        else (ROOT / CONFIG["motion_dir"] / CONFIG["default_motion"]).resolve()
    )
    if not motion.is_file():
        raise RuntimeError(f"The frozen motion clip is missing: {motion}")

    directory.mkdir(parents=True, exist_ok=True)
    reference_motion = _held_reference(motion, directory / "replay_held.npz")

    initial_q, clip, first_target, envelope_low, envelope_high = _policy_probe(
        manifest, reference_motion
    )
    lower = np.asarray(
        [joints[name]["training_joint_limits_rad"][0] for name in policy_names]
    )
    upper = np.asarray(
        [joints[name]["training_joint_limits_rad"][1] for name in policy_names]
    )
    # The Fake model declares the support envelope the frozen policy actually
    # uses while the backend holds still.  Training limits remain the base; a
    # joint the policy drives beyond them (the ankle rolls here) gets a Fake-only
    # support range with a small margin.  Runtime protection is unchanged and
    # still refuses anything outside these declared bounds; the widened joints
    # are recorded in fixture.json and are not a hardware claim.
    fake_lower = np.minimum(lower, envelope_low - 0.02)
    fake_upper = np.maximum(upper, envelope_high + 0.02)
    if np.any(initial_q < fake_lower - 1e-9) or np.any(initial_q > fake_upper + 1e-9):
        raise ValueError("The frozen replay starts outside the Fake support range")
    if np.any(first_target < fake_lower - 1e-9) or np.any(first_target > fake_upper + 1e-9):
        raise ValueError("The policy's first target is outside the Fake support range")

    # The runtime compares the first frame of an EnterExternal candidate with
    # the measured state. The asynchronous feed's selected frame may be any of
    # the policy's static-feedback targets, not only the first one, so the bound
    # covers the same 120-step envelope the Fake position range uses. It is
    # still derived from the frozen policy and this fixture's state, not relaxed
    # beyond what the backend can actually support; the floor stays the SDK's
    # demonstration delta.
    span = np.maximum(
        np.abs(first_target - initial_q),
        np.abs(envelope_low - initial_q),
    )
    span = np.maximum(span, np.abs(envelope_high - initial_q))
    continuity = np.maximum(span + 0.05, 0.1)
    continuity = np.ceil(continuity * 1000.0) / 1000.0
    torque_limit = float(np.max([joints[name]["training_effort_limit_Nm"] for name in policy_names]))

    template = json.loads(
        (sdk_source / "config" / "fake" / "run.json").read_text(encoding="utf-8")
    )
    document = json.loads(json.dumps(template))
    document["dds"]["domain"] = int(domain)
    document["dds"]["interface"] = "lo"
    document["runtime"]["control_hz"] = 500
    document["runtime"]["damping"]["kd"] = {
        name: joints[name]["kd_Nm_s_per_rad"] for name in layout_names
    }
    document["runtime"]["safety"]["joint_velocity_limits"] = {
        name: joints[name]["configured_velocity_limit_rad_s"] for name in layout_names
    }
    document["runtime"]["safety"]["torque_limits"] = {
        name: joints[name]["training_effort_limit_Nm"] for name in layout_names
    }
    document["runtime"]["safety"]["target_velocity_limits"] = {
        name: joints[name]["configured_velocity_limit_rad_s"] for name in layout_names
    }
    document["runtime"]["safety"]["timeouts"] = {
        "command_us": 100_000,
        "source_state_us": 150_000,
        "feedback_us": 20_000,
        "imu_us": 20_000,
        "supervisor_us": 300_000,
    }
    document["runtime"]["safety"]["command_limits"] = {
        "kp": {name: joints[name]["kp_Nm_per_rad"] for name in layout_names},
        "kd": {name: joints[name]["kd_Nm_s_per_rad"] for name in layout_names},
        "tau_ff": {name: joints[name]["training_effort_limit_Nm"] for name in layout_names},
    }
    document["runtime"]["continuity"]["position_delta"] = {
        name: float(continuity[index])
        for index, name in enumerate(policy_names)
    }
    document["runtime"]["continuity"]["velocity_delta"] = _joint_maps(layout_names, 0.5)
    document["runtime"]["continuity"]["torque_delta"] = _joint_maps(
        layout_names, torque_limit
    )
    document["runtime"]["imu_required"] = True
    document["application"]["initialization"]["target_position"] = {
        name: float(initial_q[index]) for index, name in enumerate(policy_names)
    }
    document["application"]["initialization"]["gains"] = {
        name: {
            "kp": float(joints[name]["kp_Nm_per_rad"]),
            "kd": float(joints[name]["kd_Nm_s_per_rad"]),
        }
        for name in layout_names
    }
    document["application"]["policy"]["model_path"] = None
    document["application"]["policy"]["inference_timeout_us"] = 100_000
    document["telemetry"]["recorder"]["enabled"] = False
    document["robot_instance"] = "instance.json"
    document.pop("deployment", None)

    model = {
        "schema_version": 1,
        "model_id": "irmv-frozen-policy-fake-25",
        "revision": CONFIG["run_id"],
        "units": {"position": "rad", "velocity": "rad_s", "torque": "Nm"},
        "joints": [
            {
                "name": name,
                "position_min": float(fake_lower[policy_names.index(name)]),
                "position_max": float(fake_upper[policy_names.index(name)]),
                "velocity_limit": float(
                    joints[name]["configured_velocity_limit_rad_s"]
                ),
                "torque_limit": float(joints[name]["training_effort_limit_Nm"]),
            }
            for name in layout_names
        ],
    }
    instance = {"schema_version": 1, "robot_model": "model.json", "backend": "fake"}

    quat = np.asarray(clip.quat[0], dtype=np.float64)
    if abs(float(np.linalg.norm(quat)) - 1.0) > 1e-6:
        raise ValueError("The reference start quaternion is not unit length")
    from scipy.spatial.transform import Rotation

    orientation_rpy = Rotation.from_quat(quat, scalar_first=True).as_euler("xyz")
    body_angular_velocity = np.asarray(clip.state(0)[1][3:6], dtype=np.float64)
    # Joint feedback is the replay's first pose with zero velocity: the runtime
    # holds the initialization target and the Fake backend stays still.
    q_by_name = {name: float(initial_q[index]) for index, name in enumerate(policy_names)}
    scenario = {
        "$comment": [
            "Deterministic 25-joint Fake feedback for the PICO external-producer",
            "acceptance.  The pose is the frozen replay's first frame; the IMU is",
            "aligned with the reference base_link orientation and angular velocity.",
        ],
        "entries": [
            {
                "elapsed_us": 0,
                "feedback": {
                    "count": POLICY_JOINT_COUNT,
                    "joints": [
                        {
                            "q": q_by_name[name],
                            "dq": 0.0,
                            "tau_est": 0.0,
                            "valid": True,
                            "connected": True,
                            "freq_hz": 500.0,
                            "error_code": 0,
                        }
                        for name in layout_names
                    ],
                    "imu": {
                        "valid": True,
                        "rx_stamp_us": 0,
                        "orientation_rpy": [float(x) for x in orientation_rpy],
                        "angular_velocity": [
                            float(x) for x in body_angular_velocity
                        ],
                        "linear_acceleration": [0.0, 0.0, 0.0],
                    },
                },
                "write_result": {"accepted": True},
            }
        ],
    }

    directory.mkdir(parents=True, exist_ok=True)
    config = directory / "run.json"
    model_path = directory / "model.json"
    instance_path = directory / "instance.json"
    scenario_path = directory / "fake_scenario.json"
    layout_path = directory / "layout.json"
    config.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    model_path.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    instance_path.write_text(json.dumps(instance, indent=2) + "\n", encoding="utf-8")
    scenario_path.write_text(json.dumps(scenario, indent=2) + "\n", encoding="utf-8")
    layout_path.write_text(
        json.dumps(list(layout_names), indent=2) + "\n", encoding="utf-8"
    )
    (directory / "fixture.json").write_text(
        json.dumps(
            {
                "run_id": CONFIG["run_id"],
                "policy_sha256": CONFIG["policy_sha256"],
                "motion": str(motion),
                "reference_motion": str(reference_motion),
                "policy_joint_names": list(policy_names),
                "sdk_joint_names": list(layout_names),
                "initial_q": [float(x) for x in initial_q],
                "first_policy_target": [float(x) for x in first_target],
                "continuity_position_delta": [float(x) for x in continuity],
                "fake_position_limits": {
                    name: [float(fake_lower[index]), float(fake_upper[index])]
                    for index, name in enumerate(policy_names)
                },
                "policy_static_target_envelope": {
                    name: [float(envelope_low[index]), float(envelope_high[index])]
                    for index, name in enumerate(policy_names)
                },
                "orientation_rpy": [float(x) for x in orientation_rpy],
                "angular_velocity": [float(x) for x in body_angular_velocity],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    return FakeFixture(
        directory=directory,
        config=config,
        model=model_path,
        scenario=scenario_path,
        layout=layout_path,
        reference_motion=reference_motion,
        policy_names=policy_names,
        layout_names=layout_names,
        initial_q=initial_q,
        first_target=first_target,
        continuity=continuity,
        domain=int(domain),
    )
