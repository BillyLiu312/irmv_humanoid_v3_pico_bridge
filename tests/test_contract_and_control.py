import mujoco
import json
import numpy as np
import pytest

from irmv_teleop.paths import POLICY, CONFIG, require_artifacts
from irmv_teleop.robot import Robot, RobotModel, MuJoCoRobotIO
from irmv_teleop.motion import MotionClip, MotionStream
from irmv_teleop.policy import TrackingPolicy
from irmv_teleop.retarget import (
    calibration_pose,
    robot_as_human,
    make_calibration,
    Retargeter,
)


@pytest.fixture(scope="module")
def robot():
    return Robot()


def test_exported_numerical_sample(robot):
    import onnxruntime as ort

    sample = np.load(POLICY.with_suffix(".check.npz"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(POLICY), sess_options=options, providers=["CPUExecutionProvider"]
    )
    output = session.run(None, {x.name: sample[x.name] for x in session.get_inputs()})[
        0
    ]
    np.testing.assert_allclose(output, sample["action"], atol=2e-4, rtol=1e-4)


@pytest.mark.parametrize(
    "key", ["robot_urdf_sha256", "robot_mjcf_sha256", "resolved_parameters_sha256"]
)
def test_rejects_robot_assets_mismatched_with_policy(monkeypatch, key):
    monkeypatch.setitem(CONFIG, key, "0" * 64)
    with pytest.raises(ValueError, match="policy embodiment"):
        RobotModel()
    with pytest.raises(ValueError, match="policy embodiment"):
        require_artifacts()


def test_retarget_without_policy_files(tmp_path, monkeypatch):
    from irmv_teleop import paths

    monkeypatch.setattr(paths, "POLICY", tmp_path / "absent.onnx")
    model = RobotModel()
    pose, height = calibration_pose(model, arms_down=True)
    frame = robot_as_human(model, pose)
    path = tmp_path / "live.json"
    make_calibration(model, frame, height, path)
    payload = Retargeter(model, path).payload(frame, seq=1)
    np.testing.assert_allclose(payload["joint_pos"], pose[7:], atol=1e-4)
    with pytest.raises(RuntimeError, match="deployment bundle"):
        Robot()


def test_explicit_policy_uses_companion_yaml_and_skips_pinned_hash(
    tmp_path, monkeypatch
):
    custom = tmp_path / "candidate.onnx"
    custom.write_bytes(b"policy placeholder")
    monkeypatch.setitem(CONFIG, "policy_sha256", "0" * 64)
    with pytest.raises(ValueError, match="Policy hash"):
        require_artifacts()
    model, deploy = require_artifacts(custom)
    assert model == custom.absolute()
    assert deploy == POLICY.with_suffix(".yaml")
    companion = tmp_path / "candidate.yaml"
    companion.write_text(POLICY.with_suffix(".yaml").read_text())
    model, deploy = require_artifacts(custom)
    assert model == custom.absolute()
    assert deploy == companion.absolute()
    with pytest.raises(FileNotFoundError, match="ONNX policy"):
        require_artifacts(tmp_path / "missing.onnx")


def test_policy_argument_selects_the_onnx_file(tmp_path, robot):
    clip = MotionClip(robot)
    io = MuJoCoRobotIO(robot)
    io.reset(*clip.state(0))
    custom = tmp_path / "candidate.onnx"
    custom.write_bytes(POLICY.read_bytes())
    policy = TrackingPolicy(robot, io, clip.window(0), policy=custom)
    assert policy.policy_path == custom.absolute()
    action, target = policy.target(clip.window(0))
    assert action.shape == (25,) and target.shape == (25,)
    np.testing.assert_allclose(target, robot.q0 + robot.scale * action)
    with pytest.raises(FileNotFoundError, match="candidate.onnx"):
        TrackingPolicy(
            robot, io, clip.window(0), policy=tmp_path / "missing" / "candidate.onnx"
        )


def test_upstream_observation_layout_and_action_feedback(robot):
    clip = MotionClip(robot)
    io = MuJoCoRobotIO(robot)
    io.reset(*clip.state(0))
    policy = TrackingPolicy(robot, io, clip.window(0))
    action, target = policy.step(clip.window(0))
    feeds = policy.last_feeds
    assert {k: v.shape for k, v in feeds.items()} == {
        "proprio": (810,),
        "root_quat_hist": (80,),
        "ref_joint_pos": (300,),
        "ref_root": (84,),
    }
    np.testing.assert_allclose(
        feeds["proprio"].reshape(10, 81)[-1, :25], clip.q[0] - robot.q0, atol=1e-6
    )
    np.testing.assert_array_equal(feeds["proprio"].reshape(10, 81)[:, 56:], 0)
    np.testing.assert_allclose(target, robot.q0 + robot.scale * action)
    io.step()
    policy.step(clip.window(1))
    np.testing.assert_array_equal(
        policy.last_feeds["proprio"].reshape(10, 81)[-1, 56:], action
    )
    np.testing.assert_allclose(
        policy.last_feeds["ref_joint_pos"].reshape(12, 25), clip.q[1:13], atol=1e-6
    )
    before = policy.last_feeds["root_quat_hist"].reshape(10, 8)[-1].copy()
    io.step()
    policy.step(clip.window(2))
    np.testing.assert_array_equal(
        policy.last_feeds["root_quat_hist"].reshape(10, 8)[-2], before
    )
    np.testing.assert_allclose(
        policy.last_feeds["root_quat_hist"].reshape(10, 8)[-1, 4:],
        clip.quat[2],
        atol=1e-6,
    )


def test_online_time_window_and_disconnect_hold(robot):
    clip = MotionClip(robot)
    stream = MotionStream(robot)
    origin = 1_000_000_000_000
    for f in range(14):
        stamp = origin + f * 20_000_000
        stream.append(clip.payload(f, stamp), stamp)
    window = stream.sample(origin + 13 * 20_000_000)
    np.testing.assert_array_equal(
        window.timestamps_ns[0] - origin, np.arange(12) * 20_000_000
    )
    np.testing.assert_allclose(window.joint_pos[0], clip.q[:12], atol=1e-6)
    assert stream.delay_s == pytest.approx(0.24)
    held = stream.sample(origin + 3_000_000_000)
    np.testing.assert_allclose(
        held.joint_pos[0], np.repeat(clip.q[13:14], 12, axis=0), atol=1e-6
    )
    np.testing.assert_array_equal(held.joint_vel, 0)
    malformed = clip.payload(14, origin + 280_000_000)
    malformed["joint_names"] = list(reversed(robot.names))
    with pytest.raises(ValueError, match="policy order"):
        stream.append(malformed, origin + 280_000_000)
    malformed = clip.payload(14, origin + 280_000_000)
    malformed["joint_pos"][0] = float("nan")
    with pytest.raises(ValueError, match="Invalid stream joint_pos"):
        stream.append(malformed, origin + 280_000_000)
    stream.close()


def test_robotio_uses_implicit_pd_and_effort_saturation(robot):
    io = MuJoCoRobotIO(robot)
    q = io.data.qpos[7:].copy()
    target = q + 100
    io.write_command(target, np.zeros(25), np.zeros(25), robot.kp, robot.kd)
    mujoco.mj_forward(robot.model, io.data)
    np.testing.assert_allclose(io.data.actuator_force, robot.effort, atol=1e-6)
    assert tuple(robot.model.actuator_biasprm[0, 1:3]) == (-70.0, -2.0)


def test_pico_preparation_precedes_capture_timeout(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from irmv_teleop import publish

    robot = RobotModel()
    pose, height = calibration_pose(robot, arms_down=True)
    frame = robot_as_human(robot, pose)
    elapsed = 0.0
    reads = []

    def sleep(seconds):
        nonlocal elapsed
        elapsed += seconds

    def read(*, fresh_only):
        reads.append(elapsed)
        return frame

    device = SimpleNamespace(read=read, close=lambda: None)
    monkeypatch.setattr(publish, "PicoInput", lambda: device)
    monkeypatch.setattr(publish, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=sleep))
    publish.calibrate_pico(
        robot, height=height, output=tmp_path / "pose.json", samples=2, timeout=1
    )
    assert reads == pytest.approx([3.0, 3.02])


def test_synthetic_ik_recovers_moving_pose(robot, tmp_path):
    q, height = calibration_pose(robot)
    human = robot_as_human(robot, q)
    path = tmp_path / "calibration.json"
    make_calibration(robot, human, height, path, synthetic=True)
    with pytest.raises(ValueError, match="Synthetic calibration"):
        Retargeter(robot, path)
    rt = Retargeter(robot, path, allow_synthetic=True)
    desired = q.copy()
    for name, angle in {
        "left_shoulder_pitch_joint": 0.2,
        "left_elbow_joint": 0.3,
        "left_wrist_roll_joint": 0.12,
        "right_wrist_roll_joint": -0.08,
        "right_wrist_pitch_joint": 0.09,
    }.items():
        desired[7 + robot.names.index(name)] = angle
    moved = robot_as_human(robot, desired)
    for _ in range(25):
        actual = rt.step(moved)
    np.testing.assert_allclose(actual, desired, atol=1e-4)


def test_description_names_and_positive_wrist_rotations(robot):
    from scipy.spatial.transform import Rotation

    assert robot.root_body == "pelvis"
    assert robot.names[0] == "waist_yaw_joint"
    assert len(robot.names) == 25 and all(
        name.endswith("_joint") for name in robot.names
    )
    expected = {
        "left_wrist_roll_joint": np.array([1.0, 0.0, 0.0]),
        "right_wrist_roll_joint": np.array([1.0, 0.0, 0.0]),
        "right_wrist_pitch_joint": np.array([0.0, 1.0, 0.0]),
    }
    for name, axis in expected.items():
        data = mujoco.MjData(robot.model)
        data.qpos[:] = robot.default_qpos
        data.qpos[7:] = 0
        mujoco.mj_kinematics(robot.model, data)
        joint = robot.model.joint(name).id
        body = robot.model.jnt_bodyid[joint]
        before = data.xmat[body].reshape(3, 3).copy()
        data.qpos[robot.model.jnt_qposadr[joint]] = 0.1
        mujoco.mj_kinematics(robot.model, data)
        delta = before.T @ data.xmat[body].reshape(3, 3)
        np.testing.assert_allclose(
            Rotation.from_matrix(delta).as_rotvec(), 0.1 * axis, atol=1e-10
        )


@pytest.mark.parametrize("identity", [None, "0" * 64])
def test_calibration_rejects_legacy_or_different_robot(robot, tmp_path, identity):
    q, height = calibration_pose(robot)
    path = tmp_path / "calibration.json"
    cfg = make_calibration(
        robot, robot_as_human(robot, q), height, path, synthetic=True
    )
    if identity is None:
        cfg["irmv_calibration"].pop("robot_model_sha256")
    else:
        cfg["irmv_calibration"]["robot_model_sha256"] = identity
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="different robot revision"):
        Retargeter(robot, path, allow_synthetic=True)


def test_live_calibration_uses_hip_heading_and_arms_down(robot, tmp_path):
    from scipy.spatial.transform import Rotation

    q, height = calibration_pose(robot, arms_down=True)
    for side in ("left", "right"):
        assert q[7 + robot.names.index(f"{side}_elbow_joint")] == np.pi / 2
    human = robot_as_human(robot, q)
    yaw = Rotation.from_euler("z", 0.6)
    for v in human.values():
        v[0] = yaw.apply(v[0] - np.array([0, 0, 1.5])).tolist()
    path = tmp_path / "live.json"
    cfg = make_calibration(robot, human, height, path)
    assert cfg["irmv_calibration"]["source_heading_rad"] == pytest.approx(0.6)
    np.testing.assert_allclose(Retargeter(robot, path).step(human), q, atol=0.003)


def test_local_pico_adapter_matches_upstream_transform():
    from irmv_teleop.retarget import PicoInput
    from scipy.spatial.transform import Rotation

    raw = np.zeros((24, 7))
    raw[:, :3] = [0.1, 0.2, 0.3]
    raw[:, 6] = 1

    class SDK:
        def is_body_data_available(self):
            return True

        def get_body_joints_pose(self):
            return raw

    pico = object.__new__(PicoInput)
    pico.sdk = SDK()
    pico._body_key = None
    pico._body_updated = 0.0
    pico.coord = Rotation.from_matrix([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    out = pico.read()
    np.testing.assert_allclose(out["Pelvis"][0], [0.1, -0.3, 0.2])
    np.testing.assert_allclose(out["Pelvis"][1], [np.sqrt(0.5), np.sqrt(0.5), 0, 0])
    assert pico.read(fresh_only=True) is None
    pico._body_updated -= 1.0
    assert pico.read() is None
    raw[0, 0] += 0.1
    assert pico.read(fresh_only=True) is not None


def test_shipped_sdk_layout_matches_the_frozen_policy(robot):
    from irmv_teleop.paths import ROOT

    layout = json.loads((ROOT / "configs/irmv_fixed_neck.layout.json").read_text())
    # The policy now uses the description names; the shipped SDK layout must be
    # exactly the policy order, or the producer would refuse the run.
    assert layout == robot.names
