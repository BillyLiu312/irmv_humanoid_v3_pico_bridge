import mujoco
import json
import numpy as np
import pytest

from irmv_teleop.paths import POLICY, CONFIG, require_artifacts
from irmv_teleop.robot import Robot, MuJoCoRobotIO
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


@pytest.mark.parametrize("key", ["robot_urdf_sha256", "robot_mjcf_sha256", "resolved_parameters_sha256"])
def test_rejects_robot_assets_mismatched_with_policy(robot, monkeypatch, key):
    monkeypatch.setitem(CONFIG, key, "0" * 64)
    with pytest.raises(ValueError, match="policy embodiment"):
        require_artifacts()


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


def test_synthetic_ik_recovers_moving_pose(robot, tmp_path):
    q, height = calibration_pose(robot)
    human = robot_as_human(robot, q)
    path = tmp_path / "calibration.json"
    make_calibration(robot, human, height, path, synthetic=True)
    with pytest.raises(ValueError, match="Synthetic calibration"):
        Retargeter(robot, path)
    rt = Retargeter(robot, path, allow_synthetic=True)
    desired = q.copy()
    desired[8] = 0.2
    desired[11] = 0.3
    moved = robot_as_human(robot, desired)
    for _ in range(25):
        actual = rt.step(moved)
    np.testing.assert_allclose(actual, desired, atol=1e-4)


@pytest.mark.parametrize("identity", [None, "0" * 64])
def test_calibration_rejects_legacy_or_different_robot(robot, tmp_path, identity):
    q, height = calibration_pose(robot)
    path = tmp_path / "calibration.json"
    cfg = make_calibration(robot, robot_as_human(robot, q), height, path, synthetic=True)
    if identity is None:
        cfg["irmv_calibration"].pop("robot_model_sha256")
    else:
        cfg["irmv_calibration"]["robot_model_sha256"] = identity
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="different robot revision"):
        Retargeter(robot, path, allow_synthetic=True)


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
    pico.coord = Rotation.from_matrix([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    out = pico.read()
    np.testing.assert_allclose(out["Pelvis"][0], [0.1, -0.3, 0.2])
    np.testing.assert_allclose(out["Pelvis"][1], [np.sqrt(0.5), np.sqrt(0.5), 0, 0])
