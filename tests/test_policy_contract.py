import os
import numpy as np
import onnx
import pytest
from conftest import export
from irmv_teleop.contract import load_policy
from irmv_teleop.robot import Robot, MuJoCoRobotIO
from irmv_teleop.policy import TrackingPolicy


def test_permuted_policy(tmp_path, geometry, clip):
    robot = Robot(
        export(tmp_path / "reverse.onnx", geometry.names[::-1], kp=list(range(25)))
    )
    io = MuJoCoRobotIO(robot)
    io.data.qpos[7:] = np.arange(25) * 0.001
    ref = clip.window(5)
    policy = TrackingPolicy(robot, io, ref)
    action, target = policy.step(ref)
    np.testing.assert_allclose(
        target, np.arange(25) * 0.0001 + np.linspace(0.004, 0.001, 25), atol=1e-8
    )
    np.testing.assert_allclose(
        policy.last_feeds["ref_joint_pos"].reshape(12, 25),
        clip.q[5:17, ::-1],
        atol=1e-7,
    )
    np.testing.assert_array_equal(
        robot.model.actuator_gainprm[:, 0], np.arange(25)[::-1]
    )
    policy.step(ref)
    np.testing.assert_array_equal(policy.last_feeds["proprio"][-25:], action)


@pytest.mark.parametrize(
    "field,value",
    [
        ("version", True),
        ("description_commit", "bad"),
        ("physics_profile", "x"),
        ("root_body", "foot"),
        ("joint_names", ["left"] * 25),
        ("kp", [1]),
        ("kd", [-1] * 25),
        ("q0", [4] * 25),
        ("action_scale", [0] * 25),
        ("q0", [float("nan")] * 25),
        ("policy_dt_us", 10000),
        ("future_steps", [0]),
        ("history_steps", 1),
    ],
)
def test_metadata(tmp_path, geometry, field, value):
    path = export(tmp_path / "wrong.onnx", geometry.names, **{field: value})
    with pytest.raises(ValueError, match=field):
        load_policy(path, geometry)


@pytest.mark.parametrize(
    "defect", ["missing", "malformed", "float64", "dynamic", "batch", "extra"]
)
def test_invalid_graph(tmp_path, geometry, policy_path, defect):
    model = onnx.load(policy_path)
    tensor = model.graph.input[1].type.tensor_type
    if defect == "missing":
        model.ClearField("metadata_props")
    if defect == "malformed":
        model.metadata_props[0].value = "no"
    if defect == "float64":
        tensor.elem_type = 11
    if defect == "dynamic":
        tensor.shape.dim[0].dim_param = "N"
    if defect == "batch":
        tensor.shape.dim.add(dim_value=1)
    if defect == "extra":
        model.graph.input.add().CopyFrom(
            onnx.helper.make_tensor_value_info("extra", 1, [1])
        )
    path = tmp_path / "wrong.onnx"
    onnx.save(model, path)
    path.with_suffix(".yaml").write_text("version: 1")
    with pytest.raises(ValueError, match="wrong.onnx"):
        load_policy(path, geometry)


def test_training_export(geometry):
    if not all(os.getenv(k) for k in ("POLICY", "GOLDEN")):
        pytest.skip("requires matched POLICY and GOLDEN")
    model = load_policy(os.environ["POLICY"], geometry)
    with np.load(os.environ["GOLDEN"]) as data:
        inputs = {arg.name: data[arg.name] for arg in model.session.get_inputs()}
        for sign in (1, -1):
            inputs["root_quat_hist"] = data["root_quat_hist"] * sign
            inputs["ref_root"] = data["ref_root"].copy()
            inputs["ref_root"].reshape(-1, 7)[:, 3:] *= sign
            np.testing.assert_allclose(
                model.session.run(None, inputs)[0], data["action"], atol=2e-4, rtol=1e-4
            )
