import json

import numpy as np
import onnx
from onnx import helper as h
import pytest

from irmv_teleop.paths import CONFIG
from irmv_teleop.robot import Robot, RobotModel
from irmv_teleop.motion import MotionClip


def export(path, names, **updates):
    fields = dict(
        version=1,
        description_commit=CONFIG["description_commit"],
        physics_profile="fixed-neck-v1",
        root_body="pelvis",
        joint_names=names,
        q0=[0.0] * 25,
        action_scale=[0.1] * 25,
        kp=[70.0] * 25,
        kd=[2.0] * 25,
        policy_dt_us=20000,
        history_steps=10,
        future_steps=list(range(-1, 11)),
    )
    fields.update(updates)
    inputs = [
        h.make_tensor_value_info(k, 1, [n])
        for k, n in [
            ("proprio", 810),
            ("root_quat_hist", 80),
            ("ref_joint_pos", 300),
            ("ref_root", 84),
        ]
    ]
    nodes = [
        h.make_node("Gather", ["proprio", "indices"], ["delta"]),
        h.make_node("Add", ["delta", "bias"], ["action"]),
    ]
    graph = h.make_graph(
        nodes,
        "tracking",
        inputs,
        [h.make_tensor_value_info("action", 1, [25])],
        [
            h.make_tensor("indices", 7, [25], range(729, 754)),
            h.make_tensor("bias", 1, [25], np.linspace(0.01, 0.04, 25)),
        ],
    )
    model = h.make_model(graph, ir_version=9, opset_imports=[h.make_opsetid("", 17)])
    h.set_model_props(model, {"irmv.teleop": json.dumps(fields)})
    onnx.save(model, path)
    return path


@pytest.fixture(scope="session")
def geometry():
    return RobotModel()


@pytest.fixture(scope="session")
def policy_path(tmp_path_factory, geometry):
    return export(tmp_path_factory.mktemp("model") / "tracking.onnx", geometry.names)


@pytest.fixture(scope="module")
def robot(policy_path):
    return Robot(policy_path)


@pytest.fixture(scope="session")
def motion_path(tmp_path_factory, geometry):
    path = tmp_path_factory.mktemp("clip") / "test.npz"
    q = np.zeros((520, 25))
    q[:, 0] = np.sin(np.arange(len(q)) * 0.04) * 0.1
    np.savez(
        path,
        fps=50,
        joint_names=geometry.names,
        joint_pos=q,
        body_pos_w=np.tile(geometry.default_qpos[:3], (len(q), 1, 1)),
        body_quat_w=np.tile([1.0, 0.0, 0.0, 0.0], (len(q), 1, 1)),
    )
    return path


@pytest.fixture(scope="module")
def clip(robot, motion_path):
    return MotionClip(robot, motion_path)
