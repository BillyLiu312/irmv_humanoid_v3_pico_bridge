from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .description import PROFILE
from .paths import CONFIG


@dataclass(frozen=True)
class PolicyModel:
    path: Path
    session: ort.InferenceSession
    to_robot: np.ndarray
    to_policy: np.ndarray
    q0: np.ndarray
    scale: np.ndarray
    kp: np.ndarray
    kd: np.ndarray


def load_policy(path, robot) -> PolicyModel:
    path = Path(path).expanduser().resolve()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    # Loading bytes leaves no base directory for ONNX external tensor references.
    data = path.read_bytes()
    try:
        session = ort.InferenceSession(
            data, sess_options=opts, providers=["CPUExecutionProvider"]
        )
    except Exception as exc:
        raise ValueError(f"{path}: ONNX load failed: {exc}") from exc

    def require(ok, field):
        if not ok:
            raise ValueError(
                f"{path}: missing or incompatible {field} (irmv.teleop v1)"
            )

    for args, expected in [
        (
            session.get_inputs(),
            dict(proprio=810, root_quat_hist=80, ref_joint_pos=300, ref_root=84),
        ),
        (session.get_outputs(), dict(action=25)),
    ]:
        require(
            {arg.name for arg in args} == expected.keys(),
            f"graph tensors {list(expected)}",
        )
        for arg in args:
            require(
                arg.type == "tensor(float)" and arg.shape == [expected[arg.name]],
                arg.name,
            )
    require(not session.get_overridable_initializers(), "graph inputs")
    try:
        meta = json.loads(session.get_modelmeta().custom_metadata_map["irmv.teleop"])
    except (KeyError, ValueError) as exc:
        raise ValueError(
            f"{path}: missing or malformed irmv.teleop metadata; re-export policy"
        ) from exc
    require(isinstance(meta, dict), "metadata")
    for key, value in dict(
        version=1,
        description_commit=CONFIG["description_commit"],
        physics_profile=PROFILE,
        root_body="pelvis",
        policy_dt_us=20000,
        history_steps=10,
    ).items():
        require(type(meta.get(key)) is type(value) and meta[key] == value, key)
    steps = meta.get("future_steps")
    require(
        steps == list(range(-1, 11)) and all(type(i) is int for i in steps),
        "future_steps",
    )
    names = meta.get("joint_names")
    require(
        isinstance(names, list)
        and len(names) == 25
        and all(isinstance(n, str) for n in names)
        and set(names) == set(robot.names),
        "joint_names",
    )
    order = np.array([names.index(n) for n in robot.names])

    def vector(name):
        values = meta.get(name)
        require(
            isinstance(values, list)
            and len(values) == 25
            and all(type(v) in (int, float) for v in values),
            name,
        )
        a = np.asarray(values, dtype=np.float64)
        require(np.isfinite(a).all(), name)
        return a

    q0, scale, kp, kd = map(vector, ("q0", "action_scale", "kp", "kd"))
    require(
        np.all((q0[order] >= robot.limits[:, 0]) & (q0[order] <= robot.limits[:, 1])),
        "q0",
    )
    require(np.all(scale > 0), "action_scale")
    require(np.all(kp >= 0), "kp")
    require(np.all(kd >= 0), "kd")
    return PolicyModel(path, session, order, np.argsort(order), q0, scale, kp, kd)
