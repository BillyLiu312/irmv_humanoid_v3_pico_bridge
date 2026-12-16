from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort

from .paths import POLICY
from sim2real.rl_policy.observations.supermimic import (
    proprio_history,
    root_quat_history,
    ref_joint_pos,
    ref_anchor,
)


class TrackingPolicy:
    """Actual upstream supermimic observations and the unmodified trained ONNX."""

    def __init__(self, robot, io, reference, policy=None):
        self.robot, self.io = robot, io
        self.policy_path = (
            POLICY if policy is None else Path(policy).expanduser().absolute()
        )
        if not self.policy_path.is_file():
            raise FileNotFoundError(f"ONNX policy file not found: {self.policy_path}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.policy_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        expected = {
            "proprio": [810],
            "root_quat_hist": [80],
            "ref_joint_pos": [300],
            "ref_root": [84],
        }
        assert {x.name: x.shape for x in self.session.get_inputs()} == expected
        assert [(x.name, x.shape) for x in self.session.get_outputs()] == [
            ("action", [25])
        ]
        self.sp = SimpleNamespace(joint_names=robot.names)
        self._read_state()
        self.env = SimpleNamespace(
            state_processor=self.sp,
            policy_joint_names=robot.names,
            joint_names_simulation=robot.names,
            body_names_simulation=robot.bodies,
            motion_joint_names=robot.names,
            motion_body_names=robot.bodies,
            default_dof_angles=robot.q0,
            robot_cfg=robot.cfg,
            motion_config=robot.deploy["motion"],
            motion_future_steps=np.arange(-1, 11),
            motion_data=reference,
        )
        self.obs = {
            "proprio": proprio_history(env=self.env, history_steps=10),
            "root_quat_hist": root_quat_history(env=self.env, history_steps=10),
            "ref_joint_pos": ref_joint_pos(
                env=self.env, future_steps=list(range(-1, 11))
            ),
            "ref_root": ref_anchor(env=self.env, future_steps=list(range(-1, 11))),
        }
        self.previous_action = np.zeros(25, dtype=np.float32)
        self.reset(reference)

    def _read_state(self):
        s = self.io.read_state()
        self.sp.joint_pos = s.qpos[7:]
        self.sp.joint_vel = s.qvel[6:]
        self.sp.root_quat_w = s.qpos[3:7]
        self.sp.root_ang_vel_b = s.qvel[3:6]

    def reset(self, reference):
        self.env.motion_data = reference
        self._read_state()
        self.previous_action.fill(0)
        for term in self.obs.values():
            term.reset()
        self._fresh = True

    def target(self, reference):
        """Compute ``(action, q_target)`` without touching the command lane."""
        self.env.motion_data = reference
        self._read_state()
        if not self._fresh:
            for term in self.obs.values():
                term.update({"action": self.previous_action})
        else:
            # Reset already inserted the first frame, do not add a duplicate tick.
            self._fresh = False
        feeds = {
            name: term.compute().astype(np.float32) for name, term in self.obs.items()
        }
        if any(not np.isfinite(v).all() for v in feeds.values()):
            raise ValueError("Non-finite policy observation")
        action = self.session.run(["action"], feeds)[0]
        if not np.isfinite(action).all():
            raise FloatingPointError("Non-finite ONNX action")
        target = self.robot.q0 + self.robot.scale * action
        self.previous_action = action.copy()
        self.last_feeds = feeds
        return action, target

    def step(self, reference):
        action, target = self.target(reference)
        self.io.write_command(
            target, np.zeros(25), np.zeros(25), self.robot.kp, self.robot.kd
        )
        return action, target
