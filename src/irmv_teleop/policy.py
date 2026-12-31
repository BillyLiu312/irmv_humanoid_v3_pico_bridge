import numpy as np

from .contract import PolicyModel
from sim2real.utils.math import (
    projected_yaw_quat,
    quat_conjugate,
    quat_mul,
    quat_rotate_inverse_numpy,
)

DOWN = np.array([[0.0, 0.0, -1.0]])
ZERO = np.zeros(25)


class TrackingPolicy:
    """SuperMimic v1: histories in policy order, IO in description order."""

    def __init__(self, robot, io, reference):
        self.robot, self.io = robot, io
        self.model: PolicyModel = robot.policy
        self.proprio = np.empty((10, 81), np.float32)
        self.roots = np.empty((10, 8), np.float32)
        self.ref_root = np.empty((12, 7), np.float32)
        self.previous_action = np.zeros(25, np.float32)
        self.reset(reference)

    def reset(self, reference):
        self.previous_action.fill(0)
        self.offset = None

    def target(self, reference):
        state = self.io.read_state()
        root = state.qpos[3:7]
        ref = reference.body_quat_w[0, :, 0]
        first = self.offset is None
        if first:
            self.offset = quat_mul(
                projected_yaw_quat(ref[0]), quat_conjugate(projected_yaw_quat(root))
            )
        else:
            self.proprio[:-1] = self.proprio[1:]
            self.roots[:-1] = self.roots[1:]
        m = self.model
        frame = self.proprio[-1]
        frame[:25] = state.qpos[7:][m.to_policy] - m.q0
        frame[25:50] = state.qvel[6:][m.to_policy]
        frame[50:53] = state.qvel[3:6]
        frame[53:56] = quat_rotate_inverse_numpy(root[None], DOWN)[0]
        frame[56:] = self.previous_action
        self.roots[-1, :4] = quat_mul(self.offset, root)
        self.roots[-1, 4:] = ref[0]
        if first:
            self.proprio[:] = frame
            self.roots[:] = self.roots[-1]
        self.ref_root[:, :3] = reference.body_pos_w[0, :, 0]
        self.ref_root[:, 3:] = ref
        self.last_feeds = dict(
            proprio=self.proprio.ravel(),
            root_quat_hist=self.roots.ravel(),
            ref_joint_pos=np.take(reference.joint_pos[0], m.to_policy, axis=1)
            .astype(np.float32, copy=False)
            .ravel(),
            ref_root=self.ref_root.ravel(),
        )
        if not all(np.isfinite(x).all() for x in self.last_feeds.values()):
            raise ValueError("Non-finite policy observation")
        action = m.session.run(["action"], self.last_feeds)[0]
        target = m.q0 + m.scale * action
        if not np.isfinite(target).all():
            raise FloatingPointError("Non-finite ONNX action or target")
        self.previous_action = action
        return action, target[m.to_robot]

    def step(self, reference):
        action, target = self.target(reference)
        self.io.write_command(target, ZERO, ZERO, self.robot.kp, self.robot.kd)
        return action, target
