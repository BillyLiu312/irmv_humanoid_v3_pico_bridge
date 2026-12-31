from __future__ import annotations

from functools import lru_cache
import copy

import mujoco
import numpy as np

from .description import scene_path
from sim2real.config.robots.base import RobotCfg
from sim2real.rl_policy.robot_io.base import RobotIO, RobotState


@lru_cache(maxsize=1)
def _model():
    model = mujoco.MjModel.from_xml_path(str(scene_path()))
    if (model.nq, model.nv, model.nu) != (32, 31, 25):
        raise ValueError("Expected floating pelvis and 25 actuated joints")
    return model


def mesh_z_bounds(model, qpos, *, collision):
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_fwdPosition(model, data)
    lo, hi = np.inf, -np.inf
    for i in range(model.ngeom):
        if (
            model.geom_type[i] != mujoco.mjtGeom.mjGEOM_MESH
            or bool(model.geom_contype[i]) != collision
        ):
            continue
        mesh = model.geom_dataid[i]
        start = model.mesh_vertadr[mesh]
        verts = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
        z = verts @ data.geom_xmat[i].reshape(3, 3)[2] + data.geom_xpos[i, 2]
        lo, hi = min(lo, z.min()), max(hi, z.max())
    if lo > hi:
        raise ValueError("Missing description mesh geometry")
    return float(lo), float(hi)


class RobotModel:
    """Geometry in MuJoCo joint order, independent of policy and SDK."""

    def __init__(self):
        self.model = m = copy.copy(_model())  # PD gains are mutable per simulation.
        self.calibration_fingerprint = scene_path().stem
        self.names = [m.joint(i).name for i in range(1, m.njnt)]
        self.limits = m.jnt_range[1:]
        self.effort = m.actuator_forcerange[:, 1]
        self.root_body = "pelvis"
        self.bodies = [m.body(i).name for i in range(1, m.nbody)]
        self.body_ids = slice(1, None)
        self.q0 = np.zeros(25)
        self.default_qpos = self.grounded(self.q0)
        self.cfg = RobotCfg(
            name="irmv",
            joint_names=tuple(self.names),
            body_names=tuple(self.bodies),
            joint_pos_lower_limit=dict(zip(self.names, self.limits[:, 0])),
            joint_pos_upper_limit=dict(zip(self.names, self.limits[:, 1])),
            joint_velocity_limit={},  # The description specifies no velocity caps.
            joint_effort_limit=dict(zip(self.names, self.effort)),
            joint_armature=dict(zip(self.names, m.dof_armature[6:])),
            joint_frictionloss=dict(zip(self.names, m.dof_frictionloss[6:])),
            mjcf_path=str(scene_path()),
            default_qpos=tuple(self.default_qpos),
            root_joint_names=("floating_base",),
            viewer_track_body_names=(self.root_body,),
        )

    def grounded(self, joints):
        pose = np.r_[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, joints]
        pose[2] = 0.002 - mesh_z_bounds(self.model, pose, collision=True)[0]
        return pose

    def fk(self, qpos, data=None):
        data = data or mujoco.MjData(self.model)
        data.qpos[:] = qpos
        mujoco.mj_forward(self.model, data)
        return data.xpos[self.body_ids].copy(), data.xquat[self.body_ids].copy()


class Robot(RobotModel):
    def __init__(self, policy):
        from .contract import load_policy

        super().__init__()
        self.policy = load_policy(policy, self)
        self.policy_path = self.policy.path
        self.q0, self.scale, self.kp, self.kd = (
            a[self.policy.to_robot]
            for a in (self.policy.q0, self.policy.scale, self.policy.kp, self.policy.kd)
        )
        self.default_qpos = self.grounded(self.q0)


class MuJoCoRobotIO(RobotIO):
    """Joint PD RobotIO in one process; stepping is explicit and deterministic."""

    def __init__(self, robot: RobotModel):
        self.robot, self.model = robot, robot.model
        self.data = mujoco.MjData(self.model)
        self.target = robot.q0.copy()
        self.reset(robot.default_qpos)

    def reset(self, qpos, qvel=None):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = qpos
        if qvel is not None:
            self.data.qvel[:] = qvel
        self.target = self.data.qpos[7:].copy()
        self.data.ctrl[:] = self.target
        mujoco.mj_forward(self.model, self.data)

    def read_state(self):
        return RobotState(
            self.data.qpos.copy(),
            self.data.qvel.copy(),
            self.data.qfrc_actuator[6:].copy(),
            int(round(self.data.time / 0.005)),
        )

    def write_command(self, q_target, dq_target, tau_ff, kp, kd):
        arrays = [
            np.asarray(x, dtype=np.float64)
            for x in [q_target, dq_target, tau_ff, kp, kd]
        ]
        if any(x.shape != (25,) or not np.isfinite(x).all() for x in arrays):
            raise ValueError("RobotIO command must have five finite 25-vectors")
        q, dq, ff, kp, kd = arrays
        if np.any(kp < 0) or np.any(kd < 0):
            raise ValueError("Negative PD gains")
        # Preserve MuJoCo's implicit position/velocity feedback, as in training.
        self.model.actuator_gainprm[:, 0] = kp
        self.model.actuator_biasprm[:, 1] = -kp
        self.model.actuator_biasprm[:, 2] = -kd
        self.model.actuator_biasprm[:, 0] = kd * dq + ff
        self.target = q.copy()
        self.data.ctrl[:] = q

    def step(self):
        for _ in range(4):
            mujoco.mj_step(self.model, self.data)
        if (
            not np.isfinite(self.data.qpos).all()
            or not np.isfinite(self.data.qvel).all()
        ):
            raise FloatingPointError("Non-finite MuJoCo state")
