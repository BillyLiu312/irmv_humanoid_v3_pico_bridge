from __future__ import annotations

import json
import shutil
import subprocess
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import yaml

from .paths import (
    ARTIFACTS,
    CONFIG,
    POLICY,
    ROBOT,
    ROOT,
    SCENE,
    require_artifacts,
    require_policy,
    require_robot_assets,
    sha256,
    write_json,
)
from sim2real.config.robots.base import RobotCfg
from sim2real.rl_policy.robot_io.base import RobotIO, RobotState


def prepare() -> dict:
    run = (ROOT / CONFIG["training_run"]).resolve()
    source = run / "inputs/asset_snapshot"
    for name, commit in [
        ("sim2real", CONFIG["sim2real_commit"]),
        ("GMR", CONFIG["gmr_commit"]),
    ]:
        actual = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT / "external" / name, text=True
        ).strip()
        if actual != commit:
            raise ValueError(f"Unexpected {name} commit: {actual}")
    if run.is_dir():
        if sha256(run / "deploy/irmv_wbc.onnx") != CONFIG["policy_sha256"]:
            raise ValueError("Configured training policy does not match frozen hash")
        ARTIFACTS.mkdir(exist_ok=True)
        if not ROBOT.exists():
            shutil.copytree(source, ROBOT)
        else:
            for p in source.rglob("*"):
                if p.is_file() and (
                    not (ROBOT / p.relative_to(source)).is_file()
                    or sha256(p) != sha256(ROBOT / p.relative_to(source))
                ):
                    raise ValueError(
                        f"Existing local snapshot differs: {p.relative_to(source)}"
                    )
        POLICY.parent.mkdir(exist_ok=True)
        for name in [
            "irmv_wbc.onnx",
            "irmv_wbc.yaml",
            "irmv_wbc.check.npz",
            "irmv_wbc.sdk_manifest.json",
        ]:
            p = run / "deploy" / name
            if p.exists():
                shutil.copy2(p, POLICY.parent / name)
        motion = ROOT / CONFIG["training_motion_dir"] / CONFIG["default_motion"]
        if motion.is_file():
            destination = ROOT / CONFIG["motion_dir"] / motion.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(motion, destination)
    else:
        from .bundle import verify

        verify()
        require_artifacts()
    tree = ET.parse(ROBOT / "mjcf/irmv_humanoid_train.xml")
    xml = tree.getroot()
    xml.find("compiler").set("meshdir", "robot/meshes")
    option = xml.find("option")
    option.attrib.update(
        timestep="0.005",
        integrator="implicitfast",
        cone="pyramidal",
        solver="Newton",
        iterations="100",
        ls_iterations="50",
        tolerance="1e-6",
    )
    ET.SubElement(
        xml.find("worldbody"),
        "geom",
        name="floor",
        type="plane",
        size="20 20 0.05",
        rgba="0.22 0.27 0.32 1",
        friction="1 0.005 0.0001",
        condim="3",
    )
    ET.SubElement(
        xml.find("worldbody"), "light", pos="0 -2 4", dir="0 0 -1", directional="true"
    )
    ET.SubElement(xml, "visual")
    tree.write(SCENE, encoding="utf-8", xml_declaration=True)
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    assert (model.nq, model.nv, model.nu) == (32, 31, 25)
    # Nominal evaluation uses unit friction on the robot and ground.
    report = {
        "status": "PASS",
        "source_run": CONFIG["run_id"],
        "asset_source": "training_snapshot" if run.is_dir() else "github_release",
        "policy_sha256": sha256(POLICY),
        "frozen_robot_xml_sha256": sha256(ROBOT / "mjcf/irmv_humanoid_train.xml"),
        "scene_sha256": sha256(SCENE),
        "nq": model.nq,
        "nv": model.nv,
        "nu": model.nu,
        "joint_names": [model.joint(i).name for i in range(1, model.njnt)],
        "scope": "Copies frozen inputs; scene adds floor, lighting and nominal simulation options",
    }
    write_json(ROOT / "reports/preparation.json", report)
    return report


class RobotModel:
    """Robot geometry and joint parameters for calibration and retargeting."""

    def __init__(self):
        require_robot_assets()
        self.resolved = json.loads(
            (ROBOT / "config/resolved_parameters.json").read_text()
        )
        # Same-sized robots can have different axes and hand mounting frames.
        self.calibration_fingerprint = sha256(ROBOT / "config/resolved_parameters.json")
        self.names = self.resolved["joint_names"]
        p = self.resolved["parameters"]
        self.q0 = np.array([p[n]["default_pos"] for n in self.names], dtype=np.float64)
        self.kp = np.array([p[n]["stiffness"] for n in self.names])
        self.kd = np.array([p[n]["damping"] for n in self.names])
        self.effort = np.array([p[n]["effort"] for n in self.names])
        self.limits = np.array([[p[n]["lower"], p[n]["upper"]] for n in self.names])
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.root_body = self.resolved.get("root_body", self.model.body(1).name)
        self.model.geom_friction[:, 0] = 1.0
        assert [
            self.model.joint(i).name for i in range(1, self.model.njnt)
        ] == self.names
        self.bodies = [self.model.body(i).name for i in range(1, self.model.nbody)]
        self.body_ids = np.array([self.model.body(n).id for n in self.bodies])
        self.default_qpos = np.r_[
            0.0,
            0.0,
            self.resolved["initial_root_height_m"],
            1.0,
            0.0,
            0.0,
            0.0,
            self.q0,
        ]
        self.cfg = RobotCfg(
            name="irmv",
            joint_names=tuple(self.names),
            body_names=tuple(self.bodies),
            joint_pos_lower_limit={n: p[n]["lower"] for n in self.names},
            joint_pos_upper_limit={n: p[n]["upper"] for n in self.names},
            joint_velocity_limit={n: p[n]["velocity"] for n in self.names},
            joint_effort_limit={n: p[n]["effort"] for n in self.names},
            joint_armature={n: p[n]["armature"] for n in self.names},
            joint_frictionloss={n: p[n]["frictionloss"] for n in self.names},
            mjcf_path=str(SCENE),
            default_qpos=tuple(self.default_qpos),
            root_joint_names=("floating_base",),
            viewer_track_body_names=(self.root_body,),
        )

    def fk(self, qpos, data=None):
        data = data or mujoco.MjData(self.model)
        data.qpos[:] = qpos
        mujoco.mj_forward(self.model, data)
        return data.xpos[self.body_ids].copy(), data.xquat[self.body_ids].copy()


class Robot(RobotModel):
    def __init__(self, policy=None):
        super().__init__()
        self.policy_path, deploy_path = require_policy(policy)
        self.deploy = yaml.safe_load(deploy_path.read_text())
        assert self.names == self.deploy["policy_joint_names"]
        self.scale = np.array([self.deploy["action_scale"][n] for n in self.names])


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
