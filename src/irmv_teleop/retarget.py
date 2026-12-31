from __future__ import annotations

import copy
import json
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .paths import SCENE, write_json

# One source point per task, matching GMR's source-keyed task dictionaries.
CORRESPONDENCE = {
    "pelvis": "Pelvis",
    "torso_link": "Spine3",
    "left_hip_yaw_link": "Left_Hip",
    "right_hip_yaw_link": "Right_Hip",
    "left_knee_link": "Left_Knee",
    "right_knee_link": "Right_Knee",
    "left_ankle_pitch_link": "Left_Ankle",
    "right_ankle_pitch_link": "Right_Ankle",
    "left_ankle_roll_link": "Left_Foot",
    "right_ankle_roll_link": "Right_Foot",
    "left_shoulder_yaw_link": "Left_Shoulder",
    "right_shoulder_yaw_link": "Right_Shoulder",
    "left_elbow_link": "Left_Elbow",
    "right_elbow_link": "Right_Elbow",
    "left_wrist_pitch_link": "Left_Wrist",
    "right_wrist_pitch_link": "Right_Wrist",
}
XROBOT_NAMES = [
    "Pelvis",
    "Left_Hip",
    "Right_Hip",
    "Spine1",
    "Left_Knee",
    "Right_Knee",
    "Spine2",
    "Left_Ankle",
    "Right_Ankle",
    "Spine3",
    "Left_Foot",
    "Right_Foot",
    "Neck",
    "Left_Collar",
    "Right_Collar",
    "Head",
    "Left_Shoulder",
    "Right_Shoulder",
    "Left_Elbow",
    "Right_Elbow",
    "Left_Wrist",
    "Right_Wrist",
    "Left_Hand",
    "Right_Hand",
]


def calibration_pose(robot, *, arms_down=False):
    """Place the calibration stance on the floor."""
    q = robot.default_qpos.copy()
    q[7:] = 0
    if arms_down:
        for side in ("left", "right"):
            q[7 + robot.names.index(f"{side}_elbow_joint")] = np.pi / 2
    d = mujoco.MjData(robot.model)
    d.qpos[:] = q
    mujoco.mj_forward(robot.model, d)
    points = []
    for g in range(robot.model.ngeom):
        if (
            not robot.model.geom_contype[g]
            or robot.model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH
        ):
            continue
        mesh = robot.model.geom_dataid[g]
        start, count = robot.model.mesh_vertadr[mesh], robot.model.mesh_vertnum[mesh]
        pts = (
            robot.model.mesh_vert[start : start + count]
            @ d.geom_xmat[g].reshape(3, 3).T
            + d.geom_xpos[g]
        )
        points.append(pts)
    vertices = np.concatenate(points)
    q[2] += 0.002 - vertices[:, 2].min()
    height = float(vertices[:, 2].max() - vertices[:, 2].min())
    return q, height


def robot_as_human(robot, qpos):
    """Synthetic mapped body poses for numerical IK checks, not a Pico capture."""
    d = mujoco.MjData(robot.model)
    d.qpos[:] = qpos
    mujoco.mj_forward(robot.model, d)
    return {
        human: [
            d.xpos[robot.model.body(body).id].tolist(),
            d.xquat[robot.model.body(body).id].tolist(),
        ]
        for body, human in CORRESPONDENCE.items()
    }


def aligned_human(frame, origin_xy, heading):
    offset = Rotation.from_euler("z", -heading)
    origin = np.r_[origin_xy, 0.0]
    return {
        n: [
            offset.apply(np.asarray(v[0]) - origin),
            (offset * Rotation.from_quat(v[1], scalar_first=True)).as_quat(
                scalar_first=True
            ),
        ]
        for n, v in frame.items()
    }


def make_calibration(
    robot, human_frame, actual_human_height, output, *, synthetic=False
):
    if not 0.5 < actual_human_height < 2.5:
        raise ValueError("Human height must be in meters")
    missing = set(CORRESPONDENCE.values()) - human_frame.keys()
    if missing:
        raise ValueError(f"XRobot frame missing body points: {sorted(missing)}")
    qpos, robot_height = calibration_pose(robot, arms_down=not synthetic)
    left = np.asarray(human_frame["Left_Hip"][0])
    right = np.asarray(human_frame["Right_Hip"][0])
    lateral = (left - right)[:2]
    if not np.linalg.norm(lateral) >= 0.03:
        raise ValueError(
            "Calibration requires distinct left/right hips in the horizontal plane"
        )
    heading = float(np.arctan2(-lateral[0], lateral[1]))
    origin = np.asarray(human_frame["Pelvis"][0])[:2]
    human = aligned_human(human_frame, origin, heading)
    target = robot_as_human(robot, qpos)
    scale = 1.0 if synthetic else robot_height / actual_human_height
    table1, table2 = {}, {}
    for body, source in CORRESPONDENCE.items():
        target_R = Rotation.from_quat(target[source][1], scalar_first=True)
        source_rot = Rotation.from_quat(human[source][1], scalar_first=True)
        rot_offset = (source_rot.inv() * target_R).as_quat(scalar_first=True).tolist()
        pos_offset = (
            target_R.inv()
            .apply(np.asarray(target[source][0]) - scale * np.asarray(human[source][0]))
            .tolist()
        )
        if source.endswith("Ankle"):
            pos_cost, ori_cost = 100.0, 0.0
        elif source.endswith("Foot"):
            pos_cost, ori_cost = 0.0, 20.0
        elif source in {"Pelvis", "Spine3"}:
            pos_cost, ori_cost = (20.0, 10.0) if source == "Pelvis" else (0.0, 10.0)
        elif source.endswith("Wrist"):
            pos_cost, ori_cost = 20.0, 5.0
        else:
            pos_cost, ori_cost = 5.0, 5.0
        table1[body] = [source, pos_cost, ori_cost, pos_offset, rot_offset]
        table2[body] = [source, pos_cost, ori_cost, pos_offset, rot_offset]
    cfg = {
        "robot_root_name": robot.root_body,
        "human_root_name": "Pelvis",
        "ground_height": 0.0,
        "human_height_assumption": actual_human_height,
        "use_ik_match_table1": True,
        "use_ik_match_table2": True,
        "human_scale_table": {n: scale for n in target},
        "ik_match_table1": table1,
        "ik_match_table2": table2,
        "irmv_calibration": {
            "synthetic": synthetic,
            "robot_model_sha256": robot.calibration_fingerprint,
            "actual_human_height_m": actual_human_height,
            "robot_height_m": robot_height,
            "position_scale": scale,
            "source_origin_xy": origin.tolist(),
            "source_heading_rad": heading,
            "robot_qpos": qpos.tolist(),
            "calibrated_at_ns": time.time_ns(),
            "scope": "Numerical initial alignment; contact feasibility and live tracking require validation",
        },
    }
    write_json(output, cfg)
    return cfg


class Retargeter:
    def __init__(self, robot, calibration_path, *, allow_synthetic=False):
        from general_motion_retargeting import GeneralMotionRetargeting
        from general_motion_retargeting.params import ROBOT_XML_DICT, IK_CONFIG_DICT

        self.robot = robot
        self.config = json.loads(calibration_path.read_text())
        self.meta = self.config["irmv_calibration"]
        if self.meta.get("robot_model_sha256") != robot.calibration_fingerprint:
            raise ValueError(
                "Calibration is missing the robot identity or belongs to a different robot revision; recalibrate with the installed model"
            )
        if self.meta["synthetic"] and not allow_synthetic:
            raise ValueError(
                "Synthetic calibration cannot be used for live Pico; calibrate first"
            )
        ROBOT_XML_DICT["irmv"] = SCENE
        IK_CONFIG_DICT.setdefault("xrobot", {})["irmv"] = calibration_path
        self.gmr = GeneralMotionRetargeting("xrobot", "irmv", verbose=False)
        self.foot_meshes = []
        if not self.meta["synthetic"]:
            self._configure_live_geometry()
        self.gmr.configuration.update(np.asarray(self.meta["robot_qpos"]))
        self.data = mujoco.MjData(robot.model)

    def _configure_live_geometry(self):
        # Separate the shared world-Z translation from calibrated body offsets.
        target = robot_as_human(self.robot, self.meta["robot_qpos"])
        vertical = np.zeros(3)
        pelvis = Rotation.from_quat(target["Pelvis"][1], scalar_first=True)
        vertical[2] = pelvis.apply(self.gmr.pos_offsets1["Pelvis"])[2]
        for offsets in (self.gmr.pos_offsets1, self.gmr.pos_offsets2):
            for name, offset in offsets.items():
                rotation = Rotation.from_quat(target[name][1], scalar_first=True)
                offset -= rotation.inv().apply(vertical)
        self.gmr.set_ground_offset(-vertical[2])

        model = self.robot.model
        feet = {
            model.body(f"{side}_ankle_{axis}_link").id
            for side in ("left", "right")
            for axis in ("pitch", "roll")
        }
        for geom in range(model.ngeom):
            if (
                model.geom_bodyid[geom] in feet
                and model.geom_contype[geom]
                and model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH
            ):
                mesh = model.geom_dataid[geom]
                start = model.mesh_vertadr[mesh]
                self.foot_meshes.append(
                    (geom, model.mesh_vert[start : start + model.mesh_vertnum[mesh]])
                )
        if not self.foot_meshes:
            raise ValueError("Live Pico retargeting requires foot collision meshes")

    def step(self, human_frame):
        human = aligned_human(
            human_frame, self.meta["source_origin_xy"], self.meta["source_heading_rad"]
        )
        qpos = self.gmr.retarget(copy.deepcopy(human), offset_to_ground=False)
        if qpos.shape != (32,) or not np.isfinite(qpos).all():
            raise ValueError("Invalid IRMV retarget result")
        if np.any(qpos[7:] < self.robot.limits[:, 0] - 0.005) or np.any(
            qpos[7:] > self.robot.limits[:, 1] + 0.005
        ):
            raise ValueError("Retarget result violates IRMV joint limits")
        if self.foot_meshes:
            self.data.qpos[:] = qpos
            mujoco.mj_kinematics(self.robot.model, self.data)
            lowest = min(
                np.min(vertices @ self.data.geom_xmat[g].reshape(3, 3)[2])
                + self.data.geom_xpos[g, 2]
                for g, vertices in self.foot_meshes
            )
            qpos[2] += max(0.0, 0.002 - lowest)
        return qpos

    def payload(self, human_frame, *, seq, received_ns=None):
        qpos = self.step(human_frame)
        pos, quat = self.robot.fk(qpos, self.data)
        stamp = time.time_ns()
        return {
            "seq": seq,
            "pico_recv_time_ns": int(received_ns or stamp),
            "publish_t_ns": stamp,
            "joint_names": self.robot.names,
            "body_names": self.robot.bodies,
            "joint_pos": qpos[7:].tolist(),
            "body_pos_w": pos.tolist(),
            "body_quat_w": quat.tolist(),
            "qpos": qpos.tolist(),
            "paused": False,
        }


class PicoInput:
    """Same XRoboToolkit API and coordinate transform as pinned upstream XRobotStreamer.

    SDK is imported only here, so CPU simulation has no Pico or robot dependency.
    """

    def __init__(self):
        try:
            import xrobotoolkit_sdk as sdk
        except ImportError as exc:
            raise RuntimeError(
                "Install XRoboToolkit PC Service + its Python binding on the Pico receiver; see README"
            ) from exc
        self.sdk = sdk
        self.sdk.init()
        self.coord = Rotation.from_matrix([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        self._body_key = None
        self._body_updated = 0.0

    def read(self, *, fresh_only=False):
        self.body_status = "unavailable"
        if not self.sdk.is_body_data_available():
            return None
        raw = np.asarray(self.sdk.get_body_joints_pose(), dtype=np.float64)
        if raw.shape != (24, 7) or not np.isfinite(raw).all():
            raise ValueError("Expected finite XRoboToolkit body data [24,7]")
        if np.any(np.linalg.norm(raw[:, 3:7], axis=-1) < 0.5):
            raise ValueError("Invalid XRoboToolkit orientation")
        timestamp = getattr(self.sdk, "get_body_timestamp_ns", None)
        stamp = timestamp() if timestamp is not None else 0
        self.body_timestamp_ns = int(stamp)
        key = stamp if stamp > 0 else raw.tobytes()
        now = time.monotonic()
        if key != self._body_key:
            self._body_key = key
            self._body_updated = now
        elif fresh_only or now - self._body_updated > 0.5:
            self.body_status = "unchanged"
            return None
        self.body_age_ms = round((now - self._body_updated) * 1000, 2)
        self.body_status = "available"
        positions = self.coord.apply(raw[:, :3])
        quats = (self.coord * Rotation.from_quat(raw[:, 3:])).as_quat(scalar_first=True)
        return {
            n: [p.tolist(), q.tolist()]
            for n, p, q in zip(XROBOT_NAMES, positions, quats)
        }

    def buttons(self):
        return {n: bool(getattr(self.sdk, f"get_{n}_button")()) for n in "ABXY"}

    def close(self):
        if hasattr(self.sdk, "close"):
            self.sdk.close()
