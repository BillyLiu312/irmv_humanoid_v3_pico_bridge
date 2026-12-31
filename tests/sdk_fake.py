"""Native SDK Fake fixture. No real backend and no installed deployment edits."""

import json
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation

from irmv_teleop.retarget import (
    XROBOT_NAMES,
    calibration_pose,
    robot_as_human,
    make_calibration,
)
from irmv_teleop.robot import RobotModel


def sdk_environment():
    return tuple(
        Path(os.environ[key]).resolve() for key in ("IRMV_SDK_SOURCE", "IRMV_SDK_BUILD")
    )


def sdk_binaries(build):
    return {
        name: next(
            root / name for root in (build / "bin", build) if (root / name).is_file()
        )
        for name in ("application", "robot_runtime")
    }


def write_fixture(directory, *, sdk_source, domain):
    directory.mkdir()
    robot = RobotModel()
    names = robot.names[::-1]
    document = json.loads((sdk_source / "config/fake/run.json").read_text())
    assert document["backend"] == "fake"
    document.update(
        robot_instance="instance.json", dds=dict(domain=domain, interface="lo")
    )
    runtime = document["runtime"]
    runtime["imu_required"] = True
    runtime["damping"]["kd"] = dict.fromkeys(names, 2.0)
    for k, v in [
        ("joint_velocity_limits", 10),
        ("target_velocity_limits", 10),
        ("torque_limits", 20),
    ]:
        runtime["safety"][k] = dict.fromkeys(names, v)
    document["application"]["initialization"].update(
        target_position=dict.fromkeys(names, 0.0),
        gains=dict.fromkeys(names, dict(kp=10.0, kd=1.0)),
    )
    model = dict(
        schema_version=1,
        model_id="bridge-fake",
        revision="1",
        units=dict(position="rad", velocity="rad_s", torque="Nm"),
        joints=[
            dict(
                name=n,
                position_min=lo,
                position_max=hi,
                velocity_limit=10,
                torque_limit=20,
            )
            for n, (lo, hi) in zip(names, robot.limits[::-1])
        ],
    )
    sample = dict(
        q=0.0,
        dq=0.0,
        tau_est=0.0,
        valid=True,
        connected=True,
        freq_hz=500.0,
        error_code=0,
    )
    imu = dict(
        valid=True,
        rx_stamp_us=0,
        orientation_rpy=[0.0] * 3,
        angular_velocity=[0.0] * 3,
        linear_acceleration=[0.0] * 3,
    )
    scenario = dict(
        entries=[
            dict(
                elapsed_us=0,
                feedback=dict(count=25, joints=[sample] * 25, imu=imu),
                write_result=dict(accepted=True),
            )
        ]
    )
    for name, obj in [
        ("run", document),
        ("model", model),
        ("instance", dict(schema_version=1, robot_model="model.json")),
        ("scenario", scenario),
    ]:
        (directory / f"{name}.json").write_text(json.dumps(obj))
    pose, height = calibration_pose(robot, arms_down=True)
    frame = robot_as_human(robot, pose)
    make_calibration(robot, frame, height, directory / "irmv-teleop/calibration.json")
    inverse = Rotation.from_euler("x", -np.pi / 2)
    raw = []
    for name in XROBOT_NAMES:
        p, q = frame.get(name, frame["Pelvis"])
        raw.append(
            np.r_[
                inverse.apply(p),
                (inverse * Rotation.from_quat(q, scalar_first=True)).as_quat(),
            ].tolist()
        )
    (directory / "xrobotoolkit_sdk.py").write_text(
        """from pathlib import Path
import time
import os
def init(): pass
def close(): pass
def get_left_controller_pose(): return [0]*6+[1]
def get_X_button(): return Path('x').exists()
def is_body_data_available():
    if Path('die').exists(): os._exit(23)
    return not Path('loss').exists()
def get_body_timestamp_ns(): return time.monotonic_ns()//20000000*20000000
def get_body_joints_pose(): return """
        + repr(raw)
        + "\n"
    )
    return SimpleNamespace(
        directory=directory,
        config=directory / "run.json",
        scenario=directory / "scenario.json",
        model=directory / "model.json",
        layout_names=tuple(names),
        policy_names=tuple(robot.names),
    )
