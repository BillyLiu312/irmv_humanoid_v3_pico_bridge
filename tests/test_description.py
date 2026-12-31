import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from irmv_teleop.robot import RobotModel
from irmv_teleop.retarget import calibration_pose


def test_left_hip_axis_in_pelvis():
    robot = RobotModel()
    m = robot.model
    assert (m.nq, m.nv, m.nu) == (32, 31, 25)
    d = mujoco.MjData(m)
    axis = np.array([0, np.sqrt(3) / 2, -0.5])
    offset = [0.0002, 0.0201339745962154, -0.0710025773880711]
    for angle in (0, 0.3):
        d.joint("left_hip_pitch_joint").qpos[0] = angle
        mujoco.mj_forward(m, d)
        np.testing.assert_allclose(
            d.joint("left_hip_pitch_joint").xaxis, axis, atol=1e-9
        )
        np.testing.assert_allclose(
            d.body("left_hip_roll_link").xpos - d.body("left_hip_pitch_link").xpos,
            Rotation.from_rotvec(angle * axis).apply(offset),
            atol=1e-9,
        )
    for name in robot.names:
        expected = (
            0.0716121192
            if "ankle" in name
            else 0.0358060596
            if any(x in name for x in ("elbow", "wrist", "shoulder"))
            else 0.125579552
        )
        assert m.dof_armature[m.joint(name).dofadr[0]] == expected
    np.testing.assert_allclose(m.actuator_forcerange, np.tile([-50, 50], (25, 1)))


def test_height_uses_visual_envelope():
    robot = RobotModel()
    q, height = calibration_pose(robot, arms_down=True)
    assert height > 1
    m = robot.model
    d = mujoco.MjData(m)
    robot.fk(q, d)
    contacts = [i for i in range(m.ngeom) if m.geom_bodyid[i] and m.geom_contype[i]]
    assert {m.body(m.geom_bodyid[i]).name for i in contacts} == {
        "left_ankle_roll_link",
        "right_ankle_roll_link",
    }
    for i in contacts:
        j = m.geom_dataid[i]
        start = m.mesh_vertadr[j]
        z = (
            m.mesh_vert[start : start + m.mesh_vertnum[j]]
            @ d.geom_xmat[i].reshape(3, 3)[2]
            + d.geom_xpos[i, 2]
        )
        assert abs(z.min() - 0.002) < 1e-6
