import numpy as np
import pytest
import time
from types import SimpleNamespace
from irmv_teleop import runtime
from irmv_teleop.motion import MotionClip
from irmv_teleop.events import EventLog


def test_slow_viewer_does_not_change_trace(
    tmp_path, monkeypatch, policy_path, motion_path, clip
):
    traces = []
    original = runtime.TrackingPolicy.step

    def record(self, ref):
        a, q = original(self, ref)
        traces[-1].append(np.r_[self.io.data.qpos, a, q, ref.joint_pos[0, 0]])
        return a, q

    monkeypatch.setattr(runtime.TrackingPolicy, "step", record)
    view = SimpleNamespace(sync=lambda: time.sleep(0.022), close=lambda: None)
    monkeypatch.setattr(runtime, "viewer_for", lambda *args: view)
    for viewer in (False, True):
        traces.append([])
        with EventLog(directory=tmp_path) as events:
            result = runtime.run_sim(
                policy=policy_path,
                motion=motion_path,
                stand_only=False,
                viewer=viewer,
                seconds=0.1,
                events=events,
            )
        assert result["policy_steps"] == 5 and result["physics_steps"] == 20
    np.testing.assert_array_equal(*traces)
    np.testing.assert_allclose(np.asarray(traces[0])[:, -25:], clip.q[:5], atol=1e-7)


def test_reference_follows_moving_pelvis_without_losing_pose(robot, clip):
    pose = robot.default_qpos.copy()
    sample = clip.window(0)
    yaw_offset = np.array([0.5**0.5, 0, 0, 0.5**0.5])
    sample.body_quat_w[0, 1, 0] = [0, 0, 0, 1]
    for step in (1, 2, 100):
        sample.body_pos_w[0, 1, 0] = [step, -step, 1.2]
        root = [0.03 * step, 0.02 * step, 0.85 - 0.001 * step]
        runtime._set_reference_pose(pose, root, sample, yaw_offset)
        np.testing.assert_array_equal(pose[:3], root)
        np.testing.assert_allclose(pose[3:7], yaw_offset, atol=1e-7)
        np.testing.assert_allclose(pose[7:], clip.q[1], atol=1e-7)
        np.testing.assert_allclose(sample.body_pos_w[0, 1, 0], [step, -step, 1.2])


def test_last_window_and_short_clip(robot, motion_path, tmp_path, clip):
    np.testing.assert_allclose(
        clip.window(len(clip) - 12).joint_pos[0, -1], clip.q[-1], atol=1e-7
    )
    with pytest.raises(ValueError):
        clip.window(len(clip) - 11)
    with np.load(motion_path) as data:
        np.savez(
            tmp_path / "short.npz",
            **{k: data[k][:5] if data[k].ndim >= 2 else data[k] for k in data},
        )
    with pytest.raises(ValueError, match="12"):
        MotionClip(robot, tmp_path / "short.npz")
