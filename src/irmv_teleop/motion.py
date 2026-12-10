from __future__ import annotations

import time
import json

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .paths import CONFIG, ROOT
from sim2real.rl_policy.utils.motion import MotionData
from sim2real.rl_policy.utils.motion_buffer import RealtimeMotionBuffer


class MotionClip:
    def __init__(self, robot, path=None):
        self.robot = robot
        self.path = (
            path or (ROOT / CONFIG["motion_dir"] / CONFIG["default_motion"]).resolve()
        )
        with np.load(self.path, allow_pickle=False) as a:
            if a["joint_names"].tolist() != robot.names:
                raise ValueError(
                    "Reference joint_names must match the policy's 25-joint order"
                )
            fps = float(a["fps"].reshape(-1)[0])
            q = a["joint_pos"].astype(np.float64)
            p = a["body_pos_w"][:, 0].astype(np.float64)
            quat = a["body_quat_w"][:, 0].astype(np.float64)
        if (
            not all(np.isfinite(x).all() for x in [q, p, quat])
            or len(q) < 3
            or fps <= 0
        ):
            raise ValueError("Invalid motion file")
        src_times = np.arange(len(q)) / fps
        ts = np.arange(int(np.floor(src_times[-1] / 0.02)) + 1) * 0.02
        self.q = np.stack([np.interp(ts, src_times, q[:, j]) for j in range(25)], -1)
        self.p = np.stack([np.interp(ts, src_times, p[:, j]) for j in range(3)], -1)
        self.quat = Slerp(src_times, Rotation.from_quat(quat, scalar_first=True))(
            ts
        ).as_quat(scalar_first=True)
        self.qd = np.gradient(self.q, 0.02, axis=0)
        self.v = np.gradient(self.p, 0.02, axis=0)
        R = Rotation.from_quat(self.quat, scalar_first=True)
        self.w = np.zeros_like(self.p)
        self.w[1:-1] = (R[2:] * R[:-2].inv()).as_rotvec() / 0.04
        self.w[0] = (R[1] * R[0].inv()).as_rotvec() / 0.02
        self.w[-1] = (R[-1] * R[-2].inv()).as_rotvec() / 0.02
        self.fk_data = mujoco.MjData(robot.model)

    def __len__(self):
        return len(self.q)

    def state(self, frame):
        f = int(np.clip(frame, 0, len(self) - 1))
        R = Rotation.from_quat(self.quat[f], scalar_first=True)
        return np.r_[self.p[f], self.quat[f], self.q[f]], np.r_[
            self.v[f], R.inv().apply(self.w[f]), self.qd[f]
        ]

    def payload(self, frame, timestamp_ns=None):
        qpos, _ = self.state(frame)
        p, quat = self.robot.fk(qpos, self.fk_data)
        stamp = int(timestamp_ns if timestamp_ns is not None else time.time_ns())
        return {
            "seq": int(frame),
            "publish_t_ns": stamp,
            "pico_recv_time_ns": stamp,
            "joint_names": self.robot.names,
            "body_names": self.robot.bodies,
            "joint_pos": qpos[7:].tolist(),
            "body_pos_w": p.tolist(),
            "body_quat_w": quat.tolist(),
            "qpos": qpos.tolist(),
            "motion_first_frame": False,
            "paused": False,
        }

    def window(self, frame):
        idx = np.clip(np.arange(frame, frame + 12), 0, len(self) - 1)
        # Only root FK is consumed by this joint-interface policy.
        B = len(self.robot.bodies)
        bp = np.zeros((1, 12, B, 3), dtype=np.float32)
        bq = np.zeros((1, 12, B, 4), dtype=np.float32)
        bq[..., 0] = 1
        bp[0, :, 0], bq[0, :, 0] = self.p[idx], self.quat[idx]
        return MotionData(
            joint_pos=self.q[idx][None].astype(np.float32),
            joint_vel=self.qd[idx][None].astype(np.float32),
            body_pos_w=bp,
            body_quat_w=bq,
            body_lin_vel_w=np.zeros_like(bp),
            body_ang_vel_w=np.zeros_like(bp),
            timestamps_ns=(idx * 20_000_000)[None],
        )


class MotionStream(RealtimeMotionBuffer):
    """Pinned sim2real buffer adapter: strict IRMV layout, deterministic clock and cleanup."""

    def __init__(self, robot, connect=None, tolerance_s=0.04):
        self.expected_joints, self.expected_bodies = robot.names, robot.bodies
        super().__init__(
            robot.cfg,
            range(-1, 11),
            motion_zmq_connect=connect,
            dt_s=0.02,
            tolerance_s=tolerance_s,
            root_body_name=robot.root_body,
        )

    def _set_layout_locked(self, *, joint_names, body_names):
        if joint_names is not None and joint_names != self.expected_joints:
            raise ValueError("Stream joint_names differ from IRMV policy order")
        if body_names is not None and body_names != self.expected_bodies:
            raise ValueError("Stream body_names differ from IRMV frozen model")
        return super()._set_layout_locked(
            joint_names=joint_names, body_names=body_names
        )

    def _RealtimeMotionBuffer__append_payload(self, payload, recv_time_ns=None):
        # Validate the network receiver path as well as deterministic test injection.
        if isinstance(payload, (str, bytes)):
            payload = json.loads(payload)
        if payload.get("joint_names") != self.expected_joints:
            raise ValueError("Stream joint_names differ from IRMV policy order")
        if payload.get("body_names") != self.expected_bodies:
            raise ValueError("Stream body_names differ from IRMV frozen model")
        expected = {
            "joint_pos": (25,),
            "body_pos_w": (len(self.expected_bodies), 3),
            "body_quat_w": (len(self.expected_bodies), 4),
        }
        for key, shape in expected.items():
            x = np.asarray(payload.get(key), dtype=np.float64)
            if x.shape != shape or not np.isfinite(x).all():
                raise ValueError(f"Invalid stream {key}; expected finite {shape}")
        norm = np.linalg.norm(payload["body_quat_w"], axis=-1)
        if not np.allclose(norm, 1.0, atol=0.01):
            raise ValueError("Invalid stream unit quaternion")
        return super()._RealtimeMotionBuffer__append_payload(
            payload, recv_time_ns=recv_time_ns
        )

    def append(self, payload, received_ns=None):
        # The upstream receiver uses this same parser; name is private in pinned commit.
        self._RealtimeMotionBuffer__append_payload(payload, recv_time_ns=received_ns)

    def sample(self, now_ns=None):
        now = time.time_ns() if now_ns is None else int(now_ns)
        # Keep an extra interpolation bracket at the oldest requested timestamp.
        self.cleanup(now - self._history_ns - 40_000_000)
        times = now - self._delay_ns + self._future_steps_ns
        shape = (1, len(times))
        q = np.zeros((*shape, 25), dtype=np.float32)
        bp = np.zeros((*shape, self._num_bodies, 3), dtype=np.float32)
        bq = np.zeros((*shape, self._num_bodies, 4), dtype=np.float32)
        qd, bv, bw = np.zeros_like(q), np.zeros_like(bp), np.zeros_like(bp)
        with self._lock:
            self._fill_sample_frames_locked(
                times, q[0], qd[0], bp[0], bv[0], bq[0], bw[0]
            )
        return MotionData(
            joint_pos=q,
            joint_vel=qd,
            body_pos_w=bp,
            body_quat_w=bq,
            body_lin_vel_w=bv,
            body_ang_vel_w=bw,
            timestamps_ns=times[None],
        )

    def close(self):
        self._motion_stream_stop.set()
        if self._motion_stream_thread is not None:
            self._motion_stream_thread.join(timeout=2)
        if self._motion_stream_socket is not None:
            self._motion_stream_socket.close(0)
