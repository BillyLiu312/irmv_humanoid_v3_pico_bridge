from __future__ import annotations

import time
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from . import paths as _paths  # noqa: F401 - register pinned sim2real checkout
from sim2real.rl_policy.utils.motion import MotionData
from sim2real.rl_policy.utils.motion_buffer import RealtimeMotionBuffer


def _payload_flag(value):
    if value is None:
        return False
    array = np.asarray(value)
    scalar = array.reshape(-1)[0].item() if array.size else False
    if isinstance(scalar, str):
        return scalar.strip().lower() in {"1", "true", "yes", "on"}
    return bool(scalar)


def _strict_integral(value, name):
    """Require a non-boolean, nonnegative integer scalar."""
    if value is None:
        raise ValueError(f"Strict reference payload requires an integer {name}")
    array = np.asarray(value)
    if array.size != 1:
        raise ValueError(f"Strict reference payload requires an integer {name}")
    scalar = array.reshape(-1)[0].item()
    if isinstance(scalar, (bool, np.bool_)) or not isinstance(
        scalar, (int, np.integer)
    ):
        raise ValueError(f"Strict reference payload requires an integer {name}")
    result = int(scalar)
    if result < 0:
        raise ValueError(f"Strict reference payload requires a nonnegative {name}")
    return result


def _strict_reference_seq(value):
    return _strict_integral(value, "seq")


def _strict_reference_publish_ns(value):
    return _strict_integral(value, "publish_t_ns")


class MotionClip:
    def __init__(self, robot, path):
        self.robot = robot
        self.path = path
        with np.load(path, allow_pickle=False) as a:
            names = a["joint_names"].tolist()
            if len(names) != 25 or set(names) != set(robot.names):
                raise ValueError(
                    "Motion joint_names must cover the 25 description joints"
                )
            if "body_names" in a and a["body_names"][0] != robot.root_body:
                raise ValueError("Motion body 0 must be pelvis")
            fps = float(a["fps"].item())
            q = a["joint_pos"][:, [names.index(n) for n in robot.names]].astype(
                np.float64
            )
            p = a["body_pos_w"][:, 0].astype(np.float64)
            quat = a["body_quat_w"][:, 0].astype(np.float64)
        if (
            not all(np.isfinite(x).all() for x in [q, p, quat])
            or len(q) < 3
            or not np.isfinite(fps)
            or fps <= 0
            or q.shape != (len(q), 25)
            or p.shape != (len(q), 3)
            or quat.shape != (len(q), 4)
            or not np.allclose(np.linalg.norm(quat, axis=1), 1, atol=0.01)
        ):
            raise ValueError("Invalid motion file")
        src_times = np.arange(len(q)) / fps
        ts = np.arange(int(np.floor(src_times[-1] / 0.02)) + 1) * 0.02
        if len(ts) < 12:
            raise ValueError("Motion requires at least 12 resampled frames")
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
        if not 0 <= frame <= len(self) - 12:
            raise ValueError("Incomplete reference window")
        idx = np.arange(frame, frame + 12)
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

    REFERENCE_TIMEOUT_NS = 150_000_000

    def __init__(
        self,
        robot,
        connect=None,
        tolerance_s=0.04,
        track_freshness=False,
        *,
        pico_after_ns=None,
    ):
        self.expected_joints, self.expected_bodies = robot.names, robot.bodies
        self.track_freshness = bool(track_freshness)
        self._pico_after_ns = pico_after_ns
        self._pico_start_ns = None
        self._pause_count = 0
        # Freshness state must exist before super().__init__ can start the ZMQ thread.
        self._reference_lock = threading.Lock()
        self._reference_generation = 0
        self._reference_segment_active = False
        self._reference_paused = False
        self._last_reference_monotonic_ns = None
        self._last_reference_seq = None
        self._last_reference_publish_ns = None
        self._reference_retirement_cutoff_ns = None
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
            raise ValueError("Stream body_names differ from IRMV description")
        return super()._set_layout_locked(
            joint_names=joint_names, body_names=body_names
        )

    def _RealtimeMotionBuffer__append_payload(
        self, payload, recv_time_ns=None, monotonic_ns=None
    ):
        # Validate the network receiver path as well as deterministic test injection.
        if isinstance(payload, (str, bytes)):
            payload = json.loads(payload)
        if payload.get("joint_names") != self.expected_joints:
            raise ValueError("Stream joint_names differ from IRMV policy order")
        if payload.get("body_names") != self.expected_bodies:
            raise ValueError("Stream body_names differ from IRMV description")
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
        if not self.track_freshness:
            # Legacy sim/replay path: paused holds and duplicate timestamps stay
            # observable exactly as the pinned upstream buffer recorded them.
            return super()._RealtimeMotionBuffer__append_payload(
                payload, recv_time_ns=recv_time_ns
            )
        monotonic_ns = (
            time.monotonic_ns() if monotonic_ns is None else int(monotonic_ns)
        )
        with self._reference_lock:
            # Validate identity before any segment state can change; otherwise an
            # absent/malformed counter could reset ordering or extend freshness.
            seq = _strict_reference_seq(payload.get("seq"))
            publish_ns = _strict_reference_publish_ns(payload.get("publish_t_ns"))
            received_wall_ns = (
                int(recv_time_ns) if recv_time_ns is not None else time.time_ns()
            )
            if abs(received_wall_ns - publish_ns) >= self.REFERENCE_TIMEOUT_NS:
                # Stale or far-future queued packet: its publication stamp is not
                # comparable to this receive time, so it cannot advance state or
                # poison the watermark for later legitimate packets.
                return
            watermark_ns = self._last_reference_publish_ns
            if watermark_ns is not None and publish_ns <= watermark_ns:
                # Repeat/regressing publication. This watermark survives segment
                # retirement, so replayed old frames cannot be rebased by the
                # upstream clock aligner; a reset counter still needs a new stamp.
                return
            last_ns = self._last_reference_monotonic_ns
            if (
                self._reference_segment_active
                and last_ns is not None
                and monotonic_ns - last_ns >= self.REFERENCE_TIMEOUT_NS
            ):
                # Retire the expired segment before interpreting control flags
                # on packets that may have been queued by the old publisher.
                self._retire_reference_locked(received_wall_ns)
            if (
                not self._reference_segment_active
                and not self._publication_after_retirement_locked(publish_ns)
            ):
                return
            if _payload_flag(payload.get("paused", False)):
                # A valid forward paused source is unusable immediately and never
                # refreshes the monotonic clock.
                if not self._reference_paused:
                    self._pause_count += 1
                self._reference_paused = True
                self._retire_reference_locked(received_wall_ns)
                self._last_reference_publish_ns = publish_ns
                return
            first_frame = _payload_flag(
                payload.get("motion_first_frame", payload.get("first_frame", False))
            )
            if self._pico_after_ns is not None:
                start = _strict_integral(
                    payload.get("pico_start_ns", 0), "pico_start_ns"
                )
                if not self._pico_after_ns < start <= publish_ns:
                    return
                if self._pico_start_ns is not None and start < self._pico_start_ns:
                    return
                # A new X activation starts a new window even if pause packets were lost.
                first_frame = first_frame or start != self._pico_start_ns
                self._pico_start_ns = start
            if first_frame:
                # An explicit segment transition may use the frame carrying it,
                # subject to the stale/publication checks above.
                self._retire_reference_locked(received_wall_ns)
            elif (
                self._reference_segment_active
                and self._last_reference_seq is not None
                and seq <= self._last_reference_seq
            ):
                # Duplicate or out-of-order frame: do not extend freshness.
                return
            super()._RealtimeMotionBuffer__append_payload(
                payload, recv_time_ns=recv_time_ns
            )
            self._reference_paused = False
            self._reference_segment_active = True
            self._last_reference_monotonic_ns = monotonic_ns
            self._last_reference_seq = seq
            self._last_reference_publish_ns = publish_ns

    def append(self, payload, received_ns=None, monotonic_ns=None):
        # The upstream receiver uses this same parser; name is private in pinned commit.
        self._RealtimeMotionBuffer__append_payload(
            payload, recv_time_ns=received_ns, monotonic_ns=monotonic_ns
        )

    @property
    def reference_generation(self):
        with self._reference_lock:
            return self._reference_generation

    def _retire_reference_locked(self, cutoff_ns):
        """Drop the usable segment; the caller holds ``_reference_lock``."""
        if not self._reference_segment_active:
            return
        self._reference_segment_active = False
        self._reference_generation += 1
        self._reference_retirement_cutoff_ns = int(cutoff_ns)
        self._last_reference_monotonic_ns = None
        self._last_reference_seq = None
        with self._lock:
            self._clear_frames_locked()

    def _publication_after_retirement_locked(self, publish_ns):
        cutoff_ns = self._reference_retirement_cutoff_ns
        return cutoff_ns is None or publish_ns > cutoff_ns

    def fresh_sample(
        self, now_ns: int, monotonic_ns: int
    ) -> tuple[int, MotionData | None]:
        """Return ``(generation, window)`` atomically, or ``(generation, None)``.

        ``now_ns`` is wall time for the interpolated playback window; the local
        monotonic clock alone decides whether the reference has expired.  A
        window is only valid when frames bracket every requested timestamp, so
        buffer edge holds never count as a fresh segment.
        """
        if not self.track_freshness:
            raise RuntimeError(
                "fresh_sample requires MotionStream(track_freshness=True)"
            )
        now = int(now_ns)
        monotonic = int(monotonic_ns)
        with self._reference_lock:
            generation, ready = self._reference_window_ready_locked(now, monotonic)
            if not ready:
                return generation, None
            times = now - self._delay_ns + self._future_steps_ns
            return generation, self._sample_window(times)

    def reference_ready(self, now_ns: int, monotonic_ns: int) -> tuple[int, bool]:
        """Validate the window without allocating samples, sharing freshness state."""
        if not self.track_freshness:
            raise RuntimeError(
                "reference_ready requires MotionStream(track_freshness=True)"
            )
        with self._reference_lock:
            return self._reference_window_ready_locked(int(now_ns), int(monotonic_ns))

    def diagnostics(self):
        with self._reference_lock:
            return dict(
                reference_seq=self._last_reference_seq,
                publish_ns=self._last_reference_publish_ns,
                generation=self._reference_generation,
                pico_start_ns=self._pico_start_ns,
            )

    @property
    def activation(self):
        # Read only under the reference lock (including the send guard).
        return self._pico_start_ns, self._pause_count

    @contextmanager
    def hold_guard(self, activation, now_ns, monotonic_ns):
        with self._reference_lock:
            _, ready = self._reference_window_ready_locked(now_ns, monotonic_ns)
            yield (
                not ready
                and not self._reference_paused
                and activation == self.activation
            )

    def reference_status(self, now_ns: int) -> str:
        """Describe an unavailable reference without changing its admission state."""
        with self._reference_lock:
            stamp = self._last_reference_publish_ns
            if stamp is None:
                return "no_frames"
            if abs(now_ns - stamp) >= self.REFERENCE_TIMEOUT_NS:
                return "stale"
            if self._reference_paused:
                return "paused"
            return "buffering"

    @contextmanager
    def reference_guard(
        self, generation: int, now_ns: int, monotonic_ns: int
    ) -> Iterator[bool]:
        """Hold the reference lock across the block while validating identity."""
        if not self.track_freshness:
            raise RuntimeError(
                "reference_guard requires MotionStream(track_freshness=True)"
            )
        expected_generation = int(generation)
        with self._reference_lock:
            current, ready = self._reference_window_ready_locked(
                int(now_ns), int(monotonic_ns)
            )
            yield bool(ready and current == expected_generation)

    def _reference_window_ready_locked(self, now_ns, monotonic_ns):
        """Return ``(generation, ready)`` for a usable window; hold the ref lock."""
        if self._reference_segment_active:
            last_ns = self._last_reference_monotonic_ns
            if (
                self._reference_paused
                or last_ns is None
                or monotonic_ns - last_ns >= self.REFERENCE_TIMEOUT_NS
            ):
                self._retire_reference_locked(now_ns)
        if self._reference_paused or not self._reference_segment_active:
            return self._reference_generation, False
        # Keep an extra interpolation bracket at the oldest requested timestamp.
        self.cleanup(now_ns - self._history_ns - 40_000_000)
        offset_ns = now_ns - self._delay_ns
        first_ns = offset_ns + int(self._future_steps_ns[0])
        last_ns = offset_ns + int(self._future_steps_ns[-1])
        with self._lock:
            stamps = self._timestamps_ns
            if len(stamps) < 2 or first_ns < stamps[0] or last_ns > stamps[-1]:
                return self._reference_generation, False
        return self._reference_generation, True

    def _sample_window(self, times):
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

    def sample(self, now_ns=None):
        now = time.time_ns() if now_ns is None else int(now_ns)
        # Keep an extra interpolation bracket at the oldest requested timestamp.
        self.cleanup(now - self._history_ns - 40_000_000)
        times = now - self._delay_ns + self._future_steps_ns
        return self._sample_window(times)

    def close(self):
        self._motion_stream_stop.set()
        if self._motion_stream_thread is not None:
            self._motion_stream_thread.join(timeout=2)
        if self._motion_stream_socket is not None:
            self._motion_stream_socket.close(0)
