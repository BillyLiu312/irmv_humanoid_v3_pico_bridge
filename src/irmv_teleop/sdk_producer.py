"""SDK external producer for policy tracking or a stationary policy reference.

The policy producer is an unarmed source. It reads the runtime's ``RobotState``,
validates the live runtime/layout/feedback and the PICO reference window, runs
the frozen policy at the existing host cadence and publishes an
``ExternalTarget`` whenever both inputs are ready. It never prepares a first
frame, never waits for an authorization and never writes the execution command
lane; the SDK application selects a source and enters External on its own.

The transport boundary is duck typed for deterministic tests; production wraps
the generated ``irmv.protocol.wire`` types through
:mod:`irmv_teleop.sdk_dds`. The generated binding is imported lazily so legacy
commands and ``--help`` do not require it.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import queue
import threading
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from .fps import InferenceFPS, format_fps

EXTERNAL_TARGET_PROTOCOL_VERSION = 1
EXECUTION_PROTOCOL_VERSION = 4
MAX_JOINTS = 64

TARGET_PERIOD_US = 20_000
REFERENCE_TIMEOUT_NS = 150_000_000
FEEDBACK_TIMEOUT_NS = 100_000_000
# One 260 ms reference window plus scheduling margin, never renewed by holds.
MAX_HOLD_NS = 350_000_000
STATE_EVIDENCE_PERIOD_NS = 1_000_000_000
LOOP_PERIOD_S = 0.002

STOP_REASON_NAMES = {
    0: "STOP_NONE",
    1: "STOP_REQUESTED",
    2: "STOP_COMMAND_TIMEOUT",
    3: "STOP_SOURCE_STATE_TIMEOUT",
    4: "STOP_SUPERVISOR_TIMEOUT",
}
EXECUTION_STATE_NAMES = {
    0: "BOOT",
    1: "ZERO_TORQUE",
    2: "DAMPING",
    3: "TRACKING",
    4: "FAULT",
    5: "BENCH",
}


def _enum_value(value) -> int:
    """Generated IDL enums are plain ``Enum`` (not ``IntEnum``)."""
    return int(value if isinstance(value, int) else value.value)


def _text_value(value) -> str:
    """Read a generated ``Text64``/``Text256`` (bytes are a list of chars)."""
    if isinstance(value, str):
        return value
    count = int(value.count)
    raw = value.bytes
    return raw[:count] if isinstance(raw, str) else "".join(raw[:count])


def _id_bytes(value) -> bytes:
    raw = value if isinstance(value, (bytes, bytearray)) else bytes(value)
    if len(raw) != 16:
        raise ValueError(f"DDS identity is {len(raw)} bytes, expected 16")
    return bytes(raw)


def _id_hex(value) -> str:
    return _id_bytes(value).hex()


def _text64(wire, value: str):
    data = value.encode("utf-8")
    if len(data) > 64:
        raise ValueError("DDS text exceeds 64 bytes")
    return wire.Text64(len(data), data.decode("utf-8") + "\0" * (64 - len(data)))


def _joint_values(values) -> list[float]:
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all() or values.ndim != 1:
        raise ValueError("Joint values must be a finite vector")
    padded = np.zeros(MAX_JOINTS, dtype=np.float64)
    padded[: len(values)] = values
    return padded.tolist()


@dataclass(frozen=True)
class JointLayout:
    """One-to-one SDK/policy joint mapping derived from ordered names."""

    sdk_names: tuple[str, ...]
    policy_names: tuple[str, ...]
    layout_id: str
    policy_to_sdk: np.ndarray
    sdk_to_policy: np.ndarray

    @classmethod
    def from_names(cls, sdk_names, policy_names) -> "JointLayout":
        sdk = tuple(str(name) for name in sdk_names)
        policy = tuple(str(name) for name in policy_names)
        if not sdk or not policy:
            raise ValueError("Joint layout must not be empty")
        for label, names in (("SDK", sdk), ("policy", policy)):
            if len(set(names)) != len(names):
                raise ValueError(f"{label} joint layout contains duplicates")
        if len(sdk) != len(policy):
            raise ValueError("SDK and policy joint layouts differ in length")
        if set(sdk) != set(policy):
            missing = sorted(set(policy) - set(sdk))
            unknown = sorted(set(sdk) - set(policy))
            raise ValueError(
                f"SDK and policy joint layouts differ; missing={missing} "
                f"unknown={unknown}"
            )
        policy_index = {name: index for index, name in enumerate(policy)}
        sdk_index = {name: index for index, name in enumerate(sdk)}
        policy_to_sdk = np.asarray([sdk_index[name] for name in policy], dtype=np.int64)
        sdk_to_policy = np.asarray([policy_index[name] for name in sdk], dtype=np.int64)
        encoded = json.dumps(
            list(sdk), separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        return cls(
            sdk_names=sdk,
            policy_names=policy,
            layout_id=hashlib.sha256(encoded).hexdigest(),
            policy_to_sdk=policy_to_sdk,
            sdk_to_policy=sdk_to_policy,
        )

    def encode(self, policy_order) -> np.ndarray:
        values = np.asarray(policy_order)
        if values.shape[-1] != len(self.policy_names):
            raise ValueError("Value order does not match the policy layout")
        out = np.empty_like(values)
        out[..., self.policy_to_sdk] = values
        return out

    def decode(self, sdk_order) -> np.ndarray:
        values = np.asarray(sdk_order)
        if values.shape[-1] != len(self.sdk_names):
            raise ValueError("Value order does not match the SDK layout")
        out = np.empty_like(values)
        out[..., self.sdk_to_policy] = values
        return out


def _rpy_to_wxyz(rpy) -> np.ndarray:
    rpy = np.asarray(rpy, dtype=np.float64)
    if rpy.shape != (3,) or not np.isfinite(rpy).all():
        raise ValueError("Invalid IMU orientation")
    quat = Rotation.from_euler("xyz", rpy).as_quat(scalar_first=True)
    norm = float(np.linalg.norm(quat))
    if not np.isfinite(norm) or norm < 1e-9:
        raise ValueError("Invalid IMU quaternion")
    return quat / norm


def _check_feedback(state, layout: JointLayout, *, require_healthy=False):
    """Validate a RobotState without allocating policy-order arrays."""
    if int(state.protocol_version) != EXECUTION_PROTOCOL_VERSION:
        raise ValueError(
            f"Unsupported RobotState protocol version {state.protocol_version}"
        )
    if _text_value(state.layout_id) != layout.layout_id:
        raise ValueError("RobotState layout_id does not match the joint layout")
    if require_healthy and not state.healthy:
        raise ValueError("RobotState is not healthy")
    feedback = state.feedback
    count = int(feedback.count)
    if count != len(layout.sdk_names):
        raise ValueError(
            f"Feedback count {count} does not match layout {len(layout.sdk_names)}"
        )
    if len(feedback.joints) < count:
        raise ValueError("Feedback joint array is too short")
    for index in range(count):
        joint = feedback.joints[index]
        if not joint.valid or not joint.connected:
            raise ValueError(f"Feedback joint {index} is not valid/connected")
        if not math.isfinite(float(joint.q)) or not math.isfinite(float(joint.dq)):
            raise ValueError("Feedback contains a non-finite joint value")
    imu = feedback.imu
    if not imu.valid:
        raise ValueError("Feedback IMU is not valid")
    rpy = imu.orientation_rpy
    omega = imu.angular_velocity
    if len(rpy) != 3 or not all(math.isfinite(float(x)) for x in rpy):
        raise ValueError("Invalid IMU orientation")
    if len(omega) != 3 or not all(math.isfinite(float(x)) for x in omega):
        raise ValueError("Feedback IMU angular velocity is invalid")


def robot_feedback(state, layout: JointLayout):
    """Map one SDK ``RobotState`` to policy-order ``qpos``/``qvel``."""
    _check_feedback(state, layout)
    feedback = state.feedback
    count = int(feedback.count)
    q_sdk = np.asarray([joint.q for joint in feedback.joints[:count]], dtype=np.float64)
    dq_sdk = np.asarray(
        [joint.dq for joint in feedback.joints[:count]], dtype=np.float64
    )
    imu = feedback.imu
    quat = _rpy_to_wxyz(imu.orientation_rpy)
    omega = np.asarray(imu.angular_velocity, dtype=np.float64)

    q = layout.decode(q_sdk)
    dq = layout.decode(dq_sdk)
    qpos = np.zeros(7 + len(q), dtype=np.float64)
    qpos[3:7] = quat
    qpos[7:] = q
    qvel = np.zeros(6 + len(dq), dtype=np.float64)
    qvel[3:6] = omega
    qvel[6:] = dq
    return qpos, qvel


class _FeedbackIO:
    """RobotIO-shaped read-only view used by ``TrackingPolicy``."""

    def __init__(self):
        self.qpos = np.zeros(0, dtype=np.float64)
        self.qvel = np.zeros(0, dtype=np.float64)

    def set(self, qpos, qvel):
        self.qpos = np.asarray(qpos, dtype=np.float64).copy()
        self.qvel = np.asarray(qvel, dtype=np.float64).copy()

    def read_state(self):
        return SimpleNamespace(
            qpos=self.qpos.copy(),
            qvel=self.qvel.copy(),
            qfrc_actuator=np.zeros(25, dtype=np.float64),
            tick=0,
        )

    def write_command(self, *args, **kwargs):
        raise RuntimeError("The SDK producer never writes through RobotIO")


class RealClock:
    def monotonic_ns(self):
        return time.monotonic_ns()

    def wall_ns(self):
        return time.time_ns()

    def sleep(self, seconds):
        time.sleep(seconds)


class DdsTransport:
    """Producer-side DDS adapter over the generated wire types."""

    def __init__(self, domain: int):
        from .sdk_dds import open_sdk_dds

        self.dds = open_sdk_dds(domain)
        self.wire = self.dds.types

    def take_states(self):
        return self.dds.take_states()

    def make_external_target(
        self,
        *,
        runtime_id,
        producer_id,
        sequence,
        source_state_seq,
        stamp_us,
        layout_id,
        q,
        dq,
        tau_ff,
        kp,
        kd,
    ):
        wire = self.wire
        arrays = [_joint_values(values) for values in (q, dq, tau_ff, kp, kd)]
        joints = wire.JointVector(len(q), *arrays)
        return wire.ExternalTarget(
            EXTERNAL_TARGET_PROTOCOL_VERSION,
            list(_id_bytes(runtime_id)),
            list(_id_bytes(producer_id)),
            int(sequence),
            int(source_state_seq),
            int(stamp_us),
            _text64(wire, layout_id),
            joints,
        )

    def write_external_target(self, sample):
        self.dds.write_external_target(sample)

    def close(self):
        self.dds.close()


class Producer:
    """One process-lifetime external source.

    Readiness is recomputed on every step from the newest valid RobotState and
    the PICO reference window. A valid target is published at the host cadence
    while both are fresh; the SDK application's selection state is never read
    here and cannot start or stop the stream.
    """

    def __init__(
        self,
        robot,
        layout: JointLayout,
        transport,
        reference,
        *,
        clock=None,
        process_id=None,
        policy_factory=None,
        logger=None,
        target_period_us=TARGET_PERIOD_US,
        reference_timeout_ns=REFERENCE_TIMEOUT_NS,
        feedback_timeout_ns=FEEDBACK_TIMEOUT_NS,
    ):
        self.robot = robot
        self.layout = layout
        self.transport = transport
        self.reference = reference
        self.clock = clock or RealClock()
        self.process_id = _id_bytes(process_id or os.urandom(16))
        if self.process_id == bytes(16):
            raise ValueError("Producer process identity must be non-zero")
        self.policy_factory = policy_factory
        self.logger = logger or self._default_logger
        self.target_period_us = int(target_period_us)
        self.target_period_ns = self.target_period_us * 1_000
        self.reference_timeout_ns = int(reference_timeout_ns)
        self.feedback_timeout_ns = int(feedback_timeout_ns)

        self.io = _FeedbackIO()
        self.policy = None
        self.policy_generation = None
        self.policy_runtime = None

        self.state = None
        self.state_seq = -1
        self.state_mono = 0
        self.state_runtime = bytes(16)
        self.state_valid = False
        self.seen_runtimes = set()

        self.reference_generation = int(reference.reference_generation)
        self.reference_ready = False
        self.reference_sample_generation = self.reference_generation

        self.hold_candidate = None
        self.hold_count = 0
        self.last_send_ns = None
        self.next_sequence = 1
        self.last_sequence = 0
        self.next_publish_ns = 0
        self.fps = InferenceFPS(self.target_period_ns)
        self.next_state_evidence_ns = 0
        self.streamed = False
        self._pause_reason = None
        self._pause_reference_status = None
        self.last_pause_reason = None
        self.interrupted = False
        self.stats = {
            "external_targets": 0,
            "read_failures": 0,
            "write_failures": 0,
        }
        self.closed = False

    @property
    def latest_state_seq(self):
        return self.state_seq

    @property
    def streaming(self) -> bool:
        return self.streamed and self._pause_reason is None

    # -- logging -------------------------------------------------------------

    @staticmethod
    def _default_logger(record):
        print(json.dumps(record, sort_keys=True), file=sys.stderr, flush=True)

    def _emit(self, event, now=None, **fields):
        record = {
            "event": event,
            "producer_process_id": self.process_id.hex(),
            "monotonic_ns": int(self.clock.monotonic_ns() if now is None else now),
        }
        record["wall_ns"] = self.clock.wall_ns()
        if isinstance(self.reference, StandReference) and self.reference.stream is not None:
            record.update(self.reference.stream.diagnostics())
        record.update(fields)
        self.logger(record)
        return record

    def _mark_paused(self, reason, now_mono, **fields):
        if self.hold_count:
            fields["held_targets"] = self.hold_count
            fields["hold_elapsed_ms"] = (now_mono - self.hold_start_ns) / 1e6
        self.hold_candidate = None
        self.hold_count = 0
        reference_status = None
        if reason == "reference_timeout":
            status = getattr(self.reference, "reference_status", None)
            if status is not None:
                reference_status = status(self.clock.wall_ns())
                fields["reference_status"] = reference_status
        if (reason, reference_status) == (
            self._pause_reason,
            self._pause_reference_status,
        ):
            return
        self.fps = InferenceFPS(self.target_period_ns)
        self._pause_reason = reason
        self._pause_reference_status = reference_status
        self.last_pause_reason = reason
        self._emit(
            "stream_paused",
            now_mono,
            reason=reason,
            last_sequence=self.last_sequence,
            last_observed_state_seq=self.state_seq,
            **fields,
        )
        if reason in {"reference_timeout", "reference_gap"}:
            self._emit(
                "reference_timeout",
                now_mono,
                reason=reason,
                last_sequence=self.last_sequence,
                last_observed_state_seq=self.state_seq,
            )

    def _mark_streaming(self, now_mono, sequence):
        resumed = self.streamed and self._pause_reason is not None
        if not self.streamed or resumed:
            self._emit(
                "streaming",
                now_mono,
                resumed=resumed,
                runtime_id=self.state_runtime.hex(),
                layout_id=self.layout.layout_id,
                sequence=sequence,
            )
        self.streamed = True
        self._pause_reason = None
        self._pause_reference_status = None

    # -- state ---------------------------------------------------------------

    def _observe_state(self, state, now_mono):
        runtime_id = _id_bytes(state.runtime_id)
        seq = int(state.state_seq)
        if _text_value(state.layout_id) != self.layout.layout_id:
            return
        if self.state is not None:
            if runtime_id == self.state_runtime:
                if seq <= self.state_seq:
                    return
            elif runtime_id in self.seen_runtimes:
                # A runtime instance is never revisited: a delayed frame from a
                # retired process cannot switch the producer back.
                return
            else:
                self.state_seq = -1

        try:
            _check_feedback(state, self.layout, require_healthy=True)
            valid, invalid = True, None
        except ValueError as exc:
            valid, invalid = False, str(exc)

        if self.hold_candidate and self._tracking_context(state) != self.hold_candidate[0]:
            self.hold_candidate = None
        self.seen_runtimes.add(runtime_id)
        self.state = state
        self.state_runtime = runtime_id
        self.state_seq = seq
        self.state_valid = valid
        # Only a valid feedback snapshot advances the freshness clock.
        self.state_mono = now_mono if valid else 0

        if self.next_state_evidence_ns == 0 or now_mono >= self.next_state_evidence_ns:
            self.next_state_evidence_ns = now_mono + STATE_EVIDENCE_PERIOD_NS
            execution_state = _enum_value(getattr(state, "execution_state", 0))
            stop_reason = _enum_value(getattr(state, "stop_reason", 0))
            self._emit(
                "state_fresh" if valid else "state_invalid",
                now_mono,
                state_seq=seq,
                runtime_id=runtime_id.hex(),
                session_id=_id_hex(getattr(state, "session_id", bytes(16))),
                producer_id=_id_hex(getattr(state, "producer_id", bytes(16))),
                epoch=int(getattr(state, "epoch", 0)),
                execution_state=execution_state,
                execution_state_name=EXECUTION_STATE_NAMES.get(
                    execution_state, "UNKNOWN"
                ),
                stop_reason=stop_reason,
                stop_reason_name=STOP_REASON_NAMES.get(stop_reason, "UNKNOWN"),
                healthy=bool(getattr(state, "healthy", False)),
                feedback_valid=valid,
                feedback_seq=int(getattr(state.feedback, "snapshot_seq", seq)),
                producer_live=True,
            )

        if not valid:
            self._mark_paused("feedback_invalid", now_mono, detail=invalid)
            return
        if self.next_publish_ns == 0:
            self.next_publish_ns = now_mono

    def _drain_states(self, now_mono):
        try:
            for state in self.transport.take_states() or ():
                self._observe_state(state, now_mono)
        except Exception as exc:
            self.stats["read_failures"] += 1
            self.state_valid = False
            self.reference_ready = False
            self._mark_paused("state_read_failed", now_mono, detail=str(exc))

    # -- reference -----------------------------------------------------------

    def _poll_reference(self, now_mono, now_wall):
        try:
            generation, fresh = self.reference.reference_ready(now_wall, now_mono)
        except Exception as exc:
            self.stats["read_failures"] += 1
            self.reference_ready = False
            self._mark_paused("reference_read_failed", now_mono, detail=str(exc))
            return
        self.reference_generation = int(generation)
        self.reference_ready = bool(fresh)

    def _take_reference_sample(self, now_mono):
        if not self.reference_ready:
            return None
        try:
            generation, sample = self.reference.fresh_sample(
                self.clock.wall_ns(), now_mono
            )
        except Exception as exc:
            self.stats["read_failures"] += 1
            self.reference_ready = False
            self._mark_paused("reference_read_failed", now_mono, detail=str(exc))
            return None
        generation = int(generation)
        self.reference_generation = generation
        if sample is None:
            return None
        self.reference_sample_generation = generation
        return sample

    def _reference_validation(self, now_mono):
        try:
            generation, fresh = self.reference.reference_ready(
                self.clock.wall_ns(), now_mono
            )
        except Exception as exc:
            self.stats["read_failures"] += 1
            self._mark_paused("reference_read_failed", now_mono, detail=str(exc))
            return False, self.reference_generation
        generation = int(generation)
        self.reference_generation = generation
        self.reference_ready = bool(fresh)
        return bool(fresh), generation

    # -- inference -----------------------------------------------------------

    def _infer(self, sample):
        state = self.state
        qpos, qvel = robot_feedback(state, self.layout)
        self.io.set(qpos, qvel)
        if self.policy is None:
            if self.policy_factory is None:
                from .policy import TrackingPolicy

                self.policy = TrackingPolicy(self.robot, self.io, sample)
            else:
                self.policy = self.policy_factory(self.io, sample)
            self.policy.reset(sample)
            self.policy_generation = self.reference_sample_generation
            self.policy_runtime = self.state_runtime
        elif (
            self.reference_sample_generation != self.policy_generation
            or self.state_runtime != self.policy_runtime
            # While Ready, the SDK has not applied our previous actions.
            # Offer a fresh first action until this producer owns tracking.
            or (
                isinstance(self.reference, StandReference)
                and _id_bytes(state.producer_id) != self.process_id
            )
        ):
            self.policy.reset(sample)
            self.policy_generation = self.reference_sample_generation
            self.policy_runtime = self.state_runtime
        _action, target = self.policy.target(sample)
        target = np.asarray(target, dtype=np.float64)
        if target.shape != (len(self.layout.policy_names),):
            raise ValueError("Policy target has the wrong joint count")
        if not np.isfinite(target).all():
            raise ValueError("Policy target contains a non-finite value")
        return target

    # -- publication ---------------------------------------------------------

    def _readiness(self, now_mono):
        if self.state is None:
            return False, "no_state"
        if not self.state_valid:
            return False, "feedback_invalid"
        if (
            self.state_mono == 0
            or now_mono - self.state_mono > self.feedback_timeout_ns
        ):
            return False, "feedback_timeout"
        if self.state_runtime == bytes(16):
            return False, "runtime_invalid"
        if not self.reference_ready:
            return False, "reference_timeout"
        return True, None

    def _tracking_context(self, state):
        if (_enum_value(state.execution_state) != 3
                or _id_bytes(state.producer_id) != self.process_id):
            return None
        return (_id_bytes(state.runtime_id), _id_bytes(state.session_id), int(state.epoch))

    def _try_hold(self, now_mono):
        if self.hold_candidate is None:
            return False
        context, activation, live_ns, target = self.hold_candidate
        if now_mono - live_ns >= MAX_HOLD_NS or self._tracking_context(self.state) != context:
            return False
        stream = self.reference.stream
        if stream.reference_status(self.clock.wall_ns()) == "paused":
            return False
        if now_mono < self.next_publish_ns:
            return True
        guard = stream.hold_guard(activation, self.clock.wall_ns(), now_mono)
        return self._send(target, self.state_seq, self.state_runtime, now_mono,
                          guard, hold_since=live_ns)

    def _maybe_publish(self, now_mono):
        ready, reason = self._readiness(now_mono)
        if not ready:
            if reason == "reference_timeout" and self._try_hold(now_mono):
                return
            self._mark_paused(reason, now_mono)
            return
        if now_mono < self.next_publish_ns:
            return

        state = self.state
        source_runtime = self.state_runtime
        source_seq = int(state.state_seq)
        source_mono = self.state_mono
        sample = self._take_reference_sample(now_mono)
        if sample is None:
            if self._try_hold(now_mono):
                return
            self._mark_paused("reference_timeout", now_mono)
            return
        generation = self.reference_sample_generation

        try:
            target = self._infer(sample)
        except Exception as exc:
            self.hold_candidate = None
            self._emit("inference_failed", now_mono, detail=str(exc))
            return

        after = self.clock.monotonic_ns()
        self.fps_report = self.fps.record(after)
        self._drain_states(after)
        fresh, current_generation = self._reference_validation(after)
        if not fresh:
            if self._readiness(after)[1] == "reference_timeout" and self._try_hold(after):
                return
            self._mark_paused("reference_timeout", after)
            return
        if current_generation != generation:
            self._mark_paused("reference_gap", after)
            return
        if after - source_mono > self.feedback_timeout_ns:
            self._mark_paused("feedback_timeout", after)
            return
        if self.state is None or not self.state_valid:
            self._mark_paused("feedback_invalid", after)
            return
        if self.state_runtime != source_runtime:
            self._mark_paused("runtime_replaced", after)
            return

        guard = self.reference.reference_guard(
            generation, self.clock.wall_ns(), self.clock.monotonic_ns()
        )
        if not self._send(target, source_seq, source_runtime, after, guard, generation):
            guard_after = self.clock.monotonic_ns()
            fresh, current_generation = self._reference_validation(guard_after)
            if not fresh and self._try_hold(guard_after):
                return
            reason = "reference_gap" if fresh and current_generation != generation else "reference_timeout"
            self._mark_paused(reason, guard_after)

    def _send(self, target, source_seq, source_runtime, after, guard,
              generation=None, hold_since=None):
        q_sdk = self.layout.encode(target)
        zeros = np.zeros_like(q_sdk)
        frame = self.transport.make_external_target(
            runtime_id=source_runtime,
            producer_id=self.process_id,
            sequence=self.next_sequence,
            source_state_seq=source_seq,
            stamp_us=after // 1_000,
            layout_id=self.layout.layout_id,
            q=q_sdk,
            dq=zeros,
            tau_ff=zeros,
            kp=self.layout.encode(self.robot.kp),
            kd=self.layout.encode(self.robot.kd),
        )
        try:
            with guard as guard_ready:
                if not guard_ready:
                    return False
                if hold_since is not None:
                    now = self.clock.monotonic_ns()
                    if now - hold_since >= MAX_HOLD_NS or now - self.state_mono > self.feedback_timeout_ns:
                        return False
                self.transport.write_external_target(frame)
                if hold_since is None:
                    self.hold_candidate = None
                    if isinstance(self.reference, StandReference) and self.reference.live:
                        context = self._tracking_context(self.state)
                        if context is not None:
                            self.hold_candidate = (
                                context, self.reference.stream.activation, after, target.copy()
                            )
        except Exception as exc:
            self.stats["write_failures"] += 1
            self._emit("write_failed", after, detail=str(exc))
            self.hold_candidate = None
            return True  # Transport failure already reported, not a reference gap.

        completed = self.clock.monotonic_ns()
        self.stats["external_targets"] += 1
        self.last_sequence = self.next_sequence
        self.next_sequence += 1
        scheduled = self.next_publish_ns + self.target_period_ns
        self.next_publish_ns = (
            scheduled if scheduled > completed else completed + self.target_period_ns
        )
        if self.last_send_ns is not None and completed - self.last_send_ns > 2 * self.target_period_ns:
            self._emit("target_gap", completed, gap_ms=(completed - self.last_send_ns) / 1e6,
                       sequence=self.last_sequence, source_state_seq=source_seq)
        self.last_send_ns = completed
        if hold_since is not None:
            self.hold_count += 1
            if self.hold_count == 1:
                self.hold_start_ns = hold_since
                self._emit("hold_started", completed, sequence=self.last_sequence,
                           source_state_seq=source_seq, limit_ms=MAX_HOLD_NS // 1_000_000,
                           reason=self.reference.reference_status(self.clock.wall_ns()))
            return True
        if self.hold_count:
            self._emit("hold_recovered", completed, held_targets=self.hold_count,
                       elapsed_ms=(completed - self.hold_start_ns) / 1e6,
                       sequence=self.last_sequence, source_state_seq=source_seq)
            self.hold_count = 0
        if isinstance(self.reference, StandReference):
            if self.last_sequence == 1:
                self._emit("stand_reference", completed)
            elif self.reference.live and self.reference.last_sent_generation != generation:
                self._emit("pico_aligned", completed, generation=generation)
            self.reference.last_sent_generation = generation
        self._mark_streaming(completed, self.last_sequence)
        if self.last_sequence == 1 or self.last_sequence % 50 == 0:
            self._emit(
                "target",
                completed,
                sequence=self.last_sequence,
                source_state_seq=source_seq,
                runtime_id=source_runtime.hex(),
            )

        return True

    # -- run loop ------------------------------------------------------------

    def step(self):
        now_mono = self.clock.monotonic_ns()
        now_wall = self.clock.wall_ns()
        self._drain_states(now_mono)
        self._poll_reference(now_mono, now_wall)
        self.fps_report = None
        self._maybe_publish(now_mono)
        if self.fps_report:
            self._emit(**self.fps_report)
        return now_mono

    def run(self, seconds=0.0):
        start = self.clock.monotonic_ns()
        try:
            while seconds <= 0 or self.clock.monotonic_ns() - start < seconds * 1e9:
                self.step()
                self.clock.sleep(LOOP_PERIOD_S)
        except KeyboardInterrupt:
            self.interrupted = True
        finally:
            self.close()
        return self.result(start)

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.transport.close()
        except Exception:
            pass

    def result(self, start_ns=None):
        elapsed = 0.0
        if start_ns is not None:
            elapsed = (self.clock.monotonic_ns() - start_ns) / 1e9
        if self.interrupted:
            status = "INTERRUPTED"
        elif self.stats["write_failures"] and not self.stats["external_targets"]:
            status = "FAIL"
        elif self.stats["external_targets"]:
            status = "PASS"
        else:
            status = "WAITING"
        return {
            "status": status,
            "mode": "sdk_external_producer",
            "producer_process_id": self.process_id.hex(),
            "layout_id": self.layout.layout_id,
            "joint_count": len(self.layout.sdk_names),
            "target_period_us": self.target_period_us,
            "external_targets": self.stats["external_targets"],
            "last_sequence": self.last_sequence,
            "last_observed_state_seq": self.state_seq,
            "last_pause_reason": self.last_pause_reason,
            "read_failures": self.stats["read_failures"],
            "write_failures": self.stats["write_failures"],
            "elapsed_s": elapsed,
            "scope": "external target feed only; no execution or physical proof",
        }


def _operator_log(record):
    event = record["event"]
    if event in ("inference_fps", "inference_drop"):
        print(f"[SDK producer] {format_fps(record)}", file=sys.stderr, flush=True)
        return
    if event == "hold_started":
        state = "WARNING"
        hint = (f"PICO {record['reason']}, holding last target at seq={record['sequence']} "
                f"for up to {record['limit_ms']} ms from the last live target.")
    elif event == "hold_recovered":
        state = "RECOVERED"
        hint = f"Live targets resumed after {record['held_targets']} held targets."
    elif event == "target_gap":
        state = "WARNING"
        hint = f"Target send gap {record['gap_ms']:.1f} ms at seq={record['sequence']}."
    elif event == "streaming":
        state = "STREAMING"
        hint = f"Sending DDS targets from seq={record['sequence']}; SDK takeover is separate."
    elif event == "stand_reference":
        state = "STAND"
        hint = "Using SDK initialization pose. Press PICO X from preview to track live."
    elif event == "pico_aligned":
        state = "PICO LIVE"
        hint = "Yaw aligned. Sending live policy targets."
    elif event == "stream_paused":
        state = "NOT STREAMING"
        reason = record["reason"]
        if reason == "reference_timeout":
            hint = {
                "no_frames": "No reference frames. Check the PICO publisher terminal.",
                "stale": "Reference frames stopped. Check PICO body tracking and publisher.",
                "paused": "Publisher is paused. Press X on the PICO controller to stream.",
                "buffering": "Receiving reference frames; waiting for the policy window.",
            }.get(record.get("reference_status"), "No usable reference window.")
        else:
            hint = {
                "no_state": "No SDK state. Check runtime, DDS domain and interface.",
                "feedback_timeout": "SDK state stopped arriving.",
                "feedback_invalid": "SDK feedback is not usable.",
                "reference_gap": "Reference stream changed or dropped frames; waiting for a fresh window.",
            }.get(reason, reason)
        if record.get("detail"):
            hint = f"{hint} {record['detail']}"
        hint = f"{hint} ({reason}; last target={record['last_sequence']})"
    elif event.endswith("_failed"):
        state = "ERROR"
        hint = f"{event}: {record.get('detail', '')}"
    else:
        return
    print(f"[SDK producer] {state} — {hint}", file=sys.stderr, flush=True)


def run_sdk_producer(
    robot, *, connect: str, domain: int, layout, seconds=0.0, log_format="human"
) -> dict:
    from pathlib import Path

    from .motion import MotionStream

    names = json.loads(Path(layout).read_text())
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ValueError("--layout must be a JSON list of ordered joint names")
    mapping = JointLayout.from_names(names, robot.names)
    reference = MotionStream(robot, connect=connect, track_freshness=True)
    try:
        transport = DdsTransport(domain)
        producer = Producer(
            robot,
            mapping,
            transport,
            reference,
            logger=_operator_log if log_format == "human" else None,
        )
        return producer.run(seconds=seconds)
    finally:
        reference.close()


class StandReference:
    """Publish stand until the first complete X-enabled PICO window."""

    # MotionStream generations are nonnegative. Crossing this boundary forces
    # TrackingPolicy.reset to align root yaw to feedback before live inference.
    reference_generation = -1

    def __init__(self, robot, target_position, stream=None):
        from .motion import MotionData

        self.stream = stream
        self.last_sent_generation = None
        self.live = False

        def window(values):
            return np.repeat(np.asarray(values, dtype=np.float32)[None, None], 12, axis=1)

        if not isinstance(target_position, dict) or set(target_position) != set(robot.names):
            raise ValueError("SDK initialization target must cover exactly the policy joints")
        target = np.array([target_position[name] for name in robot.names], dtype=np.float64)
        if target.shape != robot.q0.shape or not np.isfinite(target).all():
            raise ValueError("SDK initialization requires one finite angle per joint")
        # Keep the trained observation and action offsets independent of the reference.
        qpos = robot.default_qpos.copy()
        qpos[7:] = target
        positions, orientations = robot.fk(qpos)
        self.sample = MotionData(
            joint_pos=window(target),
            joint_vel=window(np.zeros_like(target)),
            body_pos_w=window(positions),
            body_quat_w=window(orientations),
            body_lin_vel_w=window(np.zeros_like(positions)),
            body_ang_vel_w=window(np.zeros_like(positions)),
            timestamps_ns=(np.arange(12) * TARGET_PERIOD_US * 1000)[None],
        )

    def reference_ready(self, now_ns, monotonic_ns):
        if self.live:
            return self.stream.reference_ready(now_ns, monotonic_ns)
        return self.reference_generation, True

    def fresh_sample(self, now_ns, monotonic_ns):
        if self.last_sent_generation is not None and self.stream is not None:
            generation, sample = self.stream.fresh_sample(now_ns, monotonic_ns)
            if sample is not None or self.live:
                self.live = True
                return generation, sample
        return self.reference_generation, self.sample

    def reference_status(self, now_ns):
        return self.stream.reference_status(now_ns) if self.live else "stand"

    def reference_guard(self, generation, now_ns, monotonic_ns):
        if self.live:
            return self.stream.reference_guard(generation, now_ns, monotonic_ns)
        return nullcontext(generation == self.reference_generation)


class _BridgeLog:
    """Keep disk and terminal writes off the producer thread."""

    def __init__(self, directory, human):
        self.path = directory / f"sdk-stand-{time.time_ns()}-{os.getpid()}.jsonl"
        self.human = human
        self.pending = queue.Queue(maxsize=1024)
        self.dropped = 0
        self.worker = threading.Thread(target=self._write, daemon=True)
        self.worker.start()

    def __call__(self, record):
        try:
            self.pending.put_nowait(dict(record, dropped_logs=self.dropped))
        except queue.Full:
            self.dropped += 1

    def _write(self):
        output = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            output = self.path.open("x", buffering=1)
            if self.human:
                print(f"[SDK producer] Log {self.path}", file=sys.stderr)
        except OSError as exc:
            print(f"Bridge log unavailable: {exc}", file=sys.stderr)
        try:
            for record in iter(self.pending.get, None):
                if output:
                    try:
                        print(json.dumps(record), file=output)
                    except OSError as exc:
                        print(f"Bridge log failed: {exc}", file=sys.stderr)
                        output = None
                (_operator_log if self.human else Producer._default_logger)(record)
        finally:
            if output:
                output.close()

    def close(self):
        try:
            self.pending.put(None, timeout=1)
        except queue.Full:
            return
        self.worker.join(timeout=2)


def run_sdk_stand(
    *, config, domain=None, seconds=0.0, log_format="human", policy=None,
    connect="tcp://127.0.0.1:28701",
):
    from .motion import MotionStream
    from .policy import TrackingPolicy
    from .robot import Robot

    run = json.loads(config.read_text())
    instance_path = config.parent / run["robot_instance"]
    instance = json.loads(instance_path.read_text())
    model = json.loads((instance_path.parent / instance["robot_model"]).read_text())
    names = [joint["name"] for joint in model["joints"]]
    robot = Robot(policy=policy)
    layout = JointLayout.from_names(names, robot.names)
    if run["application"]["supervision"]["target_period_us"] != TARGET_PERIOD_US:
        raise ValueError("The teleop policy requires a 20 ms target period")
    target_position = run["application"]["initialization"]["target_position"]
    dds = run["dds"]
    if dds["interface"] == "lo":
        os.environ.setdefault(
            "CYCLONEDDS_URI",
            '<CycloneDDS><Domain id="any"><General><Interfaces>'
            '<NetworkInterface name="lo"/></Interfaces></General></Domain></CycloneDDS>',
        )
    stream = MotionStream(
        robot, connect=connect, track_freshness=True, pico_after_ns=time.time_ns()
    )
    from .paths import ROOT

    log = _BridgeLog(ROOT / "reports", log_format == "human")
    try:
        reference = StandReference(robot, target_position, stream)
        producer = Producer(
            robot=robot,
            layout=layout,
            transport=DdsTransport(dds["domain"] if domain is None else domain),
            reference=reference,
            policy_factory=lambda io, sample: TrackingPolicy(
                robot, io, sample, policy=robot.policy_path
            ),
            logger=log,
        )
        log(dict(event="startup", policy=str(robot.policy_path), connect=connect,
                 config=str(config), hold_limit_ms=MAX_HOLD_NS // 1_000_000,
                 wall_ns=time.time_ns(), monotonic_ns=time.monotonic_ns()))
        return {
            **producer.run(seconds),
            "mode": "sdk_stand_policy",
            "policy": str(robot.policy_path),
        }
    finally:
        log.close()
        stream.close()
