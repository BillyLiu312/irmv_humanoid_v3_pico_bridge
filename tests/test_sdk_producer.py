"""Pure tests for the asynchronous SDK external target producer.

The producer publishes an unarmed target feed; it never prepares, is never
authorized and never writes the execution command lane. These tests pin that
model independently of the generated IDL and of the SDK runtime: readiness is
the only gate, the sequence belongs to the process, and a target always names
the RobotState that produced it.
"""

import hashlib
import json
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from irmv_teleop.sdk_producer import (
    EXTERNAL_TARGET_PROTOCOL_VERSION,
    JointLayout,
    Producer,
    robot_feedback,
)

POLICY = ["torso", "left", "right"]
SDK = ["right", "torso", "left"]
RUNTIME = b"R" * 16
SESSION = b"S" * 16
PROCESS = b"X" * 16


def text(value):
    raw = value.encode("utf-8")
    return SimpleNamespace(count=len(raw), bytes=list(raw.decode("utf-8")))


def make_state(
    layout,
    seq,
    q_sdk=None,
    dq_sdk=None,
    *,
    runtime=RUNTIME,
    session=SESSION,
    execution_state=2,
    healthy=True,
    layout_id=None,
    imu_valid=True,
    rpy=(0.0, 0.0, 0.0),
    joint_valid=True,
    count=None,
    stamp_us=None,
):
    q_sdk = np.zeros(len(layout.sdk_names)) if q_sdk is None else np.asarray(q_sdk, float)
    dq_sdk = np.zeros(len(layout.sdk_names)) if dq_sdk is None else np.asarray(dq_sdk, float)
    count = len(layout.sdk_names) if count is None else count
    joints = [
        SimpleNamespace(
            valid=joint_valid,
            connected=joint_valid,
            q=float(q_sdk[i]) if i < len(q_sdk) else 0.0,
            dq=float(dq_sdk[i]) if i < len(dq_sdk) else 0.0,
        )
        for i in range(len(layout.sdk_names))
    ]
    return SimpleNamespace(
        protocol_version=4,
        runtime_id=runtime,
        session_id=session,
        producer_id=bytes(16),
        epoch=0,
        state_seq=seq,
        stamp_us=seq * 1000 if stamp_us is None else stamp_us,
        execution_state=execution_state,
        output_action=2 if execution_state == 3 else 1,
        stop_reason=0,
        last_applied_command_seq=0,
        healthy=healthy,
        layout_id=text(layout.layout_id if layout_id is None else layout_id),
        feedback=SimpleNamespace(
            snapshot_seq=seq,
            count=count,
            joints=joints,
            imu=SimpleNamespace(
                valid=imu_valid,
                orientation_rpy=list(rpy),
                angular_velocity=[0.01, 0.02, 0.03],
            ),
        ),
    )


class FakeClock:
    def __init__(self):
        self.mono = 1_000_000_000
        self.wall = 10_000_000_000

    def monotonic_ns(self):
        return self.mono

    def wall_ns(self):
        return self.wall

    def advance(self, ns):
        self.mono += ns
        self.wall += ns

    def sleep(self, seconds):
        self.advance(int(seconds * 1e9))


class FakeReference:
    def __init__(self):
        self._generation = 1
        self.sample = SimpleNamespace(name="reference")
        self.fresh = True
        self.ready_calls = 0
        self.fresh_calls = 0
        self.guard_calls = 0
        self.guard_ready = None

    @property
    def reference_generation(self):
        return self._generation

    def bump_generation(self):
        self._generation += 1

    def fresh_sample(self, now_ns, monotonic_ns):
        self.fresh_calls += 1
        return self._generation, self.sample if self.fresh else None

    @contextmanager
    def reference_guard(self, generation, now_ns, monotonic_ns):
        self.guard_calls += 1
        if self.guard_ready is None:
            ready = self.fresh and int(generation) == self._generation
        else:
            ready = bool(self.guard_ready)
        yield ready

    def reference_ready(self, now_ns, monotonic_ns):
        self.ready_calls += 1
        return self._generation, self.fresh


class FakePolicy:
    def __init__(self, io, reference, on_target=None):
        self.io = io
        self.reference = reference
        self.on_target = on_target
        self.resets = 0
        self.targets = 0
        self.last_q = None

    def reset(self, reference):
        self.resets += 1

    def target(self, reference):
        self.targets += 1
        self.last_q = self.io.read_state().qpos[7:].copy()
        if self.on_target is not None:
            self.on_target(self)
        return np.array([10.0, 20.0, 30.0]), np.array([10.0, 20.0, 30.0])


class FakeRobot:
    names = POLICY
    q0 = np.zeros(len(POLICY))
    scale = np.ones(len(POLICY))
    kp = np.array([1.0, 2.0, 3.0])
    kd = np.array([4.0, 5.0, 6.0])


class FakeTransport:
    def __init__(self):
        self.states = []
        self.targets = []
        self.fail_targets = False
        self.closed = False

    def take_states(self):
        value, self.states = self.states, []
        return value

    def make_external_target(self, **values):
        return SimpleNamespace(kind="external_target", **values)

    def write_external_target(self, sample):
        if self.fail_targets:
            raise RuntimeError("injected DDS write failure")
        self.targets.append(sample)

    def close(self):
        self.closed = True


@pytest.fixture
def layout():
    return JointLayout.from_names(SDK, POLICY)


def make_producer(layout, on_target=None, process_id=PROCESS):
    clock = FakeClock()
    transport = FakeTransport()
    reference = FakeReference()
    policies = []
    logs = []

    def factory(io, ref):
        policy = FakePolicy(io, ref, on_target=on_target)
        policies.append(policy)
        return policy

    producer = Producer(
        FakeRobot(),
        layout,
        transport,
        reference,
        clock=clock,
        process_id=process_id,
        policy_factory=factory,
        logger=logs.append,
    )
    return producer, transport, reference, clock, policies, logs


def ingest(producer, transport, state):
    transport.states.append(state)
    producer.step()


def publish_once(producer, transport, layout, *, seq=10):
    ingest(producer, transport, make_state(layout, seq))
    assert len(transport.targets) == 1
    return transport.targets[-1]


def test_layout_permutation_layout_id_and_duplicate_rejection(layout):
    assert layout.policy_to_sdk.tolist() == [1, 2, 0]
    assert layout.sdk_to_policy.tolist() == [2, 0, 1]
    expected = hashlib.sha256(
        json.dumps(SDK, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert layout.layout_id == expected
    np.testing.assert_array_equal(
        layout.encode(np.array([10.0, 20.0, 30.0])), [30.0, 10.0, 20.0]
    )
    np.testing.assert_array_equal(
        layout.decode(np.array([30.0, 10.0, 20.0])), [10.0, 20.0, 30.0]
    )

    with pytest.raises(ValueError, match="duplicates"):
        JointLayout.from_names(["a", "a", "b"], ["a", "b", "c"])
    with pytest.raises(ValueError, match="duplicates"):
        JointLayout.from_names(["a", "b", "c"], ["a", "a", "b"])
    with pytest.raises(ValueError, match="differ"):
        JointLayout.from_names(["a", "b"], ["a", "b", "c"])
    with pytest.raises(ValueError, match="differ"):
        JointLayout.from_names(["a", "b", "c"], ["a", "b", "d"])


def test_robot_feedback_maps_policy_order_and_imu(layout):
    q_sdk = [300.0, 100.0, 200.0]
    dq_sdk = [0.3, 0.1, 0.2]
    state = make_state(
        layout,
        4,
        q_sdk=q_sdk,
        dq_sdk=dq_sdk,
        rpy=(0.0, 0.0, np.pi / 2),
    )
    qpos, qvel = robot_feedback(state, layout)
    assert qpos.shape == (10,) and qvel.shape == (9,)
    np.testing.assert_allclose(qpos[7:], [100.0, 200.0, 300.0])
    np.testing.assert_allclose(qvel[6:], [0.1, 0.2, 0.3])
    np.testing.assert_allclose(qvel[3:6], [0.01, 0.02, 0.03])
    expected = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])
    np.testing.assert_allclose(qpos[3:7], expected, atol=1e-12)


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda state: setattr(state, "protocol_version", 3), "protocol"),
        (lambda state: setattr(state.feedback.imu, "valid", False), "IMU"),
        (lambda state: setattr(state.feedback.imu, "orientation_rpy", [np.nan, 0, 0]), "orientation"),
        (lambda state: setattr(state.feedback, "joints", []), "too short"),
        (
            lambda state: setattr(state.feedback.joints[1], "valid", False),
            "not valid",
        ),
        (
            lambda state: setattr(state.feedback.joints[0], "q", np.inf),
            "non-finite",
        ),
        (
            lambda state: setattr(state.feedback, "count", 2),
            "does not match",
        ),
        (lambda state: setattr(state, "layout_id", text("0" * 64)), "layout_id"),
    ],
)
def test_robot_feedback_rejects_invalid_snapshots(layout, mutate, match):
    state = make_state(layout, 5)
    mutate(state)
    with pytest.raises(ValueError, match=match):
        robot_feedback(state, layout)


def test_fresh_state_and_reference_publish_one_external_target(layout):
    producer, transport, reference, clock, policies, logs = make_producer(layout)
    frame = publish_once(producer, transport, layout)

    assert frame.kind == "external_target"
    assert EXTERNAL_TARGET_PROTOCOL_VERSION == 1
    assert frame.runtime_id == RUNTIME
    assert frame.producer_id == PROCESS
    assert frame.sequence == 1
    assert frame.source_state_seq == 10
    assert frame.stamp_us == clock.mono // 1_000
    assert frame.layout_id == layout.layout_id
    np.testing.assert_allclose(frame.q, [30.0, 10.0, 20.0])
    np.testing.assert_allclose(frame.dq, [0.0, 0.0, 0.0])
    np.testing.assert_allclose(frame.tau_ff, [0.0, 0.0, 0.0])
    np.testing.assert_allclose(frame.kp, [3.0, 1.0, 2.0])
    np.testing.assert_allclose(frame.kd, [6.0, 4.0, 5.0])
    assert policies[0].resets == 1
    assert policies[0].targets == 1
    assert producer.result()["external_targets"] == 1
    assert any(record["event"] == "streaming" for record in logs)


def test_sequence_is_process_lifetime_and_never_resets(layout):
    producer, transport, reference, clock, policies, _ = make_producer(layout)
    publish_once(producer, transport, layout, seq=10)
    clock.advance(producer.target_period_ns)
    ingest(producer, transport, make_state(layout, 11))
    assert transport.targets[-1].sequence == 2

    # A runtime replacement owns a new sequence space but not a new producer
    # sequence space.
    new_runtime = b"N" * 16
    clock.advance(producer.target_period_ns)
    ingest(
        producer,
        transport,
        make_state(layout, 1, runtime=new_runtime, session=b"T" * 16),
    )
    assert transport.targets[-1].sequence == 3
    assert transport.targets[-1].runtime_id == new_runtime
    assert transport.targets[-1].source_state_seq == 1

    # Reference loss pauses publication; recovery continues the same counter.
    reference.fresh = False
    clock.advance(producer.target_period_ns)
    producer.step()
    assert len(transport.targets) == 3
    reference.fresh = True
    clock.advance(producer.target_period_ns)
    ingest(producer, transport, make_state(layout, 2, runtime=new_runtime, session=b"T" * 16))
    assert transport.targets[-1].sequence == 4


def test_no_publication_without_fresh_state_or_reference(layout):
    producer, transport, reference, clock, policies, logs = make_producer(layout)
    producer.step()
    assert transport.targets == []

    # A fresh reference alone is not readiness.
    reference.fresh = True
    producer.step()
    assert transport.targets == []

    # A state sample is ready, but not without the reference.
    transport.states.append(make_state(layout, 10))
    reference.fresh = False
    producer.step()
    assert transport.targets == []
    assert any(
        record["event"] == "stream_paused"
        and record.get("reason") == "reference_timeout"
        for record in logs
    )

    reference.fresh = True
    producer.step()
    assert len(transport.targets) == 1

    # Old feedback alone stops publication after the receive timeout.
    clock.advance(producer.feedback_timeout_ns + 1)
    producer.step()
    assert len(transport.targets) == 1
    assert any(
        record["event"] == "stream_paused"
        and record.get("reason") == "feedback_timeout"
        for record in logs
    )

    # The older valid sample is not reused; only a new one resumes.
    clock.advance(1_000_000)
    producer.step()
    assert len(transport.targets) == 1
    ingest(producer, transport, make_state(layout, 11))
    assert len(transport.targets) == 2
    assert transport.targets[-1].source_state_seq == 11
    resumed = [
        record for record in logs if record["event"] == "streaming" and record["resumed"]
    ]
    assert resumed


def test_invalid_or_mismatched_feedback_never_publishes(layout):
    producer, transport, _, _, _, _ = make_producer(layout)
    transport.states.append(make_state(layout, 10, imu_valid=False))
    producer.step()
    assert transport.targets == []

    transport.states.append(make_state(layout, 11, layout_id="0" * 64))
    producer.step()
    assert transport.targets == []
    assert not producer.state_valid or producer.state is None


def test_duplicate_and_retired_runtime_frames_are_ignored(layout):
    producer, transport, _, clock, _, _ = make_producer(layout)
    ingest(producer, transport, make_state(layout, 10))
    assert len(transport.targets) == 1
    ingest(producer, transport, make_state(layout, 10))
    assert len(transport.targets) == 1
    ingest(producer, transport, make_state(layout, 9))
    assert len(transport.targets) == 1

    new_runtime = b"N" * 16
    clock.advance(producer.target_period_ns)
    ingest(
        producer,
        transport,
        make_state(layout, 1, runtime=new_runtime, session=b"T" * 16),
    )
    assert len(transport.targets) == 2
    assert producer.state_runtime == new_runtime

    # A delayed frame of a retired runtime cannot switch the producer back;
    # the next cadence frame still belongs to the live runtime.
    clock.advance(producer.target_period_ns)
    ingest(producer, transport, make_state(layout, 30))
    assert producer.state_runtime == new_runtime
    assert transport.targets[-1].runtime_id == new_runtime
    assert transport.targets[-1].source_state_seq == 1


def test_target_names_the_state_used_for_inference(layout):
    newer = []

    def on_target(_policy):
        newer.append(True)
        transport.states.append(make_state(layout, 11))

    producer, transport, _, _, policies, _ = make_producer(layout, on_target=on_target)
    transport.states.append(make_state(layout, 10))
    producer.step()
    assert newer  # callback produced a newer state during inference
    frame = transport.targets[-1]
    assert frame.source_state_seq == 10
    assert producer.latest_state_seq == 11
    assert policies[0].last_q is not None


def test_newer_invalid_state_during_inference_blocks_the_write(layout):
    def on_target(_policy):
        transport.states.append(make_state(layout, 11, imu_valid=False))

    producer, transport, _, _, _, logs = make_producer(layout, on_target=on_target)
    transport.states.append(make_state(layout, 10))
    producer.step()
    assert transport.targets == []
    assert any(record["event"] == "stream_paused" for record in logs)


def test_runtime_replacement_during_inference_blocks_the_write(layout):
    new_runtime = b"N" * 16

    def on_target(_policy):
        transport.states.append(
            make_state(layout, 1, runtime=new_runtime, session=b"T" * 16)
        )

    producer, transport, _, _, _, _ = make_producer(layout, on_target=on_target)
    transport.states.append(make_state(layout, 10))
    producer.step()
    assert transport.targets == []
    assert producer.state_runtime == new_runtime


def test_feedback_age_is_checked_after_inference(layout):
    def on_target(_policy):
        clock.advance(200_000_000)

    producer, transport, _, clock, _, logs = make_producer(layout, on_target=on_target)
    transport.states.append(make_state(layout, 10))
    producer.step()
    assert transport.targets == []
    assert any(record["event"] == "stream_paused" for record in logs)


def test_reference_guard_revocation_suppresses_the_write(layout):
    producer, transport, reference, clock, _, logs = make_producer(layout)
    reference.guard_ready = False
    ingest(producer, transport, make_state(layout, 10))
    assert transport.targets == []
    assert reference.guard_calls >= 1

    reference.guard_ready = None
    clock.advance(producer.target_period_ns)
    ingest(producer, transport, make_state(layout, 11))
    assert len(transport.targets) == 1
    assert transport.targets[-1].sequence == 1


def test_reference_generation_change_resets_history_and_not_sequence(layout):
    def on_target(_policy):
        reference.bump_generation()

    producer, transport, reference, clock, policies, _ = make_producer(layout)
    publish_once(producer, transport, layout, seq=10)
    assert policies[0].resets == 1
    policies[0].on_target = on_target
    clock.advance(producer.target_period_ns)
    ingest(producer, transport, make_state(layout, 11))
    # The sample was taken in one generation and retired during inference.
    assert len(transport.targets) == 1

    policies[0].on_target = None
    clock.advance(producer.target_period_ns)
    ingest(producer, transport, make_state(layout, 12))
    assert len(transport.targets) == 2
    assert transport.targets[-1].sequence == 2
    assert policies[0].resets == 2


def test_no_catch_up_after_inference_overrun(layout):
    period = 20_000_000

    def on_target(_policy):
        clock.advance(45_000_000)

    producer, transport, _, clock, policies, _ = make_producer(layout)
    publish_once(producer, transport, layout, seq=10)
    policies[0].on_target = on_target
    clock.advance(period)
    ingest(producer, transport, make_state(layout, 11))
    assert len(transport.targets) == 2
    scheduled = producer.next_publish_ns
    assert scheduled >= clock.monotonic_ns() + period
    policies[0].on_target = None
    clock.mono = scheduled - 1
    clock.wall = scheduled - 1
    producer.step()
    assert len(transport.targets) == 2
    clock.advance(1)
    producer.step()
    assert len(transport.targets) == 3


def test_write_failure_does_not_advance_the_sequence(layout):
    producer, transport, _, clock, _, logs = make_producer(layout)
    transport.fail_targets = True
    ingest(producer, transport, make_state(layout, 10))
    assert transport.targets == []
    assert producer.result()["status"] == "FAIL"
    assert any(record["event"] == "write_failed" for record in logs)

    transport.fail_targets = False
    clock.advance(1_000_000)
    producer.step()
    assert len(transport.targets) == 1
    assert transport.targets[0].sequence == 1


def test_process_identity_is_random_per_process():
    producers = []
    for _ in range(2):
        producer, _, _, _, _, _ = make_producer(
            JointLayout.from_names(SDK, POLICY), process_id=None
        )
        producers.append(producer)
    identities = [producer.process_id for producer in producers]
    assert all(len(identity) == 16 for identity in identities)
    assert all(identity != bytes(16) for identity in identities)
    assert identities[0] != identities[1]


def test_result_status_distinguishes_waiting_and_streaming(layout):
    producer, transport, _, _, _, _ = make_producer(layout)
    assert producer.result()["status"] == "WAITING"
    publish_once(producer, transport, layout)
    result = producer.result()
    assert result["status"] == "PASS"
    assert result["mode"] == "sdk_external_producer"
    assert result["external_targets"] == 1
    assert result["last_sequence"] == 1
    assert result["last_observed_state_seq"] == 10


def test_dds_transport_builds_the_external_target_wire_shape(layout, monkeypatch):
    from types import SimpleNamespace as Namespace

    from irmv_teleop.sdk_producer import DdsTransport

    class WireText64:
        def __init__(self, count, bytes):
            self.count = count
            self.bytes = bytes

    class WireJointVector:
        def __init__(self, count, *arrays):
            self.count = count
            self.q, self.dq, self.tau_ff, self.kp, self.kd = arrays

    class WireExternalTarget:
        def __init__(self, *values):
            (
                self.protocol_version,
                self.runtime_id,
                self.producer_id,
                self.sequence,
                self.source_state_seq,
                self.stamp_us,
                self.layout_id,
                self.joints,
            ) = values

    class Wire:
        Text64 = WireText64
        JointVector = WireJointVector
        ExternalTarget = WireExternalTarget

    class Dds:
        types = Wire

        def __init__(self):
            self.targets = []

        def write_external_target(self, sample):
            self.targets.append(sample)

        def close(self):
            pass

    dds = Dds()
    monkeypatch.setattr("irmv_teleop.sdk_dds.open_sdk_dds", lambda domain: dds)
    transport = DdsTransport(1)
    frame = transport.make_external_target(
        runtime_id=RUNTIME,
        producer_id=PROCESS,
        sequence=3,
        source_state_seq=11,
        stamp_us=123,
        layout_id=layout.layout_id,
        q=[1.0, 2.0, 3.0],
        dq=[0.0, 0.0, 0.0],
        tau_ff=[0.0, 0.0, 0.0],
        kp=[4.0, 5.0, 6.0],
        kd=[7.0, 8.0, 9.0],
    )
    transport.write_external_target(frame)
    assert dds.targets == [frame]
    assert frame.protocol_version == 1
    assert frame.runtime_id == list(RUNTIME)
    assert frame.producer_id == list(PROCESS)
    assert (frame.sequence, frame.source_state_seq, frame.stamp_us) == (3, 11, 123)
    assert frame.layout_id.count == len(layout.layout_id)
    assert frame.joints.count == 3
    assert len(frame.joints.q) == 64 and len(frame.joints.kd) == 64
    assert frame.joints.q[:4] == [1.0, 2.0, 3.0, 0.0]
    assert frame.joints.kp[:4] == [4.0, 5.0, 6.0, 0.0]


def test_sdk_stand_uses_sdk_init_reference_and_publishes_policy_output():
    from irmv_teleop import sdk_producer
    from irmv_teleop.robot import Robot
    from irmv_teleop.policy import TrackingPolicy

    robot = Robot()
    names = robot.names[::-1]
    layout = JointLayout.from_names(names, robot.names)
    clock, transport = FakeClock(), FakeTransport()
    measured = robot.q0 + 0.01
    transport.states.append(make_state(layout, 10, measured[::-1]))
    trained = robot.q0.copy()
    target = trained + np.linspace(-0.04, 0.04, len(names))
    reference = sdk_producer.StandReference(robot, dict(zip(names, target[::-1])))
    np.testing.assert_array_equal(robot.q0, trained)
    np.testing.assert_array_equal(robot.default_qpos[7:], trained)
    positions, _ = robot.fk(np.r_[robot.default_qpos[:7], target])
    np.testing.assert_array_equal(reference.sample.body_pos_w[0, 0], positions.astype(np.float32))
    producer = Producer(robot, layout, transport, reference, clock=clock)
    producer.step()
    assert isinstance(producer.policy, TrackingPolicy)
    assert len(transport.targets) == 1
    first = transport.targets[0]
    np.testing.assert_allclose(producer.policy.sp.joint_pos, measured)
    np.testing.assert_array_equal(
        producer.policy.last_feeds["ref_joint_pos"].reshape(12, 25),
        np.tile(target.astype(np.float32), (12, 1)),
    )
    expected = robot.q0 + robot.scale * producer.policy.previous_action
    np.testing.assert_allclose(first.q, expected[::-1])
    assert not np.allclose(first.q, robot.q0[::-1])
    np.testing.assert_array_equal(first.kp, robot.kp[::-1])
    np.testing.assert_array_equal(first.kd, robot.kd[::-1])
    np.testing.assert_array_equal(first.dq, np.zeros(25))
    np.testing.assert_array_equal(first.tau_ff, np.zeros(25))
    clock.advance(20_000_000)
    transport.states.append(make_state(layout, 11, measured[::-1]))
    producer.step()
    np.testing.assert_allclose(transport.targets[-1].q, first.q)
    clock.advance(20_000_000)
    owned = make_state(layout, 12, robot.q0[::-1], execution_state=3)
    owned.producer_id = producer.process_id
    transport.states.append(owned)
    previous_action = producer.policy.previous_action.copy()
    producer.step()
    assert transport.targets[-1].source_state_seq == 12
    np.testing.assert_allclose(
        producer.policy.last_feeds["proprio"].reshape(10, 81)[-1, 56:], previous_action
    )
    assert not np.allclose(first.q, transport.targets[-1].q)
    clock.advance(101_000_000)
    producer.step()
    assert len(transport.targets) == 3
    assert producer.last_pause_reason == "feedback_timeout"


def test_sdk_producer_cli_loads_selected_policy(tmp_path, monkeypatch):
    from irmv_teleop import cli, sdk_producer
    from irmv_teleop.paths import POLICY as bundled

    candidate = tmp_path / "candidate.onnx"
    candidate.symlink_to(bundled)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "irmv-teleop", "sdk-producer", "--connect", "tcp://127.0.0.1:28701",
        "--domain", "3", "--layout", "layout.json", "--policy", candidate.name,
    ])

    def run(robot, **kwargs):
        layout = JointLayout.from_names(robot.names, robot.names)
        transport = FakeTransport()
        transport.states.append(make_state(layout, 10, robot.q0))
        reference = sdk_producer.StandReference(robot, dict(zip(robot.names, robot.q0)))
        producer = Producer(robot, layout, transport, reference, clock=FakeClock())
        producer.step()
        assert producer.policy.policy_path == candidate
        assert len(transport.targets) == 1
        return {"status": "PASS"}

    monkeypatch.setattr(sdk_producer, "run_sdk_producer", run)
    cli.main()


def test_sdk_stand_policy_argument_selects_robot_model(tmp_path, monkeypatch):
    from irmv_teleop import sdk_producer
    from irmv_teleop.robot import Robot

    probe = Robot()
    monkeypatch.setattr("irmv_teleop.paths.ROOT", tmp_path)
    config = tmp_path / "run.json"
    instance = tmp_path / "instance.json"
    model = tmp_path / "model.json"
    instance.write_text(json.dumps({"robot_model": "model.json"}))
    model.write_text(json.dumps({"joints": [{"name": name} for name in probe.names]}))
    config.write_text(
        json.dumps(
            {
                "robot_instance": "instance.json",
                "application": {
                    "supervision": {"target_period_us": 20000},
                    "initialization": {
                        "target_position": {name: 0.0 for name in probe.names}
                    },
                },
                "dds": {"interface": "lo", "domain": 3},
            }
        )
    )
    custom = tmp_path / "candidate.onnx"
    custom.write_bytes(b"policy placeholder; Robot does not parse ONNX")
    captured = {}

    class FakeProducer:
        def __init__(self, **kwargs):
            captured["producer"] = kwargs

        def run(self, seconds):
            captured["seconds"] = seconds
            return {"status": "PASS"}

    monkeypatch.setattr(sdk_producer, "DdsTransport", lambda domain: object())
    monkeypatch.setattr(sdk_producer, "Producer", FakeProducer)

    result = sdk_producer.run_sdk_stand(config=config, policy=custom, seconds=1.5)

    assert captured["producer"]["robot"].policy_path == custom.absolute()
    assert captured["seconds"] == 1.5
    assert result["status"] == "PASS"
    assert result["mode"] == "sdk_stand_policy"
    assert result["policy"] == str(custom.absolute())


def test_sdk_stand_cli_forwards_the_policy_argument(monkeypatch, tmp_path):
    from irmv_teleop import cli, sdk_producer

    seen = {}

    def fake_run_sdk_stand(**kwargs):
        seen.update(kwargs)
        return {"status": "PASS"}

    monkeypatch.setattr(sdk_producer, "run_sdk_stand", fake_run_sdk_stand)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "irmv-teleop",
            "sdk-stand",
            "--config",
            str(tmp_path / "run.json"),
            "--policy",
            str(tmp_path / "candidate.onnx"),
        ],
    )

    cli.main()

    assert seen == {
        "config": tmp_path / "run.json",
        "connect": "tcp://127.0.0.1:28701",
        "domain": None,
        "seconds": 0.0,
        "log_format": "human",
        "policy": tmp_path / "candidate.onnx",
    }


def test_sdk_stand_waits_for_new_x_then_aligns_yaw_before_live_inference():
    from irmv_teleop.motion import MotionStream
    from irmv_teleop.robot import Robot
    from irmv_teleop.sdk_producer import StandReference

    robot = Robot()
    layout = JointLayout.from_names(robot.names, robot.names)
    clock, transport = FakeClock(), FakeTransport()
    stream = MotionStream(robot, track_freshness=True, pico_after_ns=clock.wall)
    reference = StandReference(robot, dict(zip(robot.names, robot.q0)), stream)
    producer = Producer(robot, layout, transport, reference, clock=clock)
    pose = robot.default_qpos.copy()
    pose[7:] += 0.03
    pose[3:7] = [np.cos(0.6), 0, 0, np.sin(0.6)]
    positions, orientations = robot.fk(pose)

    def tick(seq, start, paused=False, reset=False):
        clock.advance(20_000_000)
        state = make_state(layout, seq, robot.q0, rpy=(0, 0, -0.7), execution_state=3)
        state.producer_id = producer.process_id
        transport.states.append(state)
        stream.append(
            dict(seq=seq, publish_t_ns=clock.wall, pico_recv_time_ns=clock.wall,
                 joint_names=robot.names, body_names=robot.bodies,
                 joint_pos=pose[7:].tolist(), body_pos_w=positions.tolist(),
                 body_quat_w=orientations.tolist(), pico_start_ns=start, paused=paused, motion_first_frame=reset),
            received_ns=clock.wall, monotonic_ns=clock.mono,
        )
        producer.step()

    try:
        old = clock.wall - 1
        for seq in range(1, 16):
            tick(seq, old)
        tick(16, old, paused=True)
        start = clock.wall + 1
        for seq in range(17, 30):
            tick(seq, start)
        assert len(transport.targets) == 29
        assert not reference.live
        np.testing.assert_allclose(producer.policy.last_feeds["ref_joint_pos"][:25], robot.q0)
        tick(30, start)
        assert reference.live and len(transport.targets) == 30
        feeds = producer.policy.last_feeds
        np.testing.assert_allclose(feeds["ref_joint_pos"][:25], pose[7:], atol=1e-6)
        history = feeds["root_quat_hist"].reshape(10, 8)
        np.testing.assert_allclose(history[:, :4], history[:, 4:], atol=1e-6)
        np.testing.assert_allclose(history[-1, :4], pose[3:7], atol=1e-6)
        # The offset stays fixed as the operator turns.
        pose[3:7] = [np.cos(0.8), 0, 0, np.sin(0.8)]
        positions, orientations = robot.fk(pose)
        for seq in range(31, 45):
            tick(seq, start)
        latest = producer.policy.last_feeds["root_quat_hist"][-8:]
        np.testing.assert_allclose(latest[:4], history[-1, :4], atol=1e-6)
        np.testing.assert_allclose(latest[4:], pose[3:7], atol=1e-6)
        for seq in range(45, 59):
            tick(seq, start, reset=seq == 45)
            assert len(transport.targets) == seq
            if seq < 58:
                np.testing.assert_array_equal(transport.targets[-1].q, transport.targets[43].q)
        assert producer.hold_count == 0
        tick(59, start, paused=True)
        assert len(transport.targets) == 58
        assert producer.last_pause_reason == "reference_timeout"
    finally:
        stream.close()


@pytest.mark.parametrize("interrupt", ["recover", "expire", "pause", "owner", "feedback", "epoch", "stale"])
def test_live_reference_hold(layout, interrupt):
    from irmv_teleop.sdk_producer import StandReference

    producer, transport, stream, clock, policies, logs = make_producer(layout)
    stand = object.__new__(StandReference)
    stand.stream = stream
    stand.live = True
    stand.last_sent_generation = 1
    producer.reference = stand
    stream.activation = (123, 0)
    stream.diagnostics = lambda: {}
    stream.reference_status = lambda now: "buffering"

    @contextmanager
    def contextmanager_guard(activation, *args):
        yield activation == stream.activation and not stream.fresh

    stream.hold_guard = contextmanager_guard

    def tick(seq):
        clock.advance(20_000_000)
        state = make_state(layout, seq, execution_state=3)
        state.producer_id = PROCESS
        if seq > 2:
            if interrupt == "owner":
                state.producer_id = bytes(16)
            if interrupt == "epoch":
                state.epoch += 1
            if interrupt == "feedback":
                state.healthy = False
            if interrupt == "pause":
                stream.reference_status = lambda now: "paused"
        if seq <= 2 or interrupt != "stale":
            transport.states.append(state)
        producer.step()

    tick(1)
    stream.fresh = False
    for seq in range(2, 20):
        stream.bump_generation()
        if interrupt == "recover" and seq == 15:
            stream.fresh = True
        tick(seq)
    assert len(transport.targets) == dict(recover=19, expire=18, stale=7).get(interrupt, 2)
    for i, frame in enumerate(transport.targets, 1):
        assert frame.sequence == i
        assert frame.source_state_seq == (min(i, 2) if interrupt == "stale" else i)
        np.testing.assert_array_equal(frame.q, transport.targets[0].q)
    assert sum(r["event"] == "hold_started" for r in logs) == 1
    assert any(r["event"] == "hold_recovered" for r in logs) == (interrupt == "recover")
    assert policies[0].targets == (6 if interrupt == "recover" else 1)


def test_bridge_log(tmp_path):
    from irmv_teleop.sdk_producer import _BridgeLog

    log = _BridgeLog(tmp_path, human=False)
    log(dict(event="target", sequence=42))
    log.close()
    assert json.loads(log.path.read_text())["sequence"] == 42
