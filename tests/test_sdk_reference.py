from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
import pytest

from irmv_teleop.motion import MotionClip, MotionStream
from irmv_teleop.paths import POLICY
from irmv_teleop.policy import TrackingPolicy
from irmv_teleop.robot import MuJoCoRobotIO, Robot

DT_NS = 20_000_000
TIMEOUT_NS = 150_000_000
WALL0 = 1_700_000_000_000_000_000
MONO0 = 20_000_000_000


@pytest.fixture(scope="module")
def robot():
    return Robot()


@pytest.fixture(scope="module")
def clip(robot):
    return MotionClip(robot)


def _append(
    stream,
    clip,
    frame,
    wall_ns,
    monotonic_ns,
    *,
    seq=None,
    first_frame=False,
    paused=False,
    drop_seq=False,
    publish_ns=None,
    drop_publish=False,
    received_ns=None,
):
    payload = clip.payload(frame, wall_ns)
    if drop_seq:
        payload.pop("seq", None)
    elif seq is not None:
        payload["seq"] = seq
    if drop_publish:
        payload.pop("publish_t_ns", None)
    elif publish_ns is not None:
        payload["publish_t_ns"] = publish_ns
    payload["motion_first_frame"] = bool(first_frame)
    payload["paused"] = bool(paused)
    stream.append(
        payload,
        received_ns=wall_ns if received_ns is None else received_ns,
        monotonic_ns=monotonic_ns,
    )


def _append_segment(
    stream,
    clip,
    *,
    wall0,
    mono0,
    frame0=0,
    seq0=0,
    count=14,
    first_frame=True,
):
    for k in range(count):
        _append(
            stream,
            clip,
            frame0 + k,
            wall0 + k * DT_NS,
            mono0 + k * DT_NS,
            seq=seq0 + k,
            first_frame=first_frame and k == 0,
        )


def test_reference_status_distinguishes_x_pause_from_missing_frames(robot, clip):
    stream = MotionStream(robot, track_freshness=True)
    try:
        assert stream.reference_status(WALL0) == "no_frames"
        _append(stream, clip, 0, WALL0, MONO0, paused=True)
        assert stream.reference_status(WALL0) == "paused"
        assert stream.reference_status(WALL0 + TIMEOUT_NS) == "stale"
        _append(stream, clip, 1, WALL0 + DT_NS, MONO0 + DT_NS, first_frame=True)
        assert stream.reference_status(WALL0 + DT_NS) == "buffering"
    finally:
        stream.close()


def test_operator_log_suppresses_periodic_frames_and_explains_x_pause(capsys):
    from irmv_teleop.sdk_producer import _operator_log

    _operator_log({"event": "state_fresh"})
    _operator_log({"event": "target"})
    assert capsys.readouterr().err == ""
    _operator_log(
        {
            "event": "stream_paused",
            "reason": "reference_timeout",
            "reference_status": "paused",
            "last_sequence": 0,
        }
    )
    assert "Press X on the PICO controller" in capsys.readouterr().err
    _operator_log({"event": "streaming", "sequence": 1})
    assert "SDK takeover is separate" in capsys.readouterr().err


def test_fresh_sample_requires_a_bracketed_window(robot, clip):
    stream = MotionStream(robot, track_freshness=True)
    try:
        assert stream.fresh_sample(WALL0, MONO0) == (0, None)
        _append_segment(stream, clip, wall0=WALL0, mono0=MONO0)
        generation, sample = stream.fresh_sample(
            WALL0 + 280_000_000, MONO0 + 280_000_000
        )
        assert generation == 0
        assert sample is not None
        # The wall clock selects the window; this monotonic timestamp is fresh.
        early = stream.fresh_sample(WALL0 + 200_000_000, MONO0 + 280_000_000)
        late = stream.fresh_sample(WALL0 + 340_000_000, MONO0 + 280_000_000)
        assert early == (0, None)
        assert late == (0, None)
        assert stream.reference_generation == 0
    finally:
        stream.close()


def test_fresh_sample_returns_twelve_real_frames_from_a_bracketed_window(robot, clip):
    stream = MotionStream(robot, track_freshness=True)
    try:
        _append_segment(stream, clip, wall0=WALL0, mono0=MONO0)
        generation, sample = stream.fresh_sample(
            WALL0 + 280_000_000, MONO0 + 280_000_000
        )
        assert generation == 0
        assert sample is not None
        assert sample.joint_pos.shape == (1, 12, 25)
        np.testing.assert_array_equal(
            sample.timestamps_ns[0] - WALL0, np.arange(1, 13) * DT_NS
        )
        np.testing.assert_allclose(sample.joint_pos[0], clip.q[1:13], atol=1e-6)
        assert np.isfinite(sample.joint_pos).all()
    finally:
        stream.close()


def test_duplicate_frames_do_not_prolong_freshness(robot, clip):
    stream = MotionStream(robot, track_freshness=True)
    try:
        _append_segment(stream, clip, wall0=WALL0, mono0=MONO0)
        last_wall = WALL0 + 13 * DT_NS
        last_mono = MONO0 + 13 * DT_NS
        for k in range(3):
            _append(
                stream,
                clip,
                13,
                last_wall + (40 + 20 * k) * 1_000_000,
                last_mono + (40 + 20 * k) * 1_000_000,
                seq=13,
            )
        # Duplicates do not retire the segment on their own...
        assert stream.reference_generation == 0
        # ...and they do not move the monotonic freshness deadline either.
        generation, sample = stream.fresh_sample(
            WALL0 + 280_000_000, last_mono + TIMEOUT_NS
        )
        assert (generation, sample) == (1, None)
    finally:
        stream.close()


def test_paused_frames_immediately_retire_and_need_a_new_window(robot, clip):
    stream = MotionStream(robot, track_freshness=True)
    try:
        _append_segment(stream, clip, wall0=WALL0, mono0=MONO0)
        _append(
            stream,
            clip,
            13,
            WALL0 + 270_000_000,
            MONO0 + 270_000_000,
            seq=13,
            paused=True,
        )
        assert stream.reference_generation == 1
        assert stream.fresh_sample(WALL0 + 280_000_000, MONO0 + 280_000_000) == (
            1,
            None,
        )
        _append(
            stream,
            clip,
            13,
            WALL0 + 290_000_000,
            MONO0 + 290_000_000,
            seq=13,
            paused=True,
        )
        assert stream.reference_generation == 1
        wall1 = WALL0 + 2_000_000_000
        _append_segment(
            stream,
            clip,
            wall0=wall1,
            mono0=MONO0 + 300_000_000,
            frame0=40,
            seq0=0,
        )
        generation, sample = stream.fresh_sample(
            wall1 + 280_000_000, MONO0 + 580_000_000
        )
        assert generation == 1
        assert sample is not None
        np.testing.assert_allclose(sample.joint_pos[0], clip.q[41:53], atol=1e-6)
    finally:
        stream.close()


def test_gap_at_timeout_retires_the_segment_before_the_next_tick(robot, clip):
    stream = MotionStream(robot, track_freshness=True)
    try:
        _append_segment(stream, clip, wall0=WALL0, mono0=MONO0)
        wall1 = WALL0 + 2_000_000_000
        gap_mono = MONO0 + 13 * DT_NS + TIMEOUT_NS
        _append(stream, clip, 40, wall1, gap_mono, seq=14)
        # Ingest observed the timeout gap: the old segment is gone and the packet
        # that caused retirement is published at the new boundary, so it cannot
        # seed the next segment.
        assert stream.reference_generation == 1
        assert stream.latest_timestamp_ns is None
        generation, sample = stream.fresh_sample(
            wall1 + 280_000_000, gap_mono + 10_000_000
        )
        assert (generation, sample) == (1, None)
        seed_wall = wall1 + DT_NS
        seed_mono = gap_mono + DT_NS
        _append(stream, clip, 41, seed_wall, seed_mono, seq=15)
        assert stream.latest_timestamp_ns == seed_wall
        for k in range(2, 15):
            _append(
                stream,
                clip,
                40 + k,
                wall1 + k * DT_NS,
                gap_mono + k * DT_NS,
                seq=14 + k,
            )
        generation, sample = stream.fresh_sample(
            seed_wall + 280_000_000, seed_mono + 13 * DT_NS + 20_000_000
        )
        assert generation == 1
        assert sample is not None
        np.testing.assert_allclose(sample.joint_pos[0], clip.q[42:54], atol=1e-6)
    finally:
        stream.close()


def test_reset_reference_counter_needs_a_fresh_bracketed_segment(robot, clip):
    stream = MotionStream(robot, track_freshness=True)
    try:
        _append_segment(stream, clip, wall0=WALL0, mono0=MONO0)
        wall1 = WALL0 + 2_000_000_000
        mono1 = MONO0 + 280_000_000
        _append(
            stream,
            clip,
            40,
            wall1,
            mono1,
            seq=0,
            first_frame=True,
        )
        assert stream.reference_generation == 1
        generation, sample = stream.fresh_sample(
            wall1 + 280_000_000, mono1 + 10_000_000
        )
        assert (generation, sample) == (1, None)
        for k in range(1, 14):
            _append(
                stream,
                clip,
                40 + k,
                wall1 + k * DT_NS,
                mono1 + k * DT_NS,
                seq=k,
            )
        generation, sample = stream.fresh_sample(
            wall1 + 280_000_000, mono1 + 13 * DT_NS + 20_000_000
        )
        assert generation == 1
        assert sample is not None
        np.testing.assert_allclose(sample.joint_pos[0], clip.q[41:53], atol=1e-6)
    finally:
        stream.close()


def test_reference_ready_agrees_with_fresh_sample(robot, clip):
    stream = MotionStream(robot, track_freshness=True)
    try:
        _append_segment(stream, clip, wall0=WALL0, mono0=MONO0)
        now, mono = WALL0 + 280_000_000, MONO0 + 280_000_000
        generation, sample = stream.fresh_sample(now, mono)
        assert generation == 0
        assert sample is not None
        assert stream.reference_ready(now, mono) == (0, True)
        assert stream.fresh_sample(WALL0 + 200_000_000, mono) == (0, None)
        assert stream.reference_ready(WALL0 + 200_000_000, mono) == (0, False)
        expired_mono = MONO0 + 13 * DT_NS + TIMEOUT_NS
        assert stream.fresh_sample(now, expired_mono) == (1, None)
        assert stream.reference_ready(now, expired_mono) == (1, False)
    finally:
        stream.close()


def test_reference_guard_validates_generation_and_window(robot, clip):
    stream = MotionStream(robot, track_freshness=True)
    try:
        _append_segment(stream, clip, wall0=WALL0, mono0=MONO0)
        now, mono = WALL0 + 280_000_000, MONO0 + 280_000_000
        with stream.reference_guard(0, now, mono) as ready:
            assert ready is True
            assert stream._reference_lock.locked()
        assert not stream._reference_lock.locked()
        with stream.reference_guard(1, now, mono) as ready:
            assert ready is False
        with stream.reference_guard(0, WALL0 + 200_000_000, mono) as ready:
            assert ready is False
        expired_mono = MONO0 + 13 * DT_NS + TIMEOUT_NS
        with stream.reference_guard(0, now, expired_mono) as ready:
            assert ready is False
        assert stream.reference_generation == 1
        with stream.reference_guard(1, now, expired_mono) as ready:
            assert ready is False
    finally:
        stream.close()


def test_legacy_stream_keeps_paused_hold_frames(robot, clip):
    stream = MotionStream(robot)
    try:
        _append_segment(stream, clip, wall0=WALL0, mono0=MONO0)
        held_wall = WALL0 + 13 * DT_NS
        for k in range(1, 15):
            _append(
                stream,
                clip,
                13,
                held_wall + k * DT_NS,
                MONO0 + (13 + k) * DT_NS,
                seq=13 + k,
                paused=True,
            )
        # The legacy sim/replay path must still ingest paused holds verbatim.
        assert stream.latest_timestamp_ns == held_wall + 14 * DT_NS
        assert stream.reference_generation == 0
        window = stream.sample(held_wall + 15 * DT_NS)
        np.testing.assert_allclose(
            window.joint_pos[0],
            np.repeat(clip.q[13:14], 12, axis=0),
            atol=1e-6,
        )
        with pytest.raises(RuntimeError, match="track_freshness"):
            stream.fresh_sample(WALL0 + 280_000_000, MONO0 + 280_000_000)
        with pytest.raises(RuntimeError, match="track_freshness"):
            stream.reference_ready(WALL0 + 280_000_000, MONO0 + 280_000_000)
        with pytest.raises(RuntimeError, match="track_freshness"):
            with stream.reference_guard(0, WALL0 + 280_000_000, MONO0 + 280_000_000):
                pass
    finally:
        stream.close()


def test_strict_ingest_rejects_absent_seq_without_extending_freshness(robot, clip):
    stream = MotionStream(robot, track_freshness=True)
    try:
        _append_segment(stream, clip, wall0=WALL0, mono0=MONO0)
        last_mono = MONO0 + 13 * DT_NS
        with pytest.raises(ValueError, match="seq"):
            _append(
                stream,
                clip,
                13,
                WALL0 + 300_000_000,
                last_mono + TIMEOUT_NS - 10_000_000,
                drop_seq=True,
            )
        assert stream.reference_generation == 0
        # An absent counter must not move the monotonic freshness deadline.
        assert stream.fresh_sample(WALL0 + 280_000_000, last_mono + TIMEOUT_NS) == (
            1,
            None,
        )
    finally:
        stream.close()


@pytest.mark.parametrize("bad_seq", ["absent", True, -1, 1.5, "3", [1, 2]])
def test_strict_ingest_rejects_invalid_seq_without_resetting_segment(
    robot, clip, bad_seq
):
    stream = MotionStream(robot, track_freshness=True)
    try:
        _append_segment(stream, clip, wall0=WALL0, mono0=MONO0)
        with pytest.raises(ValueError, match="seq"):
            _append(
                stream,
                clip,
                13,
                WALL0 + 300_000_000,
                MONO0 + 270_000_000,
                seq=bad_seq,
                first_frame=True,
                drop_seq=bad_seq == "absent",
            )
        # An invalid counter cannot reset or retire the established segment.
        assert stream.reference_generation == 0
        generation, sample = stream.fresh_sample(
            WALL0 + 280_000_000, MONO0 + 280_000_000
        )
        assert generation == 0
        assert sample is not None
    finally:
        stream.close()


def test_strict_ingest_drops_stale_queued_publication(robot, clip):
    stream = MotionStream(robot, track_freshness=True)
    try:
        _append_segment(stream, clip, wall0=WALL0, mono0=MONO0)
        last_mono = MONO0 + 13 * DT_NS
        # Published at WALL0+270 ms but only received at WALL0+600 ms.
        _append(
            stream,
            clip,
            14,
            WALL0 + 270_000_000,
            last_mono + 20_000_000,
            seq=14,
            received_ns=WALL0 + 600_000_000,
        )
        assert stream.reference_generation == 0
        assert stream.latest_timestamp_ns == WALL0 + 13 * DT_NS
        # The stale queued packet did not move the freshness deadline.
        assert stream.fresh_sample(WALL0 + 280_000_000, last_mono + TIMEOUT_NS) == (
            1,
            None,
        )
    finally:
        stream.close()


def test_far_future_publication_cannot_poison_the_watermark(robot, clip):
    stream = MotionStream(robot, track_freshness=True)
    try:
        _append_segment(stream, clip, wall0=WALL0, mono0=MONO0)
        # Arrives at WALL0+300 ms but claims a publication ten seconds ahead.
        _append(
            stream,
            clip,
            40,
            WALL0 + 300_000_000,
            MONO0 + 270_000_000,
            seq=0,
            first_frame=True,
            publish_ns=WALL0 + 10_000_000_000,
            received_ns=WALL0 + 300_000_000,
        )
        assert stream.reference_generation == 0
        assert stream.latest_timestamp_ns == WALL0 + 13 * DT_NS
        # Legitimate following packets must still be accepted and usable.
        wall1 = WALL0 + 280_000_000
        mono1 = MONO0 + 280_000_000
        for k in range(14):
            _append(
                stream,
                clip,
                14 + k,
                wall1 + k * DT_NS,
                mono1 + k * DT_NS,
                seq=14 + k,
            )
        assert stream.reference_generation == 0
        assert stream.latest_timestamp_ns == wall1 + 13 * DT_NS
        generation, sample = stream.fresh_sample(
            wall1 + 280_000_000, mono1 + 13 * DT_NS + 20_000_000
        )
        assert generation == 0
        assert sample is not None
        np.testing.assert_allclose(sample.joint_pos[0], clip.q[15:27], atol=1e-6)
    finally:
        stream.close()


def test_strict_ingest_requires_new_publication_after_retirement(robot, clip):
    stream = MotionStream(robot, track_freshness=True)
    try:
        _append_segment(stream, clip, wall0=WALL0, mono0=MONO0)
        last_mono = MONO0 + 13 * DT_NS
        retired_mono = last_mono + TIMEOUT_NS
        retired_wall = WALL0 + retired_mono - MONO0
        assert stream.fresh_sample(retired_wall, retired_mono) == (1, None)
        assert stream.latest_timestamp_ns is None
        # Replaying the last accepted stamp is dropped even with matching receive
        # wall time, so the upstream clock aligner cannot rebase it.
        _append(
            stream,
            clip,
            40,
            WALL0 + 260_000_000,
            retired_mono + 10_000_000,
            seq=0,
            first_frame=True,
            received_ns=WALL0 + 260_000_000,
        )
        assert stream.reference_generation == 1
        assert stream.latest_timestamp_ns is None
        _append(
            stream,
            clip,
            40,
            WALL0 + 240_000_000,
            retired_mono + 20_000_000,
            seq=0,
            first_frame=True,
            received_ns=WALL0 + 240_000_000,
        )
        assert stream.reference_generation == 1
        assert stream.latest_timestamp_ns is None
        # A low-sequence restart needs a publication after the retirement cutoff.
        mono1 = retired_mono + 30_000_000
        wall1 = retired_wall + 30_000_000
        _append(
            stream,
            clip,
            40,
            wall1,
            mono1,
            seq=0,
            first_frame=True,
            publish_ns=wall1,
            received_ns=wall1,
        )
        assert stream.reference_generation == 1
        assert stream.latest_timestamp_ns == wall1
        for k in range(1, 14):
            _append(
                stream,
                clip,
                40 + k,
                wall1 + k * DT_NS,
                mono1 + k * DT_NS,
                seq=k,
            )
        generation, sample = stream.fresh_sample(
            wall1 + 280_000_000, mono1 + 13 * DT_NS + 20_000_000
        )
        assert generation == 1
        assert sample is not None
        np.testing.assert_allclose(sample.joint_pos[0], clip.q[41:53], atol=1e-6)
    finally:
        stream.close()


@pytest.mark.parametrize("first_frame", [False, True])
def test_retirement_cutoff_rejects_queued_publication(robot, clip, first_frame):
    stream = MotionStream(robot, track_freshness=True)
    try:
        _append_segment(stream, clip, wall0=WALL0, mono0=MONO0)
        last_mono = MONO0 + 13 * DT_NS
        assert stream.fresh_sample(WALL0 + 600_000_000, last_mono + TIMEOUT_NS) == (
            1,
            None,
        )
        # This frame is newer than the last accepted publication and is still
        # within the wire age limit, but predates the retirement boundary.
        _append(
            stream,
            clip,
            40,
            WALL0 + 590_000_000,
            last_mono + TIMEOUT_NS + 10_000_000,
            seq=14,
            first_frame=first_frame,
            received_ns=WALL0 + 610_000_000,
        )
        assert stream.reference_generation == 1
        assert stream.latest_timestamp_ns is None
        # The next truly later publication can seed and rewarms normally.
        seed_wall = WALL0 + 620_000_000
        seed_mono = last_mono + TIMEOUT_NS + 20_000_000
        _append(stream, clip, 40, seed_wall, seed_mono, seq=14)
        assert stream.latest_timestamp_ns == seed_wall
        for k in range(1, 14):
            _append(
                stream,
                clip,
                40 + k,
                seed_wall + k * DT_NS,
                seed_mono + k * DT_NS,
                seq=14 + k,
            )
        generation, sample = stream.fresh_sample(
            seed_wall + 280_000_000, seed_mono + 13 * DT_NS + 20_000_000
        )
        assert generation == 1
        assert sample is not None
        np.testing.assert_allclose(sample.joint_pos[0], clip.q[41:53], atol=1e-6)
    finally:
        stream.close()


def test_stale_first_frame_cannot_reset_active_segment(robot, clip):
    stream = MotionStream(robot, track_freshness=True)
    try:
        _append_segment(stream, clip, wall0=WALL0, mono0=MONO0)
        # Publication at WALL0+300 ms received only at WALL0+700 ms.
        _append(
            stream,
            clip,
            40,
            WALL0 + 300_000_000,
            MONO0 + 270_000_000,
            seq=0,
            first_frame=True,
            received_ns=WALL0 + 700_000_000,
        )
        assert stream.reference_generation == 0
        generation, sample = stream.fresh_sample(
            WALL0 + 280_000_000, MONO0 + 280_000_000
        )
        assert generation == 0
        assert sample is not None
    finally:
        stream.close()


@pytest.mark.parametrize("missing", ["publish_t_ns", "seq"])
def test_malformed_paused_metadata_does_not_retire(robot, clip, missing):
    stream = MotionStream(robot, track_freshness=True)
    try:
        _append_segment(stream, clip, wall0=WALL0, mono0=MONO0)
        with pytest.raises(ValueError, match=missing):
            if missing == "publish_t_ns":
                _append(
                    stream,
                    clip,
                    13,
                    WALL0 + 300_000_000,
                    MONO0 + 270_000_000,
                    seq=14,
                    paused=True,
                    drop_publish=True,
                )
            else:
                _append(
                    stream,
                    clip,
                    13,
                    WALL0 + 300_000_000,
                    MONO0 + 270_000_000,
                    seq=True,
                    paused=True,
                )
        assert stream.reference_generation == 0
        generation, sample = stream.fresh_sample(
            WALL0 + 280_000_000, MONO0 + 280_000_000
        )
        assert generation == 0
        assert sample is not None
    finally:
        stream.close()


class _RecordingIO:
    def __init__(self, inner=None, state=None):
        self.inner = inner
        self.state = state
        self.writes = []

    def read_state(self):
        return self.state if self.inner is None else self.inner.read_state()

    def write_command(self, *args):
        self.writes.append(args)
        if self.inner is not None:
            self.inner.write_command(*args)


class _FixedTerm:
    def __init__(self, value):
        self.value = value
        self.updates = []

    def update(self, context):
        self.updates.append(np.asarray(context["action"]).copy())

    def compute(self):
        return self.value


def test_target_matches_the_checked_in_golden_onnx_contract(robot):
    golden = np.load(POLICY.with_suffix(".check.npz"))
    io = _RecordingIO(state=SimpleNamespace(qpos=np.zeros(32), qvel=np.zeros(31)))
    policy = object.__new__(TrackingPolicy)
    policy.robot = robot
    policy.io = io
    policy.sp = SimpleNamespace(joint_names=robot.names)
    policy.env = SimpleNamespace(motion_data=None)
    policy.obs = {
        name: _FixedTerm(golden[name])
        for name in ("proprio", "root_quat_hist", "ref_joint_pos", "ref_root")
    }
    policy.previous_action = np.zeros(25, dtype=np.float32)
    policy._fresh = False
    policy.last_feeds = {}
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    policy.session = ort.InferenceSession(
        str(POLICY), sess_options=options, providers=["CPUExecutionProvider"]
    )

    action, target = policy.target(None)

    np.testing.assert_allclose(action, golden["action"], atol=2e-4, rtol=1e-4)
    np.testing.assert_allclose(target, robot.q0 + robot.scale * action)
    assert io.writes == []
    for name, term in policy.obs.items():
        np.testing.assert_array_equal(policy.last_feeds[name], golden[name])
        np.testing.assert_array_equal(term.updates[-1], np.zeros(25))
    action_again, _ = policy.target(None)
    np.testing.assert_array_equal(action_again, action)
    for term in policy.obs.values():
        np.testing.assert_array_equal(term.updates[-1], action)


def test_legacy_step_writes_the_same_target_as_target(robot, clip):
    io_target = _RecordingIO(inner=MuJoCoRobotIO(robot))
    io_step = _RecordingIO(inner=MuJoCoRobotIO(robot))
    io_target.inner.reset(*clip.state(0))
    io_step.inner.reset(*clip.state(0))
    target_policy = TrackingPolicy(robot, io_target, clip.window(0))
    step_policy = TrackingPolicy(robot, io_step, clip.window(0))

    action_target, target_target = target_policy.target(clip.window(0))
    assert io_target.writes == []
    action_step, target_step = step_policy.step(clip.window(0))

    np.testing.assert_array_equal(action_target, action_step)
    np.testing.assert_array_equal(target_target, target_step)
    np.testing.assert_allclose(target_target, robot.q0 + robot.scale * action_target)
    assert len(io_step.writes) == 1
    q, dq, tau_ff, kp, kd = io_step.writes[0]
    np.testing.assert_array_equal(q, target_step)
    np.testing.assert_array_equal(dq, np.zeros(25))
    np.testing.assert_array_equal(tau_ff, np.zeros(25))
    np.testing.assert_array_equal(kp, robot.kp)
    np.testing.assert_array_equal(kd, robot.kd)
    for name in target_policy.last_feeds:
        np.testing.assert_array_equal(
            target_policy.last_feeds[name], step_policy.last_feeds[name]
        )
