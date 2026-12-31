from irmv_teleop.fps import InferenceFPS


def test_stall_visible_even_when_average_recovers():
    fps = InferenceFPS()
    ms = 1_000_000
    assert fps.record(0) is None
    assert fps.record(60 * ms) == {"event": "inference_drop", "gap_ms": 60.0}
    for t in [70, 80, 90, 100, *range(120, 1000, 20)]:
        assert fps.record(t * ms) is None
    assert fps.record(1000 * ms) == {
        "event": "inference_fps", "fps": 50.0, "max_gap_ms": 60.0, "drops": 1
    }
    assert fps.record(1040 * ms)["event"] == "inference_drop"


def test_drop_threshold_follows_configured_period():
    fps = InferenceFPS(period_ns=10_000_000)
    fps.record(0)
    assert fps.record(19_000_000) is None
    assert fps.record(39_000_000)["event"] == "inference_drop"
    assert fps.record(59_000_000) is None
    assert fps.record(1_000_000_000)["drops"] == 3
