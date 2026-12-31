import pytest
from irmv_teleop.health import HealthMonitor

MS = 1_000_000


@pytest.mark.parametrize("name,limit,stall", [("INPUT", 30, 80), ("CONTROL", 25, 51)])
def test_gap(name, limit, stall):
    seen = []
    monitor = HealthMonitor(lambda *a, **k: seen.append(a))
    monitor.observe(name, 0)
    monitor.poll((stall - 1) * MS)
    assert not seen
    monitor.poll(stall * MS)
    monitor.poll(100 * MS)
    assert [a[3] for a in seen] == ["WARNING"]
    for t in range(100, 2100, 20):
        monitor.observe(name, t * MS)
    assert len(seen) == 1
    monitor.observe(name, 2100 * MS)
    assert [a[3] for a in seen] == ["WARNING", "INFO"]
    monitor.suspend(name)
    monitor.poll(5000 * MS)
    assert len(seen) == 2


@pytest.mark.parametrize("name,limit", [("INPUT", 30), ("CONTROL", 25)])
def test_rolling_intervals(name, limit):
    seen = []
    m = HealthMonitor(lambda *a, **k: seen.append(a))
    t = 0
    m.observe(name, t)
    for period in [limit + 1] * 4 + [limit] * 42 + [limit + 1] * 4:
        t += period * MS
        m.observe(name, t)
    assert not seen
    m.observe(name, t + (limit + 1) * MS)
    assert len(seen) == 1 and str(limit) in seen[0][4]
