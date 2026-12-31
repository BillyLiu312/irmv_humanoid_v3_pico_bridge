import json
import pytest
from irmv_teleop.events import EventLog


def test_sparse_events(tmp_path, capsys):
    lines = []
    with EventLog(directory=tmp_path) as log:
        log.display = lines.append
        log.emit("REQUEST", "INPUT", "start", "INFO", "PICO X requested start")
        log.emit("STATE", "CONTROL", "live", "INFO", "Live tracking started")
        log.emit("HEALTH", "CONTROL", "write", "ERROR", "DDS writer closed")
        log.emit("HEALTH", "INPUT", "xr", "WARNING", "No new PICO frame for 80 ms")
    records = [json.loads(s) for s in log.path.read_text().splitlines()]
    assert [r["category"] for r in records] == ["REQUEST", "STATE", "HEALTH", "HEALTH"]
    for line in ("[ERROR] DDS writer closed", "[WARNING] No new PICO frame for 80 ms"):
        assert line in lines
    assert "[ERROR] DDS writer closed\n" in capsys.readouterr().err


def test_quiet_hour():
    from irmv_teleop.health import HealthMonitor

    m = HealthMonitor(lambda *args, **kwargs: pytest.fail(str(args)))
    for i in range(180000):
        m.observe("CONTROL", i * 20000000)


def test_disk_error_does_not_hide_alert(tmp_path, capsys):
    bad = tmp_path / "file"
    bad.touch()
    with EventLog(directory=bad) as log:
        log.emit("HEALTH", "INPUT", "ik", "ERROR", "IK rejected a non-finite pose")
    err = capsys.readouterr().err
    assert "Event log" in err and "[ERROR] IK rejected" in err
