import json
import sys
import time
import pytest
from irmv_teleop import publish
from irmv_teleop.retarget import calibration_pose, robot_as_human, make_calibration


@pytest.fixture
def saved(tmp_path, monkeypatch, geometry):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    path = tmp_path / "irmv-teleop/calibration.json"
    pose, height = calibration_pose(geometry, arms_down=True)
    make_calibration(geometry, robot_as_human(geometry, pose), height, path)
    return path


def test_matching_geometry_reuses_calibration(saved, robot):
    assert publish.ensure_calibration(robot) == saved


@pytest.mark.parametrize(
    "kind", ["missing", "corrupt", "synthetic", "geometry", "table"]
)
def test_unusable_calibration_needs_terminal(kind, saved, geometry, monkeypatch):
    obj = json.loads(saved.read_text())
    if kind == "missing":
        saved.unlink()
    elif kind == "corrupt":
        saved.write_text("{")
    else:
        if kind == "synthetic":
            obj["irmv_calibration"]["synthetic"] = True
        if kind == "geometry":
            obj["irmv_calibration"]["robot_model_sha256"] = "other"
        if kind == "table":
            obj.pop("ik_match_table1")
        saved.write_text(json.dumps(obj))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    with pytest.raises(RuntimeError, match="irmv-teleop calibrate"):
        publish.ensure_calibration(geometry)


@pytest.mark.parametrize("failure", [KeyboardInterrupt, TimeoutError, ValueError])
def test_cancel_preserves_calibration(saved, geometry, monkeypatch, failure):
    original = saved.read_bytes()
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "")

    def fail(robot, *, height, output):
        output.write_text("partial")
        raise failure()

    monkeypatch.setattr(publish, "calibrate_pico", fail)
    with pytest.raises(failure):
        publish.ensure_calibration(geometry, force=True, height=1.7)
    assert saved.read_bytes() == original


def test_gap_vs_child_exit(saved, geometry, monkeypatch, tmp_path):
    # A real subprocess with a headset binding that initializes but has no tracking.
    (tmp_path / "xrobotoolkit_sdk.py").write_text(
        "def init(): pass\ndef close(): pass\ndef is_body_data_available(): return False\ndef get_X_button(): return False\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    with publish.live_reference(geometry) as stream:
        stream.check()
        assert stream.fresh_sample(time.time_ns(), time.monotonic_ns())[1] is None
        child = stream.child
        child.kill()
        child.wait(timeout=3)
        with pytest.raises(RuntimeError, match="PICO"):
            stream.check()
    assert child.returncode is not None
