import json
import pytest
from irmv_teleop.cli import main


def test_stand_only_without_xr(tmp_path, monkeypatch, policy_path, capfd):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert (
        main(
            [
                "sim",
                "--stand-only",
                "--policy",
                str(policy_path),
                "--seconds",
                ".1",
                "--no-viewer",
                "--log-format",
                "json",
            ]
        )
        == 0
    )
    assert json.loads(capfd.readouterr().out)["physics_steps"] == 20
    assert not (tmp_path / "irmv-teleop/calibration.json").exists()


@pytest.mark.parametrize(
    "args",
    [
        "sim --stand-only --motion x --policy y",
        "sim --policy x --show-reference --no-viewer",
        "producer --policy x --config run.json --show-reference",
        "producer --config run.json",
        "producer --policy model.onnx",
        "producer --r --policy model.onnx",
        "sim --real --policy model.onnx",
        "calibrate --real",
        "publish",
        "sdk-stand",
        "sdk-producer",
        "replay",
        "prepare",
        "calibrate-pico",
        "sim --policy x --seconds nan",
    ],
)
def test_invalid_cli(args):
    with pytest.raises(SystemExit) as exc:
        main(args.split())
    assert exc.value.code == 2
