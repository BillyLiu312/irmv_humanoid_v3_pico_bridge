import json
import os
import subprocess
import sys

import pytest
from irmv_teleop import cli
from irmv_teleop.deployment import load_deployment


@pytest.fixture
def config(tmp_path, geometry, monkeypatch):
    monkeypatch.delenv("CYCLONEDDS_URI", raising=False)
    (tmp_path / "device").mkdir()
    (tmp_path / "device/instance.json").write_text(
        json.dumps(dict(schema_version=1, robot_model="../model.json"))
    )
    model = dict(
        schema_version=1,
        units=dict(position="rad", velocity="rad_s", torque="Nm"),
        imu_link="pelvis",
        joints=[
            dict(name=n, position_min=-1, position_max=1)
            for n in reversed(geometry.names)
        ],
        parallel_bindings=[dict(name="pair", logical_joints=geometry.names[:2])],
    )
    run = dict(
        schema_version=1,
        robot_instance="device/instance.json",
        dds=dict(domain=17, interface="lo"),
        parallel_control_space=dict(pair="logical_joint"),
        joint_position_limits={geometry.names[0]: dict(min=-0.1, max=0.1)},
        application=dict(
            supervision=dict(target_period_us=20000),
            initialization=dict(target_position=dict.fromkeys(geometry.names, 0)),
        ),
    )

    def save():
        (tmp_path / "model.json").write_text(json.dumps(model))
        path = tmp_path / "run.json"
        path.write_text(json.dumps(run))
        return load_deployment(path, geometry)

    return run, model, save


def test_real_requires_existing_namespace(
    config, tmp_path, policy_path, monkeypatch, capfd
):
    _, _, save = config
    save()
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setenv("IRMV_CONFIG", str(tmp_path / "run.json"))
    monkeypatch.delenv("IRMV_DDS_LAUNCHER", raising=False)
    monkeypatch.setattr(cli, "_DDS_NAMESPACE", tmp_path / "irmv-dds")
    assert cli.main(["producer", "--real", "--policy", str(policy_path)]) == 1
    assert "Missing " + str(tmp_path / "irmv-dds") in capfd.readouterr().err


def test_real_worker_after_sudo_env_reset(
    config, tmp_path, policy_path, monkeypatch, capfd
):
    _, _, save = config
    save()
    namespace = tmp_path / "irmv-dds"
    namespace.touch()
    monkeypatch.setattr(cli, "_DDS_NAMESPACE", namespace)
    monkeypatch.setattr(os, "getuid", lambda: 12345)
    monkeypatch.delenv("IRMV_DDS_LAUNCHER", raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "user state"))
    monkeypatch.setenv("IRMV_CONFIG", str(tmp_path / "wrong.json"))
    monkeypatch.setenv("IRMV_SDK_DDS_GENERATED", str(tmp_path / "dds bindings"))
    popen = subprocess.Popen

    def deny_namespace(command, **kwargs):
        # Exercise the post-sudo command with an empty environment and no setns.
        drop = command.index("/usr/bin/env")
        assert command[:drop] == [
            "sudo", "--", "ip", "netns", "exec", "irmv-dds",
            "/usr/bin/sudo", "-u", "#12345", "--",
        ]
        python = command.index(sys.executable)
        probe = """
import os, sys
from pathlib import Path
from irmv_teleop import cli
assert os.environ["_IRMV_DDS_WORKER"] == "1"
assert os.environ["_IRMV_XR_ENDPOINT"] == ""
assert os.environ["IRMV_SDK_DDS_GENERATED"] == sys.argv[1]
cli._DDS_NAMESPACE = Path(sys.argv[2])
sys.exit(cli.main(sys.argv[3:]))
"""
        return popen(
            [
                *command[drop:python],
                sys.executable,
                "-c",
                probe,
                os.environ["IRMV_SDK_DDS_GENERATED"],
                str(namespace),
                *command[command.index("irmv_teleop.cli") + 1 :],
            ],
            env={},
            stdout=kwargs["stdout"],
        )

    monkeypatch.setattr(subprocess, "Popen", deny_namespace)
    result = cli.main(
        [
            "producer",
            "--real",
            "--stand-only",
            "--policy",
            str(policy_path),
            "--config",
            str(tmp_path / "run.json"),
            "--log-format",
            "json",
        ]
    )
    assert result == 1
    assert capfd.readouterr().out == ""
    (log,) = (tmp_path / "user state/irmv-teleop/events").glob("*.jsonl")
    records = [json.loads(line) for line in log.read_text().splitlines()]
    (failure,) = [r for r in records if r["level"] == "ERROR"]
    reason = failure["reason"]
    assert "did not enter irmv-dds" in reason or "/proc/self/ns/net" in reason


@pytest.mark.parametrize("domain", ["any", "17", "18"])
def test_domain_must_apply_to_selected_interface(config, monkeypatch, domain):
    run, model, load = config
    uri = f'<CycloneDDS><Domain id="{domain}"><General><Interfaces><NetworkInterface name="lo"/></Interfaces></General></Domain></CycloneDDS>'
    monkeypatch.setenv("CYCLONEDDS_URI", uri)
    if domain == "18":
        with pytest.raises(ValueError, match="dds.domain"):
            load()
    else:
        assert load().domain == 17


def test_deployment(config, geometry):
    run, model, load = config
    deployment = load()
    assert deployment.domain == 17 and deployment.names == geometry.names[::-1]
    assert deployment.limits[0].tolist() == [-0.1, 0.1]


@pytest.mark.parametrize(
    "bad", ["imu", "direct", "period", "narrow", "widen", "interface", "units", "axis"]
)
def test_rejects_bad_deployment(config, bad, geometry, monkeypatch):
    run, model, load = config
    if bad == "imu":
        model["imu_link"] = "waist"
    if bad == "direct":
        run["parallel_control_space"]["pair"] = "direct_motor"
    if bad == "period":
        run["application"]["supervision"]["target_period_us"] = 10000
    if bad == "narrow":
        run["application"]["initialization"]["target_position"][geometry.names[0]] = 0.2
    if bad == "widen":
        run["joint_position_limits"][geometry.names[0]]["max"] = 2
    if bad == "interface":
        monkeypatch.setenv(
            "CYCLONEDDS_URI", '<CycloneDDS><NetworkInterface name="eth0"/></CycloneDDS>'
        )
    if bad == "units":
        model["units"]["position"] = "degrees"
    if bad == "axis":
        model["parallel_bindings"][0]["logical_joints"] = ["bad", "worse"]
    with pytest.raises(ValueError):
        load()
