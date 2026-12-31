import json
import pytest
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
