"""Read only the SDK deployment fields that constrain an external producer."""

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np


@dataclass(frozen=True)
class Deployment:
    names: list[str]
    domain: int
    uri: str
    target: dict[str, float]
    limits: np.ndarray


def _uri(interface, domain):
    if not isinstance(interface, str) or not interface.strip():
        raise ValueError("Invalid dds.interface")
    uri = os.getenv("CYCLONEDDS_URI")
    if uri:
        try:
            root = (
                ET.parse(uri[7:]).getroot()
                if uri.startswith("file://")
                else ET.fromstring(uri)
            )
        except (OSError, ET.ParseError) as exc:
            raise ValueError(
                "Unable to verify CYCLONEDDS_URI against run.json"
            ) from exc
        domains = root.findall("Domain")
        if (
            root.tag != "CycloneDDS"
            or len(domains) != 1
            or domains[0].get("id") not in ("any", str(domain))
        ):
            raise ValueError("CYCLONEDDS_URI must select dds.domain or any")
        devices = domains[0].findall("General/Interfaces/NetworkInterface")
        if (
            len(devices) != 1
            or devices[0].get("name") != interface
            or devices[0].get("autodetermine", "false").lower() != "false"
        ):
            raise ValueError("CYCLONEDDS_URI conflicts with dds.interface")
        return uri
    root = ET.fromstring(
        '<CycloneDDS><Domain id="any"><General><Interfaces/></General></Domain></CycloneDDS>'
    )
    ET.SubElement(root.find(".//Interfaces"), "NetworkInterface", name=interface)
    return ET.tostring(root, encoding="unicode")


def load_deployment(config: Path, robot) -> Deployment:
    def read(path):
        doc = json.loads(path.read_text())
        if doc["schema_version"] != 1:
            raise ValueError(f"{path}: unsupported schema_version")
        return doc

    run = read(config)
    instance = config.parent / run["robot_instance"]
    model = read(instance.parent / read(instance)["robot_model"])
    if model["units"] != dict(position="rad", velocity="rad_s", torque="Nm"):
        raise ValueError("SDK joint units must be rad, rad_s, Nm")
    if model.get("imu_link", "pelvis") != "pelvis":
        raise ValueError("Expected pelvis imu_link")
    joints = {j["name"]: j for j in model["joints"]}
    if len(model["joints"]) != 25 or set(joints) != set(robot.names):
        raise ValueError("SDK logical joint layout mismatch")
    bindings = model.get("parallel_bindings", [])
    spaces = run.get("parallel_control_space", {})
    if len(spaces) != len(bindings) or any(
        spaces.get(b["name"]) != "logical_joint" for b in bindings
    ):
        raise ValueError("Each SDK parallel binding requires logical_joint control")
    # The wire uses model order. Binding order only pairs the two logical axes.
    bound = set()
    for binding in bindings:
        pair = binding["logical_joints"]
        if (
            len(pair) != 2
            or len(set(pair)) != 2
            or not set(pair) <= joints.keys()
            or bound.intersection(pair)
        ):
            raise ValueError(f"Invalid logical axes for {binding['name']}")
        bound.update(pair)
    app = run["application"]
    if app["supervision"]["target_period_us"] != 20000:
        raise ValueError("SDK target_period_us must be 20000")
    target = app["initialization"]["target_position"]
    narrowed = run.get("joint_position_limits", {})
    if target.keys() != joints.keys() or not narrowed.keys() <= joints.keys():
        raise ValueError("Invalid SDK target or limit names")
    limits = []
    for i, name in enumerate(robot.names):
        joint = joints[name]
        low, high = joint["position_min"], joint["position_max"]
        bounds = narrowed.get(name, {"min": low, "max": high})
        a, b = bounds["min"], bounds["max"]
        if (
            not all(
                type(x) in (float, int) and math.isfinite(x)
                for x in (low, high, a, b, target[name])
            )
            or not low <= a < b <= high
        ):
            raise ValueError(f"{name}: invalid SDK position bounds")
        a, b = max(a, robot.limits[i, 0]), min(b, robot.limits[i, 1])
        if not a <= target[name] <= b:
            raise ValueError(f"{name}: SDK initialization outside position limits")
        limits.append((a, b))
    domain = run["dds"]["domain"]
    if type(domain) is not int or not 0 <= domain <= 230:
        raise ValueError("Invalid DDS domain")
    return Deployment(
        list(joints),
        domain,
        _uri(run["dds"]["interface"], domain),
        target,
        np.asarray(limits),
    )
