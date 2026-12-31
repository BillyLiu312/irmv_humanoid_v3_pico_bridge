"""The fixed-neck-v1 simulation profile for the pinned IRMV description."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from xml.etree import ElementTree as ET
import subprocess

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .paths import CONFIG, ROOT

PROFILE = "fixed-neck-v1"
DESCRIPTION = ROOT / "external/description"


def _origin(element):
    origin = element.find("origin")
    return dict(pos=origin.get("xyz"), euler=origin.get("rpy"))


def _add_inertia(body, inertial):
    # MJCF fullinertia is expressed in link axes, not URDF inertial axes.
    origin = _origin(inertial)
    r = Rotation.from_euler("xyz", np.fromstring(origin["euler"], sep=" ")).as_matrix()
    values = inertial.find("inertia").attrib
    tensor = np.array(
        [[float(values["i" + min(i, j) + max(i, j)]) for j in "xyz"] for i in "xyz"]
    )
    tensor = r @ tensor @ r.T
    components = tensor[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
    ET.SubElement(
        body,
        "inertial",
        pos=origin["pos"],
        mass=inertial.find("mass").get("value"),
        fullinertia=" ".join(map(str, components)),
    )


def _scene(urdf):
    xml = ET.Element("mujoco", model=PROFILE)
    ET.SubElement(
        xml,
        "compiler",
        angle="radian",
        eulerseq="XYZ",
        balanceinertia="true",
        inertiafromgeom="false",
    )
    ET.SubElement(
        xml,
        "option",
        timestep="0.005",
        integrator="implicitfast",
        cone="pyramidal",
        solver="Newton",
        iterations="100",
        ls_iterations="50",
        tolerance="1e-6",
        gravity="0 0 -9.81",
    )
    assets = ET.SubElement(xml, "asset")
    world = ET.SubElement(xml, "worldbody")
    ET.SubElement(
        world,
        "geom",
        name="floor",
        type="plane",
        size="20 20 0.05",
        rgba="0.22 0.27 0.32 1",
    )
    ET.SubElement(world, "light", pos="0 -2 4", dir="0 0 -1", directional="true")
    actuators = ET.SubElement(xml, "actuator")
    links = {link.get("name"): link for link in urdf.findall("link")}
    meshes = {}

    def add_link(parent, name, joint=None):
        link = links[name]
        body = ET.SubElement(
            parent, "body", name=name, **({} if joint is None else _origin(joint))
        )
        _add_inertia(body, link.find("inertial"))
        if joint is None:
            ET.SubElement(body, "freejoint", name="floating_base")
        elif joint.get("type") == "revolute":
            key = joint.get("name")
            limit = joint.find("limit")
            if any(part in key for part in ("shoulder", "elbow", "wrist")):
                armature = "0.0358060596"
            elif "ankle" in key:
                armature = "0.0716121192"
            else:
                armature = "0.125579552"
            ET.SubElement(
                body,
                "joint",
                name=key,
                axis=joint.find("axis").get("xyz"),
                range=f"{limit.get('lower')} {limit.get('upper')}",
                armature=armature,
            )
            ET.SubElement(
                actuators, "position", name=key, joint=key, forcerange="-50 50"
            )
        elif joint.get("type") != "fixed":
            raise ValueError(f"Unsupported joint on {name}")
        for part in link.findall("visual") + link.findall("collision"):
            filename = part.find("geometry/mesh").get("filename")
            if filename not in meshes:
                meshes[filename] = Path(filename).stem
                ET.SubElement(
                    assets,
                    "mesh",
                    name=meshes[filename],
                    file=str(DESCRIPTION / filename),
                )
            flags = (
                dict(
                    contype="0",
                    conaffinity="0",
                    rgba=part.find("material/color").get("rgba"),
                )
                if part.tag == "visual"
                else dict(group="3", rgba="0 0 0 0")
            )
            ET.SubElement(
                body,
                "geom",
                type="mesh",
                mesh=meshes[filename],
                **_origin(part),
                **flags,
            )
        for child in urdf.findall("joint"):
            if child.find("parent").get("link") == name:
                add_link(body, child.find("child").get("link"), child)

    add_link(world, "pelvis")
    return ET.ElementTree(xml)


@lru_cache(maxsize=1)
def scene_path() -> Path:
    if not (DESCRIPTION / ".git").exists():
        raise FileNotFoundError("Robot description missing; run bash scripts/setup.sh")
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=DESCRIPTION, text=True
    ).strip()
    if revision != CONFIG["description_commit"]:
        raise ValueError(f"Unexpected description revision: {revision}")
    source = (DESCRIPTION / "irmv_v3_fixed_neck.urdf").read_bytes()
    urdf = ET.fromstring(source)
    digest = sha256(source)
    meshes = sorted({mesh.get("filename") for mesh in urdf.iter("mesh")})
    modified = subprocess.run(
        ["git", "diff", "--quiet", revision, "--", "irmv_v3_fixed_neck.urdf", *meshes],
        cwd=DESCRIPTION,
    )
    if modified.returncode:
        raise ValueError("Robot description files differ from the pinned revision")
    digest.update(bytes(DESCRIPTION))
    for filename in meshes:
        digest.update((DESCRIPTION / filename).read_bytes())
    cache = ROOT / "artifacts" / PROFILE / mujoco.__version__
    path = cache / (digest.hexdigest() + ".xml")
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        tree = _scene(urdf)
        with NamedTemporaryFile(dir=cache, delete=False) as tmp:
            tree.write(tmp, encoding="utf-8")
        Path(tmp.name).replace(path)
    return path
