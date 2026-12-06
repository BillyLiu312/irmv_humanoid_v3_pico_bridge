"""Build, install and verify the frozen runtime bundle without training packages."""
from __future__ import annotations

import argparse
import json
import shutil
import tarfile
import tempfile
from pathlib import Path

from .paths import ARTIFACTS, CONFIG, ROOT, sha256, write_json

MANIFEST = "irmv_humanoid_v3_manifest.json"


def verify(directory: Path = ARTIFACTS) -> dict:
    manifest = json.loads((directory / MANIFEST).read_text())
    if manifest["run_id"] != CONFIG["run_id"]:
        raise ValueError("Deployment bundle is from a different training run")
    if manifest["policy_sha256"] != CONFIG["policy_sha256"]:
        raise ValueError("Deployment bundle has a different policy")
    required = {
        "scene.xml", "policy/irmv_wbc.onnx", "policy/irmv_wbc.yaml",
        "policy/irmv_wbc.check.npz", "policy/irmv_wbc.sdk_manifest.json",
        "robot/config/resolved_parameters.json", "robot/mjcf/irmv_humanoid_train.xml",
        f"motions/{CONFIG['default_motion']}",
    }
    if not required.issubset(manifest["files"]):
        raise ValueError("Deployment bundle is missing required runtime files")
    for name, expected in manifest["files"].items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()):
            raise ValueError(f"Invalid bundle path: {name}")
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Deployment bundle file is missing or changed: {name}")
    if sha256(directory / "policy/irmv_wbc.onnx") != CONFIG["policy_sha256"]:
        raise ValueError("ONNX differs from the configured policy")
    return {"status": "PASS", "verified_files": len(manifest["files"])}


def build(output: Path) -> dict:
    files = {
        p.relative_to(ARTIFACTS).as_posix(): sha256(p)
        for p in sorted(ARTIFACTS.rglob("*"))
        if p.is_file() and p.name != MANIFEST and "__pycache__" not in p.parts
    }
    write_json(ARTIFACTS / MANIFEST, {
        "run_id": CONFIG["run_id"], "policy_sha256": CONFIG["policy_sha256"],
        "files": files,
        "motion_notice": "LAFAN1 / lvhaidong LAFAN1_Retargeting_Dataset, CC BY-NC-ND 4.0; private research snapshot",
        "hardware_sdk_used": False,
    })
    verify()
    output.mkdir(parents=True, exist_ok=True)
    archive = output / CONFIG["artifact_archive"]
    with tarfile.open(archive, "w:gz") as bundle:
        for name in sorted([*files, MANIFEST]):
            bundle.add(ARTIFACTS / name, arcname=f"artifacts/{name}", recursive=False)
    digest = sha256(archive)
    config = {**CONFIG, "artifact_bundle_sha256": digest}
    write_json(ROOT / "configs/project.json", config)
    (output / "irmv_humanoid_v3_SHA256SUMS").write_text(f"{digest}  {archive.name}\n")
    return {"status": "PASS", "archive": str(archive), "sha256": digest}


def install(archive: Path) -> dict:
    if sha256(archive) != CONFIG["artifact_bundle_sha256"]:
        raise ValueError("Downloaded archive SHA256 differs from configs/project.json")
    with tempfile.TemporaryDirectory(prefix="irmv_humanoid_v3_") as tmp:
        staging = Path(tmp)
        with tarfile.open(archive, "r:gz") as bundle:
            members = bundle.getmembers()
            for member in members:
                path = (staging / member.name).resolve()
                if not path.is_relative_to(staging / "artifacts") or not member.isfile():
                    raise ValueError(f"Invalid deployment archive member: {member.name}")
            bundle.extractall(staging, members=members)
        extracted = staging / "artifacts"
        result = verify(extracted)
        for path in extracted.rglob("*"):
            if path.is_file():
                destination = ARTIFACTS / path.relative_to(extracted)
                if destination.exists() and sha256(destination) != sha256(path):
                    raise ValueError(f"Existing artifact differs; move it aside first: {destination}")
        shutil.copytree(extracted, ARTIFACTS, dirs_exist_ok=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify")
    commands.add_parser("build").add_argument("--output", type=Path, default=ROOT / "dist")
    commands.add_parser("install").add_argument("archive", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        result = build(args.output)
    elif args.command == "install":
        result = install(args.archive)
    else:
        result = verify()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
