"""Install and validate a local release in an isolated checkout without a training sibling."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from irmv_teleop.paths import CONFIG, ROOT, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise RuntimeError("Choose a fresh standalone validation directory")
    archive = args.archive.resolve()
    assert sha256(archive) == CONFIG["artifact_bundle_sha256"]
    checkout = output / "bridge"
    shutil.copytree(ROOT, checkout, ignore=shutil.ignore_patterns(
        ".git", ".venv", "external", "artifacts", "reports", "dist", "__pycache__", ".ruff_cache", ".pytest_cache", "*.egg-info"))
    for name in ("sim2real", "GMR"):
        shutil.copytree(ROOT / "external" / name, checkout / "external" / name,
                        ignore=shutil.ignore_patterns("__pycache__", ".ruff_cache", ".pytest_cache"))
    training = (checkout / CONFIG["training_run"]).resolve()
    assert not training.exists()
    env = {key: value for key, value in os.environ.items() if key not in ("VIRTUAL_ENV", "IRMV_ASSET_DIR")}
    env.update(UV_OFFLINE="1", PYTHONPATH=str(checkout / "src"), MUJOCO_GL="egl", OMP_NUM_THREADS="4")
    log = output / "standalone.log"
    with log.open("w") as stream:
        for command in (
            [sys.executable, "scripts/irmv_humanoid_v3_artifacts.py", "install", str(archive)],
            ["bash", "scripts/setup.sh"],
            [str(checkout / ".venv/bin/python"), "scripts/validate.py"],
            [str(checkout / ".venv/bin/python"), "-m", "irmv_teleop.bundle", "verify"],
        ):
            subprocess.run(command, cwd=checkout, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    validation = json.loads((checkout / "reports/validation.json").read_text())
    preparation = json.loads((checkout / "reports/preparation.json").read_text())
    assert validation["status"] == "PASS" and validation["run_id"] == CONFIG["run_id"]
    assert preparation["asset_source"] == "github_release"
    result = {"status": "PASS", "run_id": CONFIG["run_id"], "archive_sha256": sha256(archive),
        "policy_sha256": CONFIG["policy_sha256"], "isolated_checkout": str(checkout),
        "training_sibling_present": False, "python_environment": "new checkout-local virtual environment",
        "dependency_source": "local pinned git caches, same commits and patches as setup.sh",
        "setup": "PASS", "bundle_file_verification": "PASS", "bridge_validation": validation,
        "live_pico_validated": False, "real_robot_sdk_used": False}
    write_json(output / "validation.json", result)
    write_json(ROOT / "reports" / (CONFIG["artifact_release"] + "_standalone_validation.json"), result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
