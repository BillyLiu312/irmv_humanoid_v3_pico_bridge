from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads((ROOT / "configs/project.json").read_text())
ARTIFACTS = ROOT / "artifacts"
ROBOT = ARTIFACTS / "robot"
POLICY = ARTIFACTS / "policy/irmv_wbc.onnx"
SCENE = ARTIFACTS / "scene.xml"
for folder in (ROOT / "external/sim2real", ROOT / "external/GMR"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def resolve_policy(policy: Path | None = None) -> tuple[Path, Path]:
    if policy is None:
        return POLICY, POLICY.with_suffix(".yaml")
    model = Path(policy).expanduser().absolute()
    if not model.is_file():
        raise FileNotFoundError(f"ONNX policy file not found: {model}")
    deploy = model.with_suffix(".yaml")
    if not deploy.is_file():
        deploy = POLICY.with_suffix(".yaml")
    return model, deploy


def _require_files(*files: Path) -> None:
    if not all(path.is_file() for path in files):
        raise RuntimeError(
            "Download the deployment bundle with "
            "`bash scripts/irmv_humanoid_v3_download_artifacts.sh`, "
            "or run `uv run irmv-teleop prepare` beside the original training checkout."
        )


def require_robot_assets() -> None:
    assets = (
        ("robot_urdf_sha256", ROBOT / "urdf/irmv_humanoid_train.urdf"),
        ("robot_mjcf_sha256", ROBOT / "mjcf/irmv_humanoid_train.xml"),
        ("resolved_parameters_sha256", ROBOT / "config/resolved_parameters.json"),
    )
    _require_files(SCENE, *(path for _, path in assets))
    for key, path in assets:
        if CONFIG.get(key) and sha256(path) != CONFIG[key]:
            raise ValueError(f"Robot asset differs from the configured policy embodiment: {path.name}")


def require_policy(policy: Path | None = None) -> tuple[Path, Path]:
    model, deploy = resolve_policy(policy)
    _require_files(model, deploy)
    if policy is None and sha256(model) != CONFIG["policy_sha256"]:
        raise ValueError("Policy hash differs from the configured frozen training run")
    return model, deploy


def require_artifacts(policy: Path | None = None) -> tuple[Path, Path]:
    require_robot_assets()
    return require_policy(policy)
