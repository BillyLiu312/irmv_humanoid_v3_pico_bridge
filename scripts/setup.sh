#!/usr/bin/env bash
set -euo pipefail
project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"
mkdir -p external reports

checkout_dependency() {
  local repo_url=$1 repo_dir=$2 repo_commit=$3 patch_file=$4
  if [[ ! -d "$repo_dir/.git" ]]; then
    git clone --filter=blob:none --no-checkout "$repo_url" "$repo_dir"
    git -C "$repo_dir" fetch --depth 1 origin "$repo_commit"
    if [[ "$repo_dir" == external/GMR ]]; then
      git -C "$repo_dir" sparse-checkout set general_motion_retargeting
    fi
    git -C "$repo_dir" checkout --detach "$repo_commit"
  fi
  if [[ $(git -C "$repo_dir" rev-parse HEAD) != "$repo_commit" ]]; then
    echo "Unexpected dependency revision in $repo_dir; see configs/project.json" >&2
    exit 1
  fi
  if git -C "$repo_dir" apply --reverse --check "$project_root/$patch_file" 2>/dev/null; then
    return
  fi
  git -C "$repo_dir" apply --check "$project_root/$patch_file"
  git -C "$repo_dir" apply "$project_root/$patch_file"
}

checkout_dependency https://github.com/EGalahad/sim2real.git external/sim2real \
  bb9ceee1d8d02e1c661caec966de8b2b582e0a7d patches/sim2real-local.patch
checkout_dependency https://github.com/EGalahad/GMR.git external/GMR \
  235b0558db3473c18ba818565701a551542831d8 patches/gmr-local.patch

uv sync --frozen --python 3.10
if [[ ! -f artifacts/policy/irmv_wbc.onnx ]]; then
  training_run=$(python3 -c 'import json; print(json.load(open("configs/project.json"))["training_run"])')
  if [[ ! -d "$training_run" ]]; then
    bash scripts/irmv_humanoid_v3_download_artifacts.sh
  fi
fi
uv run --frozen irmv-teleop prepare
