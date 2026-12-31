#!/usr/bin/env bash
set -euo pipefail
project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"
mkdir -p external

checkout_dependency() {
  local repo_url=$1 repo_dir=$2 patch_file=${4:-} repo_commit
  repo_commit=$(python3 -c 'import json,sys; print(json.load(open("configs/project.json"))[sys.argv[1]])' "$3")
  if [[ ! -e "$repo_dir/.git" ]]; then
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
  [[ -n "$patch_file" ]] || return 0
  if git -C "$repo_dir" apply --reverse --check "$project_root/$patch_file" 2>/dev/null; then
    return
  fi
  git -C "$repo_dir" apply --check "$project_root/$patch_file"
  git -C "$repo_dir" apply "$project_root/$patch_file"
}

checkout_dependency https://github.com/EGalahad/sim2real.git external/sim2real \
  sim2real_commit patches/sim2real-local.patch
checkout_dependency https://github.com/EGalahad/GMR.git external/GMR \
  gmr_commit patches/gmr-local.patch
checkout_dependency git@github.com:tianzong-cheng/irmv-humanoid-v3-description.git \
  external/description description_commit

uv sync --frozen --python 3.10 --inexact
