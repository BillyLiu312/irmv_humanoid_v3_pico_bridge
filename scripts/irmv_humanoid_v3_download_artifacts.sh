#!/usr/bin/env bash
set -euo pipefail
project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"
if ! command -v gh >/dev/null; then
  echo 'Install GitHub CLI and run gh auth login, or download the release archive in your browser.' >&2
  echo 'Then run: python3 scripts/irmv_humanoid_v3_artifacts.py install /path/to/irmv_humanoid_v3_deploy.tar.gz' >&2
  exit 1
fi
mapfile -t release < <(python3 -c 'import json; c=json.load(open("configs/project.json")); print(c["github_repository"]); print(c["artifact_release"]); print(c["artifact_archive"])')
download_dir=$(mktemp -d -t irmv_humanoid_v3.XXXXXXXX)
trap 'rm -rf "$download_dir"' EXIT
gh release download "${release[1]}" --repo "${release[0]}" \
  --pattern "${release[2]}" --dir "$download_dir"
python3 scripts/irmv_humanoid_v3_artifacts.py install "$download_dir/${release[2]}"
