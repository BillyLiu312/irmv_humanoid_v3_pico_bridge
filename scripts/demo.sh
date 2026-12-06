#!/usr/bin/env bash
set -euo pipefail
project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"
source_mode=${1:-replay}
demo_seconds=${2:-0}
case "$source_mode" in
  replay|synthetic) ;;
  *) echo 'Usage: bash scripts/demo.sh [replay|synthetic] [seconds]' >&2; exit 2 ;;
esac

uv run --frozen irmv-teleop publish --source "$source_mode" \
  --bind tcp://127.0.0.1:28701 --controller-bind tcp://127.0.0.1:5592 \
  > "reports/demo_${source_mode}_publisher.log" 2>&1 &
publisher_pid=$!
cleanup() {
  kill -INT "$publisher_pid" 2>/dev/null || true
  sleep .2
  kill -TERM "$publisher_pid" 2>/dev/null || true
  wait "$publisher_pid" 2>/dev/null || true
}
trap cleanup EXIT INT TERM
uv run --frozen irmv-teleop sim --autostart --viewer --port 8080 --seconds "$demo_seconds"
