#!/usr/bin/env bash
# Provision the optional Python SDK DDS transport for the bridge.
#
# Inputs (explicit, no adjacent-checkout default):
#   IRMV_SDK_SOURCE   the SDK source checkout containing protocol/*.idl and
#                     include/irmv/protocol/*.hpp
#   IRMV_SDK_BUILD    the SDK build directory containing cyclonedds-prefix
#
# Optional:
#   IRMV_SDK_DDS_GENERATED  output directory (default: <bridge>/build/sdk_dds/python)
#   IRMV_SDK_DDS_PYTHON     interpreter to provision (default: <bridge>/.venv/bin/python)
#
# The script installs the Python binding pinned to the SDK's CycloneDDS version,
# links it against that build's own prefix, generates the Python types from the
# SDK IDL with the prefix's idlc, and derives the topic/QoS manifest from the
# SDK headers. It never writes to the SDK checkout.
set -euo pipefail

die() {
  echo "setup_sdk_dds: $*" >&2
  exit 1
}

project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

: "${IRMV_SDK_SOURCE:?IRMV_SDK_SOURCE must name the read-only SDK source checkout}"
: "${IRMV_SDK_BUILD:?IRMV_SDK_BUILD must name the SDK build directory with cyclonedds-prefix}"

sdk_source=$(realpath "$IRMV_SDK_SOURCE")
sdk_build=$(realpath "$IRMV_SDK_BUILD")

[[ -f "$sdk_source/protocol/execution.idl" ]] ||
  die "$sdk_source/protocol/execution.idl is missing"
[[ -f "$sdk_source/protocol/external_target.idl" ]] ||
  die "$sdk_source/protocol/external_target.idl is missing"
[[ -f "$sdk_source/include/irmv/protocol/types.hpp" ]] ||
  die "$sdk_source/include/irmv/protocol/types.hpp is missing"
[[ -f "$sdk_source/include/irmv/protocol/external_target.hpp" ]] ||
  die "$sdk_source/include/irmv/protocol/external_target.hpp is missing"
[[ -f "$sdk_source/cmake/Dependencies.cmake" ]] ||
  die "$sdk_source/cmake/Dependencies.cmake is missing"

sdk_version=$(sed -n 's/^set(IRMV_CYCLONEDDS_VERSION "\([^"]*\)")/\1/p' \
  "$sdk_source/cmake/Dependencies.cmake" | head -n 1)
sdk_commit=$(sed -n '/set(IRMV_CYCLONEDDS_COMMIT/,/)/p' \
  "$sdk_source/cmake/Dependencies.cmake" |
  grep -oE '"[0-9a-f]{40}"' | head -n 1 | tr -d '"')
sdk_cxx_commit=$(sed -n '/set(IRMV_CYCLONEDDS_CXX_COMMIT/,/)/p' \
  "$sdk_source/cmake/Dependencies.cmake" |
  grep -oE '"[0-9a-f]{40}"' | head -n 1 | tr -d '"')
[[ -n "$sdk_version" && -n "$sdk_commit" && -n "$sdk_cxx_commit" ]] ||
  die "$sdk_source/cmake/Dependencies.cmake does not pin the CycloneDDS release and commits"

binding_version="${IRMV_SDK_DDS_BINDING_VERSION:-11.0.1}"
[[ "$binding_version" == "$sdk_version" ]] ||
  die "Python binding $binding_version is not the SDK CycloneDDS release $sdk_version"
[[ "$binding_version" == "11.0.1" ]] ||
  die "this bridge is validated only with cyclonedds 11.0.1, got $binding_version"

prefix="$sdk_build/cyclonedds-prefix"
manifest="$prefix/irmv-cyclonedds-manifest.txt"
[[ -f "$manifest" ]] ||
  die "$prefix has no irmv-cyclonedds-manifest.txt; it is not a matching SDK prefix"
grep -qx "cyclonedds-version=$sdk_version" "$manifest" ||
  die "$prefix is not a CycloneDDS $sdk_version prefix"
grep -qx "cyclonedds=$sdk_commit" "$manifest" ||
  die "$prefix was not built from the pinned CycloneDDS source"
grep -qx "cyclonedds-cxx=$sdk_cxx_commit" "$manifest" ||
  die "$prefix was not built from the pinned CycloneDDS C++ source"
grep -q "define DDS_VERSION \"$sdk_version\"" "$prefix/include/dds/version.h" ||
  die "$prefix/include/dds/version.h does not report $sdk_version"
for required in lib/libddsc.so lib/libddscxx.so bin/idlc; do
  [[ -e "$prefix/$required" ]] || die "$prefix/$required is missing"
done

python="${IRMV_SDK_DDS_PYTHON:-$project_root/.venv/bin/python}"
[[ -x "$python" ]] ||
  die "$python is not executable; sync the bridge environment first"
command -v uv >/dev/null 2>&1 ||
  die "uv is required to install the pinned Python binding"

echo "setup_sdk_dds: SDK CycloneDDS $sdk_version ($sdk_commit)"
echo "setup_sdk_dds: prefix $prefix"

# Install the binding from source so it links the SDK's own libddsc, never an
# implicit wheel's bundled or older native library. --reinstall keeps a stale
# environment from satisfying the requirement with a differently linked copy;
# --no-deps keeps the frozen bridge environment untouched. The binding's
# optional CLI dependency (rich-click) is not needed by the library, the IDL
# generator plugin, or this adapter.
CYCLONEDDS_HOME="$prefix" UV_LINK_MODE=copy \
  uv pip install --python "$python" --reinstall --no-deps --no-binary cyclonedds \
  "cyclonedds==$binding_version"

"$python" - "$binding_version" "$prefix" <<'PY'
import importlib.metadata
import pathlib
import sys

want, prefix_text = sys.argv[1], sys.argv[2]
prefix = pathlib.Path(prefix_text).resolve()
got = importlib.metadata.version("cyclonedds")
if got != want:
    raise SystemExit(f"setup_sdk_dds: installed cyclonedds {got}, expected {want}")
import cyclonedds.__library__ as library

actual = pathlib.Path(library.library_path).resolve()
expected = (prefix / "lib" / "libddsc.so").resolve()
if actual != expected:
    raise SystemExit(
        "setup_sdk_dds: the Python binding does not use the SDK prefix native "
        f"library: {actual} != {expected}"
    )
from cyclonedds.domain import DomainParticipant  # noqa: F401
PY

stage=$(mktemp -d "${TMPDIR:-/tmp}/irmv-sdk-dds.XXXXXX")
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/exec" "$stage/external" "$stage/merged"

idlc="$prefix/bin/idlc"
venv_bin=$(dirname "$python")
export PATH="$venv_bin:$PATH"
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

(cd "$stage/exec" &&
  "$idlc" -l py -I "$sdk_source/protocol" "$sdk_source/protocol/execution.idl")
(cd "$stage/external" &&
  "$idlc" -l py -I "$sdk_source/protocol" "$sdk_source/protocol/external_target.idl")

[[ -f "$stage/exec/irmv/protocol/wire/_execution.py" ]] ||
  die "idlc did not generate the execution types"
[[ -f "$stage/external/irmv/protocol/wire/_external_target.py" ]] ||
  die "idlc did not generate the external target types"

# idlc emits one module per IDL file and each file's package __init__ exports
# only its own types. Merge both generated modules into one irmv.protocol.wire
# package so the external target module can resolve the execution types it uses.
"$python" - "$stage" <<'PY'
import ast
import pathlib
import shutil
import sys

stage = pathlib.Path(sys.argv[1])
exec_pkg = stage / "exec" / "irmv"
external_pkg = stage / "external" / "irmv"
merged = stage / "merged" / "irmv"
shutil.copytree(exec_pkg, merged)
shutil.copy2(
    external_pkg / "protocol" / "wire" / "_external_target.py",
    merged / "protocol" / "wire" / "_external_target.py",
)

def imported_names(init: pathlib.Path, module: str) -> list[str]:
    tree = ast.parse(init.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == module:
            return [alias.name for alias in node.names]
    raise SystemExit(f"setup_sdk_dds: {init} does not import from {module}")

wire = merged / "protocol" / "wire"
execution_names = imported_names(wire / "__init__.py", "_execution")
external_names = imported_names(
    external_pkg / "protocol" / "wire" / "__init__.py", "_external_target"
)
lines = [
    '"""',
    "  Generated by Eclipse Cyclone DDS idlc Python Backend",
    "  Merged from the SDK protocol/execution.idl and protocol/external_target.idl.",
    "  Module: irmv.protocol.wire",
    '"""',
    "",
    "from ._execution import " + ", ".join(execution_names),
    "from ._external_target import " + ", ".join(external_names),
    "__all__ = [",
]
for name in execution_names + external_names:
    lines.append(f'    "{name}",')
lines.append("]")
(wire / "__init__.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
PY

# Verify names, annotations and enum members before publishing the tree.
PYTHONPATH="$stage/merged" "$python" - "$sdk_version" <<'PY'
import dataclasses
import sys

import irmv.protocol.wire as wire
from cyclonedds.idl._type_normalize import get_idl_annotations

expected_version, expected_joints = 4, 64
if wire.PROTOCOL_VERSION != expected_version:
    raise SystemExit("setup_sdk_dds: generated execution protocol version is wrong")
if wire.MAX_JOINTS != expected_joints:
    raise SystemExit("setup_sdk_dds: generated MAX_JOINTS is wrong")
fields = {
    "ExternalTarget": [
        "protocol_version",
        "runtime_id",
        "producer_id",
        "sequence",
        "source_state_seq",
        "stamp_us",
        "layout_id",
        "joints",
    ],
    "JointCommand": [
        "protocol_version",
        "runtime_id",
        "session_id",
        "producer_id",
        "epoch",
        "command_seq",
        "source_state_seq",
        "stamp_us",
        "layout_id",
        "joints",
    ],
    "RobotState": [
        "protocol_version",
        "runtime_id",
        "session_id",
        "producer_id",
        "epoch",
        "state_seq",
        "stamp_us",
        "execution_state",
        "output_action",
        "stop_reason",
        "fault_id",
        "last_applied_command_seq",
        "healthy",
        "damping_eligible",
        "config_id",
        "layout_id",
        "feedback",
        "faults",
    ],
}
for name, want in fields.items():
    got = [field.name for field in dataclasses.fields(getattr(wire, name))]
    if got != want:
        raise SystemExit(f"setup_sdk_dds: {name} fields are {got}, expected {want}")
for name in ("ExternalTarget", "JointCommand"):
    if get_idl_annotations(getattr(wire, name)).get("extensibility") != "final":
        raise SystemExit(f"setup_sdk_dds: @final was not preserved on {name}")
if wire.ExecutionState.TRACKING.name != "TRACKING":
    raise SystemExit("setup_sdk_dds: ExecutionState member name changed")
print("setup_sdk_dds: generated names and DDS annotations verified", file=sys.stderr)
PY

out_dir="${IRMV_SDK_DDS_GENERATED:-$project_root/build/sdk_dds/python}"
mkdir -p "$out_dir"

# The endpoint manifest is derived from the SDK's frozen TopicDescriptors, not
# restated by the bridge. It records the topic and the exact reader/writer QoS.
"$python" - "$sdk_source" "$sdk_version" "$sdk_commit" "$sdk_cxx_commit" \
  "$binding_version" "$prefix" "$stage/merged" "$out_dir" <<'PY'
import json
import pathlib
import re
import shutil
import subprocess
import sys

(
    sdk_source,
    sdk_version,
    sdk_commit,
    sdk_cxx_commit,
    binding_version,
    prefix_text,
    staged_text,
    out_text,
) = sys.argv[1:]
source = pathlib.Path(sdk_source)
prefix = pathlib.Path(prefix_text).resolve()
staged = pathlib.Path(staged_text)
out = pathlib.Path(out_text)

descriptor = re.compile(
    r"inline constexpr TopicDescriptor\s+(\w+)\s*\{\s*"
    r'"([^"]+)"\s*,\s*\{\s*Reliability::(\w+)\s*,\s*'
    r"Durability::(\w+)\s*,\s*([0-9']+)\s*,\s*([0-9']+)\s*\}\s*\}\s*;",
    re.S,
)
header_paths = [
    source / "include/irmv/protocol/types.hpp",
    source / "include/irmv/protocol/external_target.hpp",
]
transport_header = source / "include/irmv/transport/external_target_transport.hpp"
if transport_header.is_file():
    header_paths.append(transport_header)
text = "\n".join(path.read_text(encoding="utf-8") for path in header_paths)
topics = {}
for match in descriptor.finditer(text):
    constant, name, reliability, durability, depth, blocking = match.groups()
    topics[constant] = {
        "name": name,
        "reliability": "reliable" if reliability == "Reliable" else "best_effort",
        "durability": durability.lower(),
        "history_depth": int(depth.replace("'", "")),
        "max_blocking_time_us": int(blocking.replace("'", "")),
    }
expected_constants = {
    "kJointCommandTopic",
    "kRobotStateTopic",
    "kExternalTargetTopic",
}
missing = expected_constants - set(topics)
if missing:
    raise SystemExit(f"setup_sdk_dds: could not derive SDK endpoints: {sorted(missing)}")
capacity = re.search(
    r"inline constexpr std::size_t kExternalTargetDdsCapacity\s*=\s*([0-9']+)",
    text,
)
if capacity is None:
    raise SystemExit(
        "setup_sdk_dds: could not derive the external target DDS instance capacity"
    )
topics["kExternalTargetTopic"]["max_instances"] = int(
    capacity.group(1).replace("'", "")
)

document = {
    "version": 1,
    "cyclonedds_version": sdk_version,
    "cyclonedds_commit": sdk_commit,
    "cyclonedds_cxx_commit": sdk_cxx_commit,
    "python_binding_version": binding_version,
    "native": {
        "prefix": str(prefix),
        "library": str((prefix / "lib" / "libddsc.so").resolve()),
        "binding_version": binding_version,
    },
    "topics": topics,
}
for stale in (out / "irmv.new", out / "irmv.old"):
    if stale.exists():
        shutil.rmtree(stale)
shutil.copytree(staged / "irmv", out / "irmv.new")
target = out / "irmv"
old = out / "irmv.old"
if target.exists():
    target.rename(old)
(out / "irmv.new").rename(target)
if old.exists():
    shutil.rmtree(old)
(out / "sdk_endpoints.json").write_text(
    json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)

revision = subprocess.run(
    ["git", "-C", str(source), "rev-parse", "HEAD"],
    check=False,
    capture_output=True,
    text=True,
).stdout.strip()
idl_digests = {}
import hashlib

for name in ("execution.idl", "external_target.idl"):
    idl_digests[name] = hashlib.sha256(
        (source / "protocol" / name).read_bytes()
    ).hexdigest()
provenance = {
    "sdk_source": str(source),
    "sdk_revision": revision or None,
    "cyclonedds_version": sdk_version,
    "cyclonedds_commit": sdk_commit,
    "cyclonedds_cxx_commit": sdk_cxx_commit,
    "python_binding_version": binding_version,
    "idl_sha256": idl_digests,
    "generated_at": subprocess.run(
        ["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"],
        check=False,
        capture_output=True,
        text=True,
    ).stdout.strip(),
}
(out / "sdk_dds_provenance.json").write_text(
    json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)
PY

PYTHONPATH="$out_dir" "$python" - "$out_dir" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1]).resolve()
import irmv.protocol.wire as wire
import cyclonedds.__library__ as library

if root not in pathlib.Path(wire.__file__).resolve().parents:
    raise SystemExit("setup_sdk_dds: final import did not come from the output tree")
manifest = json.loads((root / "sdk_endpoints.json").read_text(encoding="utf-8"))
if manifest["cyclonedds_version"] != "11.0.1":
    raise SystemExit("setup_sdk_dds: final endpoint manifest names the wrong release")
print(f"setup_sdk_dds: generated types at {root}")
print(f"setup_sdk_dds: python binding uses {library.library_path}")
PY

echo "setup_sdk_dds: run the opt-in acceptance with"
echo "  IRMV_SDK_SOURCE=$sdk_source IRMV_SDK_BUILD=$sdk_build \\"
echo "  uv run --frozen python -m pytest -q tests/test_sdk_dds.py"
