"""Optional Python CycloneDDS transport for the SDK external producer.

The wire types are generated from the SDK's own ``protocol/execution.idl`` and
``protocol/external_target.idl`` by ``scripts/setup_sdk_dds.sh``; this module
contains no field layout of its own. It only owns the DDS entities of the
producer side: the RobotState reader and ExternalTarget writer the producer
loop uses, plus opt-in observers of the external target and execution command
lanes for acceptance evidence.

Importing this module is cheap and does not import the generated types, the
CycloneDDS binding, or any bridge policy dependency. :func:`open_sdk_dds` is
where the optional dependency is resolved.
"""

from __future__ import annotations

import ast
import gc
import importlib
import importlib.metadata
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Mapping

_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_GENERATED = _ROOT / "build" / "sdk_dds" / "python"
_ENDPOINTS_FILENAME = "sdk_endpoints.json"
_MAX_DOMAIN = 230
_TAKE_LIMIT = 1024

# The role names this adapter exposes, the descriptor constant in the generated
# endpoint manifest, and the generated wire type. The topic name, reliability,
# durability, history depth and blocking time come from the SDK headers and are
# emitted into sdk_endpoints.json at setup time; nothing here restates them.
_ENDPOINT_ROLES: dict[str, tuple[str, str]] = {
    "state": ("kRobotStateTopic", "RobotState"),
    "external_target": ("kExternalTargetTopic", "ExternalTarget"),
    "command": ("kJointCommandTopic", "JointCommand"),
}
_READER_ROLES = ("state",)
_WRITER_ROLES = ("external_target",)


class SdkDdsError(RuntimeError):
    """The optional SDK DDS transport is unavailable or was used incorrectly."""


class SdkDdsUnavailable(SdkDdsError):
    """The generated types or the pinned CycloneDDS binding are not provisioned."""


def generated_root() -> Path:
    """The directory holding the generated ``irmv.protocol.wire`` package.

    ``IRMV_SDK_DDS_GENERATED`` overrides the repository-local build directory;
    ``scripts/setup_sdk_dds.sh`` writes the default location.
    """

    override = os.environ.get("IRMV_SDK_DDS_GENERATED")
    return Path(override).expanduser() if override else _DEFAULT_GENERATED


def _load_generated_wire(root: Path) -> ModuleType:
    package = root / "irmv" / "protocol" / "wire" / "__init__.py"
    if not package.is_file():
        raise SdkDdsUnavailable(
            f"generated SDK DDS types are missing at {root}; run "
            "scripts/setup_sdk_dds.sh with IRMV_SDK_SOURCE and IRMV_SDK_BUILD"
        )
    root = root.resolve()

    # One process selects one pinned generated tree. If a different tree was
    # already imported, fail instead of unloading modules that may belong to
    # something else in the process.
    existing = sys.modules.get("irmv.protocol.wire")
    if existing is not None:
        location = Path(getattr(existing, "__file__", "")).resolve()
        if root not in location.parents:
            raise SdkDdsUnavailable(
                f"irmv.protocol.wire is already imported from {location}, not "
                f"from {root}; one process selects one generated SDK DDS tree"
            )
        return existing

    root_text = str(root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    importlib.invalidate_caches()
    try:
        wire = importlib.import_module("irmv.protocol.wire")
    except ImportError as error:
        raise SdkDdsUnavailable(
            f"cannot import the generated SDK DDS types from {root}"
        ) from error
    location = Path(getattr(wire, "__file__", "")).resolve()
    if root not in location.parents:
        raise SdkDdsUnavailable(
            f"irmv.protocol.wire resolved to {location}, not to {root}; one "
            "process selects one generated SDK DDS tree"
        )
    return wire


def _load_manifest(root: Path) -> dict[str, Any]:
    manifest = root / _ENDPOINTS_FILENAME
    if not manifest.is_file():
        raise SdkDdsUnavailable(
            f"generated SDK DDS endpoint manifest is missing at {manifest}; run "
            "scripts/setup_sdk_dds.sh with IRMV_SDK_SOURCE and IRMV_SDK_BUILD"
        )
    document = json.loads(manifest.read_text(encoding="utf-8"))
    if document.get("version") != 1:
        raise SdkDdsUnavailable(
            f"unsupported generated endpoint manifest version in {manifest}"
        )
    topics = document.get("topics")
    if not isinstance(topics, dict):
        raise SdkDdsUnavailable(
            f"generated endpoint manifest in {manifest} has no topics"
        )
    for role, (constant, _) in _ENDPOINT_ROLES.items():
        if constant not in topics:
            raise SdkDdsUnavailable(
                f"generated endpoint manifest in {manifest} is missing {constant}"
            )
    native = document.get("native")
    if not isinstance(native, dict):
        raise SdkDdsUnavailable(
            f"generated endpoint manifest in {manifest} has no native prefix/library; "
            "run scripts/setup_sdk_dds.sh again"
        )
    for key in ("prefix", "library", "binding_version"):
        if not isinstance(native.get(key), str) or not native[key]:
            raise SdkDdsUnavailable(
                f"generated endpoint manifest in {manifest} has no native {key}"
            )
    return document


def _native_paths(manifest: Mapping[str, Any]) -> tuple[Path, Path, str]:
    native = manifest["native"]
    prefix = Path(native["prefix"]).expanduser().resolve()
    canonical = Path(native["library"]).expanduser().resolve()
    version = native["binding_version"]
    expected = (prefix / "lib" / "libddsc.so").resolve()
    launcher = prefix / "lib" / "libddsc.so"
    if canonical != expected:
        raise SdkDdsUnavailable(
            f"generated native library {canonical} is not {expected}"
        )
    if not prefix.is_dir() or not launcher.is_file() or not canonical.is_file():
        raise SdkDdsUnavailable(
            f"generated native prefix is incomplete: {prefix} / {launcher}"
        )
    return prefix, canonical, version


def _validate_binding_metadata(version: str, canonical: Path) -> None:
    """Check the installed binding without importing cyclonedds.

    Importing the package loads a native library; the recorded build-time path
    and the distribution version must be verified first.
    """

    try:
        installed = importlib.metadata.version("cyclonedds")
    except importlib.metadata.PackageNotFoundError as error:
        raise SdkDdsUnavailable(
            "the pinned cyclonedds Python binding is not installed; run "
            "scripts/setup_sdk_dds.sh"
        ) from error
    if installed != version:
        raise SdkDdsUnavailable(
            f"installed cyclonedds {installed} does not match the generated "
            f"manifest's {version}"
        )
    spec = importlib.util.find_spec("cyclonedds")
    if spec is None or not spec.submodule_search_locations:
        raise SdkDdsUnavailable(
            "the cyclonedds Python package has no importable location"
        )
    package_dir = Path(next(iter(spec.submodule_search_locations)))
    library_py = package_dir / "__library__.py"
    if not library_py.is_file():
        raise SdkDdsUnavailable(
            f"cannot verify the CycloneDDS native library: {library_py} is missing"
        )
    try:
        tree = ast.parse(library_py.read_text(encoding="utf-8"))
    except (OSError, SyntaxError) as error:
        raise SdkDdsUnavailable(
            f"cannot read the CycloneDDS native library selection from {library_py}"
        ) from error
    values: dict[str, Any] = {}
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            try:
                values[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                continue
    if values.get("in_wheel") is not False:
        raise SdkDdsUnavailable(
            "the installed cyclonedds binding is a wheel or does not record its "
            "native library; setup must build it against the SDK prefix"
        )
    recorded = values.get("library_path")
    if not isinstance(recorded, str):
        raise SdkDdsUnavailable(f"{library_py} does not record a native library path")
    if Path(recorded).expanduser().resolve() != canonical:
        raise SdkDdsUnavailable(
            f"the installed cyclonedds binding selects {recorded}, not the "
            f"generated native library {canonical}"
        )


def _select_native_prefix(prefix: Path) -> None:
    if "CYCLONEDDS_PYTHON_NO_IMPORT_LIBS" in os.environ:
        raise SdkDdsUnavailable(
            "CYCLONEDDS_PYTHON_NO_IMPORT_LIBS prevents loading the SDK native library"
        )
    inherited = os.environ.get("CYCLONEDDS_HOME")
    if inherited:
        resolved = Path(inherited).expanduser().resolve()
        if resolved != prefix:
            raise SdkDdsUnavailable(
                f"CYCLONEDDS_HOME={inherited!r} does not match the generated "
                f"native prefix {prefix}"
            )
    else:
        # The binding's loader prefers CYCLONEDDS_HOME over its recorded path.
        # Select the one prefix the generated types belong to before importing.
        os.environ["CYCLONEDDS_HOME"] = str(prefix)


def _loaded_libddsc_paths() -> list[Path]:
    maps = Path("/proc/self/maps")
    try:
        lines = maps.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    loaded = []
    for line in lines:
        path = next(
            (part for part in reversed(line.split()) if part.startswith("/")), None
        )
        if path is None:
            continue
        name = Path(path).name
        if name == "libddsc.so" or name.startswith("libddsc.so."):
            try:
                loaded.append(Path(path).resolve())
            except OSError:
                loaded.append(Path(path))
    return loaded


def _reject_loaded_native_mismatch(canonical: Path) -> None:
    for loaded in _loaded_libddsc_paths():
        if loaded != canonical:
            raise SdkDdsUnavailable(
                f"a mismatched CycloneDDS library is already loaded: {loaded} "
                f"!= {canonical}"
            )


def _verify_loaded_binding(canonical: Path) -> None:
    try:
        import cyclonedds.internal as internal
    except ImportError as error:  # pragma: no cover - depends on provisioning
        raise SdkDdsUnavailable(
            "the cyclonedds binding could not be imported"
        ) from error
    handle = getattr(internal.DDS, "_dll_handle", None)
    name = getattr(handle, "_name", None)
    if not name:
        raise SdkDdsUnavailable("the cyclonedds binding has no loaded native library")
    actual = Path(name).expanduser().resolve()
    if actual != canonical:
        raise SdkDdsUnavailable(
            f"the cyclonedds binding loaded {actual}, not the generated native "
            f"library {canonical}"
        )


def _endpoint_qos(endpoint: Mapping[str, Any]):
    from cyclonedds.core import Policy, Qos
    from cyclonedds.util import duration

    depth = int(endpoint["history_depth"])
    if depth < 1:
        raise SdkDdsUnavailable(f"invalid history depth for {endpoint['name']}")
    # Keyed endpoints carry the SDK's bounded source-instance capacity in the
    # manifest; single-instance lanes leave it absent.
    instances = int(endpoint.get("max_instances", 1))
    if instances < 1:
        raise SdkDdsUnavailable(f"invalid instance bound for {endpoint['name']}")
    policies = [
        Policy.Durability.Volatile,
        Policy.History.KeepLast(depth),
        Policy.ResourceLimits(
            max_samples=depth * instances,
            max_instances=instances,
            max_samples_per_instance=depth,
        ),
    ]
    if endpoint["reliability"] == "reliable":
        policies.append(
            Policy.Reliability.Reliable(
                duration(microseconds=int(endpoint["max_blocking_time_us"]))
            )
        )
    elif endpoint["reliability"] == "best_effort":
        policies.append(Policy.Reliability.BestEffort)
    else:
        raise SdkDdsUnavailable(
            f"invalid reliability for {endpoint['name']}: {endpoint['reliability']}"
        )
    if endpoint["durability"] != "volatile":
        raise SdkDdsUnavailable(
            f"unexpected durability for {endpoint['name']}: {endpoint['durability']}"
        )
    return Qos(*policies)


class SdkDds:
    """The producer-side DDS entities of one SDK deployment.

    ``types`` is the generated ``irmv.protocol.wire`` module, with every IDL
    type, enumerator and member name unchanged. The ``take_*`` methods are
    non-blocking and return only valid data samples. Command and external
    target observation are independent acceptance views, enabled explicitly.
    """

    def __init__(
        self,
        *,
        domain: int,
        types: ModuleType,
        endpoints: Mapping[str, Mapping[str, Any]],
        participant: Any,
        topics: Mapping[str, Any],
        readers: Mapping[str, Any],
        writers: Mapping[str, Any],
        command_reader: Any | None,
        external_target_reader: Any | None,
    ) -> None:
        self.domain = domain
        self.types = types
        self.endpoints = dict(endpoints)
        self._participant = participant
        self._topics = dict(topics)
        self._readers = dict(readers)
        self._writers = dict(writers)
        self._command_reader = command_reader
        self._external_target_reader = external_target_reader
        self._closed = False

    def _ensure_open(self) -> None:
        if self._closed:
            raise SdkDdsError("the SDK DDS transport is closed")

    def _take(self, role: str) -> list[Any]:
        self._ensure_open()
        from cyclonedds.internal import InvalidSample

        samples = self._readers[role].take(N=_TAKE_LIMIT)
        return [sample for sample in samples if not isinstance(sample, InvalidSample)]

    def take_states(self) -> list[Any]:
        """Take every buffered RobotState sample."""

        return self._take("state")

    def take_commands(self) -> list[Any]:
        """Take every buffered JointCommand the command lane published.

        This is an independent observer of ``irmv/v1/joint_command`` with the
        SDK reader QoS. It exists for acceptance evidence and is not part of the
        producer's control path; enable it with ``observe_commands=True``.
        """

        self._ensure_open()
        if self._command_reader is None:
            raise SdkDdsError(
                "command observation is not enabled; "
                "call open_sdk_dds(domain, observe_commands=True)"
            )
        from cyclonedds.internal import InvalidSample

        samples = self._command_reader.take(N=_TAKE_LIMIT)
        return [sample for sample in samples if not isinstance(sample, InvalidSample)]

    def take_external_targets(self) -> list[Any]:
        """Take every buffered ExternalTarget sample.

        This is an independent observer of ``irmv/v1/external_target`` with the
        SDK reader QoS. The producer writes the same topic; enable the view with
        ``observe_external_targets=True``.
        """

        self._ensure_open()
        if self._external_target_reader is None:
            raise SdkDdsError(
                "external target observation is not enabled; "
                "call open_sdk_dds(domain, observe_external_targets=True)"
            )
        from cyclonedds.internal import InvalidSample

        samples = self._external_target_reader.take(N=_TAKE_LIMIT)
        return [sample for sample in samples if not isinstance(sample, InvalidSample)]

    def write_external_target(self, sample: Any) -> None:
        self._ensure_open()
        self._writers["external_target"].write(sample)

    def close(self) -> None:
        """Release every DDS entity this adapter owns. Idempotent."""

        if self._closed:
            return
        self._closed = True
        # Drop children before the participant so their destructors delete the
        # entities while the participant is still alive. The binding has no
        # public entity delete; __del__ performs the dds_delete.
        self._readers.clear()
        self._writers.clear()
        self._topics.clear()
        self._command_reader = None
        self._external_target_reader = None
        self._participant = None
        gc.collect()


def _decode_fault_chars(buffer, deserialize_kind, key_enabled):
    # Match CycloneDDS 11.0.1's list of chars and signed-char ASCII range.
    # Buffer.read (unlike read_bytes) rejects a truncated fixed-size field.
    return list(buffer.read("256s", 256).decode("ascii"))


def _patch_fault_text(wire: ModuleType) -> None:
    """Batch the 64 x 256 fault characters carried by every RobotState."""
    from cyclonedds.idl._machinery import ArrayMachine, CharMachine

    # Patch only the generated Text256.bytes decoder, not ArrayMachine
    # globally. Both final CDR layouts encode char[256] without a length.
    idl = wire.Text256.__idl__
    idl.populate()
    for machine in (idl.v1_machine, idl.v2_machine):
        field = machine.members_machines["bytes"]
        if (
            isinstance(field, ArrayMachine)
            and isinstance(field.submachine, CharMachine)
            and field.size == 256
            and not field.add_size_header
        ):
            field.deserialize = _decode_fault_chars


def open_sdk_dds(
    domain: int,
    *,
    observe_commands: bool = False,
    observe_external_targets: bool = False,
) -> SdkDds:
    """Open the SDK producer endpoints on ``domain``.

    ``observe_commands`` and ``observe_external_targets`` additionally
    subscribe to those lanes for independent acceptance observation. The
    producer itself only reads RobotState and writes ExternalTarget.
    """

    if isinstance(domain, bool) or not isinstance(domain, int):
        raise TypeError("domain must be an integer")
    if not 0 <= domain <= _MAX_DOMAIN:
        raise ValueError(f"domain must be between 0 and {_MAX_DOMAIN}, got {domain}")

    root = generated_root()
    manifest = _load_manifest(root)
    prefix, canonical, binding_version = _native_paths(manifest)
    _validate_binding_metadata(binding_version, canonical)
    _select_native_prefix(prefix)
    _reject_loaded_native_mismatch(canonical)
    wire = _load_generated_wire(root)
    _verify_loaded_binding(canonical)
    _reject_loaded_native_mismatch(canonical)
    _patch_fault_text(wire)
    endpoints = manifest["topics"]

    try:
        from cyclonedds.domain import DomainParticipant
        from cyclonedds.pub import DataWriter
        from cyclonedds.sub import DataReader
        from cyclonedds.topic import Topic
    except ImportError as error:  # pragma: no cover - depends on provisioning
        raise SdkDdsUnavailable(
            "the pinned cyclonedds Python binding is not installed; run "
            "scripts/setup_sdk_dds.sh"
        ) from error

    participant = DomainParticipant(domain)
    topics: dict[str, Any] = {}
    readers: dict[str, Any] = {}
    writers: dict[str, Any] = {}
    roles: dict[str, Mapping[str, Any]] = {}
    used = set(_READER_ROLES) | set(_WRITER_ROLES)
    if observe_commands:
        used.add("command")
    if observe_external_targets:
        used.add("external_target")
    try:
        for role, (constant, type_name) in _ENDPOINT_ROLES.items():
            if role not in used:
                continue
            endpoint = endpoints[constant]
            type_class = getattr(wire, type_name)
            topic = Topic(participant, endpoint["name"], type_class)
            topics[role] = topic
            roles[role] = endpoint
        for role in _READER_ROLES:
            readers[role] = DataReader(
                participant, topics[role], qos=_endpoint_qos(roles[role])
            )
        for role in _WRITER_ROLES:
            writers[role] = DataWriter(
                participant, topics[role], qos=_endpoint_qos(roles[role])
            )
        command_reader = None
        if observe_commands:
            command_reader = DataReader(
                participant, topics["command"], qos=_endpoint_qos(roles["command"])
            )
        external_target_reader = None
        if observe_external_targets:
            external_target_reader = DataReader(
                participant,
                topics["external_target"],
                qos=_endpoint_qos(roles["external_target"]),
            )
    except Exception:
        # Let the participant and every entity built so far be released by
        # their destructors rather than leaking a half-open transport.
        topics.clear()
        readers.clear()
        writers.clear()
        participant = None
        gc.collect()
        raise

    return SdkDds(
        domain=domain,
        types=wire,
        endpoints=roles,
        participant=participant,
        topics=topics,
        readers=readers,
        writers=writers,
        command_reader=command_reader,
        external_target_reader=external_target_reader,
    )
