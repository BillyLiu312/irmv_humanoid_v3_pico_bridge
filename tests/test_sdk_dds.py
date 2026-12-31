"""Opt-in transport acceptance for the Python SDK DDS adapter.

This is a process test against the real SDK ``robot_runtime`` over real
CycloneDDS: the runtime publishes RobotState protocol v4, the Python adapter
reads it, and the unarmed ``ExternalTarget`` feed it writes is observed on the
same wire by an independent reader. It does not select or adopt a source; that
belongs to the SDK application phase acceptance, which runs after the SDK side
of the external mode exists.

Run it only with an explicit SDK source and build::

    IRMV_SDK_SOURCE=/path/to/irmv_humanoid_sdk \\
    IRMV_SDK_BUILD=/path/to/irmv_humanoid_sdk/build/sim \\
    uv run --frozen python -m pytest -q tests/test_sdk_dds.py

The generated types and the pinned binding come from
``scripts/setup_sdk_dds.sh``. Without ``IRMV_SDK_SOURCE`` and
``IRMV_SDK_BUILD`` this file skips and the rest of the bridge is unaffected.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path

import pytest

OPT_IN = bool(os.environ.get("IRMV_SDK_SOURCE") and os.environ.get("IRMV_SDK_BUILD"))
ROOT = Path(__file__).resolve().parents[1]
GENERATED = ROOT / "build" / "sdk_dds" / "python"

TARGET_PERIOD_US = 20_000
EXPECTED_ENDPOINTS = {
    "state": ("irmv/v1/robot_state", "best_effort", 1),
    "external_target": ("irmv/v1/external_target", "best_effort", 1),
    "command": ("irmv/v1/joint_command", "best_effort", 1),
}


def _monotonic_us() -> int:
    return time.monotonic_ns() // 1_000


def _text64(text: str):
    raw = text.encode("ascii")
    if len(raw) > 64:
        raise ValueError(f"text does not fit Text64: {text!r}")
    return _wire().Text64(
        count=len(raw), bytes=raw.decode("ascii") + "\x00" * (64 - len(raw))
    )


def _decode_text(value) -> str:
    return "".join(value.bytes[: value.count])


def _id_bytes(value) -> bytes:
    return bytes(int(item) for item in value)


def _joints(q_values):
    wire = _wire()
    q = [0.0] * 64
    dq = [0.0] * 64
    tau_ff = [0.0] * 64
    kp = [0.0] * 64
    kd = [0.0] * 64
    for index, value in enumerate(q_values):
        q[index] = float(value)
        kp[index] = 10.0
        kd[index] = 1.0
    return wire.JointVector(
        count=len(q_values), q=q, dq=dq, tau_ff=tau_ff, kp=kp, kd=kd
    )


_WIRE = None


def _wire():
    if _WIRE is None:
        raise AssertionError("the generated wire types are not loaded yet")
    return _WIRE


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return ""


def _wait_text(path: Path, pattern: str, timeout_s: float) -> str:
    deadline = time.monotonic() + timeout_s
    text = ""
    while time.monotonic() < deadline:
        text = _read(path)
        if re.search(pattern, text):
            return text
        time.sleep(0.05)
    return text


def _tail(path: Path, limit: int = 1200) -> str:
    return _read(path)[-limit:]


class _Process:
    def __init__(self, command: list[str], log: Path, work: Path, env: dict):
        self.log = log
        self._out = log.open("w", encoding="utf-8")
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=self._out,
            stderr=subprocess.STDOUT,
            cwd=work,
            env=env,
        )

    def stop(self, timeout: float = 10) -> None:
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGTERM)
            try:
                self.process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=timeout)
        self._out.close()


def _latest_state(sdk, latest=None, timeout_s: float = 5.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        for state in sdk.take_states():
            if latest is None or state.state_seq >= latest.state_seq:
                latest = state
        if latest is not None:
            return latest
        time.sleep(0.02)
    raise AssertionError(f"no RobotState arrived within {timeout_s:.1f} s")


def _check_fault_text(wire, state):
    # Exercise both nested CDR decoders, including the last fixed-capacity
    # slot. The decoded character lists must remain independent and writable.
    state.faults.count = 1
    first = state.faults.details[0].message
    first.count = 5
    first.bytes[:5] = list("fault")
    state.faults.details[-1].message.bytes[-1] = "!"
    for v2 in (False, True):
        payload = state.serialize(use_version_2=v2)
        decoded = wire.RobotState.deserialize(payload)
        assert decoded == state
        assert decoded.serialize(use_version_2=v2) == payload
        decoded.faults.details[1].message.bytes[0] = "x"
        assert decoded.faults.details[2].message.bytes[0] == "\x00"

        text = first.serialize(use_version_2=v2)
        with pytest.raises(struct.error):
            wire.Text256.deserialize(text[:-1])
        with pytest.raises(ValueError):
            wire.Text256.deserialize(text[:-1] + b"\xff")


def _run(tmp_path: Path, monkeypatch, source: Path, build: Path):
    runtime_binary = build / "robot_runtime"
    assert runtime_binary.is_file(), f"{runtime_binary} is missing"

    deployment = tmp_path / "deployment"
    shutil.copytree(source / "config/fake", deployment)
    run_config = deployment / "run.json"
    fake_scenario = source / "tests/support/fake_static.json"
    assert fake_scenario.is_file(), f"{fake_scenario} is missing"

    model = json.loads((deployment / "model.json").read_text(encoding="utf-8"))
    names = [joint["name"] for joint in model["joints"]]
    layout_id = hashlib.sha256(
        json.dumps(names, separators=(",", ":")).encode("ascii")
    ).hexdigest()
    assert len(names) == 2

    domain = int(os.environ.get("IRMV_TEST_DDS_DOMAIN", secrets.randbelow(101) + 120))
    assert 0 <= domain <= 230

    dds_uri = tmp_path / "cyclonedds.xml"
    dds_uri.write_text(
        '<CycloneDDS><Domain id="any"><General><Interfaces>'
        '<NetworkInterface name="lo"/></Interfaces></General></Domain></CycloneDDS>\n',
        encoding="utf-8",
    )
    child_env = dict(os.environ)
    child_env.pop("CYCLONEDDS_URI", None)

    runtime_log = tmp_path / "runtime.log"
    trace = tmp_path / "trace.jsonl"
    runtime_process = _Process(
        [
            str(runtime_binary),
            "--config",
            str(run_config),
            "--domain",
            str(domain),
            "--fake-scenario",
            str(fake_scenario),
            "--output-trace",
            str(trace),
        ],
        runtime_log,
        tmp_path,
        child_env,
    )
    sdk = None
    try:
        text = _wait_text(runtime_log, r'state="ZeroTorque"', 25)
        assert 'state="ZeroTorque"' in text, (
            "the runtime never reached ZeroTorque: " + _tail(runtime_log)
        )

        monkeypatch.setenv("CYCLONEDDS_URI", f"file://{dds_uri}")
        from irmv_teleop.sdk_dds import open_sdk_dds

        sdk = open_sdk_dds(domain, observe_commands=True, observe_external_targets=True)
        global _WIRE
        _WIRE = sdk.types
        wire = sdk.types
        assert wire.ExternalTarget.__idl_typename__ == (
            "irmv.protocol.wire.ExternalTarget"
        )
        assert [
            field.name
            for field in __import__("dataclasses").fields(wire.ExternalTarget)
        ] == [
            "protocol_version",
            "runtime_id",
            "producer_id",
            "sequence",
            "source_state_seq",
            "stamp_us",
            "layout_id",
            "joints",
        ]
        assert [
            field.name for field in __import__("dataclasses").fields(wire.RobotState)
        ] == [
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
        ]
        for role, (name, reliability, depth) in EXPECTED_ENDPOINTS.items():
            endpoint = sdk.endpoints[role]
            assert endpoint["name"] == name
            assert endpoint["history_depth"] == depth
            if reliability is not None:
                assert endpoint["reliability"] == reliability

        baseline = _latest_state(sdk)
        assert baseline.protocol_version == 4
        assert baseline.state_seq > 0
        assert len(baseline.feedback.joints) == 64
        assert baseline.feedback.count == 2
        assert baseline.feedback.joints[0].valid
        assert _decode_text(baseline.layout_id) == layout_id
        assert len(_id_bytes(baseline.runtime_id)) == 16
        _check_fault_text(wire, baseline)

        producer_id = secrets.token_bytes(16)
        while producer_id == b"\x00" * 16:
            producer_id = secrets.token_bytes(16)
        q_values = [round(0.001 * (index + 1), 12) for index in range(20)]
        published = []
        for index, q0 in enumerate(q_values):
            state = _latest_state(sdk, baseline)
            sample = wire.ExternalTarget(
                protocol_version=1,
                runtime_id=list(_id_bytes(state.runtime_id)),
                producer_id=list(producer_id),
                sequence=index + 1,
                source_state_seq=state.state_seq,
                stamp_us=_monotonic_us(),
                layout_id=_text64(layout_id),
                joints=_joints([q0, -q0]),
            )
            sdk.write_external_target(sample)
            published.append(sample)
            time.sleep(0.005)

        observed = []
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            observed.extend(sdk.take_external_targets())
            if len(observed) >= len(published):
                break
            time.sleep(0.01)
        assert observed, "the independent feed observer saw no ExternalTarget"
        by_sequence = {int(sample.sequence): sample for sample in observed}
        assert set(by_sequence) & set(range(1, len(published) + 1))
        latest = observed[-1]
        assert latest.protocol_version == 1
        assert _id_bytes(latest.producer_id) == producer_id
        assert _id_bytes(latest.runtime_id) == _id_bytes(baseline.runtime_id)
        assert _decode_text(latest.layout_id) == layout_id
        assert latest.joints.count == 2
        assert len(latest.joints.q) == 64
        assert latest.source_state_seq >= baseline.state_seq
        observed_q = None
        for sequence in sorted(by_sequence):
            sample = by_sequence[sequence]
            observed_q = round(sample.joints.q[0], 12)
        assert observed_q in q_values, (observed_q, q_values[:3])

        # The feed producer never wrote the legacy execution command lane.
        assert all(
            _id_bytes(sample.producer_id) != producer_id
            for sample in sdk.take_commands()
        )
        assert runtime_process.process.poll() is None
    finally:
        if sdk is not None:
            sdk.close()
        runtime_process.stop(timeout=15)


def _generated_manifest():
    path = GENERATED / "sdk_endpoints.json"
    if not path.is_file():
        pytest.skip("generated SDK DDS types are not provisioned")
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document.get("native"), dict):
        pytest.skip("generated manifest predates native prefix recording; rerun setup")
    if "kExternalTargetTopic" not in document.get("topics", {}):
        pytest.skip("generated manifest predates the external target feed; rerun setup")
    try:
        import importlib.metadata

        importlib.metadata.version("cyclonedds")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("the pinned cyclonedds binding is not provisioned")
    return path, document


def test_open_sdk_dds_rejects_missing_generated_tree(tmp_path, monkeypatch):
    from irmv_teleop.sdk_dds import SdkDdsUnavailable, open_sdk_dds

    missing = tmp_path / "absent"
    monkeypatch.setenv("IRMV_SDK_DDS_GENERATED", str(missing))
    with pytest.raises(SdkDdsUnavailable, match="missing"):
        open_sdk_dds(1)


def test_open_sdk_dds_rejects_inherited_mismatched_home(tmp_path, monkeypatch):
    _, document = _generated_manifest()
    native = document["native"]
    expected_prefix = Path(native["prefix"]).resolve()
    monkeypatch.setenv("IRMV_SDK_DDS_GENERATED", str(GENERATED))
    monkeypatch.setenv("CYCLONEDDS_HOME", str(tmp_path / "not-the-sdk-prefix"))
    from irmv_teleop.sdk_dds import SdkDdsUnavailable, open_sdk_dds

    with pytest.raises(SdkDdsUnavailable, match="CYCLONEDDS_HOME"):
        open_sdk_dds(1)
    assert "cyclonedds" not in sys.modules
    assert "irmv.protocol.wire" not in sys.modules
    assert Path(native["prefix"]).resolve() == expected_prefix


def test_open_sdk_dds_rejects_preloaded_mismatched_native(tmp_path):
    _, document = _generated_manifest()
    canonical = Path(document["native"]["library"]).resolve()
    fake = tmp_path / "libddsc.so.11"
    shutil.copy2(canonical, fake)
    script = (
        "import sys\n"
        "import ctypes\n"
        f"ctypes.CDLL({str(fake)!r}, mode=ctypes.RTLD_GLOBAL)\n"
        "from irmv_teleop.sdk_dds import SdkDdsUnavailable, open_sdk_dds\n"
        "try:\n"
        "    open_sdk_dds(1)\n"
        "except SdkDdsUnavailable as error:\n"
        "    print(error)\n"
        "else:\n"
        "    raise SystemExit(2)\n"
        "assert 'cyclonedds' not in sys.modules\n"
        "assert 'irmv.protocol.wire' not in sys.modules\n"
        "raise SystemExit(0)\n"
    )
    environment = dict(os.environ)
    environment["IRMV_SDK_DDS_GENERATED"] = str(GENERATED)
    environment.pop("CYCLONEDDS_HOME", None)
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "already loaded" in result.stdout, result.stdout + result.stderr


@pytest.mark.skipif(
    not OPT_IN,
    reason="set IRMV_SDK_SOURCE and IRMV_SDK_BUILD to run the SDK DDS acceptance",
)
def test_sdk_dds_transport_acceptance(tmp_path, monkeypatch):
    source = Path(os.environ["IRMV_SDK_SOURCE"]).resolve()
    build = Path(os.environ["IRMV_SDK_BUILD"]).resolve()
    _run(tmp_path, monkeypatch, source, build)
