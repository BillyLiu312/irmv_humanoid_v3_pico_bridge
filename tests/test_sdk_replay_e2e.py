"""Opt-in SDK Fake acceptance: real DDS, ONNX, capture process and IK; synthetic headset."""

from __future__ import annotations

import hashlib
import json
import os
import pty
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

import sdk_fake  # noqa: E402

KEYS = {
    "damping": b"d",
    "initialize": b"i",
    "start_external": b"g",
    "exit": b"x",
}
READY = r"behavior=Ready runtime=Tracking "
EXTERNAL = r"behavior=External runtime=Tracking "
EXTERNAL_OWNED = r"behavior=External runtime=Tracking .*external=owned"
REFUSED = r"external=refused"
DAMPING = r"behavior=Damping runtime=Damping "

pytestmark = pytest.mark.skipif(
    not (os.environ.get("IRMV_SDK_SOURCE") and os.environ.get("IRMV_SDK_BUILD")),
    reason="set IRMV_SDK_SOURCE and IRMV_SDK_BUILD to run the SDK acceptance",
)


# ---------------------------------------------------------------------------
# Small process, log and DDS helpers.
# ---------------------------------------------------------------------------


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return ""


def _tail(text: str, count: int = 1000) -> str:
    return text[-count:]


def _count(text: str, pattern: str) -> int:
    return len(re.findall(pattern, text))


def _id_hex(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).hex()
    try:
        return bytes(int(piece) & 0xFF for piece in value).hex()
    except (TypeError, ValueError):
        return ""


def _wait_text(path: Path, pattern: str, timeout_s: float) -> str:
    deadline = time.monotonic() + timeout_s
    text = ""
    while time.monotonic() < deadline:
        text = _read(path)
        if re.search(pattern, text):
            return text
        time.sleep(0.02)
    return text


def _wait_runtime_timeout(process, start_lines: int, timeout_s: float):
    """The first NEW runtime event that both times out and leaves Tracking."""

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        lines = process.text().splitlines()
        for line in lines[start_lines:]:
            if (
                'from="Tracking"' in line
                and 'to="Damping"' in line
                and 'stop="CommandTimeout"' in line
            ):
                return line, int(line.split()[1]) * 1000, lines
        time.sleep(0.02)
    lines = process.text().splitlines()
    raise AssertionError(
        "no new Tracking->Damping CommandTimeout event; tail: "
        + _tail("\n".join(lines[start_lines:]))
    )


class ManagedProcess:
    """A child in its own process group with a private output file."""

    def __init__(self, args, *, cwd, log_path, env=None):
        self.log_path = log_path
        self.log = open(log_path, "wb")
        self.process = subprocess.Popen(
            [str(arg) for arg in args],
            stdout=self.log,
            stderr=subprocess.STDOUT,
            cwd=cwd,
            env=env,
            start_new_session=True,
        )

    def text(self) -> str:
        return _read(self.log_path)

    def wait_text(self, pattern: str, timeout_s: float) -> str:
        text = _wait_text(self.log_path, pattern, timeout_s)
        if not re.search(pattern, text):
            raise AssertionError(
                f"{self.process.args[0]} did not print {pattern!r} in "
                f"{timeout_s:.1f}s; tail: {_tail(text)}"
            )
        return text

    def alive(self) -> bool:
        return self.process.poll() is None

    def stop(self, timeout_s: float = 10.0) -> None:
        if self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.process.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.process.wait(timeout=timeout_s)
        self.log.close()


class PtyApplication(ManagedProcess):
    """The real application behind a true PTY, as the operator terminal is."""

    def __init__(self, args, *, cwd, log_path, env=None):
        self.log_path = log_path
        self.log = open(log_path, "wb")
        self._master, slave = pty.openpty()
        self._buffer = bytearray()
        self._lock = threading.Lock()
        self._closed = threading.Event()
        try:
            self.process = subprocess.Popen(
                [str(arg) for arg in args],
                stdin=slave,
                stdout=slave,
                stderr=slave,
                cwd=cwd,
                env=env,
                start_new_session=True,
                close_fds=True,
            )
        finally:
            os.close(slave)
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        while not self._closed.is_set():
            try:
                chunk = os.read(self._master, 65536)
            except OSError:
                break
            if not chunk:
                break
            with self._lock:
                self._buffer.extend(chunk)
            self.log.write(chunk)
            self.log.flush()
        try:
            os.close(self._master)
        except OSError:
            pass

    def text(self) -> str:
        with self._lock:
            return self._buffer.decode("utf-8", "replace")

    def send(self, key: str) -> None:
        os.write(self._master, KEYS[key])

    def wait_text(self, pattern: str, timeout_s: float) -> str:
        deadline = time.monotonic() + timeout_s
        text = ""
        while time.monotonic() < deadline:
            text = self.text()
            if re.search(pattern, text):
                return text
            time.sleep(0.02)
        raise AssertionError(
            f"{self.process.args[0]} did not print {pattern!r} in "
            f"{timeout_s:.1f}s; tail: {_tail(text)}"
        )

    def stop(self, timeout_s: float = 10.0) -> None:
        if self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.process.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.process.wait(timeout=timeout_s)
        self._closed.set()
        self._reader.join(timeout=2)
        self.log.close()


def _wait_more(process, pattern: str, before: int, timeout_s: float) -> str:
    deadline = time.monotonic() + timeout_s
    text = process.text()
    while time.monotonic() < deadline:
        text = process.text()
        if _count(text, pattern) > before:
            return text
        time.sleep(0.02)
    return text


def _events(path: Path) -> list[dict]:
    result = []
    for line in _read(path).splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            result.append(record)
    return result


def _wait_event(path: Path, predicate, timeout_s: float) -> list[dict]:
    deadline = time.monotonic() + timeout_s
    events = []
    while time.monotonic() < deadline:
        events = _events(path)
        if any(predicate(event) for event in events):
            return events
        time.sleep(0.02)
    return events


def _trace_records(path: Path) -> list[dict]:
    result = []
    for line in _read(path).splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            result.append(record)
    return result


def _enum_int(value) -> int:
    return int(getattr(value, "value", value))


class Observer:
    """Independent DDS reader for the feed, commands and received state times."""

    def __init__(self, domain: int):
        from irmv_teleop.sdk_dds import open_sdk_dds

        self.dds = open_sdk_dds(
            domain, observe_commands=True, observe_external_targets=True
        )
        self._lock = threading.Lock()
        self._commands: list = []
        self._targets: list = []
        self._states: list[tuple[int, object]] = []
        self._error: Exception | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                commands = self.dds.take_commands()
                targets = self.dds.take_external_targets()
                states = self.dds.take_states()
                received = time.monotonic_ns()
                with self._lock:
                    self._commands.extend(commands)
                    self._targets.extend(targets)
                    self._states.extend((received, sample) for sample in states)
            except Exception as exc:
                with self._lock:
                    self._error = exc
                return
            self._stop.wait(0.005)

    def _check(self) -> None:
        if self._error is not None:
            raise AssertionError("DDS observation failed") from self._error

    def state_records(self) -> list[tuple[int, object]]:
        with self._lock:
            self._check()
            return list(self._states)

    def commands(self, *, producer_id: str | None = None) -> list:
        with self._lock:
            self._check()
            return [
                sample
                for sample in self._commands
                if producer_id is None or _id_hex(sample.producer_id) == producer_id
            ]

    def targets(
        self,
        *,
        producer_id: str | None = None,
        sent_after_ns: int | None = None,
    ) -> list:
        with self._lock:
            self._check()
            return [
                sample
                for sample in self._targets
                if (producer_id is None or _id_hex(sample.producer_id) == producer_id)
                and (
                    sent_after_ns is None
                    or int(sample.stamp_us) * 1_000 > sent_after_ns
                )
            ]

    def states(self) -> list:
        return [sample for _, sample in self.state_records()]

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
        self.dds.close()

    def stop(self) -> None:
        self.close()


def _feed_map(targets) -> dict[int, tuple[float, ...]]:
    result = {}
    for sample in targets:
        count = int(sample.joints.count)
        result[int(sample.sequence)] = tuple(
            round(float(sample.joints.q[index]), 6) for index in range(count)
        )
    return result


def _wait_feed(observer, producer_id: str, minimum: int, timeout_s: float):
    deadline = time.monotonic() + timeout_s
    targets = []
    while time.monotonic() < deadline:
        targets = observer.targets(producer_id=producer_id)
        if len({int(sample.sequence) for sample in targets}) >= minimum:
            return targets
        time.sleep(0.02)
    return targets


def _external_targets(trace: Path, producer_id: str) -> list[dict]:
    result = []
    for record in _trace_records(trace):
        target = record.get("target")
        if not record.get("target_present") or not isinstance(target, dict):
            continue
        if target.get("producer_id") != producer_id:
            continue
        result.append(record)
    return result


def _assert_adopted(
    trace: Path,
    producer_id: str,
    observer,
    minimum: int,
    timeout_s: float = 10.0,
):
    """Trace is authoritative for adoption; the live observer supplies lineage.

    The observer is polled again on every pass: a snapshot taken immediately
    after the operator key can precede the samples the runtime is already
    adopting, which would make a correct run look lossy.
    """

    deadline = time.monotonic() + timeout_s
    adopted = []
    feed = {}
    matching = []
    while time.monotonic() < deadline:
        adopted = _external_targets(trace, producer_id)
        feed = _feed_map(observer.targets(producer_id=producer_id))
        by_sequence = {}
        for record in adopted:
            sequence = int(record["target"].get("command_seq", 0))
            by_sequence.setdefault(sequence, record)
        matching = [sequence for sequence in sorted(by_sequence) if sequence in feed]
        if len(matching) >= minimum:
            break
        time.sleep(0.05)
    assert len(matching) >= minimum, (
        f"the runtime adopted only {len(matching)} distinct feed sequences "
        f"whose source samples the observer retained"
    )
    for sequence in matching:
        values = by_sequence[sequence].get("target_q")
        assert isinstance(values, list) and len(values) == 25
        expected = feed[sequence]
        assert len(expected) == 25
        assert all(
            abs(float(value) - reference) < 1e-5
            for value, reference in zip(values, expected)
        ), f"adopted target {sequence} differs from the feed sample"
    return adopted, matching, feed


# ---------------------------------------------------------------------------
# Shared deployment: fixture, runtime, application and self-explanatory controls.
# ---------------------------------------------------------------------------


class Deployment:
    def __init__(self, tmp_path: Path, sdk, domain: int):
        source, build, binaries = sdk
        self.source, self.build, self.binaries = source, build, binaries
        self.fixture = sdk_fake.write_fixture(
            tmp_path / "fixture", sdk_source=source, domain=domain
        )
        self.work = self.fixture.directory
        self.domain = domain
        from irmv_teleop.sdk_dds import generated_root

        endpoints = generated_root() / "sdk_endpoints.json"
        assert endpoints.is_file(), (
            f"generated SDK endpoint provenance is missing: {endpoints}; "
            "run scripts/setup_sdk_dds.sh"
        )
        shutil.copyfile(endpoints, self.work / "sdk_endpoints.json")
        provenance = endpoints.with_name("sdk_dds_provenance.json")
        assert provenance.is_file(), f"missing DDS build provenance: {provenance}"
        shutil.copyfile(provenance, self.work / provenance.name)
        (self.work / "sdk_provenance.json").write_text(
            json.dumps(
                {
                    "sdk_source": str(source),
                    "sdk_build": str(build),
                    "generated_endpoints": str(endpoints),
                    "generated_endpoints_sha256": hashlib.sha256(
                        endpoints.read_bytes()
                    ).hexdigest(),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        self.dds_uri = self.work / "cyclonedds.xml"
        self.dds_uri.write_text(
            '<CycloneDDS><Domain id="any"><General><Interfaces>'
            '<NetworkInterface name="lo"/></Interfaces></General></Domain></CycloneDDS>\n',
            encoding="utf-8",
        )
        self.child_env = dict(os.environ)
        self.child_env.pop("CYCLONEDDS_URI", None)
        self.python_env = dict(self.child_env)
        self.python_env["CYCLONEDDS_URI"] = f"file://{self.dds_uri}"
        # Child producer/publisher processes run from the fixture directory;
        # name this checkout's source absolutely instead of relying on the
        # parent's relative PYTHONPATH or on an installed copy.
        pythonpath = os.pathsep.join([str(self.work), str(ROOT / "src")])
        self.python_env["XDG_CONFIG_HOME"] = str(self.work)
        self.python_env["XDG_STATE_HOME"] = str(self.work)
        self.python_env.pop("IRMV_DDS_LAUNCHER", None)
        inherited = self.python_env.get("PYTHONPATH")
        if inherited:
            pythonpath = pythonpath + os.pathsep + inherited
        self.python_env["PYTHONPATH"] = pythonpath
        self.previous_cyclone = os.environ.get("CYCLONEDDS_URI")
        self.runtime = None
        self.app = None
        self.producer = None
        self.observer = None

    def __enter__(self):
        self.runtime = ManagedProcess(
            [
                self.binaries["robot_runtime"],
                "--config",
                self.fixture.config,
                "--domain",
                self.domain,
                "--fake-scenario",
                self.fixture.scenario,
                "--output-trace",
                self.work / "trace.jsonl",
            ],
            cwd=self.work,
            log_path=self.work / "runtime.log",
            env=self.child_env,
        )
        self.runtime.wait_text(r'state="ZeroTorque"', 20)
        return self

    def __exit__(self, *_):
        for process in (
            self.observer,
            self.producer,
            self.app,
            self.runtime,
        ):
            if process is not None:
                process.stop()
        if self.previous_cyclone is None:
            os.environ.pop("CYCLONEDDS_URI", None)
        else:
            os.environ["CYCLONEDDS_URI"] = self.previous_cyclone

    def start_app(self) -> PtyApplication:
        self.app = PtyApplication(
            [
                self.binaries["application"],
                "--config",
                self.fixture.config,
                "--domain",
                self.domain,
                "--locomotion-source",
                "none",
            ],
            cwd=self.work,
            log_path=self.work / "application.log",
            env=self.child_env,
        )
        self.app.wait_text(r"behavior=Standby runtime=ZeroTorque ", 20)
        self.app.wait_text(r"external_feed=ready", 20)
        return self.app

    def drive_to_ready(self) -> None:
        self.app.send("damping")
        self.app.wait_text(DAMPING, 15)
        self.app.send("initialize")
        self.app.wait_text(READY, 25)

    def start_observer(self) -> Observer:
        os.environ["CYCLONEDDS_URI"] = f"file://{self.dds_uri}"
        self.observer = Observer(self.domain)
        return self.observer

    def start_producer(self, policy) -> ManagedProcess:
        self.producer = ManagedProcess(
            [
                sys.executable,
                "-m",
                "irmv_teleop.cli",
                "producer",
                "--config",
                self.fixture.config,
                "--policy",
                policy,
                "--log-format",
                "json",
            ],
            cwd=self.work,
            log_path=self.work / "producer.log",
            env=self.python_env,
        )
        return self.producer


@pytest.fixture(scope="module")
def sdk():
    source, build = sdk_fake.sdk_environment()
    return source, build, sdk_fake.sdk_binaries(build)


@pytest.fixture()
def domain() -> int:
    return int(os.environ.get("IRMV_SDK_E2E_DOMAIN", 200 + os.getpid() % 20))


# ---------------------------------------------------------------------------
# Fixture acceptance.
# ---------------------------------------------------------------------------


def test_fixture_reaches_ready_with_true_sdk(tmp_path, sdk, domain):
    with Deployment(tmp_path, sdk, domain) as dep:
        fixture = dep.fixture
        model = json.loads(fixture.model.read_text(encoding="utf-8"))
        config = json.loads(fixture.config.read_text(encoding="utf-8"))
        assert [joint["name"] for joint in model["joints"]] == list(
            fixture.layout_names
        )
        assert fixture.layout_names == tuple(reversed(fixture.policy_names))
        assert len(model["joints"]) == 25
        assert config["runtime"]["safety"]["timeouts"]["command_us"] == 100_000
        assert config["application"]["policy"]["model_path"] is None

        dep.start_app()
        dep.drive_to_ready()
        text = dep.app.text()
        assert "behavior=Fault" not in text
        assert "cause=LocalPolicyFailed" not in text

        trace = dep.work / "trace.jsonl"
        deadline = time.monotonic() + 5
        adopted = []
        while time.monotonic() < deadline:
            adopted = [
                record
                for record in _trace_records(trace)
                if record.get("target_present") and record.get("joint_count") == 25
            ]
            if adopted:
                break
            time.sleep(0.05)
        assert adopted, "the runtime never adopted a 25-joint target"
        assert any(record.get("state") == "Tracking" for record in adopted)

        dep.app.send("exit")
        dep.app.wait_text(r"application: exit stop=confirmed", 25)
        assert dep.app.process.wait(timeout=10) == 0


# ---------------------------------------------------------------------------
# Full acceptance.
# ---------------------------------------------------------------------------


def test_external_feed_loss_and_recovery_end_to_end(tmp_path, sdk, domain, policy_path):
    with Deployment(tmp_path, sdk, domain) as dep:
        dep.start_app()
        dep.drive_to_ready()
        observer = dep.start_observer()
        producer = dep.start_producer(policy_path)
        trace = dep.work / "trace.jsonl"
        producer.wait_text('"operation": "streaming"', 25)
        event = next(
            r for r in _events(producer.log_path) if r.get("operation") == "streaming"
        )
        pid = event["producer_process_id"]
        feed = _wait_feed(observer, pid, 5, 5)
        assert len(feed) >= 5
        assert not observer.commands(producer_id=pid)
        assert not _external_targets(trace, pid)
        dep.app.send("start_external")
        dep.app.wait_text(EXTERNAL_OWNED, 8)
        _assert_adopted(trace, pid, observer, 5)
        (dep.work / "x").touch()
        producer.wait_text('"operation": "pico_aligned"', 8)
        (dep.work / "x").unlink()
        before = len(dep.runtime.text().splitlines())
        (dep.work / "loss").touch()
        producer.wait_text('"operation": "hold_started"', 3)
        _wait_runtime_timeout(dep.runtime, before, 5)
        assert producer.alive()
        floor = max(_feed_map(observer.targets(producer_id=pid)))
        before_owned = _count(dep.app.text(), EXTERNAL_OWNED)
        (dep.work / "loss").unlink()
        producer.wait_text('"resumed": true', 6)
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            latest = max(_feed_map(observer.targets(producer_id=pid)))
            if latest >= floor + 5:
                break
            time.sleep(0.02)
        assert latest >= floor + 5
        assert _count(dep.app.text(), EXTERNAL_OWNED) == before_owned
        assert all(
            r["target"]["command_seq"] <= floor for r in _external_targets(trace, pid)
        )
        before_ready = _count(dep.app.text(), READY)
        dep.app.send("damping")
        dep.app.send("initialize")
        assert _count(_wait_more(dep.app, READY, before_ready, 8), READY) > before_ready
        dep.app.send("start_external")
        assert (
            _count(_wait_more(dep.app, EXTERNAL_OWNED, before_owned, 8), EXTERNAL_OWNED)
            > before_owned
        )
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            _, matching, _ = _assert_adopted(trace, pid, observer, 5)
            if max(matching) > floor:
                break
            time.sleep(0.05)
        assert max(matching) > floor
        (dep.work / "die").touch()
        assert producer.process.wait(timeout=6) == 1
        assert "PICO publisher exited" in producer.text()
