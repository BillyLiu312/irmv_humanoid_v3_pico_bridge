"""Opt-in process acceptance for the frozen policy as an external producer.

``test_fixture_reaches_ready_with_true_sdk`` proves the generated 25-joint Fake
deployment is accepted by the real SDK ``robot_runtime`` and ``application``:
the operator drives it through Damping and Initializing to Ready and the
runtime's trace shows adopted 25-joint targets.

``test_external_feed_loss_and_recovery_end_to_end`` runs the real runtime,
application, ZMQ replay publisher and ``irmv-teleop sdk-producer`` over real
DDS. The producer starts before the reference and streams unarmed
``ExternalTarget`` samples only after both inputs are fresh. The operator's
``g`` selection enters External, the runtime trace shows the raw feed sequences
adopted, a reference-only loss stops new samples and lets the runtime fall back
with ``CommandTimeout``, and recovery resumes the feed without an automatic
takeover; only a second explicit ``g`` enters External again.

Both are skipped unless ``IRMV_SDK_SOURCE`` and ``IRMV_SDK_BUILD`` are set.
Every run uses a private directory, a loopback DDS domain and ephemeral ZMQ
ports; no SDK source or shipped configuration is modified.
"""

from __future__ import annotations

import hashlib
import json
import os
import pty
import re
import shutil
import signal
import socket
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


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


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
        matching = [
            sequence for sequence in sorted(by_sequence) if sequence in feed
        ]
        if len(matching) >= minimum:
            break
        time.sleep(0.05)
    assert len(matching) >= minimum, (
        f"the runtime adopted only {len(matching)} distinct feed sequences "
        f"whose source samples the observer retained"
    )
    for sequence in matching:
        values = by_sequence[sequence].get("target_q")
        if not isinstance(values, list) or len(values) != 25:
            continue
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
        pythonpath = str(ROOT / "src")
        inherited = self.python_env.get("PYTHONPATH")
        if inherited:
            pythonpath = pythonpath + os.pathsep + inherited
        self.python_env["PYTHONPATH"] = pythonpath
        self.previous_cyclone = os.environ.get("CYCLONEDDS_URI")
        self.reference_port = _free_port()
        self.controller_port = _free_port()
        self.reference_connect = f"tcp://127.0.0.1:{self.reference_port}"
        self.runtime = None
        self.app = None
        self.publisher = None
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
            self.publisher,
            self.runtime,
        ):
            if process is not None:
                process.stop()
        if self.previous_cyclone is None:
            os.environ.pop("CYCLONEDDS_URI", None)
        else:
            os.environ["CYCLONEDDS_URI"] = self.previous_cyclone

    def start_replay(self, suffix: str) -> ManagedProcess:
        self.publisher = ManagedProcess(
            [
                sys.executable,
                "-m",
                "irmv_teleop.cli",
                "publish",
                "--source",
                "replay",
                "--motion",
                self.fixture.reference_motion,
                "--bind",
                f"tcp://127.0.0.1:{self.reference_port}",
                "--controller-bind",
                f"tcp://127.0.0.1:{self.controller_port}",
                "--hz",
                "50",
                "--seconds",
                "0",
                "--output",
                self.work / f"publish_{suffix}.json",
            ],
            cwd=ROOT,
            log_path=self.work / f"publisher_{suffix}.log",
            env=self.python_env,
        )
        self.publisher.wait_text(r"Publishing IRMV replay at 50 Hz", 30)
        return self.publisher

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

    def start_producer(self) -> ManagedProcess:
        self.producer = ManagedProcess(
            [
                sys.executable,
                "-m",
                "irmv_teleop.cli",
                "sdk-producer",
                "--connect",
                self.reference_connect,
                "--domain",
                self.domain,
                "--layout",
                self.fixture.layout,
                "--seconds",
                "0",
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
        assert json.loads(fixture.layout.read_text(encoding="utf-8")) == list(
            fixture.layout_names
        )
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


def test_external_feed_loss_and_recovery_end_to_end(tmp_path, sdk, domain):
    with Deployment(tmp_path, sdk, domain) as dep:
        fixture = dep.fixture
        trace = dep.work / "trace.jsonl"
        summary = {"fixture": str(dep.work), "domain": domain}
        try:
            # The SDK starts first. The producer then starts without a
            # reference: it must not pretend to be ready.
            dep.start_app()
            dep.drive_to_ready()
            observer = dep.start_observer()
            producer = dep.start_producer()
            time.sleep(0.5)
            assert observer.targets() == [], (
                "the producer published before the reference was alive"
            )

            # A selection attempt with no eligible source is refused and leaves
            # the Ready output untouched.
            dep.app.send("start_external")
            refused = dep.app.wait_text(REFUSED, 10)
            assert not re.search(EXTERNAL, refused), _tail(refused)
            assert re.search(READY, dep.app.text())

            # The reference arrives; the producer starts its unarmed feed.
            dep.start_replay("one")
            events = _wait_event(
                dep.work / "producer.log",
                lambda event: event.get("event") == "streaming",
                20.0,
            )
            streaming = next(
                event for event in events if event.get("event") == "streaming"
            )
            producer_id = streaming["producer_process_id"]
            summary["producer_id"] = producer_id
            targets = _wait_feed(observer, producer_id, minimum=2, timeout_s=20.0)
            assert len({int(sample.sequence) for sample in targets}) >= 2, (
                "the producer did not publish the feed: "
                + _tail(producer.text())
            )
            feed = _feed_map(observer.targets(producer_id=producer_id))
            assert feed
            first_feed = sorted(feed)
            assert min(first_feed) > 0
            summary["first_sequences"] = first_feed[:5]
            # The feed is unarmed: no producer frame reached the execution lane.
            assert observer.commands(producer_id=producer_id) == []

            # Explicit selection. Applied only after the runtime's own check.
            before_external = _count(dep.app.text(), EXTERNAL)
            adopted_before = len(_external_targets(trace, producer_id))
            # Let the application's catalog consume the just-observed samples,
            # then select the earliest still-fresh target. The fixture's first
            # frame bound is the policy's first command, not a long-held frame.
            time.sleep(0.05)
            dep.app.send("start_external")
            dep.app.wait_text(EXTERNAL_OWNED, 20)
            assert _count(dep.app.text(), EXTERNAL) > before_external
            adopted, matching, _feed_after_press = _assert_adopted(
                trace, producer_id, observer, minimum=5
            )
            summary["first_adopted_sequences"] = matching[:8]
            assert len(adopted) > adopted_before

            # Reference-only loss: the publisher dies, every other process
            # stays alive, the feed stops and the runtime times out.
            runtime_lines = len(dep.runtime.text().splitlines())
            pause_count = sum(
                1
                for event in _events(dep.work / "producer.log")
                if event.get("event") == "stream_paused"
                and event.get("reason") == "reference_timeout"
            )
            dep.publisher.stop()
            events = []
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                events = _events(dep.work / "producer.log")
                pauses = [
                    event
                    for event in events
                    if event.get("event") == "stream_paused"
                    and event.get("reason") == "reference_timeout"
                ]
                if len(pauses) > pause_count:
                    break
                time.sleep(0.02)
            pauses = [
                event
                for event in events
                if event.get("event") == "stream_paused"
                and event.get("reason") == "reference_timeout"
            ]
            assert len(pauses) > pause_count, _tail(producer.text())
            pause = pauses[pause_count]
            summary["pause_reason"] = pause.get("reason")
            assert producer.alive() and dep.app.alive() and dep.runtime.alive()

            stop_line, stop_ns, _ = _wait_runtime_timeout(
                dep.runtime, runtime_lines, 8
            )
            summary["stop_line"] = stop_line

            # Nothing was published after the loss event, even if a frame sent
            # just before it arrived later.
            late = observer.targets(
                producer_id=producer_id,
                sent_after_ns=int(pause["monotonic_ns"]),
            )
            assert late == [], (
                "producer feed continued after reference loss: "
                f"{[int(sample.sequence) for sample in late[-5:]]}"
            )
            observed = []
            deadline = time.monotonic() + 4
            while time.monotonic() < deadline:
                observed = [
                    event
                    for event in _events(dep.work / "producer.log")
                    if event.get("event") == "state_fresh"
                    and event.get("monotonic_ns", 0) > pause.get("monotonic_ns", 0)
                ]
                if len(observed) >= 2:
                    break
                time.sleep(0.02)
            state_sequences = [int(event.get("state_seq", 0)) for event in observed]
            assert len(state_sequences) >= 2
            assert state_sequences[-1] > state_sequences[0]
            summary["post_loss_state_sequences"] = state_sequences[-3:]

            # Recovery resumes the same process-lifetime sequence; nothing may
            # take over automatically.
            dep.start_replay("two")
            recover = []
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                recover = [
                    event
                    for event in _events(dep.work / "producer.log")
                    if event.get("event") == "streaming"
                    and event.get("resumed")
                    and int(event.get("monotonic_ns", 0)) > pause["monotonic_ns"]
                ]
                if recover:
                    break
                time.sleep(0.02)
            assert recover, "the producer did not resume after reference recovery"
            resumed_at = int(recover[-1]["monotonic_ns"])
            resumed = observer.targets(
                producer_id=producer_id, sent_after_ns=resumed_at
            )
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and len(resumed) < 5:
                resumed = observer.targets(
                    producer_id=producer_id, sent_after_ns=resumed_at
                )
                time.sleep(0.02)
            assert len(resumed) >= 5
            resumed_sequences = [int(sample.sequence) for sample in resumed]
            assert min(resumed_sequences) > max(feed)
            summary["resumed_sequences"] = resumed_sequences[:5]
            external_count = _count(dep.app.text(), EXTERNAL)
            time.sleep(1.0)
            assert _count(dep.app.text(), EXTERNAL) == external_count, (
                "the application re-entered External without an operator key"
            )
            assert dep.app.alive() and producer.alive() and dep.runtime.alive()

            # Manual re-selection after the new feed exists. Status text is a
            # whole-buffer history, so every wait below is for a NEW line; a
            # leftover from drive_to_ready or the first g cannot satisfy it.
            # The extra Damping wait is deliberately omitted: the app may
            # already be Damping after the runtime's CommandTimeout and need
            # not reprint it. Sending d then i from any post-timeout state
            # still has to produce a fresh Ready line.
            dep.app.send("damping")
            ready_count = _count(dep.app.text(), READY)
            dep.app.send("initialize")
            text = _wait_more(dep.app, READY, ready_count, 25)
            assert _count(text, READY) > ready_count, (
                "the application never returned to a NEW Ready line: "
                + _tail(text)
            )
            # The feed exists now; the second key must select a sample that is
            # at least as new as the newest one visible at the press, not
            # merely continue evidence from the first session.
            floor_targets = observer.targets(producer_id=producer_id)
            assert floor_targets, "no feed sample was retained before re-selection"
            feed_floor = max(int(sample.sequence) for sample in floor_targets)
            owned_count = _count(dep.app.text(), EXTERNAL_OWNED)
            dep.app.send("start_external")
            text = _wait_more(dep.app, EXTERNAL_OWNED, owned_count, 20)
            assert _count(text, EXTERNAL_OWNED) > owned_count, (
                "the second g was never applied: " + _tail(text)
            )
            # The trace/observer still retain pre-loss adoption, so the first
            # pass of _assert_adopted can satisfy >=5 from the first session.
            # Poll until the new handover is actually visible; the deadline is
            # bounded and the assertion below is unchanged.
            deadline = time.monotonic() + 10
            adopted_after = []
            matching_after = []
            feed_now = {}
            while True:
                adopted_after, matching_after, feed_now = _assert_adopted(
                    trace, producer_id, observer, minimum=5
                )
                if any(sequence >= feed_floor for sequence in matching_after):
                    break
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.05)
            assert any(sequence >= feed_floor for sequence in matching_after), (
                "post-handover adoption predates the feed visible at the "
                f"second key (floor {feed_floor}): {matching_after}"
            )
            old_sequences = set(matching)
            new_sequences = [
                sequence
                for sequence in matching_after
                if sequence not in old_sequences and sequence >= feed_floor
            ]
            assert new_sequences, (
                "the second selection did not adopt a new feed sequence"
            )
            summary["second_adopted_sequences"] = new_sequences[:8]

            dep.app.send("exit")
            dep.app.wait_text(r"application: exit stop=confirmed", 25)
            assert dep.app.process.wait(timeout=10) == 0
            (dep.work / "summary.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )
        except Exception as exc:
            (dep.work / "summary.json").write_text(
                json.dumps({**summary, "error": str(exc)}, indent=2) + "\n",
                encoding="utf-8",
            )
            raise
