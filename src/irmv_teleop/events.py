"""One sparse event stream for the operator, viewer and private run log."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time
import uuid

from .health import HealthMonitor


class EventLog:
    def __init__(self, *, directory=None, json_mode=False, shared_path=None):
        root = (
            Path(os.getenv("XDG_STATE_HOME") or Path.home() / ".local/state")
            / "irmv-teleop/events"
        )
        self.path = (
            Path(shared_path)
            if shared_path
            else (directory or root)
            / (time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex + ".jsonl")
        )
        self.shared = bool(shared_path)
        self.json_mode = json_mode
        self.start = time.monotonic_ns()
        self.display = None
        self.pending = queue.Queue(maxsize=256)
        self.dropped = 0
        self.monitor = HealthMonitor(self.emit)
        self.stop = threading.Event()
        self.writer = threading.Thread(target=self._write, daemon=True)
        self.watchdog = threading.Thread(target=self._watch, daemon=True)
        self.last_stamp = None
        self.input_lost = False
        self.untimed = False

    def __enter__(self):
        self.writer.start()
        self.watchdog.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.watchdog.join(timeout=0.2)
        self.writer.join(timeout=2)
        if self.writer.is_alive():
            print("[ERROR] Event log drain timed out.", file=sys.stderr)

    def _watch(self):
        while not self.stop.wait(0.005):
            self.monitor.poll(time.monotonic_ns())

    def emit(self, category, component, operation, level, reason, **context):
        record = dict(
            utc=datetime.now(timezone.utc).isoformat(),
            elapsed_ns=time.monotonic_ns() - self.start,
            run_id=self.path.stem,
            category=category,
            component=component,
            operation=operation,
            level=level,
            reason=" ".join(reason.splitlines()),
            **context,
        )
        try:
            self.pending.put_nowait(record)
        except queue.Full:
            self.dropped += 1

    def _write(self):
        output = None
        try:
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            flags = os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW
            if not self.shared:
                flags |= os.O_CREAT | os.O_EXCL
            output = os.fdopen(os.open(self.path, flags, 0o600), "a", buffering=1)
            if not self.shared and not self.json_mode:
                print(f"Event log: {self.path}", file=sys.stderr)
        except OSError as exc:
            print(f"[ERROR] Event log unavailable: {exc}", file=sys.stderr)
        overflow = False
        while not self.stop.is_set() or not self.pending.empty():
            if self.dropped and not overflow:
                print("[ERROR] Event queue full; dropping records.", file=sys.stderr)
                overflow = True
            try:
                record = self.pending.get(timeout=0.05)
            except queue.Empty:
                continue
            if self.dropped:
                record["dropped"] = self.dropped
            line = json.dumps(record, ensure_ascii=False)
            if output:
                try:
                    print(line, file=output)
                except OSError as exc:
                    print(f"[ERROR] Event log write failed: {exc}", file=sys.stderr)
                    output = None
            level = record["level"]
            message = f"[{level}] {record['reason']}"
            if self.display:
                try:
                    self.display(message)
                except (RuntimeError, OSError):
                    self.display = None
            if (
                not self.json_mode
                and sys.stderr.isatty()
                and level in ("WARNING", "ERROR")
            ):
                message = f"\033[{33 if level == 'WARNING' else 31}m{message}\033[0m"
            print(line if self.json_mode else message, file=sys.stderr, flush=True)
        if output:
            output.close()

    def input_sample(self, stamp, now):
        if not stamp:
            self.monitor.suspend("INPUT")
            if not self.untimed:
                self.emit(
                    "HEALTH",
                    "INPUT",
                    "xr",
                    "WARNING",
                    "PICO timestamps unavailable; input timing disabled.",
                )
                self.untimed = True
            return
        if self.last_stamp is not None and stamp < self.last_stamp:
            self.monitor.suspend("INPUT")
            self.emit(
                "HEALTH", "INPUT", "xr", "WARNING", "PICO sample clock moved backwards."
            )
        if self.last_stamp != stamp:
            self.monitor.observe("INPUT", now)
        self.last_stamp = stamp
        if self.input_lost or self.untimed:
            self.emit("STATE", "INPUT", "xr", "INFO", "PICO body updates resumed.")
            self.input_lost = self.untimed = False

    def input_unavailable(self):
        self.monitor.suspend("INPUT")
        if not self.input_lost:
            self.input_lost = True
            self.emit(
                "HEALTH", "INPUT", "xr", "WARNING", "PICO body tracking unavailable."
            )

    def producer(self, record):
        fields = dict(record)
        event = fields.pop("event")
        detail = fields.pop("detail", None)
        cause = fields.pop("reason", event)
        if event == "state_invalid":
            return  # the corresponding pause includes the specific reason
        if event == "hold_started":
            cause = event
        if event == "state_fresh":
            message = f"SDK {fields['execution_state_name']}; producer {fields['producer_id']}."
        else:
            message = {
                "streaming": "Publishing SDK targets.",
                "stand_reference": "Standing.",
                "pico_aligned": "PICO tracking started.",
                "hold_started": "Live reference unavailable; holding last target.",
                "hold_recovered": "Fresh PICO targets resumed.",
                "write_failed": "DDS ExternalTarget write failed",
                "no_state": "Waiting for SDK feedback.",
                "feedback_timeout": "SDK feedback older than 100 ms.",
                "feedback_invalid": "SDK feedback invalid",
                "reference_timeout": f"Live reference {fields.get('reference_status', 'unavailable')}.",
                "layout_mismatch": "SDK feedback layout differs from run.json.",
                "inference_failed": "Policy inference failed",
                "state_read_failed": "DDS feedback read failed",
                "reference_read_failed": "Motion reference read failed",
                "reference_gap": "Motion reference changed during inference.",
                "runtime_replaced": "SDK runtime replaced.",
            }.get(cause, event.replace("_", " "))
        if detail:
            message += f": {detail}"
        level = "INFO"
        if event == "write_failed" or (
            event == "stream_paused"
            and cause not in ("no_state", "reference_timeout", "reference_gap")
        ):
            level = "ERROR"
        if event == "hold_started":
            level = "WARNING"
        self.emit(
            "STATE" if level == "INFO" else "HEALTH",
            "CONTROL",
            event,
            level,
            message,
            cause=cause,
            **fields,
        )
