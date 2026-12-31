"""Two monotonic progress clocks. This module never makes control decisions."""

from collections import deque
from dataclasses import dataclass, field
from threading import Lock

MS = 1_000_000
SECOND = 1000 * MS


@dataclass
class _Clock:
    last: int
    late: deque = field(default_factory=lambda: deque(maxlen=5))
    warned: int | None = None
    healthy: int | None = None


class HealthMonitor:
    def __init__(self, emit):
        self.emit = emit
        self.active = {}
        self.stage = "control tick"
        self.lock = Lock()

    def start(self, stream, now_ns):
        with self.lock:
            if stream not in self.active:
                self.active[stream] = _Clock(now_ns)

    def suspend(self, stream):
        with self.lock:
            self.active.pop(stream, None)

    def observe(self, stream, now_ns):
        with self.lock:
            clock = self.active.get(stream)
            if clock is None:
                self.active[stream] = _Clock(now_ns)
                return
            self._evaluate(stream, clock, now_ns, True)

    def poll(self, now_ns):
        with self.lock:
            for name, clock in self.active.items():
                self._evaluate(name, clock, now_ns, False)

    def _evaluate(self, name, clock, now, completed):
        gap = now - clock.last
        if gap < 0:
            return
        pico = name == "INPUT"
        period = 30 if pico else 25
        stalled = gap >= 80 * MS if pico else gap > 50 * MS
        while clock.late and clock.late[0] <= now - SECOND:
            clock.late.popleft()
        if completed:
            clock.last = now
            if gap > period * MS:
                clock.late.append(now)
        source = "PICO input" if pico else "Control"
        operation = "xr" if pico else "tick"
        if stalled or len(clock.late) >= 5:
            clock.healthy = now if completed and len(clock.late) < 5 else None
            if clock.warned is not None:
                return
            clock.warned = now
            if stalled:
                message = (
                    f"No new PICO body frame for {gap / MS:.1f} ms (limit: 80 ms)."
                    if pico
                    else f"Control gap {gap / MS:.1f} ms exceeds 50 ms ({self.stage})."
                )
            else:
                message = (
                    f"{source}: 5 intervals exceeded {period} ms in the last second."
                )
            self.emit("HEALTH", name, operation, "WARNING", message, gap_ms=gap / MS)
        elif clock.warned is not None and completed:
            if clock.healthy is None:
                clock.healthy = now
            if now - clock.healthy >= 2 * SECOND:
                duration = (now - clock.warned) / SECOND
                self.emit(
                    "HEALTH",
                    name,
                    operation,
                    "INFO",
                    f"{source} recovered after {duration:.2f} s.",
                    duration_s=duration,
                )
                clock.warned = None
                clock.healthy = None
