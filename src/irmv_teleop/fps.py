"""Measure live policy cadence from consecutive inference completions."""


class InferenceFPS:
    def __init__(self, period_ns=20_000_000):
        self.period_ns = period_ns
        self.previous = None

    def record(self, now):
        if self.previous is None:
            self.start = self.previous = now
            self.frames = self.worst = self.drops = 0
            return None

        gap = now - self.previous
        self.previous = now
        self.frames += 1
        self.worst = max(self.worst, gap)
        dropped = gap >= 2 * self.period_ns
        self.drops += int(dropped)

        elapsed = now - self.start
        if elapsed >= 1_000_000_000:
            report = dict(
                event="inference_fps",
                fps=round(self.frames * 1e9 / elapsed, 1),
                max_gap_ms=round(self.worst / 1e6, 1),
                drops=self.drops,
            )
            self.start = now
            self.frames = self.worst = self.drops = 0
            return report
        if dropped and self.drops == 1:
            return dict(event="inference_drop", gap_ms=round(gap / 1e6, 1))
        return None


def format_fps(report):
    if report["event"] == "inference_drop":
        return f"Inference FPS DROP | gap {report['gap_ms']:.1f} ms"
    warning = " | FPS DROP" if report["drops"] else ""
    return (
        f"Inference FPS: {report['fps']:.1f} | max gap {report['max_gap_ms']:.1f} ms"
        f" | drops {report['drops']}{warning}"
    )
