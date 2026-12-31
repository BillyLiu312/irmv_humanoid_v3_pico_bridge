import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys

from .events import EventLog
from .paths import sha256


def _duration(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds < 0:
        raise argparse.ArgumentTypeError("Expected nonnegative seconds")
    return seconds


def _parse(argv):
    parser = argparse.ArgumentParser(prog="irmv-teleop")
    sub = parser.add_subparsers(dest="command", required=True)
    producer = sub.add_parser("producer", help="Offer unarmed SDK targets")
    producer.add_argument("--config", type=Path, required=True, help="SDK run.json")
    sim = sub.add_parser("sim", help="Run local lockstep MuJoCo")
    display = sim.add_mutually_exclusive_group()
    display.add_argument("--no-viewer", dest="viewer", action="store_false")
    display.add_argument(
        "--show-reference",
        action="store_true",
        help="Overlay the translucent reference at the simulated pelvis position",
    )
    for driver in (producer, sim):
        driver.add_argument(
            "--policy", type=Path, required=True, help="Self-contained ONNX v1 policy"
        )
        driver.add_argument(
            "--seconds",
            type=_duration,
            default=0.0,
            help="Stop after this duration (0: unlimited)",
        )
        modes = driver.add_mutually_exclusive_group()
        modes.add_argument(
            "--stand-only",
            action="store_true",
            help="Use a standing reference instead of PICO",
        )
        if driver is sim:
            modes.add_argument(
                "--motion", type=Path, help="Replay an external NPZ instead of PICO"
            )
    calibrate = sub.add_parser(
        "calibrate", help="Replace the current operator calibration"
    )
    calibrate.add_argument("--height", type=float, metavar="METERS")
    for command in (producer, sim, calibrate):
        command.add_argument("--log-format", choices=["human", "json"], default="human")
    return parser.parse_args(argv)


def _isolated(launcher, argv, args, events, output):
    from .deployment import load_deployment
    from .publish import capture_process
    from .robot import Robot

    robot = Robot(args.policy)
    load_deployment(args.config, robot)
    env = dict(os.environ)
    env.pop("IRMV_DDS_LAUNCHER")
    env["_IRMV_DDS_WORKER"] = "1"
    source = (
        nullcontext(("", None)) if args.stand_only else capture_process(robot, events)
    )
    with source as (endpoint, child):
        env["_IRMV_XR_ENDPOINT"] = endpoint
        if child:
            env["_IRMV_XR_PID"] = str(child.pid)
        env["_IRMV_EVENT_PATH"] = str(events.path)
        with subprocess.Popen(
            [launcher, sys.executable, "-m", "irmv_teleop.cli", *argv],
            env=env,
            stdout=output,
        ) as worker:
            try:
                while worker.poll() is None:
                    if child and child.poll() is not None:
                        raise RuntimeError(
                            "PICO publisher exited during isolated deployment"
                        )
                    try:
                        return worker.wait(timeout=0.01)
                    except subprocess.TimeoutExpired:
                        continue
                return worker.returncode
            finally:
                if worker.poll() is None:
                    worker.terminate()
                    try:
                        worker.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        worker.kill()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = _parse(argv)
    if args.log_format != "json":
        return _run(argv, args, None)
    # Reserve stdout for the result even when native XR or viewer code writes to fd 1.
    sys.stdout.flush()
    with os.fdopen(os.dup(1), "w") as output:
        os.dup2(2, 1)
        try:
            return _run(argv, args, output)
        finally:
            sys.stdout.flush()
            os.dup2(output.fileno(), 1)


def _run(argv, args, output):
    worker = args.command == "producer" and os.getenv("_IRMV_DDS_WORKER") == "1"
    with EventLog(
        json_mode=args.log_format == "json",
        shared_path=os.environ.get("_IRMV_EVENT_PATH") if worker else None,
    ) as events:
        try:
            if worker and not os.path.samefile(
                "/proc/self/ns/net", "/run/netns/irmv-dds"
            ):
                raise RuntimeError("DDS launcher did not enter irmv-dds")
            if not worker:
                fields = {}
                if args.command != "calibrate":
                    fields = dict(
                        policy=args.policy.name,
                        policy_sha256=sha256(args.policy),
                        stand_only=args.stand_only,
                    )
                events.emit(
                    "SYSTEM",
                    args.command,
                    "startup",
                    "INFO",
                    f"{args.command} started",
                    **fields,
                )
            if (
                args.command == "producer"
                and not worker
                and os.getenv("IRMV_DDS_LAUNCHER")
            ):
                return _isolated(
                    os.environ["IRMV_DDS_LAUNCHER"], argv, args, events, output
                )
            options = vars(args).copy()
            options.pop("command")
            options.pop("log_format")
            if args.command == "producer":
                from .sdk_producer import run_producer

                result = run_producer(
                    **options,
                    events=events,
                    endpoint=os.environ["_IRMV_XR_ENDPOINT"] if worker else None,
                )
            elif args.command == "sim":
                from .runtime import run_sim

                result = run_sim(**options, events=events)
            else:
                from .publish import ensure_calibration, RobotModel

                path = ensure_calibration(
                    RobotModel(), force=True, height=args.height, events=events
                )
                result = dict(status="PASS", calibration=str(path))
            if args.log_format == "json":
                print(json.dumps(result), file=output)
            return (
                0
                if result["status"] == "PASS"
                else 130
                if result["status"] == "INTERRUPTED"
                else 1
            )
        except (KeyboardInterrupt, EOFError):
            events.emit("REQUEST", args.command, "cancel", "INFO", "Shutdown requested")
            return 130
        except Exception as exc:
            events.emit(
                "HEALTH",
                args.command,
                "failure",
                "ERROR",
                f"{args.command} failed: {exc}",
            )
            return 1
        finally:
            if not worker:
                events.emit(
                    "SYSTEM",
                    args.command,
                    "shutdown",
                    "INFO",
                    f"{args.command} stopped",
                )


def entrypoint():
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    return main()


if __name__ == "__main__":
    sys.exit(entrypoint())
