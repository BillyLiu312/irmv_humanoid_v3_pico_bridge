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

_DDS_NAMESPACE = Path("/run/netns/irmv-dds")


def _duration(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds < 0:
        raise argparse.ArgumentTypeError("Expected nonnegative seconds")
    return seconds


def _parse(argv):
    parser = argparse.ArgumentParser(prog="irmv-teleop")
    sub = parser.add_subparsers(dest="command", required=True)
    producer = sub.add_parser(
        "producer", help="Offer unarmed SDK targets", allow_abbrev=False
    )
    producer.add_argument(
        "--real",
        action="store_true",
        help="Run only DDS in irmv-dds via sudo or IRMV_DDS_LAUNCHER; does not arm the SDK",
    )
    producer.add_argument(
        "--config",
        type=Path,
        help="SDK run.json (required unless --real uses the installed SDK config)",
    )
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
    args = parser.parse_args(argv)
    if args.command == "producer" and not args.real and args.config is None:
        producer.error("--config is required without --real")
    return args


def _sudo_launcher():
    if not _DDS_NAMESPACE.exists():
        raise RuntimeError(f"Missing {_DDS_NAMESPACE}; check the SDK network setup")
    uid = os.getuid()
    if uid == 0:
        raise RuntimeError("Run producer --real as your normal user, without sudo")
    # Restore worker settings only after dropping privileges, not via sudo -E.
    return [
        "sudo",
        "--",
        "ip",
        "netns",
        "exec",
        _DDS_NAMESPACE.name,
        "/usr/bin/sudo",
        "-u",
        f"#{uid}",
        "--",
        "/usr/bin/env",
    ]


def _isolated(launcher, argv, args, events, output):
    from .deployment import load_deployment
    from .publish import capture_process
    from .robot import Robot

    robot = Robot(args.policy)
    load_deployment(args.config, robot)
    prefix = [launcher] if launcher else _sudo_launcher()
    if not launcher and not args.stand_only:
        # Authenticate before XR starts sending to the time-bounded IPC socket.
        subprocess.run(["sudo", "-v"], check=True)
    source = (
        nullcontext(("", None)) if args.stand_only else capture_process(robot, events)
    )
    with source as (endpoint, child):
        worker_env = {
            "_IRMV_DDS_WORKER": "1",
            "_IRMV_XR_ENDPOINT": endpoint,
            "_IRMV_EVENT_PATH": str(events.path),
        }
        if child:
            worker_env["_IRMV_XR_PID"] = str(child.pid)
        env = None
        if launcher:
            env = dict(os.environ, **worker_env)
            env.pop("IRMV_DDS_LAUNCHER")
        else:
            for key in ("IRMV_SDK_DDS_GENERATED", "CYCLONEDDS_HOME", "CYCLONEDDS_URI"):
                if key in os.environ:
                    worker_env[key] = os.environ[key]
            prefix.extend(f"{key}={value}" for key, value in worker_env.items())
        with subprocess.Popen(
            [*prefix, sys.executable, "-m", "irmv_teleop.cli", *argv],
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
            if worker and not os.path.samefile("/proc/self/ns/net", _DDS_NAMESPACE):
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
            if args.command == "producer" and not worker:
                launcher = os.getenv("IRMV_DDS_LAUNCHER")
                if args.config is None:
                    prefix = Path(os.getenv("IRMV_PREFIX") or "/opt/irmv")
                    args.config = Path(
                        os.getenv("IRMV_CONFIG") or prefix / "etc/irmv/run.json"
                    )
                    argv = [*argv, "--config", str(args.config)]
                if args.real or launcher:
                    return _isolated(launcher, argv, args, events, output)
            options = vars(args).copy()
            options.pop("command")
            options.pop("log_format")
            if args.command == "producer":
                from .sdk_producer import run_producer

                options.pop("real")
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
