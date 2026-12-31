from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="IRMV Pico/PartyMimic MuJoCo sandbox")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare", help="Copy and verify the frozen training assets/policy")
    for name in ["replay", "sim", "publish"]:
        p = sub.add_parser(name)
        p.add_argument("--seconds", type=float, default=10 if name == "replay" else 0)
        p.add_argument(
            "--viewer", action=argparse.BooleanOptionalAction, default=name == "sim"
        )
        p.add_argument("--port", type=int, default=8081 if name == "publish" else 8080)
        p.add_argument("--output", type=Path)
        if name in {"replay", "publish"}:
            p.add_argument("--motion", type=Path)
            p.add_argument("--start", type=float, default=0)
        if name == "replay":
            p.add_argument("--online-buffer", action="store_true")
            p.add_argument("--realtime", action="store_true")
            p.add_argument("--video", action="store_true")
        elif name == "sim":
            p.add_argument("--connect")
            p.add_argument("--controller-connect")
            p.add_argument(
                "--autostart",
                action="store_true",
                help="Start only the simulated policy once stream is ready",
            )
        else:
            p.add_argument(
                "--source", choices=["replay", "synthetic", "pico"], default="replay"
            )
            p.add_argument("--bind", default="tcp://*:28701")
            p.add_argument("--controller-bind", default="tcp://*:5592")
            p.add_argument("--hz", type=float, default=50)
            p.add_argument("--calibration", type=Path)
    p = sub.add_parser(
        "sdk-producer",
        help="Run an ONNX policy as an SDK external producer over DDS",
    )
    p.add_argument(
        "--policy",
        type=Path,
        help="Override the frozen ONNX policy; use its companion .yaml when present",
    )
    p.add_argument("--connect", required=True, help="Reference ZMQ publisher address")
    p.add_argument("--domain", type=int, required=True, help="DDS domain")
    p.add_argument(
        "--layout",
        type=Path,
        required=True,
        help=(
            "JSON ordered SDK joint-name list; for the fixed-neck SDK use "
            "configs/irmv_fixed_neck.layout.json"
        ),
    )
    p.add_argument("--seconds", type=float, default=0)
    p.add_argument(
        "--log-format",
        choices=["human", "json"],
        default="human",
        help="Show operator status changes (default) or verbose JSON evidence",
    )
    p = sub.add_parser("sdk-stand", help="Stand until PICO X starts live tracking")
    p.add_argument("--connect", default="tcp://127.0.0.1:28701", help="PICO ZMQ publisher address")
    p.add_argument("--config", type=Path, required=True, help="SDK run.json")
    p.add_argument(
        "--policy",
        type=Path,
        help="Override the frozen ONNX policy; use its companion .yaml when present",
    )
    p.add_argument("--domain", type=int, help="Override the configured DDS domain")
    p.add_argument("--seconds", type=float, default=0, help="Run until Ctrl+C by default")
    p.add_argument("--log-format", choices=["human", "json"], default="human")
    p = sub.add_parser("calibrate-pico")
    p.add_argument(
        "--height", type=float, required=True, help="Operator measured height, meters"
    )
    p.add_argument("--output", type=Path)
    p.add_argument("--samples", type=int, default=60)
    p.add_argument("--timeout", type=float, default=30)
    args = vars(parser.parse_args())
    command = args.pop("command")
    if args.get("video"):
        os.environ.setdefault("MUJOCO_GL", "egl")
    if command == "sdk-stand":
        from .sdk_producer import run_sdk_stand

        result = run_sdk_stand(**args)
    elif command == "prepare":
        from .robot import prepare

        result = prepare()
    elif command == "sdk-producer":
        from .robot import Robot
        from .sdk_producer import run_sdk_producer

        result = run_sdk_producer(Robot(policy=args.pop("policy")), **args)
    else:
        from .robot import Robot, RobotModel

        robot = RobotModel() if command in {"publish", "calibrate-pico"} else Robot()
        if command == "replay":
            from .runtime import replay

            result = replay(robot, **args)
        elif command == "sim":
            from .runtime import stream_simulation

            result = stream_simulation(robot, **args)
        elif command == "publish":
            from .publish import publish

            result = publish(robot, **args)
        else:
            from .publish import calibrate_pico

            result = calibrate_pico(robot, **args)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if result.get("status") != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
