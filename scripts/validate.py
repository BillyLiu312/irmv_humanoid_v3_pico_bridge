"""Repeat offline and real TCP publisher/controller validation without robot/Pico."""

import argparse
import json
import signal
import subprocess
import sys
import time
import urllib.request
import socket

from irmv_teleop.paths import CONFIG, ROOT, POLICY, sha256, write_json


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run(args, logfile):
    with logfile.open("w") as f:
        result = subprocess.run(
            [sys.executable, *args], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT
        )
    if result.returncode:
        raise RuntimeError(f"Validation command failed: {args}; see {logfile}")


def streaming(source):
    motion_port, controller_port = free_port(), free_port()
    output = ROOT / f"reports/validate_stream_{source}.json"
    with (
        (ROOT / f"reports/validate_stream_{source}.log").open("w") as a,
        (ROOT / f"reports/validate_publish_{source}.log").open("w") as b,
    ):
        sim = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "irmv_teleop.cli",
                "sim",
                "--no-viewer",
                "--autostart",
                "--seconds",
                "13",
                "--connect",
                f"tcp://127.0.0.1:{motion_port}",
                "--controller-connect",
                f"tcp://127.0.0.1:{controller_port}",
                "--output",
                str(output),
            ],
            stdout=a,
            stderr=subprocess.STDOUT,
            cwd=ROOT,
        )
        pub = None
        try:
            time.sleep(1)
            pub = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "irmv_teleop.cli",
                    "publish",
                    "--source",
                    source,
                    "--bind",
                    f"tcp://127.0.0.1:{motion_port}",
                    "--controller-bind",
                    f"tcp://127.0.0.1:{controller_port}",
                    "--seconds",
                    "18",
                    "--output",
                    f"reports/validate_publish_{source}.json",
                ],
                stdout=b,
                stderr=subprocess.STDOUT,
                cwd=ROOT,
            )
            status = sim.wait(timeout=30)
        finally:
            if sim.poll() is None:
                sim.terminate()
                sim.wait(timeout=5)
            if pub is not None and pub.poll() is None:
                pub.send_signal(signal.SIGINT)
                try:
                    pub.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pub.terminate()
                    pub.wait(timeout=5)
        if status != 0:
            raise RuntimeError(f"{source} stream failed: see {a.name}")
    result = json.loads(output.read_text())
    assert result["policy_steps"] >= 400 and result["failure"] is None
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    run(
        ["-m", "pytest", "-q", "--junitxml=reports/tests.xml"],
        ROOT / "reports/tests.log",
    )
    print("Contract, control, stream and IK tests passed", flush=True)
    for mode, flags in [("direct", []), ("buffer", ["--online-buffer"])]:
        run(
            [
                "-m",
                "irmv_teleop.cli",
                "replay",
                "--seconds",
                "10",
                *flags,
                "--output",
                f"reports/validate_{mode}.json",
            ],
            ROOT / f"reports/validate_{mode}.log",
        )
    streams = {}
    for source in ["replay", "synthetic"]:
        streams[source] = streaming(source)
        print(
            f"{source} TCP stream passed: {streams[source]['policy_steps']} physics control steps",
            flush=True,
        )
    from irmv_teleop.robot import Robot, MuJoCoRobotIO
    from irmv_teleop.runtime import viewer_for

    r = Robot()
    io = MuJoCoRobotIO(r)
    port = free_port()
    v = viewer_for(r, io, port)
    try:
        v.sync()
        http_status = urllib.request.urlopen(
            f"http://127.0.0.1:{port}", timeout=10
        ).status
        assert http_status == 200
    finally:
        v.close()
    if args.video:
        run(
            [
                "-m",
                "irmv_teleop.cli",
                "replay",
                "--seconds",
                "6",
                "--video",
                "--output",
                "reports/walk_preview.json",
            ],
            ROOT / "reports/video.log",
        )
    report = {
        "status": "PASS",
        "run_id": CONFIG["run_id"],
        "policy_sha256": sha256(POLICY),
        "contract_tests": "reports/tests.xml",
        "direct_replay": "reports/validate_direct.json",
        "buffer_replay": "reports/validate_buffer.json",
        "streams": streams,
        "viewer_http_status": http_status,
        "scope": "CPU MuJoCo without external support; replay and synthetic body FK inputs; real TCP ZMQ",
        "live_pico_validated": False,
        "real_robot_sdk_used": False,
        "viewer_http_checked": True,
        "video_artifact": "reports/walk_preview.mp4" if args.video else None,
        "remaining": [
            "Pico receiver SDK/service installation on operator machine",
            "Human still-pose calibration",
            "Live human tracking and contact feasibility evaluation",
        ],
    }
    write_json(ROOT / "reports/validation.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
