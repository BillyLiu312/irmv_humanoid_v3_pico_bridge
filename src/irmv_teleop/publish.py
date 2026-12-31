from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import zmq
from scipy.spatial.transform import Rotation

from .motion import MotionClip
from .paths import ROOT, write_json
from .retarget import (
    PicoInput,
    Retargeter,
    calibration_pose,
    make_calibration,
    robot_as_human,
)
from sim2real.utils.common import PicoControllerStateMessage


def calibrate_pico(robot, *, height, output=None, samples=60, timeout=30):
    output = Path(output or ROOT / "configs/xrobot_to_irmv.calibrated.json")
    device = PicoInput()
    frames = []
    try:
        print("Stand upright with straight legs and both arms hanging straight down.", flush=True)
        for remaining in (3, 2, 1):
            print(f"Calibration starts in {remaining}...", flush=True)
            time.sleep(1)
        print("Collecting calibration. Keep still.", flush=True)
        deadline = time.monotonic() + timeout
        while len(frames) < samples and time.monotonic() < deadline:
            frame = device.read(fresh_only=True)
            if frame is not None:
                frames.append(frame)
            time.sleep(0.02)
    finally:
        device.close()
    if len(frames) < samples:
        raise TimeoutError("Insufficient Pico body frames for calibration")
    averaged = {}
    for name in frames[0]:
        pos = np.asarray([f[name][0] for f in frames])
        rotations = Rotation.from_quat([f[name][1] for f in frames], scalar_first=True)
        if (
            np.linalg.norm(pos.std(axis=0)) > 0.025
            or np.max((rotations.mean().inv() * rotations).magnitude()) > 0.2
        ):
            raise ValueError(
                f"Calibration motion detected at {name}; keep still and retry"
            )
        averaged[name] = [
            pos.mean(axis=0).tolist(),
            rotations.mean().as_quat(scalar_first=True).tolist(),
        ]
    cfg = make_calibration(robot, averaged, height, output)
    write_json(
        output.with_suffix(".capture.json"),
        {"source": "Pico XRoboToolkit", "samples": samples, "body_poses": averaged},
    )
    return {
        "status": "PASS",
        "calibration": str(output),
        "metadata": cfg["irmv_calibration"],
    }


def publish(
    robot,
    *,
    source="replay",
    motion=None,
    bind="tcp://*:28701",
    controller_bind="tcp://*:5592",
    seconds=0,
    start=0,
    hz=50,
    calibration=None,
    viewer=False,
    port=8081,
    output=None,
):
    if hz <= 0:
        raise ValueError("publish frequency must be positive")
    context = zmq.Context.instance()
    socket = context.socket(zmq.PUB)
    socket.setsockopt(zmq.LINGER, 0)
    socket.bind(bind)
    buttons_socket = context.socket(zmq.PUB)
    buttons_socket.setsockopt(zmq.LINGER, 0)
    buttons_socket.bind(controller_bind)
    device = retarget = clip = None
    view = None
    if source == "replay":
        clip = MotionClip(robot, motion)
    elif source == "synthetic":
        cal_path = ROOT / "configs/xrobot_to_irmv.synthetic.json"
        qpos, height = calibration_pose(robot)
        human = robot_as_human(robot, qpos)
        make_calibration(robot, human, height, cal_path, synthetic=True)
        retarget = Retargeter(robot, cal_path, allow_synthetic=True)
        clip = MotionClip(robot, motion)
        # Virtual body tracking follows a recorded IRMV pose; no real Pico evidence.
        initial, _ = clip.state(int(start / 0.02))
        retarget.gmr.configuration.update(initial)
    else:
        path = Path(calibration or ROOT / "configs/xrobot_to_irmv.calibrated.json")
        if not path.is_file():
            raise FileNotFoundError("Run calibrate-pico before live publishing")
        retarget = Retargeter(robot, path)
        device = PicoInput()
    if viewer:
        from .robot import MuJoCoRobotIO
        from .runtime import viewer_for

        reference_io = MuJoCoRobotIO(robot)
        view = viewer_for(robot, reference_io, port)
    print(
        f"Publishing IRMV {source} at {hz:g} Hz on {bind}; no hardware commands",
        flush=True,
    )
    time.sleep(0.5)  # ZMQ subscription handshake.
    begin = time.perf_counter()
    deadline = begin
    seq = 0
    paused = source == "pico"
    pico_start_ns = 0
    previous_x = False
    pico_status = None
    last = None
    disconnected = False
    gap = {}
    anchor = None
    times = []
    output = Path(output or ROOT / f"reports/publish_{source}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    capture = output.with_suffix(".jsonl").open("w") if source == "pico" else None
    try:
        while seconds <= 0 or time.perf_counter() - begin < seconds:
            t0 = time.perf_counter()
            preview_qpos = None
            buttons = {n: False for n in "ABXY"}
            if source == "replay":
                f = int((time.perf_counter() - begin + start) / 0.02)
                if f >= len(clip):
                    break
                payload = clip.payload(f)
            else:
                if device is None:
                    f = int((time.perf_counter() - begin + start) / 0.02)
                    if f >= len(clip):
                        break
                    qpos, _ = clip.state(f)
                    human = robot_as_human(robot, qpos)
                    received = time.time_ns()
                else:
                    human = device.read()
                    received = time.time_ns()
                    buttons = device.buttons()
                    if buttons["X"] and not previous_x:
                        paused = not paused
                        if not paused:
                            pico_start_ns = received
                            anchor = None
                    previous_x = buttons["X"]
                    status = (human is not None, paused)
                    if status != pico_status:
                        pico_status = status
                        if human is None:
                            state = "NO BODY DATA"
                            hint = (
                                "Check headset connection and full-body tracking. "
                                f"X gate is {'paused' if paused else 'open'}."
                            )
                        elif paused:
                            state = "PREVIEW ONLY"
                            hint = "Body tracking received; press PICO controller X to stream."
                        else:
                            state = "LIVE"
                            hint = (
                                "Body tracking received; publishing reference frames."
                            )
                        print(f"[PICO] {state} — {hint}", flush=True)
                message = PicoControllerStateMessage(
                    timestamp_ns=time.time_ns(), **buttons
                )
                buttons_socket.send(message.to_bytes())
                if human is None:
                    if not disconnected:
                        gap = dict(body_loss_ns=received, body_loss_reason=device.body_status)
                        print(f"[PICO] WARNING body data {device.body_status} at {received}", flush=True)
                    disconnected = True
                    anchor = None
                    time.sleep(0.01)
                    deadline = time.perf_counter()
                    continue
                if paused:
                    if last is None:
                        payload = retarget.payload(human, seq=seq, received_ns=received)
                    else:
                        payload = dict(last)
                        payload["motion_first_frame"] = False
                    payload["paused"] = True
                    if view is not None:
                        preview_qpos = (
                            retarget.step(human)
                            if last is not None
                            else payload["qpos"]
                        )
                else:
                    payload = retarget.payload(human, seq=seq, received_ns=received)
                # Keep xy/yaw continuous after unpause; retain original vertical motion.
                if source == "pico" and not paused:
                    raw_q = np.asarray(payload["qpos"])
                    if anchor is None:
                        if last is None:
                            anchor = (np.zeros(3), Rotation.identity(), np.zeros(3))
                        else:
                            prev_q = np.asarray(last["qpos"])
                            yaw0 = Rotation.from_quat(
                                raw_q[3:7], scalar_first=True
                            ).as_euler("xyz")[2]
                            yaw1 = Rotation.from_quat(
                                prev_q[3:7], scalar_first=True
                            ).as_euler("xyz")[2]
                            anchor = (
                                np.r_[raw_q[:2], 0.0],
                                Rotation.from_euler("z", yaw1 - yaw0),
                                np.r_[prev_q[:2], 0.0],
                            )
                    src, rot, dst = anchor
                    raw_q[:3] = rot.apply(raw_q[:3] - src) + dst
                    raw_q[3:7] = (
                        rot * Rotation.from_quat(raw_q[3:7], scalar_first=True)
                    ).as_quat(scalar_first=True)
                    bp, bq = robot.fk(raw_q)
                    payload.update(
                        qpos=raw_q.tolist(),
                        body_pos_w=bp.tolist(),
                        body_quat_w=bq.tolist(),
                    )
                if disconnected:
                    payload["motion_first_frame"] = True
                    disconnected = False
            stamp = time.time_ns()
            payload.update(
                seq=seq,
                publish_t_ns=stamp,
                pico_recv_time_ns=received
                if device is not None
                else payload.get("pico_recv_time_ns", stamp),
            )
            if source == "pico":
                # Repeat the X edge so a dropped first frame cannot lose the handoff.
                payload["pico_start_ns"] = pico_start_ns
            socket.send_json(payload)
            if view is not None:
                reference_io.reset(
                    np.asarray(
                        payload["qpos"] if preview_qpos is None else preview_qpos
                    )
                )
                view.sync()
            last = payload
            seq += 1
            times.append((time.perf_counter() - t0) * 1000)
            if source == "pico":
                row = (
                    payload
                    if preview_qpos is None
                    else dict(payload, preview_qpos=np.asarray(preview_qpos).tolist())
                )
                row = dict(row, body_timestamp_ns=device.body_timestamp_ns,
                           body_age_ms=device.body_age_ms, **gap)
                if gap:
                    row["body_loss_ms"] = (received - gap["body_loss_ns"]) / 1e6
                    gap = {}
                capture.write(json.dumps(row) + "\n")
            deadline += 1 / hz
            time.sleep(max(0, deadline - time.perf_counter()))
    except KeyboardInterrupt:
        pass
    finally:
        socket.close(0)
        buttons_socket.close(0)
        if view is not None:
            view.close()
        if device is not None:
            device.close()
        if capture is not None:
            capture.close()
    report = {
        "status": "PASS" if seq else "FAIL",
        "source": source,
        "frames": seq,
        "publish_hz": hz,
        "mean_frame_processing_ms": float(np.mean(times)) if times else None,
        "wall_seconds": time.perf_counter() - begin,
        "hardware_commands": False,
    }
    write_json(output, report)
    return report
