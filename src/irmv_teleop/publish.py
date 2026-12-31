"""Owned, host-side XR process. Only local live drivers start this module."""

from contextlib import contextmanager
import json
import os
import select
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
import zmq
from scipy.spatial.transform import Rotation

from .motion import MotionStream
from .retarget import CORRESPONDENCE, PicoInput, Retargeter, make_calibration
from .robot import RobotModel


def calibrate_pico(robot, *, height, output, samples=60, timeout=30):
    device = PicoInput()
    frames = []
    try:
        for remaining in (3, 2, 1):
            print(f"Calibration starts in {remaining}...", file=sys.stderr, flush=True)
            time.sleep(1)
        deadline = time.monotonic() + timeout
        while len(frames) < samples and time.monotonic() < deadline:
            frame = device.read(fresh_only=True)
            if frame is not None:
                frames.append(frame)
            time.sleep(0.02)
    finally:
        device.close()
    if len(frames) < samples:
        raise TimeoutError(
            "Insufficient distinct PICO frames; retry irmv-teleop calibrate"
        )
    averaged = {}
    for name in frames[0]:
        pos = np.asarray([f[name][0] for f in frames])
        rotations = Rotation.from_quat([f[name][1] for f in frames], scalar_first=True)
        mean = rotations.mean()
        if (
            np.linalg.norm(pos.std(axis=0)) > 0.025
            or np.max((mean.inv() * rotations).magnitude()) > 0.2
        ):
            raise ValueError(
                f"Calibration movement at {name}; keep still and retry irmv-teleop calibrate"
            )
        averaged[name] = [
            pos.mean(axis=0).tolist(),
            mean.as_quat(scalar_first=True).tolist(),
        ]
    make_calibration(robot, averaged, height, output)


def _compatible(path, robot):
    try:
        config = json.loads(path.read_text())
        meta = config["irmv_calibration"]
        if (
            meta["synthetic"] is not False
            or meta["method"] != "arms-down-v1"
            or meta["robot_model_sha256"] != robot.calibration_fingerprint
            or config["robot_root_name"] != "pelvis"
            or config["human_root_name"] != "Pelvis"
        ):
            return False

        def valid(value, shape):
            a = np.asarray(value)
            return a.shape == shape and np.isfinite(a).all()

        if not (
            valid(meta["robot_qpos"], (32,))
            and valid(meta["source_origin_xy"], (2,))
            and valid(meta["source_heading_rad"], ())
            and 0.5 < config["human_height_assumption"] < 2.5
            and config["ground_height"] == 0
        ):
            return False
        for i in (1, 2):
            table = config[f"ik_match_table{i}"]
            if (
                not config[f"use_ik_match_table{i}"]
                or set(table) != CORRESPONDENCE.keys()
            ):
                return False
            for link, name in CORRESPONDENCE.items():
                source, p, r, offset, quat = table[link]
                scale = config["human_scale_table"][name]
                if not (
                    source == name
                    and valid([p, r, scale], (3,))
                    and p >= 0
                    and r >= 0
                    and (p > 0 or r > 0)
                    and scale > 0
                    and valid(offset, (3,))
                    and valid(quat, (4,))
                    and abs(np.linalg.norm(quat) - 1) < 1e-5
                ):
                    return False
        return True
    except (OSError, KeyError, ValueError, TypeError):
        return False


def ensure_calibration(robot, *, force=False, height=None, events=None):
    path = (
        Path(os.getenv("XDG_CONFIG_HOME") or Path.home() / ".config")
        / "irmv-teleop/calibration.json"
    )
    if not force and _compatible(path, robot):
        return path
    if not sys.stdin.isatty():
        raise RuntimeError(
            "Valid calibration required; run irmv-teleop calibrate in a terminal"
        )
    if events:
        events.emit("REQUEST", "INPUT", "calibrate", "INFO", "Calibration requested")
    if height is None:
        height = float(input("Operator height in metres: "))
    if not 0.5 < height < 2.5:
        raise ValueError("Expected height in metres between 0.5 and 2.5")
    if input(
        "Stand upright, legs straight, arms hanging down. Enter to calibrate, q to cancel: "
    ).strip():
        raise KeyboardInterrupt
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / path.name
        calibrate_pico(robot, height=height, output=tmp)
        if not _compatible(tmp, robot):
            raise ValueError(
                "Calibration validation failed; retry irmv-teleop calibrate"
            )
        tmp.chmod(0o600)
        tmp.replace(path)
    if events:
        events.emit("STATE", "INPUT", "calibrate", "INFO", "Calibration saved")
    return path


def _x_edges(sdk):
    # Before the first left-controller packet both the button and pose are zero.
    released = False
    while True:
        if not any(sdk.get_left_controller_pose()[3:]):
            released = False
            yield False
            continue
        pressed = bool(sdk.get_X_button())
        yield released and pressed
        released = not pressed


def _capture(endpoint, path):
    with zmq.Context() as context, context.socket(zmq.PUSH) as socket:
        socket.linger = 500
        socket.sndtimeo = 1000
        socket.sndhwm = 16
        socket.connect(endpoint)
        device = None
        stage = "initialization"
        try:
            rt = Retargeter(RobotModel(), path)
            device = PicoInput()
            x_edges = _x_edges(device.sdk)
            socket.send_json({"event": "ready"})
            active = False
            start = seq = 0
            last = None
            anchor = None
            first = True
            last_stamp = 0
            available = None
            while True:
                stage = "XR read"
                if next(x_edges):
                    active = not active
                    start = time.time_ns()
                    first = True
                    socket.send_json({"event": "start" if active else "pause"})
                frame = device.read(fresh_only=True)
                if frame is None:
                    if device.body_status == "unavailable" and available is not False:
                        socket.send_json({"event": "unavailable"})
                        available = False
                    time.sleep(0.002)
                    continue
                now = time.monotonic_ns()
                received = time.time_ns()
                stamp = device.body_timestamp_ns
                if last_stamp and stamp < last_stamp:
                    first = True
                last_stamp = stamp
                available = True
                socket.send_json({"event": "sample", "time": now, "stamp": stamp})
                if not active:
                    continue
                stage = "IK"
                q = rt.step(frame)
                if first:
                    anchor = None
                    if last is not None:
                        yaw = Rotation.from_quat(
                            [last[3:7], q[3:7]], scalar_first=True
                        ).as_euler("xyz")[:, 2]
                        anchor = (
                            q[:2].copy(),
                            Rotation.from_euler("z", yaw[0] - yaw[1]),
                            last[:2].copy(),
                        )
                if anchor is not None:
                    src, rot, dst = anchor
                    q[:2] = rot.apply(np.r_[q[:2] - src, 0])[:2] + dst
                    q[3:7] = (
                        rot * Rotation.from_quat(q[3:7], scalar_first=True)
                    ).as_quat(scalar_first=True)
                pos, quat = rt.robot.fk(q, rt.data)
                stage = "reference publication"
                socket.send_json(
                    dict(
                        event="frame",
                        seq=seq,
                        publish_t_ns=time.time_ns(),
                        pico_recv_time_ns=received,
                        joint_pos=q[7:].tolist(),
                        body_pos_w=pos.tolist(),
                        body_quat_w=quat.tolist(),
                        motion_first_frame=first,
                        pico_start_ns=start,
                        paused=False,
                    )
                )
                first = False
                last = q.copy()
                seq += 1
        except KeyboardInterrupt:
            return
        except Exception as exc:
            socket.send_json(
                {"event": "failed", "reason": f"PICO {stage} failed: {exc}"}
            )
            raise SystemExit(1)
        finally:
            if device:
                device.close()


@contextmanager
def capture_process(robot, events):
    path = ensure_calibration(robot, events=events)
    with tempfile.TemporaryDirectory(prefix="irmv-") as folder:
        endpoint = f"ipc://{folder}/xr"
        child = subprocess.Popen(
            [sys.executable, "-m", __name__, endpoint, str(path)],
            stdout=sys.stderr,
            start_new_session=True,
        )
        try:
            yield endpoint, child
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


class LiveStream(MotionStream):
    def __init__(self, robot, endpoint, child, events):
        super().__init__(robot, pico_after_ns=time.time_ns())
        self.child = child
        self.publisher_fd = None
        if child is None:
            self.publisher_fd = os.pidfd_open(int(os.environ["_IRMV_XR_PID"]))
        self.events = events
        self.failure = None
        self.ready = threading.Event()
        self.stop = threading.Event()
        self.receiver = threading.Thread(
            target=self._receive, args=(endpoint,), daemon=True
        )
        self.receiver.start()

    def _receive(self, endpoint):
        try:
            with zmq.Context() as context, context.socket(zmq.PULL) as sock:
                sock.bind(endpoint)
                while not self.stop.is_set():
                    if not sock.poll(20):
                        continue
                    msg = sock.recv_json()
                    event = msg.pop("event")
                    if event == "ready":
                        self.ready.set()
                    elif event == "failed":
                        raise RuntimeError(msg["reason"])
                    elif event == "frame":
                        if (
                            time.time_ns() - msg["pico_recv_time_ns"]
                            < self.REFERENCE_TIMEOUT_NS
                        ):
                            self.append(
                                dict(
                                    msg,
                                    joint_names=self.expected_joints,
                                    body_names=self.expected_bodies,
                                )
                            )
                    elif event in ("pause", "start"):
                        if self.events:
                            self.events.emit(
                                "REQUEST",
                                "INPUT",
                                event,
                                "INFO",
                                f"PICO X requested {event}",
                            )
                        if event == "pause":
                            with self._reference_lock:
                                self._reference_paused = True
                                self._pause_count += 1
                                self._retire_reference_locked(time.time_ns())
                    elif self.events:
                        if event == "sample":
                            self.events.input_sample(msg["stamp"], msg["time"])
                        elif event == "unavailable":
                            self.events.input_unavailable()
        except Exception as exc:
            self.failure = exc
            self.ready.set()

    def check(self):
        if self.failure:
            raise RuntimeError(f"PICO stream: {self.failure}") from self.failure
        if (
            self.publisher_fd is not None
            and select.select([self.publisher_fd], [], [], 0)[0]
        ):
            raise RuntimeError("PICO publisher exited during isolated deployment")
        if self.child and self.child.poll() is not None:
            raise RuntimeError(
                f"PICO publisher exited with status {self.child.returncode}"
            )

    def close(self):
        self.stop.set()
        self.receiver.join(timeout=2)
        if self.publisher_fd is not None:
            os.close(self.publisher_fd)
        super().close()


@contextmanager
def live_reference(robot, events=None, *, endpoint=None):
    if endpoint is None:
        with capture_process(robot, events) as (address, child):
            with _connected(robot, address, child, events) as stream:
                yield stream
    else:
        with _connected(robot, endpoint, None, events) as stream:
            yield stream


@contextmanager
def _connected(robot, address, child, events):
    stream = LiveStream(robot, address, child, events)
    try:
        deadline = time.monotonic() + 30
        while not stream.ready.wait(0.05):
            stream.check()
            if time.monotonic() >= deadline:
                raise TimeoutError("PICO publisher initialization exceeded 30 s")
        stream.check()
        yield stream
    finally:
        stream.close()


if __name__ == "__main__":
    _capture(sys.argv[1], Path(sys.argv[2]))
