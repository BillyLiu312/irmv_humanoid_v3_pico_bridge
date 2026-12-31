from __future__ import annotations

import time
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .fps import InferenceFPS, format_fps
from .motion import MotionClip, MotionStream
from .paths import CONFIG, ROOT, write_json
from .policy import TrackingPolicy
from .robot import MuJoCoRobotIO


def viewer_for(robot, io, port):
    from sim2real.utils.mjviser_viewer import MjviserMujocoViewer

    return MjviserMujocoViewer(
        robot.model,
        io.data,
        label="IRMV PartyMimic MuJoCo",
        port=port,
        tracked_body_id=robot.model.body(robot.root_body).id,
    )


def error_metrics(io, reference):
    pos, quat = reference.body_pos_w[0, 0, 0], reference.body_quat_w[0, 0, 0]
    R = Rotation.from_quat(io.data.qpos[3:7], scalar_first=True).as_matrix()
    Rr = Rotation.from_quat(quat, scalar_first=True).as_matrix()
    z_error = abs(float(pos[2] - io.data.qpos[2]))
    tilt_error = abs(float(Rr[2, 2] - R[2, 2]))
    return z_error, tilt_error


def replay(
    robot,
    *,
    motion=None,
    seconds=10,
    start=0,
    online_buffer=False,
    realtime=False,
    viewer=False,
    port=8080,
    output=None,
    video=False,
):
    clip = MotionClip(robot, motion)
    first = int(round(start / 0.02))
    count = min(int(round(seconds / 0.02)), len(clip) - first - 12)
    if first < 0 or count <= 0:
        raise ValueError("Replay interval does not fit the reference clip")
    io = MuJoCoRobotIO(robot)
    io.reset(*clip.state(first))
    stream = MotionStream(robot) if online_buffer else None
    origin = 1_000_000_000_000

    def reference_at(f):
        if stream is None:
            return clip.window(f)
        # The raw stream has acquired enough history to supply f..f+11.
        latest = f + 13
        for k in range(reference_at.published + 1, latest + 1):
            stamp = origin + k * 20_000_000
            stream.append(clip.payload(k, stamp), stamp)
        reference_at.published = latest
        return stream.sample(origin + latest * 20_000_000)

    reference_at.published = first - 1
    ref = reference_at(first)
    policy = TrackingPolicy(robot, io, ref)
    view = viewer_for(robot, io, port) if viewer else None
    writer = renderer = None
    output = Path(output or ROOT / "reports/replay.json")
    if video:
        import imageio.v2 as imageio

        output.parent.mkdir(parents=True, exist_ok=True)
        renderer = mujoco.Renderer(robot.model, height=384, width=640)
        writer = imageio.get_writer(output.with_suffix(".mp4"), fps=25, codec="libx264")
    records, inference_ms, errors, references = [], [], [], []
    failure = None
    wall_start = time.perf_counter()
    try:
        for k in range(count):
            f = first + k
            ref = reference_at(f)
            t = time.perf_counter()
            action, target = policy.step(ref)
            inference_ms.append((time.perf_counter() - t) * 1000)
            io.step()
            next_ref = clip.window(f + 1)
            references.append(np.r_[next_ref.body_pos_w[0, 0, 0], next_ref.body_quat_w[0, 0, 0], next_ref.joint_pos[0, 0]])
            ze, te = error_metrics(io, next_ref)
            errors.append([ze, te])
            records.append((io.data.qpos.copy(), action.copy(), target.copy()))
            if view is not None:
                view.sync()
            if renderer is not None and k % 2 == 0:
                camera = mujoco.MjvCamera()
                camera.lookat[:] = io.data.qpos[:3]
                camera.distance = 2.8
                camera.azimuth = 130
                camera.elevation = -15
                renderer.update_scene(io.data, camera=camera)
                image = renderer.render()
                writer.append_data(image)
                if k == min(100, count - 1):
                    from PIL import Image

                    Image.fromarray(image).save(output.with_suffix(".png"))
            if ze > 0.25 or te > 0.8:
                failure = {
                    "step": k,
                    "reference_frame": f + 1,
                    "height_error_m": ze,
                    "tilt_error": te,
                }
                break
            if realtime:
                time.sleep(max(0, wall_start + (k + 1) * 0.02 - time.perf_counter()))
    finally:
        if view is not None:
            view.close()
        if writer is not None:
            writer.close()
            renderer.close()
        if stream is not None:
            stream.close()
    data = np.asarray([r[0] for r in records])
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output.with_suffix(".npz"),
        qpos=data,
        action=np.asarray([r[1] for r in records]),
        q_target=np.asarray([r[2] for r in records]),
        errors=np.asarray(errors),
        reference_qpos=np.asarray(references),
    )
    result = {
        "status": "PASS" if failure is None else "FAIL",
        "mode": "buffer_replay" if stream else "direct_replay",
        "motion": str(clip.path),
        "start_s": start,
        "requested_seconds": seconds,
        "completed_steps": len(records),
        "simulated_seconds": len(records) * 0.02,
        "failure": failure,
        "physics_dt_s": 0.005,
        "policy_dt_s": 0.02,
        "no_external_support": True,
        "mean_inference_and_observation_ms": float(np.mean(inference_ms)),
        "max_height_error_m": float(np.max(np.asarray(errors)[:, 0])),
        "max_tilt_error": float(np.max(np.asarray(errors)[:, 1])),
        "wall_seconds": time.perf_counter() - wall_start,
        "scope": "Single recorded reference, CPU MuJoCo, no live Pico or hardware validation",
    }
    write_json(output, result)
    return result


def stream_simulation(
    robot,
    *,
    connect=None,
    controller_connect=None,
    seconds=0,
    viewer=True,
    port=8080,
    autostart=False,
    output=None,
):
    from sim2real.rl_policy.controllers.pico import PicoController

    stream = MotionStream(robot, connect or CONFIG["motion_connect"])
    io = MuJoCoRobotIO(robot)
    controls = PicoController(
        connect=controller_connect or CONFIG["pico_controller_connect"]
    )
    view = viewer_for(robot, io, port) if viewer else None
    reset_event = False
    if view is not None:
        with view.server.gui.add_folder("IRMV simulation"):
            reset_button = view.server.gui.add_button("Reset to current reference")
            run_button = view.server.gui.add_button("Start policy")
            hold_button = view.server.gui.add_button("Freeze simulation")
            requested_gui_mode = None

            @reset_button.on_click
            def reset_to_reference(_):
                nonlocal reset_event
                reset_event = True

            @run_button.on_click
            def start_policy(_):
                nonlocal requested_gui_mode
                requested_gui_mode = "policy"

            @hold_button.on_click
            def hold_policy(_):
                nonlocal requested_gui_mode
                requested_gui_mode = "zero"

    # Load ONNX before taking the initialization frame; model loading must not
    # turn a fresh online reference into a stale starting pose.
    policy = TrackingPolicy(robot, io, stream.sample())
    initialized = False
    mode = "waiting"
    start = time.perf_counter()
    deadline = start
    steps = 0
    fps = None
    records, references, actions = [], [], []
    failure = None
    first_stamp = None
    max_age = 0.0
    print(
        "Waiting for an IRMV motion stream. A: reset/init, A+B: policy, B: hold. Simulation only.",
        flush=True,
    )
    try:
        while seconds <= 0 or time.perf_counter() - start < seconds:
            stamp = stream.latest_timestamp_ns
            if stamp is None:
                time.sleep(0.01)
                continue
            if first_stamp is None:
                first_stamp = stamp
            # Accumulate the future window before starting physics.
            if stamp - first_stamp < 300_000_000:
                time.sleep(0.01)
                continue
            ref = stream.sample()
            requested = controls.get_control_mode()
            if view is not None and requested_gui_mode is not None:
                requested = requested_gui_mode
                requested_gui_mode = None
            if reset_event:
                requested = "init"
                reset_event = False
            if not initialized or requested == "init":
                q = np.r_[
                    ref.body_pos_w[0, 0, 0],
                    ref.body_quat_w[0, 0, 0],
                    ref.joint_pos[0, 0],
                ]
                io.reset(q)
                policy.reset(ref)
                initialized = True
                mode = "policy" if autostart else "init"
                print(
                    f"Initialized simulation at current reference; mode={mode}",
                    flush=True,
                )
            if requested == "policy":
                policy.reset(ref)
                mode = "policy"
            elif requested == "zero":
                mode = "hold"
            age = max(0, (time.time_ns() - stamp) / 1e9)
            max_age = max(max_age, age)
            if mode == "policy":
                action, _ = policy.step(ref)
                if fps is None:
                    fps = InferenceFPS()
                report = fps.record(time.perf_counter_ns())
                if report:
                    print(format_fps(report), flush=True)
                io.step()
                records.append(io.data.qpos.copy())
                references.append(np.r_[ref.body_pos_w[0, 0, 0], ref.body_quat_w[0, 0, 0], ref.joint_pos[0, 0]])
                actions.append(action.copy())
                steps += 1
                ze, te = error_metrics(io, ref)
                if ze > 0.25 or te > 0.8:
                    failure = {"height_error_m": ze, "tilt_error": te, "step": steps}
                    mode = "fallen"
                    print(
                        f"Tracking failure; simulation frozen. Press A to reset: {failure}",
                        flush=True,
                    )
            else:
                fps = None
            if view is not None:
                view.sync()
            deadline += 0.02
            if deadline < time.perf_counter() - 0.1:
                deadline = time.perf_counter()
            time.sleep(max(0, deadline - time.perf_counter()))
    except KeyboardInterrupt:
        pass
    finally:
        stream.close()
        controls.close()
        if view is not None:
            view.close()
    result = {
        "status": "PASS" if steps > 0 and failure is None else "FAIL",
        "mode": "zmq_mujoco",
        "policy_steps": steps,
        "failure": failure,
        "final_control_mode": mode,
        "max_source_age_s": max_age,
        "wall_seconds": time.perf_counter() - start,
        "motion_step_0_delay_s": stream.delay_s,
        "current_f_delay_s": stream.delay_s + 0.02,
        "hardware_sdk_used": False,
    }
    output = Path(output or ROOT / "reports/stream.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output.with_suffix(".npz"), qpos=np.asarray(records),
        reference_qpos=np.asarray(references), action=np.asarray(actions), policy_dt_s=.02)
    write_json(output, result)
    return result
