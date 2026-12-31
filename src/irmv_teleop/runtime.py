"""Local policy and physics advance together. No SDK connection or viewer clock."""

from contextlib import ExitStack
from threading import Event
import time

import mujoco
from scipy.spatial.transform import Rotation

from .motion import MotionClip
from .policy import TrackingPolicy
from .publish import live_reference
from .robot import Robot, MuJoCoRobotIO
from .sdk_producer import StandReference
from sim2real.utils.math import quat_conjugate, quat_mul


def viewer_for(robot, io, events, reset):
    from sim2real.utils.mjviser_viewer import MjviserMujocoViewer

    view = MjviserMujocoViewer(
        robot.model,
        io.data,
        label="IRMV V3",
        port=8080,
        tracked_body_id=robot.model.body("pelvis").id,
    )
    banner = view.server.gui.add_markdown("Waiting for simulation")
    events.display = lambda line: setattr(banner, "content", line)

    @view.server.gui.add_button("Reset simulation").on_click
    def request_reset(_):
        events.emit("REQUEST", "SIM", "reset", "INFO", "Simulation reset requested")
        reset.set()

    return view


def _set_reference_pose(qpos, root_position, sample, yaw_offset):
    # After the physics step, window index 1 is current. Undo the policy's
    # sim-to-reference yaw alignment, but keep changes in reference heading.
    qpos[:3] = root_position
    qpos[3:7] = quat_mul(quat_conjugate(yaw_offset), sample.body_quat_w[0, 1, 0])
    qpos[7:] = sample.joint_pos[0, 1]


class _ReferenceOverlay:
    def __init__(self, view):
        from mjviser.conversions import merge_geoms

        self.view = view
        model = view.model
        self.data = mujoco.MjData(model)
        # mjviser moves this world frame when the camera follows a body.
        self.frame = view.server.scene.add_frame(
            f"{view.scene.fixed_bodies_frame.name}/reference",
            show_axes=False,
            visible=False,
        )
        self.meshes = {}
        for body_id in range(1, model.nbody):
            body = model.body(body_id)
            start = body.geomadr[0]
            geoms = [
                i for i in range(start, start + body.geomnum[0])
                if model.geom_rgba[i, 3] > 0
            ]
            if not geoms:
                continue
            mesh = merge_geoms(model, geoms)
            self.meshes[body_id] = view.server.scene.add_mesh_simple(
                f"{self.frame.name}/{body.name}",
                mesh.vertices,
                mesh.faces,
                color=(20, 190, 255),
                opacity=0.4,
                cast_shadow=False,
                receive_shadow=False,
            )

    def sync(self, sample, yaw_offset):
        view, data = self.view, self.data
        _set_reference_pose(data.qpos, view.data.qpos[:3], sample, yaw_offset)
        mujoco.mj_kinematics(view.model, data)
        with view.server.atomic():
            view.sync()
            for body_id, mesh in self.meshes.items():
                mesh.position = data.xpos[body_id]
                mesh.wxyz = data.xquat[body_id]
            self.frame.visible = True


def _tracking_error(io, ref):
    pos, quat = ref.body_pos_w[0, 0, 0], ref.body_quat_w[0, 0, 0]
    z = abs(float(pos[2] - io.data.qpos[2]))
    tilt = Rotation.from_quat([quat, io.data.qpos[3:7]], scalar_first=True).as_matrix()[
        :, 2, 2
    ]
    if z > 0.25 or abs(tilt[0] - tilt[1]) > 0.8:
        return f"Simulation tracking failed: height error {z:.3f} m, vertical alignment error {abs(tilt[0] - tilt[1]):.3f}."


def run_sim(*, policy, motion, stand_only, viewer, seconds, events, show_reference=False):
    robot = Robot(policy)
    clip = MotionClip(robot, motion) if motion else None
    io = MuJoCoRobotIO(robot)
    reset = Event()
    ticks = frame = 0
    timed_ticks = max(1, round(seconds * 50)) if seconds else None
    if clip and (len(clip) < 13 or (timed_ticks and timed_ticks > len(clip) - 12)):
        raise ValueError(
            "Motion too short for requested ticks plus 12-frame comparison window"
        )
    with ExitStack() as stack:
        stream = (
            None
            if clip or stand_only
            else stack.enter_context(live_reference(robot, events))
        )
        view = viewer_for(robot, io, events, reset) if viewer else None
        if view:
            stack.callback(view.close)
        overlay = _ReferenceOverlay(view) if view and show_reference else None
        paced = bool(stream or view)
        health = events.monitor
        start = deadline = time.monotonic()
        frozen = False
        last_generation = None
        controller = None
        reference = StandReference(robot, dict(zip(robot.names, robot.q0)), stream)
        if clip:
            io.reset(*clip.state(0))
        events.emit(
            "STATE",
            "SIM",
            "start",
            "INFO",
            "Motion replay started" if clip else "Standing",
        )
        while True:
            if seconds and (
                time.monotonic() - start >= seconds
                if stream or frozen
                else ticks >= timed_ticks
            ):
                break
            if stream:
                stream.check()
            if reset.is_set():
                reset.clear()
                frame = 0
                if clip:
                    io.reset(*clip.state(0))
                else:
                    io.reset(robot.default_qpos)
                frozen = False
                last_generation = None
                events.emit("STATE", "SIM", "reset", "INFO", "Simulation reset")
            if frozen:
                time.sleep(0.02)
                continue
            if clip:
                if frame >= len(clip) - 12:
                    break
                generation, sample = 0, clip.window(frame)
            else:
                generation, sample = reference.fresh_sample(
                    time.time_ns(), time.monotonic_ns()
                )
            if sample is None:
                if last_generation is not None:
                    health.suspend("CONTROL")
                    last_generation = None
                    events.emit(
                        "STATE",
                        "SIM",
                        "paused",
                        "INFO",
                        "Simulation paused: no usable live reference",
                    )
                time.sleep(0.005)
                continue
            if generation != last_generation:
                if controller is None:
                    controller = TrackingPolicy(robot, io, sample)
                else:
                    controller.reset(sample)
                if reference.live:
                    events.emit("STATE", "SIM", "live", "INFO", "PICO tracking started")
                last_generation = generation
                deadline = time.monotonic()
            if stream:
                health.start("CONTROL", time.monotonic_ns())
                health.stage = "ONNX inference"
            controller.step(sample)
            if stream:
                stream.check()
                with reference.reference_guard(
                    generation, time.time_ns(), time.monotonic_ns()
                ) as ready:
                    if not ready:
                        last_generation = None
                        health.suspend("CONTROL")
                        continue
                    io.step()
                health.observe("CONTROL", time.monotonic_ns())
                health.stage = "simulation pacing"
            else:
                io.step()
            reference.last_sent_generation = generation
            ticks += 1
            frame += 1
            error = _tracking_error(io, clip.window(frame) if clip else sample)
            if error:
                if not view:
                    raise RuntimeError(error)
                events.emit("HEALTH", "SIM", "tracking", "ERROR", error)
                health.suspend("CONTROL")
                frozen = True
            if view:
                mujoco.mj_kinematics(robot.model, io.data)
                if overlay:
                    overlay.sync(sample, controller.offset)
                else:
                    view.sync()
            if paced:
                deadline += 0.02
                now = time.monotonic()
                if deadline > now:
                    time.sleep(deadline - now)
                else:
                    deadline = now
        return dict(
            status="FAIL" if frozen else "PASS",
            policy_steps=ticks,
            physics_steps=4 * ticks,
        )
