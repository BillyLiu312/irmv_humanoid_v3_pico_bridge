"""Render recorded ONNX bridge physics beside the actual consumed references."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from irmv_teleop.paths import CONFIG, ROOT, ROBOT, SCENE, POLICY, sha256, write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seconds", type=float, default=6)
    ap.add_argument("--output-dir", type=Path)
    args = ap.parse_args()
    out = args.output_dir or ROOT / "reports" / (CONFIG["run_id"] + "_visualization")
    out.mkdir(parents=True, exist_ok=True)
    tree = ET.parse(SCENE)
    xml = tree.getroot()
    xml.find("compiler").set("meshdir", str(ROBOT / "meshes"))
    visual = xml.find("visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="720")
    ET.SubElement(visual, "headlight", ambient=".45 .45 .45", diffuse=".55 .55 .55")
    m = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    data = mujoco.MjData(m)
    renderer = mujoco.Renderer(m, width=640, height=420)
    opt = mujoco.MjvOption()
    opt.geomgroup[3] = False
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 2.7, 135, -15
    visual_geoms = m.geom_group == 2
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    rows = []
    modes = [("validate_direct", "Direct ONNX replay"), ("validate_buffer", "Buffered ONNX replay"),
             ("validate_stream_replay", "TCP replay -> buffer -> ONNX"),
             ("validate_stream_synthetic", "Body FK -> GMR IK -> TCP -> ONNX")]
    for stem, label in modes:
        metadata = ROOT / "reports" / (stem + ".json")
        result = json.loads(metadata.read_text())
        assert result["status"] == "PASS" and result["failure"] is None
        recording = metadata.with_suffix(".npz")
        with np.load(recording) as raw:
            actual = raw["qpos"]
            reference = raw["reference_qpos"]
        assert actual.shape == reference.shape and actual.shape[1] == 32
        assert np.isfinite(actual).all() and np.isfinite(reference).all()
        count = min(len(actual), round(args.seconds * 50))
        assert count >= round(args.seconds * 50)
        video = out / (stem + ".mp4")
        command = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x520",
            "-r", "25", "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-threads", "2",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]
        pipe = subprocess.Popen(command, stdin=subprocess.PIPE)
        for frame in range(0, count, 2):
            canvas = Image.new("RGB", (1280, 520), "white")
            draw = ImageDraw.Draw(canvas)
            draw.text((12, 8), label+f" | IRMV description aligned | t={frame*.02:.2f}s", font=font, fill="#263447")
            for panel, q in enumerate((actual[frame], reference[frame])):
                data.qpos[:] = q
                mujoco.mj_forward(m, data)
                camera.lookat[:] = [q[0], q[1], .65]
                m.geom_rgba[visual_geoms] = [.64, .67, .72, 1] if panel == 0 else [.12, .43, .86, 1]
                renderer.update_scene(data, camera=camera, scene_option=opt)
                canvas.paste(Image.fromarray(renderer.render()), (panel*640, 64))
                draw.rectangle((panel*640, 38, panel*640+639, 63), fill="#e8edf4")
                draw.text((panel*640+12, 40), "ONNX + MuJoCo physics" if panel == 0 else "Consumed reference", font=small, fill="#263447")
            draw.text((12, 492), "Policy 50 Hz | physics 200 Hz | actual bridge recording | no live Pico or hardware capture", font=small, fill="#263447")
            if frame == count//4*2:
                canvas.save(out / (stem+".png"))
            pipe.stdin.write(np.asarray(canvas).tobytes())
        pipe.stdin.close()
        assert pipe.wait() == 0
        subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(video), "-f", "null", "-"], check=True)
        rows.append({"mode": stem, "label": label, "seconds": count/50, "frames": len(range(0, count, 2)),
            "video": video.name, "sha256": sha256(video), "recording_sha256": sha256(recording), "metadata_sha256": sha256(metadata),
            "full_decode": "PASS", "physics_result": result})
    renderer.close()
    listing = out / "concat.txt"
    listing.write_text("".join("file '"+r["video"]+"'\n" for r in rows))
    montage = out / "bridge_montage.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
        "-c", "copy", "-movflags", "+faststart", str(montage)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(montage), "-f", "null", "-"], check=True)
    result = {"status": "PASS", "run_id": CONFIG["run_id"], "policy_sha256": sha256(POLICY),
        "robot_urdf_sha256": sha256(ROBOT / "urdf/irmv_humanoid_train.urdf"), "clips": rows,
        "montage": montage.name, "montage_sha256": sha256(montage), "montage_seconds": sum(r["seconds"] for r in rows),
        "scope": "Actual bridge ONNX/MuJoCo direct, buffered and TCP replay plus synthetic body-to-IK reference. No live Pico or robot validation."}
    write_json(out / "validation.json", result)
    cards = "".join('<h2>'+r['label']+'</h2><video controls preload="metadata" src="'+r['video']+'"></video>' for r in rows)
    (out / "index.html").write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><style>body{font:16px system-ui;max-width:1280px;margin:30px auto;line-height:1.7}video{width:100%}</style><h1>IRMV '+CONFIG["run_id"]+' Pico bridge 仿真验证</h1><p>左侧为新 ONNX 驱动的 MuJoCo 仿真，右侧为桥接实际消费的参考。合成输入由机器人 FK 生成，经 GMR IK 和 TCP 传输；这不是实际 Pico 人体采集。</p><video controls src="bridge_montage.mp4"></video>'+cards+'<p><a href="validation.json">验证记录</a></p></html>')
    print(json.dumps({"status": "PASS", "visualization": str(out / "index.html"), "montage": str(montage), "seconds": result["montage_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
