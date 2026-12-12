"""Render both views of the captured Warp rise, using its recorded states."""

import argparse
import json
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont


BLUE = "#63d8ff"
ORANGE = "#ffb469"
TEXT = "#eaf1f5"
MUTED = "#b8c6d1"


def draw_video(out):
    raw = np.load(out / "replay.npz")
    report = json.loads((out / "diagnosis.json").read_text())
    model = mj.MjModel.from_binary_path(str(out / "frozen_visual.mjb"))
    data = mj.MjData(model)
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, 530)
    model.vis.global_.offheight = max(model.vis.global_.offheight, 370)
    model.vis.headlight.ambient[:] = [.47, .47, .47]
    model.vis.headlight.diffuse[:] = [.76, .76, .76]
    for i in range(model.ngeom):
        name = (model.geom(i).name + model.body(int(model.geom_bodyid[i])).name).lower()
        if model.geom(i).name == "floor":
            model.geom_rgba[i] = [.38, .43, .49, 1.]
        elif "right" in name or name.startswith(("r0_link", "r1_link")):
            model.geom_rgba[i] = [.12, .64, .91, 1.]
        elif "left" in name or name.startswith(("l0_link", "l1_link")):
            model.geom_rgba[i] = [.96, .51, .17, 1.]
    font = {s: ImageFont.truetype("/mnt/c/Windows/Fonts/msyh.ttc", s) for s in (16, 19, 22, 32)}
    opt = mj.MjvOption()
    opt.geomgroup[2] = 0
    base = model.body("base_link").id
    points = model.geom_pos[model.geom_bodyid == base]
    limits = np.stack((points.min(0), points.max(0) + [0., 0., .025])).T
    corners = np.array([[x, y, z] for x in limits[0] for y in limits[1] for z in limits[2]])
    edges = [(i, i ^ mask) for i in range(len(corners)) for mask in (1, 2, 4) if (i ^ mask) > i]
    cams = []
    for azimuth, elevation in ((98, -5), (-37, -2)):
        cam = mj.MjvCamera()
        mj.mjv_defaultCamera(cam)
        cam.distance, cam.azimuth, cam.elevation = .94, azimuth, elevation
        cams.append(cam)

    ms = raw["ms"]
    boundary = raw["frames"]
    replay_title = "原始轨迹重现" if report["exact_reproduction"] else "同初态重跑 · 接触时序略有变化"
    k = model.nq + model.nv
    sub = report["warp"]
    tm = np.array([r["ms"] for r in sub])
    forces = np.array([r["loads_bw"] for r in sub])
    gaps = np.array([r["gap_mm"] for r in sub])
    event = report["events"]["warp"]["both_below_0p02_bw_ms"]
    timeline = [(t, "完整起身尝试 · 0.25×") for t in np.arange(0, 1230, 1000*.25/30)]
    timeline.extend((t, "失载局部慢放 · 0.07×") for t in np.arange(965, 1160, 1000*.07/30))
    timeline.extend([(event, "定格 · 双轮载荷低于 2% 体重")] * 25)

    target = out / "hero_minute10_case25_replay.mp4"
    temporary = target.with_suffix(".partial.mp4")
    encoder = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", "1120x720", "-framerate", "30", "-i", "-", "-c:v", "libx264", "-preset", "fast",
               "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)]
    with mj.Renderer(model, height=370, width=530) as renderer, subprocess.Popen(encoder, stdin=subprocess.PIPE) as writer:
        for t, title in timeline:
            pose = [np.interp(t, ms, boundary[:, i]) for i in range(model.nq)]
            if tm[0] <= t <= tm[-1]:
                pose = [np.interp(t, tm, raw["qpos"][:, i]) for i in range(model.nq)]
            data.qpos[:] = pose
            mj.mj_normalizeQuat(model, data.qpos)
            mj.mj_forward(model, data)
            loads = [np.interp(t, tm, forces[:, i]) if tm[0] <= t <= tm[-1] else
                     np.interp(t, ms, boundary[:, k+1+i]) for i in range(2)]
            ground = [np.interp(t, tm, gaps[:, i]) if tm[0] <= t <= tm[-1] else
                      np.interp(t, ms, boundary[:, k+3+i]) for i in range(2)]
            height = np.interp(t, ms, boundary[:, k])
            image = Image.new("RGB", (1120, 720), "#11202c")
            draw = ImageDraw.Draw(image)
            draw.text((24, 12), f"Hero · {replay_title}", font=font[32], fill=TEXT)
            draw.text((28, 58), f"{title}    |    仿真时间 {t:07.1f} ms    |    腹高 {height:5.1f} mm", font=font[22], fill=MUTED)
            for x, cam, name in zip((20, 570), cams, ("侧视", "斜前视"), strict=True):
                cam.lookat[:] = [pose[0], pose[1], max(.13, min(.22, pose[2]-.04))]
                renderer.update_scene(data, camera=cam, scene_option=opt)
                outline = corners @ data.xmat[base].reshape(3, 3).T + data.xpos[base]
                scene = renderer.scene
                for start, end in edges:
                    geom = scene.geoms[scene.ngeom]
                    mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                                    np.eye(3).ravel(), np.array([.57, .73, .81, .75]))
                    mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_CAPSULE, .0013, outline[start], outline[end])
                    scene.ngeom += 1
                image.paste(Image.fromarray(renderer.render()), (x, 96))
                draw.rounded_rectangle((x+12, 108, x+88, 139), 4, fill="#142431")
                draw.text((x+20, 111), name, font=font[16], fill=TEXT)

            for i, (name, color) in enumerate((("右轮", BLUE), ("左轮", ORANGE))):
                x = 28 + 550*i
                draw.text((x, 476), f"{name}   载荷 {loads[i]*100:6.1f}% 体重   离地间隙 {ground[i]:+6.2f} mm",
                          font=font[22], fill=color)
            plot = (65, 553, 1070, 655)
            lo, hi = 980, 1130
            xp = lambda value: plot[0]+(value-lo)/(hi-lo)*(plot[2]-plot[0])
            yp = lambda value: plot[3]-min(1.7, max(0., value))/1.7*(plot[3]-plot[1])
            draw.rectangle(plot, fill="#1a2a36", outline="#567080")
            draw.rectangle((xp(1010), plot[1], xp(1080), plot[3]), fill="#243d3c")
            draw.text((plot[0], 522), "轮地法向载荷   ·   背景色用于对齐原日志的 1010–1080 ms", font=font[19], fill=TEXT)
            for value in (0., .5, 1., 1.5):
                draw.line((plot[0], yp(value), plot[2], yp(value)), fill="#395263")
                draw.text((14, yp(value)-8), f"{value:.1f}", font=font[16], fill=MUTED)
            shown = (tm >= lo) & (tm <= hi)
            for i, color in enumerate((BLUE, ORANGE)):
                draw.line([(xp(s), yp(v)) for s, v in zip(tm[shown], forces[shown,i], strict=True)], fill=color, width=3)
            draw.line((xp(event), plot[1], xp(event), plot[3]), fill="#ff7780", width=2)
            if lo <= t <= hi:
                draw.line((xp(t), plot[1], xp(t), plot[3]), fill=TEXT, width=2)
            for stamp in (980, 1010, 1040, 1070, 1100, 1130):
                draw.text((xp(stamp)-19, 660), str(stamp), font=font[16], fill=MUTED)
            draw.text((65, 690), "横轴为仿真时间（ms）。红线标出本次回放双轮载荷均低于 2% 体重的时刻。", font=font[16], fill=MUTED)
            writer.stdin.write(image.tobytes())
        writer.stdin.close()
        if writer.wait() != 0:
            raise RuntimeError("ffmpeg failed to encode the replay")
    temporary.replace(target)
    print(target, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    draw_video(parser.parse_args().out)
