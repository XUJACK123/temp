"""Animate the original saved 10 ms telemetry for seed 507101, case 25."""

import argparse
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def render(run, output):
    source = run / "review_507101"
    with np.load(source / "seed_507101.npz") as capture, np.load(source / "sync.npz") as sync:
        case = 4*36 + 24
        trace = capture["samples"][case]
        skew = sync["skew_mm"][case]
    rows = (trace[:, 0] >= 940) & (trace[:, 0] <= 1160) & (trace[:, 1] > 0)
    trace, skew = trace[rows], skew[rows]
    time = trace[:, 0]
    output.parent.mkdir(parents=True, exist_ok=True)
    video = output.with_suffix(".partial.mp4")
    width, height = 1120, 760
    font = {s: ImageFont.truetype("/mnt/c/Windows/Fonts/msyh.ttc", s) for s in (16, 19, 23, 32)}
    right, left, neutral, white = "#69dcff", "#ffb974", "#beced9", "#f0f5f8"
    stop = 1090
    frames = [*np.repeat(np.arange(len(time)), 9), *np.repeat(np.flatnonzero(time == stop)[0], 39)]
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
           "-r", "30", "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(video)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as pipe:
        for index in frames:
            t, _, _, belly, _, _, right_gap, left_gap, right_load, left_load, roll, pitch, *_ = trace[index]
            canvas = Image.new("RGB", (width, height), "#12212d")
            d = ImageDraw.Draw(canvas)
            d.text((26, 16), "Hero · 10 分钟版 · 70 ms 保载原始记录", font=font[32], fill=white)
            d.text((28, 66), "第 25 个初态 · 原始仿真采样间隔 10 ms · 蓝色右轮，橙色左轮", font=font[19], fill=neutral)
            d.text((28, 106), f"时间 {t:4.0f} ms   腹高 {belly:5.1f} mm   俯仰 {np.degrees(pitch):+5.1f}°   横滚 {np.degrees(roll):+5.1f}°   轮心错位 {skew[index]:5.1f} mm",
                   font=font[23], fill=white)

            def plot(y, title, curves, limits, ticks):
                x0, x1, y0, y1 = 76, 1067, y+35, y+169
                px = lambda v: x0 + (v-time[0])/(time[-1]-time[0])*(x1-x0)
                py = lambda v: y1 - (v-limits[0])/(limits[1]-limits[0])*(y1-y0)
                d.text((x0, y), title, font=font[19], fill=white)
                d.rectangle((x0,y0,x1,y1), fill="#1a2d3b")
                d.rectangle((px(1010),y0,px(1080),y1), fill="#294742")
                for value in ticks:
                    d.line((x0, py(value), x1, py(value)), fill="#456170")
                    d.text((19, py(value)-10), str(value), font=font[16], fill=neutral)
                for values,color in curves:
                    points = [(px(s),py(v)) for s,v in zip(time, values, strict=True)]
                    d.line(points, fill=color, width=3)
                    d.ellipse((px(t)-5, py(values[index])-5,px(t)+5,py(values[index])+5), fill=color)
                d.line((px(stop),y0,px(stop),y1), fill="#ff7884", width=2)
                d.line((px(t),y0,px(t),y1), fill=white, width=2)
                for value in (940, 980, 1010, 1050, 1080, 1090, 1120, 1160):
                    d.text((px(value)-18,y1+4), str(value), font=font[16], fill=neutral)

            plot(154, f"双轮法向载荷（体重比）    右 {right_load:.2f}    左 {left_load:.2f}",
                 ((trace[:, 8], right), (trace[:, 9], left)), (0., 1.5), (0., .5, 1., 1.5))
            plot(355, f"轮地间隙（mm）    右 {right_gap:+.2f}    左 {left_gap:+.2f}",
                 ((trace[:, 6], right), (trace[:, 7], left)), (-5., 120.), (0, 30, 60, 90, 120))
            plot(556, "腹高（mm）", ((trace[:, 3], "#bedfbf"),), (45., 230.), (50, 100, 150, 200))
            d.text((640, 555), "绿区为原始 70 ms 保载段。红线为首次两轮同时读零。", font=font[16], fill=neutral)
            pipe.stdin.write(canvas.tobytes())
        pipe.stdin.close()
        if pipe.wait() != 0:
            raise RuntimeError("ffmpeg failed to encode source telemetry")
    video.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.run, args.output)
