"""Capture and render same-start Warp replays for the original and 30-minute policies."""

import argparse
import hashlib
from pathlib import Path
import subprocess
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from fudan_lift_video_1204 import render
from screen_hero_grounded_checkpoints import review_paired, support_case
from train_fudan_tail_first import height_points
from train_hero_fold_1207 import digest, ref_data, setup
from train_hero_grounded_cycle import load_grounded_policy
from train_pure_rl import save_json


class VideoTrace:
    def __init__(self, folder, case, group_size, final_group):
        self.folder = folder
        self.indices = (case, group_size * final_group + case)
        self.samples = []

    def begin(self, env):
        self.indices = env.ids.new_tensor(self.indices)
        self.origin = height_points(env.e)[self.indices, 0].clone()
        model = env.e.mj
        mujoco.mj_saveModel(model, str(self.folder / "frozen_visual.mjb"), None)

    def sample(self, env, enabled):
        e = env.e
        i = self.indices
        wheel, belly, _ = e._contact_values()
        height = e._clearance()
        tail = height_points(e)[i, 0] - self.origin
        frame = torch.column_stack((e.qpos[i], env.elapsed[i] * 10, height[i] * 1000., wheel[i] * 100.,
                                    env.belly_share()[i] * 100., tail * 1000., belly[i], enabled[i], env.reason[i]))
        self.samples.append(frame)

    def finish(self, seed):
        tracks = torch.stack(self.samples, 1).cpu().numpy()
        np.savez_compressed(self.folder / "seated_trace.npz", before=tracks[0], after=tracks[1])


def choose_case(raw_folder, seed, *, prioritize_high):
    with np.load(raw_folder / f"seated_{seed}" / f"seed_{seed}.npz") as series:
        cases = series["samples"].reshape(8, 36, -1, 15)
        seats = series["seats"].reshape(8, 36)
    original = [support_case(int(seat), row) for seat, row in zip(seats[0], cases[0], strict=True)]
    final = [support_case(int(seat), row) for seat, row in zip(seats[-1], cases[-1], strict=True)]

    def key(i):
        a, b = original[i], final[i]
        if prioritize_high:
            return b["high_ms"], a["low_ms"], -i
        return (a["low_ms"] >= 100 and b["first_high_ms"] is not None,
                a["low_ms"] - b["low_ms"], -i)

    pick = max(range(36), key=key)
    return pick, original[pick], final[pick]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "checkpoint", "run", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    paths = (args.checkpoint, args.checkpoint, *(args.run / f"minute_{i:02d}.pt" for i in range(5, 31, 5)))
    configs = [torch.load(path, map_location="cuda", weights_only=True) for path in paths]
    plant = args.root / "motor_envelope_1208" / "candidate_frozen"
    physics = digest(plant / "wheel_plant.json")
    if any(config["physics"] != physics for config in configs):
        raise ValueError("Video checkpoints must share frozen physics")
    actors = [load_grounded_policy(config).eval() for config in configs]
    factory = setup(plant, args.out)
    ref = ref_data(args.root / "calibration", "held")
    source = args.run / "final_review"
    clips = []
    summaries = []
    for seed, prioritize_high, subtitle in (
        (502251, True, "例 1 · 第 30 分钟策略在本批高位保载最长"),
        (502257, False, "例 2 · 原 #103 的双轮承重保持更久"),
    ):
        case, baseline, final = choose_case(source, seed, prioritize_high=prioritize_high)
        output = args.out / f"case_{seed}"
        output.mkdir(exist_ok=False)
        trace = VideoTrace(output, case, 36, len(actors)-1)
        review_paired(factory, ref, actors, configs, seed, 250, trace)
        info = dict(title="Hero 起身 · 第 30 分钟检查点",
                    subtitle=subtitle+" · 同一坐姿初态 · 0.3 倍速 · 蓝色右轮、橙色左轮",
                    lane_titles=["左：原始 #103", "右：SuperMimic 第 30 分钟"],
                    seat=baseline["seat"], seed=seed, case=case+1, output_stem="replay",
                    physics=physics, original_metrics=baseline, minute_30_metrics=final,
                    source_sha256=[hashlib.sha256(path.read_bytes()).hexdigest() for path in (paths[0], paths[-1])])
        save_json(output / "seated_video.json", info)
        summaries.append(info)
        print(seed, case+1, baseline["low_ms"], final["low_ms"], final["high_ms"], flush=True)
        render(SimpleNamespace(out=output))
        clips.append(output / "replay.mp4")
    concat = args.out / "clips.txt"
    concat.write_text("".join(f"file '{path.relative_to(args.out).as_posix()}'\n" for path in clips), encoding="utf-8")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(concat),
                    "-c", "copy", "-movflags", "+faststart", str(args.out / "hero_minute30_comparison.mp4")], check=True)
    save_json(args.out / "comparison_cases.json", dict(cases=summaries))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
