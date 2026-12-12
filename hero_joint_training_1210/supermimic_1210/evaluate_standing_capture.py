"""Compare retained standing from matched, already-loaded states after a seated evaluation."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hero_grounded_wm import model_state
from probe_hero_grounded_handoff import configure
from train_hero_fold_1207 import digest, ref_data, setup
from train_hero_grounded_cycle import GroundedRise, load_grounded_policy
from train_pure_rl import save_json
from train_support_campaign import load_residual
from train_support_handoff import StandingHandoff, handoff_scale
from train_support_reward_ab import AUTHORITY, BLEND_TICKS, blend_support, still_live
from warp_support_reward import dual_support


def short_ages(rows, count):
    """Spread fixed checks over the bank's approach height range."""
    ordered = sorted(rows, key=lambda row: row["event"]["height_mm"])
    indices = np.linspace(0, len(ordered)-1, min(len(ordered), count)).round().astype(int)
    return [ordered[i] for i in indices]


def review(factory, ref, config, original, residuals, snapshots, steps, handoffs=()):
    count = len(snapshots)
    groups = ("parent", "parent_repeat", *residuals)
    env = GroundedRise(factory, count*len(groups), 512501, ref)
    try:
        configure(env, config)
        env.e.gyro_noise = 0.
        bank = {k: torch.stack([row["state"][k] for row in snapshots]) for k in snapshots[0]["state"]}
        picks = env.ids.remainder(count)
        env.restore(env.ids, bank, picks)
        env.elapsed[:] = torch.stack([row["progress"]["elapsed"] for row in snapshots])[picks]
        env.seat[:] = env.ids.new_tensor([row["event"]["seat"]-1 for row in snapshots])[picks]
        env.init_geometry()
        initial = model_state(env)
        if not bool(dual_support(initial).all()):
            raise ValueError("A selected near-standing state restored without both wheels carrying")
        streak = torch.stack([row["streak"] for row in snapshots])[picks]-1
        blend = (torch.stack([row["blend"] for row in snapshots])[picks]-1).clamp_min(0)
        local = torch.zeros_like(env.ids)
        longest = local.clone()
        high_run = local.clone()
        high_best = local.clone()
        first_lost = env.ids.new_full((env.n,), -1)
        ended_at = first_lost.clone()
        deadlines = env.elapsed.clone()+steps
        target = float(env.e.height)
        complete = StandingHandoff(env.ids[:count])
        for tick in range(steps):
            live = still_live(env)
            pre = model_state(env)
            streak, blend = blend_support(pre, live, streak, blend)
            h = env.history.flatten(1)
            action = original.actor(h)[0].tanh()
            for j, (name, actor) in enumerate(residuals.items(), 2):
                take = slice(j*count, (j+1)*count)
                correction = (AUTHORITY / BLEND_TICKS)*blend[take, None]*actor.actor(h[take])[0].tanh()
                if name in handoffs:
                    correction = correction*handoff_scale(pre[take])
                elif name == "complete_handoff":
                    correction = correction*complete.scale(pre[take], live[take] & (blend[take]>0))
                action[take] = (action[take] + correction).clamp(-1., 1.)
            _, ended, _ = env.step(action, deadlines)
            physical = model_state(env)
            height = physical[:, 3]*.10
            held = dual_support(physical) & live & ~ended
            high = held & (height >= .080)
            upright = (high & ((height-target).abs() <= .025) &
                       (physical[:, 8:10].abs().amax(-1) <= .13962634) &
                       (physical[:, 13:15].abs().amax(-1) <= .05))
            high_run = (high_run+1)*high
            high_best = torch.maximum(high_best, high_run)
            local = (local+1)*upright
            longest = torch.maximum(longest, local)
            first_lost = torch.where(live & ~held & (first_lost<0), (tick+1)*10, first_lost)
            ended_at = torch.where(ended & (ended_at<0), (tick+1)*10, ended_at)
            if tick%25==24 and bool(env.done.all()):
                break
        metrics = torch.stack(((high_best-1).clamp_min(0)*10, (longest-1).clamp_min(0)*10, first_lost, ended_at, env.reason), -1)
        metrics = metrics.reshape(len(groups), count, 5).cpu().numpy()
        summary = {}
        for name, (high, stand, lost, ended, reason) in zip(groups, metrics.transpose(0, 2, 1), strict=True):
            summary[name] = dict(high_max_ms=int(high.max()), quiet_max_ms=int(stand.max()),
                                 quiet_median_ms=float(np.median(stand)), quiet_1s=int((stand>=1000).sum()),
                                 quiet_10s=int((stand>=10000).sum()), stopped=int((ended>=0).sum()),
                                 quiet_by_start_ms=stand.tolist(), first_loss_by_start_ms=lost.tolist(), reasons=reason.tolist())
        return dict(scope="restored loaded snapshots", cases=count, test_ms=steps*10, target_mm=target*1000,
                    checkpoints=summary, source_heights_mm=[row["event"]["height_mm"] for row in snapshots])
    finally:
        env.e.close()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "checkpoint", "residual", "starts", "run"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--steps", type=int, default=1250)
    cli.add_argument("--count", type=int, default=18)
    cli.add_argument("--paired-handoff", action="store_true")
    args = cli.parse_args()
    results = {} if args.paired_handoff else json.loads((args.run / "result.json").read_text(encoding="utf-8"))
    config = torch.load(args.checkpoint, map_location="cuda", weights_only=True)
    source = torch.load(args.starts, map_location="cuda", weights_only=True)
    plant = args.root / "motor_envelope_1208/candidate_frozen"
    if config["physics"] != digest(plant / "wheel_plant.json") or config["physics"] != source["physics"]:
        raise ValueError("The near-standing audit requires the training physics")
    snapshots = short_ages([row for row in source["starts"] if row["event"]["phase"] == "standing"], args.count)
    names = ("initial", *results.get("checkpoints", ()))
    paths = (args.residual, *(args.run / f"{name}.pt" for name in names[1:]))
    models = {name: load_residual(path, config["physics"])[0] for name, path in zip(names, paths, strict=True)}
    handoffs = ()
    if args.paired_handoff:
        models["handoff"] = models["initial"]
        models["complete_handoff"] = models["initial"]
        handoffs = ("handoff",)
    report = review(setup(plant, args.run), ref_data(args.root / "calibration", "held"), config,
                    load_grounded_policy(config).eval(), models, snapshots, args.steps, handoffs)
    name = "standing_handoff_probe.json" if args.paired_handoff else "standing_snapshot_review.json"
    save_json(args.run / name, report)
    for name, row in report["checkpoints"].items():
        print(name, {key: val for key,val in row.items() if not isinstance(val,list)}, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        main()
