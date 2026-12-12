"""Paired local seated-policy tests at the first sustained wheel-support loss."""
import argparse
from pathlib import Path

import torch

from fudan_recover import SIDE_ORDER
import train_fudan_tail_first_v11 as tail


def initial(factory, seed, n):
    src = tail.TailEnv(factory, n, seed, tail.CONFIG["ordered"], False)
    try:
        tail.vary_seated_starts(src, seed, None)
        src.forward()
        return src.capture(src.ids), int(src.e.pre_enable_wait.max())
    finally:
        src.e.close()


@torch.no_grad()
def run(factory, policy, state, wait, seed, variants, trigger=None):
    count = len(state["history"])
    env = tail.TailEnv(factory, count * len(variants), seed, tail.CONFIG["ordered"], False)
    env.restore(env.ids, state, env.ids % count)
    c = env.e.coordination_target_controller
    if trigger is not None:
        side = trigger[:, 0].repeat(len(variants))
        onset = trigger[:, 1].repeat(len(variants)) // 10 - 10
        offsets = env.e.tensor(variants).repeat_interleave(count, dim=0)
    support_run = torch.zeros_like(env.elapsed)
    long_support = support_run.clone()
    eligible = torch.zeros_like(env.done)
    loss_ms = torch.full_like(env.elapsed, -1)
    loss_side = torch.full_like(env.elapsed, -1)
    absent = support_run.clone()
    pending_time, pending_side = loss_ms.clone(), loss_side.clone()
    try:
        for _ in range(wait + 360):
            active = (env.e.phase > 0) & ~env.done
            targets = tail.action(policy, env)[:, SIDE_ORDER].clone()
            if trigger is not None:
                t = env.elapsed - onset
                gate = active & (t >= 0) & (t < 20) & (side >= 0) & (side <= 1)
                joints = (side.clamp(0, 1) * 3)[:, None] + torch.arange(3, device=env.device)
                delta = offsets * gate[:, None] / c.scale[joints]
                targets.scatter_add_(1, joints, delta)
            targets = targets.clamp(c.minimum, c.maximum)
            _, ended, _ = env.step(targets[:, SIDE_ORDER], tail.HORIZON)
            wheel, _, other = env.e._contact_values()
            near = env.wheel_ground_gap() <= .003
            loaded = near & (wheel >= .12)
            valid = active & ~ended & ~other
            dual = loaded.all(1) & valid
            support_run = torch.where(dual, support_run + 1, 0)
            long_support = torch.maximum(long_support, support_run)
            eligible |= (support_run >= 6) & (env.sequence.times[:, 0] >= 0)
            absent = torch.where(eligible & ~dual & valid, absent + 1, 0)
            first = (absent == 1) & (loss_ms < 0)
            side_now = torch.where(~loaded[:, 0], torch.where(~loaded[:, 1], 2, 0), 1)
            # Timestamp and side refer to the first of three consecutive absent samples.
            pending_time = torch.where(first, env.elapsed * 10, pending_time)
            pending_side = torch.where(first, side_now, pending_side)
            commit = (absent == 3) & (loss_ms < 0)
            loss_ms = torch.where(commit, pending_time, loss_ms)
            loss_side = torch.where(commit, pending_side, loss_side)
        rows = []
        for i in range(len(variants)):
            s = slice(i * count, (i + 1) * count)
            ts = env.sequence.times[s]
            rows.append(dict(variant=variants[i], loss_side=loss_side[s].tolist(),
                first_loss_ms=loss_ms[s].tolist(), bilateral_ms=((long_support[s]-1).clamp_min(0)*10).tolist(),
                transfer=(ts[:,1]>=0).tolist(), loaded_lift=(ts[:,2]>=0).tolist(),
                peak_share=(100*env.sequence.share_best[s]).tolist(), hip=((env.reason[s]&1)!=0).tolist(),
                clearance_mm=(1000*env.sequence.height_best[s]).tolist(), seat=env.seat[s].tolist()))
        return rows, torch.stack((loss_side, loss_ms), 1)
    finally:
        env.e.close()


def main():
    p = argparse.ArgumentParser()
    for name in ("out", "inputs", "checkpoint"):
        p.add_argument("--"+name, required=True, type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    assert tail.digest(a.inputs/"wheel_plant.json") == tail.PHYSICS and tail.digest(a.inputs/"starts.json") == tail.STARTS
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        factory = tail.setup(a.inputs, a.out)
        policy = tail.load_policy(a.checkpoint)
        offsets = [[0,0,0],[.07,0,0],[-.07,0,0],[0,.09,0],[0,-.09,0],[0,0,8],[0,0,-8]]
        batches = []
        for seed in (661073,661091):
            tail.status(a.out, "paired_test", seed=seed)
            state, wait = initial(factory, seed, 24)
            ref, events = run(factory, policy, state, wait, seed, offsets[:1])
            rows, _ = run(factory, policy, state, wait, seed, offsets, events)
            batches.append(dict(seed=seed, reference=ref[0], rows=rows))
            tail.save_json(a.out/"paired.json", dict(physics=tail.PHYSICS, checkpoint=tail.digest(a.checkpoint),
                                                    offsets_units=["hip_rad","knee_rad","wheel_rad_s"], batches=batches))
        tail.status(a.out,"paired_complete")

if __name__ == "__main__":
    main()
