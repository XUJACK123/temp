"""Time the real actor update at different imagined-rollout batch sizes."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

import torch

from fit_transfer_contacts import TransferGuardModel
from supermimic_dynamics import Value, update_actor
from train_hero_grounded_cycle import load_grounded_policy
from train_pure_rl import save_json
from transfer_reward import TransferReward


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "actor", "resume", "world", "data", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    args = cli.parse_args()
    parent, actor, resume, world, record = [torch.load(path, map_location="cuda", weights_only=True)
                                           for path in (args.parent, args.actor, args.resume, args.world, args.data)]
    tape = record["tape"]
    live = tape["live"] & (tape["state"][..., 3] >= .12) & (tape["state"][..., 3] <= .95)
    pool = {name: tape[name][live].float() for name in ("state", "history", "state_context")}
    sd, cd = pool["state"].shape[-1], pool["state_context"].shape[-1]
    wm = TransferGuardModel(sd, cd, world["certificate"]["limits"]).cuda()
    wm.load_state_dict(resume["world"])
    reference = load_grounded_policy(parent).eval().requires_grad_(False)
    initial = load_grounded_policy(actor).eval().requires_grad_(True)
    profile = TransferReward()
    initial_value = Value(sd, cd, memory_dim=profile.memory_dim).cuda()
    initial_value.load_state_dict(resume["value"])
    history = pool["history"][:256, None]
    rows = []
    for size in (256, 2048, 256):
        model, value = deepcopy(initial), deepcopy(initial_value)
        actor_opt = torch.optim.Adam(model.parameters(), lr=4.e-6)
        value_opt = torch.optim.Adam(value.parameters(), lr=8.e-5)
        actor_opt.load_state_dict(deepcopy(resume["actor_optimizer"]))
        value_opt.load_state_dict(deepcopy(resume["value_optimizer"]))
        rng = torch.Generator(device="cuda").manual_seed(504223)
        torch.cuda.reset_peak_memory_stats()
        try:
            for step in range(22):
                if step == 4:
                    torch.cuda.synchronize()
                    start = perf_counter()
                indices = torch.randint(len(pool["state"]), (size,), device="cuda", generator=rng)
                data = {name: item[indices, None] for name, item in pool.items()}
                data["memory"] = profile.initial_memory(data["state"])
                update_actor(model, reference, wm, value, actor_opt, value_opt, data, dict(history=history),
                             8, None, None, reward_profile=profile, anchor_weight=2.5, fit_value=True)
            torch.cuda.synchronize()
            seconds = perf_counter() - start
            rows.append(dict(batch=size, updates_per_second=18./seconds, trajectories_per_second=18.*size/seconds,
                             peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20))
        except torch.OutOfMemoryError:
            rows.append(dict(batch=size, out_of_memory=True))
        print(json.dumps(rows[-1]), flush=True)
        del model, value, actor_opt, value_opt
        torch.cuda.empty_cache()
    save_json(args.out, dict(phase="finished", measured_updates=18, rows=rows))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
