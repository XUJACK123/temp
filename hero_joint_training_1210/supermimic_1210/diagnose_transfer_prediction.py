"""Measure which predicted signals change action rankings on development data."""

import argparse
import json
from pathlib import Path

import torch

from certify_transfer_wm import HORIZON, OPTIONS
from fit_transfer_contacts import TransferContactModel
from transfer_reward import TransferReward


@torch.no_grad()
def diagnose(model, tape, count):
    profile = TransferReward()
    state = tape["state"][0].float()
    frame = tape["history"][0, :, -32:].float()
    sources = dict(truth=None, predicted=None, true_load=[0, 1], true_gap=[4, 5],
                   true_pose=[3, 8, 9, 12, 13, 14], true_contacts=[0, 1, 4, 5, 6, 7],
                   true_guard=None, true_pose_and_contacts=list(range(15)))
    memory = {name: profile.initial_memory(state) for name in sources}
    totals = {name: state.new_zeros(len(state)) for name in sources}
    live = {name: torch.ones_like(state[:, 0], dtype=torch.bool) for name in sources}
    errors = []
    for tick in range(HORIZON):
        action, context = tape["action"][tick].float(), tape["state_context"][tick].float()
        state, frame, _, guard, _ = model(state, frame, action, context)
        truth = tape["next_state"][tick].float()
        actual_ended = tape["ended"][tick]
        teacher, *_ = model(tape["state"][tick].float(), tape["history"][tick, :, -32:].float(), action, context)
        valid = tape["live"][tick] & ~actual_ended
        model_load = (state[valid, :2] - truth[valid, :2]).abs().mean().item()
        teacher_load = (teacher[valid, :2] - truth[valid, :2]).abs().mean().item()
        gap = (state[valid, 4:6] - truth[valid, 4:6]).abs().mean().item() * 100.
        errors.append(dict(ms=10*(tick+1), load=model_load, teacher_forced_load=teacher_load, gap_mm=gap))
        for name, columns in sources.items():
            end = actual_ended if name in ("truth", "true_guard") else guard >= 0.
            if name == "truth":
                forecast = truth
            elif columns is None:
                forecast = state
            else:
                forecast = state.clone()
                forecast[:, columns] = truth[:, columns]
            parts, memory[name] = profile.whole_step(forecast, memory[name])
            totals[name] += .9975**tick * live[name] * torch.where(end, -.04, parts.sum(1))
            live[name] &= ~end
    pairs = torch.triu_indices(OPTIONS, OPTIONS, 1, device=state.device)
    def delta(x):
        return x.reshape(OPTIONS, count)[pairs[0]] - x.reshape(OPTIONS, count)[pairs[1]]
    actual = delta(totals.pop("truth"))
    decisive = actual.abs() > .006
    return dict(comparisons=int(decisive.sum()), error_by_horizon=errors,
                rank={name: float((delta(value)[decisive].sign() == actual[decisive].sign()).float().mean())
                      for name, value in totals.items()})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--weights", type=Path, required=True)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--seed", type=int, action="append", required=True)
    args = cli.parse_args()
    checkpoint = torch.load(args.weights, map_location="cuda", weights_only=True)
    for seed in args.seed:
        item = torch.load(args.data / f"seed_{seed}_branches.pt", map_location="cuda", weights_only=True)
        tape = item["tape"]
        model = TransferContactModel(tape["state"].shape[-1], tape["state_context"].shape[-1]).cuda()
        model.load_state_dict(checkpoint["model"])
        print(json.dumps(dict(seed=seed, **diagnose(model, tape, item["count"])), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
