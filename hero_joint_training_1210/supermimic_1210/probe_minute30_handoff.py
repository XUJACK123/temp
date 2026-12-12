"""Check a simulation-only handoff after the original policy establishes wheel support."""

import argparse
from pathlib import Path

import numpy as np
import torch

from screen_hero_grounded_checkpoints import SupportTrace, review_paired, support_case
from train_hero_fold_1207 import digest, ref_data, setup
from train_hero_grounded_cycle import load_grounded_policy
from train_pure_rl import save_json


def summarize(cases):
    return dict(n=len(cases), low100=sum(case["low_ms"] >= 100 for case in cases),
                high120=sum(case["high_ms"] >= 120 for case in cases),
                high_any=sum(case["first_high_ms"] is not None for case in cases),
                longest_high=max(case["high_ms"] for case in cases),
                stopped=sum(case["guard_ms"] is not None for case in cases))


class SupportHandoff:
    def __init__(self, original):
        self.original = original
        self.streak = None
        self.blend = None

    def __call__(self, env, history, actions):
        ids = env.ids[-36:]
        if self.streak is None:
            self.streak = torch.zeros_like(ids)
            self.blend = torch.zeros_like(ids)
        loads, belly, other = env.e._contact_values()
        gap = env.wheel_ground_gap()
        dual = ((env.e.phase[ids] > 0) & ~env.done[ids] & ~belly[ids] & ~other[ids]
                & (loads[ids].amin(1) >= .12) & (loads[ids].sum(1) >= .55)
                & (gap[ids].amax(1) <= .008) & (env.e._clearance()[ids] >= .015))
        self.streak = torch.where(dual, self.streak + 1, 0)
        self.blend = ((self.blend > 0) | (self.streak >= 3)) * (self.blend + 1).clamp_max(4)
        old_actions = self.original.actor(history[ids])[0].tanh()
        actions[ids] = torch.lerp(old_actions, actions[ids], (self.blend.float() / 4.)[:, None])
        return actions


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "checkpoint", "final", "out"):
        cli.add_argument(f"--{option}", type=Path, required=True)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plant = args.root / "motor_envelope_1208" / "candidate_frozen"
    original, trained = [torch.load(path, map_location="cuda", weights_only=True) for path in (args.checkpoint, args.final)]
    if original["physics"] != trained["physics"] or original["physics"] != digest(plant / "wheel_plant.json"):
        raise ValueError("Checkpoints and Warp replay must share the frozen plant")
    actors = [load_grounded_policy(config).eval() for config in (original, trained)]
    factory = setup(plant, args.out)
    reference = ref_data(args.root / "calibration", "held")
    result = []
    for seed in (502251, 502257):
        trace = SupportTrace(args.out / f"seed_{seed}")
        gate = SupportHandoff(actors[0])
        review_paired(factory, reference, (*actors, actors[-1]), (original, trained, trained), seed, 300, trace,
                      filter_actions=gate)
        with np.load(trace.directory / f"seed_{seed}.npz") as data:
            cases = [support_case(s, row) for s, row in zip(data["seats"], data["samples"], strict=True)]
        summary = {name: summarize(cases[i*36:(i+1)*36])
                   for i, name in enumerate(("parent", "minute_30", "handoff"))}
        result.append(dict(seed=seed, policies=summary, switched=int((gate.blend > 0).sum())))
        save_json(args.out / "probe.json", dict(phase="evaluating", seeds=result))
        print(result[-1], flush=True)
    save_json(args.out / "probe.json", dict(phase="finished", seeds=result))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
