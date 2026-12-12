"""Measure how much of an uninterrupted seated transfer a frozen policy can control."""
import argparse
import json
from pathlib import Path

import torch

from search_fudan_seated_transfer import spawn
from train_fudan_tail_first_v9 import load_policy, save_json, setup, status
from verify_fudan_student_blended import replay


def summarize(rows):
    return dict(
        transfer=sum(row["transfer"] for row in rows),
        lift=sum(row["lift"] for row in rows),
        guard=sum(row["stop_reason"] != 0 for row in rows),
        no_stop_transfer=sum(row["transfer"] and row["stop_reason"] == 0 for row in rows),
        support_percent=sum(row["peak_support_percent"] for row in rows) / len(rows),
        by_seat=[sum(row["transfer"] and row["seat"] == seat for row in rows) for seat in (1, 2, 3)],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "reference", "student", "paths", "recipes", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--brake", type=float, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    paths = json.loads(args.paths.read_text())
    recipes = json.loads(args.recipes.read_text())
    mixes = dict(guide=(0., 0., 0.), student=(1., 1., 1.),
                 approach_quarter=(.25, 0., 0.), approach_half=(.5, 0., 0.),
                 approach_full=(1., 0., 0.), transfer_quarter=(0., .25, 0.),
                 transfer_half=(0., .5, 0.), transfer_full=(0., 1., 0.),
                 after_half=(0., 0., .5), after_full=(0., 0., 1.))
    if "third_tick" not in recipes[0][0]:
        del mixes["after_half"], mixes["after_full"]
    width = 36
    results = []
    with torch.cuda.stream(torch.cuda.Stream()):
        factory = setup(args.inputs, args.out)
        reference, student = (load_policy(path) for path in (args.reference, args.student))
        fractions = torch.tensor(list(mixes.values()), dtype=torch.float32, device="cuda").repeat_interleave(width, 0)
        for index, seed in enumerate((657291, 657293)):
            status(args.out, "measuring_student_handoff", seed=seed)
            ready = spawn(factory, seed, width)
            bank = {key: value.repeat((len(mixes),) + (1,) * (value.ndim - 1)) for key, value in ready.items()}
            rows, _, _ = replay(factory, reference, bank, paths, recipes[index], seed,
                                brake=args.brake, student=student, student_fraction=fractions)
            panels = []
            for arm, name in enumerate(mixes):
                cases = rows[arm * width:(arm + 1) * width]
                panels.append(dict(arm=name, student_fraction=mixes[name], **summarize(cases), cases=cases))
            results.append(dict(seed=seed, arms=panels))
            save_json(args.out / "paired.json", results)
    status(args.out, "student_handoff_reviewed")


if __name__ == "__main__":
    main()
