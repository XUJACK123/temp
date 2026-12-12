"""Verify a contact search chain from complete seated starts without intermediate restores."""
import argparse
import json
from pathlib import Path

import torch

from search_fudan_seated_transfer import spawn
from train_fudan_tail_first_v11 import load_policy, save_json, setup, status
from verify_fudan_loaded_capture_replay import replay


def read(path):
    return json.loads(path.read_text())


def choices(base, searches, group):
    base_plans = read(base / "candidate_recipes.json")
    base_origins = read(base / f"seated_origins_{group}.json")
    enabled = torch.load(base / f"complete_seated_bank_{group}.pt", map_location="cpu", weights_only=True)
    initial = enabled["sim.qpos"]
    frontiers = [read(folder / "paired_review.json")[group] for folder in searches]
    selected_origins = [read(folder / "initial_state_origins.json")[group] for folder in searches[1:]]
    plans, matches = [], []
    caches = [torch.load(folder / f"successful_snapshots_{group}.pt", map_location="cpu", weights_only=True)
              for folder in searches[:-1]]
    for template, origin in enumerate(base_origins):
        tick = origin["enabled_ticks"]
        match = initial[template]
        stages = []
        for level, frontier in enumerate(frontiers):
            if level < len(selected_origins):
                selected = selected_origins[level][template]
                trial = selected["trial"]
                if trial % 3 != template:
                    raise ValueError("Continuation uses a different seated template")
                stages.append((tick, frontier[trial // 3]["recipe"]))
                stored = caches[level][selected["tick"]]
                row = (stored["ids"] == trial).nonzero().flatten().item()
                match = stored["states"]["sim.qpos"][row]
                tick += 1 + selected["tick"]
            else:
                def rank(candidate):
                    row = candidate["cases"][template]
                    return (row["lift_ms"] >= 50, row["lift_ms"], row["peak_support_percent"],
                            row["stop_reason"] == 0, row["transfer_ms"])
                stages.append((tick, max(frontier, key=rank)["recipe"]))
        start = base_plans[origin["plan"]][template]
        plans.append(dict(start, original_row=origin["row"], extra_stages=start.get("extra_stages",[]) + stages))
        matches.append(match)
    return plans, torch.stack(matches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "reference", "paths", "base", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--searches", type=Path, nargs="+", required=True)
    parser.add_argument("--brake", type=float, required=True)
    parser.add_argument("--fresh-seed", type=int, nargs=2, default=(657311,657313))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    paths = read(args.paths)
    combinations = [choices(args.base, args.searches, n) for n in range(2)]
    save_json(args.out / "candidate_recipes.json", [recipe for recipe, _ in combinations])
    with torch.cuda.stream(torch.cuda.Stream()):
        factory = setup(args.inputs, args.out)
        reference = load_policy(args.reference)
        matched, fresh = [], []
        matched_seeds=[read(args.base/f"seated_origins_{i}.json")[0]["seed"] for i in range(2)]
        if len(set((*matched_seeds,*args.fresh_seed)))!=4:
            raise ValueError("Fresh replay seeds must differ from both matched seeds")
        for index, seed in enumerate(matched_seeds):
            status(args.out, "matching_full_seated_chain", seed=seed)
            plans, expected = combinations[index]
            bank = spawn(factory, seed, 36)
            selected = [r["original_row"] for r in plans]
            states = {k: v[selected] for k, v in bank.items()}
            results, _, _ = replay(factory, reference, states, paths, plans, seed,
                                   expected=expected, brake=args.brake)
            matched.append(dict(seed=seed, rows=results))
            save_json(args.out / "matched.json", matched)
        for index, seed in enumerate(args.fresh_seed):
            status(args.out, "independent_full_seated_chain", seed=seed)
            plans, _ = combinations[index]
            bank = spawn(factory, seed, 36)
            results, _, _ = replay(factory, reference, bank, paths, plans, seed, brake=args.brake)
            fresh.append(dict(seed=seed, rows=results))
            save_json(args.out / "independent.json", fresh)
    status(args.out, "continuous_support_chain_reviewed")


if __name__ == "__main__":
    main()
