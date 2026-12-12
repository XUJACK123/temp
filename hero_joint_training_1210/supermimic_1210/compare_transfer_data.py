"""Compare the old data and targeted additions using the same initial WM and budget."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import torch

from certify_transfer_wm import HORIZON, gate, minibatch, paired_targets, preference_loss, validate
from fit_transfer_contacts import TransferGuardModel, read_tape, subrecord, with_guards
from train_pure_rl import save_json


def batch_for(records, size, rng):
    # Each input contributes exactly the requested number of valid 80 ms sequence starts.
    batches = [minibatch([record], size, HORIZON, rng) for record in records]
    return {key: torch.cat([batch[key] for batch in batches], 0) for key in batches[0]}


@torch.no_grad()
def measure(model, record):
    tape = record[0]
    guess, *_ = model(tape["state"][0].float(), tape["history"][0, :, -32:].float(),
                      tape["action"][0].float(), tape["state_context"][0].float())
    good = tape["live"][0]
    error = (guess[good, :2] - tape["next_state"][0, good, :2].float()).abs().mean().item()
    summary = dict(wheel_load_mae_10ms=error, **validate(model, record))
    before = subrecord(record, ("pre_loss",))
    if before is not None:
        summary["pre_loss"] = validate(model, before)
    return summary


def fit(model, old, extension, dev, steps, group, status):
    shared_rng = torch.Generator(device="cuda").manual_seed(504201)
    replacement_rng = torch.Generator(device="cuda").manual_seed(504203)
    rank_rng = torch.Generator(device="cuda").manual_seed(504207)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.e-4, weight_decay=1.e-4)
    shared_targets = [paired_targets(record) for record in old]
    extension_targets = [paired_targets(record) for record in extension]
    if any(not len(target[2]) for target in [*shared_targets, *extension_targets]):
        raise ValueError("Each sequence pool needs decisive 80 ms action comparisons")
    history = []
    for i in range(steps):
        offset = (3*i) % len(old)
        regular = [old[(offset+j) % len(old)] for j in range(3)]
        replacement = (i // 4 + i % 4) % len(extension)
        extra = extension[replacement]
        batches = batch_for(regular, 80, shared_rng), batch_for([extra], 80, replacement_rng)
        batch = {name: torch.cat((batches[0][name], batches[1][name]), dim=0) for name in batches[0]}
        if i % 4 == 3:
            pair_tape, pair_targets = extra[0], extension_targets[replacement]
        else:
            pair_tape, pair_targets = old[offset][0], shared_targets[offset]
        optimizer.zero_grad(set_to_none=True)
        loss = model.loss(batch) + 2.5 * preference_loss(model, pair_tape, pair_targets, rank_rng)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()
        if (i+1) % 150 == 0 or i+1 == steps:
            scores = [measure(model, item) for item in dev]
            history.append(dict(step=i+1, dev=scores))
            status.update(phase=group, updates=i+1, latest_dev=scores)
            print(group, i+1, [(round(row["wheel_load_mae_10ms"], 4), round(row["accuracy"] or 0., 4))
                              for row in scores], flush=True)
            save_json(Path(status["status_file"]), status)
    return history


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "world", "mined", "development", "blind", "reward-audit", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--dev-seed", type=int, action="append", required=True)
    cli.add_argument("--blind-seed", type=int, action="append", required=True)
    cli.add_argument("--steps", type=int, default=1200)
    args = cli.parse_args()
    source = torch.load(args.world, map_location="cuda", weights_only=True)
    initial_gate = source["gate"]
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    actor_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    reward_hash = hashlib.sha256(Path(__file__).with_name("transfer_reward.py").read_bytes()).hexdigest()
    if (initial_gate["architecture"] != "contact_and_guard" or source["physics"] != ck["physics"]
            or initial_gate["actor_sha256"] != actor_hash or initial_gate["reward_sha256"] != reward_hash):
        raise ValueError("Initializer, #103, reward and frozen plant must match")
    args.out.mkdir(parents=True, exist_ok=False)
    old_seeds = initial_gate["fit_seeds"]
    new_files = sorted(args.mined.glob("seed_*_branches.pt"))
    new_seeds = [int(path.name.split("_")[1]) for path in new_files]
    seeds = old_seeds + new_seeds + args.dev_seed + args.blind_seed
    if len(set(seeds)) != len(seeds) or len(args.dev_seed) != 2 or len(args.blind_seed) != 2 or not new_seeds:
        raise ValueError("Need verified additions, two new blind batches and disjoint training/development origins")
    paths = {str(seed): initial_gate["data_paths"][str(seed)] for seed in old_seeds}
    paths.update({str(seed): str(args.mined) for seed in new_seeds})
    paths.update({str(seed): str(args.development) for seed in args.dev_seed})
    paths.update({str(seed): str(args.blind) for seed in args.blind_seed})
    physics = ck["physics"]

    def record(seed):
        return with_guards(read_tape(Path(paths[str(seed)]) / f"seed_{seed}_branches.pt", physics, actor_hash))

    old = [record(seed) for seed in old_seeds]
    added = [record(seed) for seed in new_seeds]
    dev = [record(seed) for seed in args.dev_seed]
    tape = old[0][0]
    initial = TransferGuardModel(tape["state"].shape[-1], tape["state_context"].shape[-1], initial_gate["limits"]).cuda()
    initial.load_state_dict(source["model"])
    status = dict(phase="ready", status_file=str(args.out / "progress.json"), steps_per_group=args.steps,
                  initializer_sha256=hashlib.sha256(args.world.read_bytes()).hexdigest(), new_seeds=new_seeds,
                  batch_sequences=320, replacement_sequences=80, horizon_ms=80)
    save_json(Path(status["status_file"]), status)
    models = {}
    histories = {}
    for name, extension in (("control", old), ("added_pairs", added)):
        models[name] = deepcopy(initial)
        histories[name] = fit(models[name], old, extension, dev, args.steps, name, status)
        torch.save(models[name].state_dict(), args.out / f"{name}.pt")

    audit = json.loads(args.reward_audit.read_text())["passed"]
    records = [record(seed) for seed in args.blind_seed]
    results = {}
    for name, model in (("initial", initial), *models.items()):
        results[name] = [dict(seed=seed, **measure(model, item)) for seed, item in zip(args.blind_seed, records, strict=True)]
    eligible = {name: bool(audit and gate(results[name])) for name in models}
    # Prefer the added-data arm if both pass. Check the same predeclared physical and ranking rules for each.
    selected = next((name for name in ("added_pairs", "control") if eligible[name]), None)
    comparison = dict(status, phase="finished", blind=results, dev=histories, passed=eligible, selected=selected,
                      policy_training_allowed=selected is not None, old_fit_seeds=old_seeds, dev_seeds=args.dev_seed,
                      blind_seeds=args.blind_seed, target_agreement=.85)
    if selected is not None:
        fit_seeds = old_seeds + (new_seeds if selected == "added_pairs" else [])
        certificate = dict(phase="finished", physics=physics, actor_sha256=actor_hash, reward_sha256=reward_hash,
                           fit_seeds=fit_seeds, data_paths=paths, validation=results[selected], limits=initial_gate["limits"],
                           passed=True, policy_training_allowed=True, architecture="contact_and_guard")
        torch.save(dict(physics=physics, model=models[selected].state_dict(), gate=certificate),
                   args.out / "hero_transfer_wm.pt")
    save_json(args.out / "result.json", comparison)
    save_json(Path(status["status_file"]), dict(status, phase="finished", policy_training_allowed=selected is not None))
    print("matched blind", {name: [(row["seed"], row["wheel_load_mae_10ms"], row["accuracy"],
                                    row["wheel_load_mae"]) for row in rows] for name, rows in results.items()},
          "selected", selected, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
