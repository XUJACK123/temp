"""Mine verified loss and recapture branches from low states the frozen WM misranks."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path

import torch

from certify_transfer_wm import HORIZON, OPTIONS, real_branches, validate
from collect_transfer_contacts import contact_context, contact_state, gather_starts, save_record
from fit_transfer_contacts import TransferGuardModel, subrecord
from train_hero_fold_1207 import digest, ref_data, setup
from train_hero_grounded_cycle import load_grounded_policy
from train_pure_rl import save_json


def action_schedules(event, device, steps):
    axes = torch.eye(6, device=device)
    side = 3 * event["weak_side"]
    hip, knee, wheel = axes[side:side+3]
    other_knee = axes[4-side]
    both_wheels = axes[2] + axes[5]
    early = torch.stack((.27*knee, .22*hip-.22*knee, .29*wheel, .23*knee-.16*other_knee))
    late = torch.stack((.29*knee, .23*hip-.22*knee, .23*knee+.19*wheel))
    time = torch.arange(steps, device=device)
    # Probe both signs. The simulator outcomes, rather than the pulse signs, supply the labels.
    early_weight = (time + 1).clamp(0, 2) * (6 - time).clamp(0, 2) * .25
    late_weight = (time - 3).clamp(0, 2) * (14 - time).clamp(0, 2) * .25
    actions = torch.cat((early_weight[:, None, None] * torch.cat((early, -early))[None],
                         late_weight[:, None, None] * torch.cat((late, -late, .20*both_wheels[None]))[None]), 1)
    return torch.cat((torch.zeros(steps, 2, 6, device=device), actions), 1)


def support_outcome(state, valid, side):
    first_loss, recapture = None, None
    encountered_support = False
    streak = 0
    for tick, (s, live) in enumerate(zip(state, valid, strict=True)):
        if not live:
            break
        holds = min(s[:2]) >= .12 and sum(s[:2]) >= .55 and max(s[4:6]) <= .08 and max(s[6:8]) < .5 and s[3] >= .15
        if encountered_support and first_loss is None and (s[side] < .12 or s[4+side] > .08):
            first_loss = tick
        if holds:
            encountered_support = True
            streak += 1
            if first_loss is not None and streak >= 2 and recapture is None:
                recapture = tick - 1
        else:
            streak = 0
    return first_loss, recapture


def select_pairs(record, ranking):
    tape, count, events = record
    columns = tape["next_state"][..., :8].reshape(-1, OPTIONS, count, 8).float().cpu()
    active = (tape["live"] & ~tape["ended"]).reshape(-1, OPTIONS, count).cpu()
    initial = tape["state"][0, :count, :8].float().cpu()
    candidates, counts = [], Counter()
    for i, (event, row) in enumerate(zip(events, ranking["cases"], strict=True)):
        if not .08 <= initial[i, 3] <= .80:
            counts["outside_low_clearance"] += 1
            continue
        if row["pairs"] < 6 or row["correct"] == row["pairs"]:
            counts["no_clear_ranking_error"] += 1
            continue
        counts["misranked_low"] += 1
        side = event["weak_side"]
        outcomes = [support_outcome(torch.cat((initial[i, None], columns[:, lane, i])).tolist(),
                                    [True, *active[:, lane, i].tolist()], side) for lane in range(OPTIONS)]
        baseline, repeat = outcomes[:2]
        both = active[:HORIZON, 0, i] & active[:HORIZON, 1, i]
        repeat_gap = float((columns[:HORIZON, 0, i, :2][both] - columns[:HORIZON, 1, i, :2][both]).abs().mean())
        if not both.any() or baseline != repeat or repeat_gap > .025:
            counts["original_repeat_mismatch"] += 1
            continue
        first, caught = baseline
        early = [(lost, j) for j, (lost, _) in enumerate(outcomes) if j >= 2 and lost is not None
                 and (lost < first if first is not None else lost <= HORIZON)]
        recover = [(recaught, lost, j) for j, (lost, recaught) in enumerate(outcomes) if j >= 2
                   and lost is not None and recaught is not None and (caught is None or recaught < caught)]
        if not early or not recover:
            counts["missing_verified_contrast"] += 1
            continue
        early.sort()
        recover.sort()
        distinct = next(((a, b) for a in early for b in recover if a[1] != b[2]), None)
        if distinct is None:
            counts["missing_distinct_branches"] += 1
            continue
        (loss_tick, loss_lane), (catch_tick, recovery_loss_tick, recovery_lane) = distinct
        elapsed = event["start_ms"]
        details = dict(event, decisive_pairs=row["pairs"], incorrect_pairs=row["pairs"]-row["correct"],
                       original_first_loss_ms=None if first is None else elapsed+10*first,
                       original_recapture_ms=None if caught is None else elapsed+10*caught,
                       early_loss_ms=elapsed+10*loss_tick, recapture_branch_first_loss_ms=elapsed+10*recovery_loss_tick,
                       recapture_ms=elapsed+10*catch_tick, early_loss_lane=loss_lane, recapture_lane=recovery_lane,
                       repeat_wheel_load_mae=repeat_gap)
        candidates.append((i, details))
    counts["verified_triples"] = len(candidates)
    # Cap branches per scene but preserve all supported seat types when selecting high-error starts.
    kept = []
    for seat in (1, 2, 3):
        subset = [(i, row) for i, row in candidates if row["seat"] == seat]
        subset.sort(key=lambda x: (x[1]["incorrect_pairs"], x[1]["decisive_pairs"]), reverse=True)
        kept.extend(subset[:4])
    return kept, dict(counts)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "checkpoint", "world", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--seed", type=int, action="append", required=True)
    args = cli.parse_args()
    plant = args.root / "motor_envelope_1208" / "candidate_frozen"
    ck = torch.load(args.checkpoint, map_location="cuda", weights_only=True)
    wm = torch.load(args.world, map_location="cuda", weights_only=True)
    actor_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if not (wm["physics"] == ck["physics"] == digest(plant / "wheel_plant.json")
            and wm["gate"]["actor_sha256"] == actor_hash):
        raise ValueError("Mining requires the same #103 policy and frozen plant")
    args.out.mkdir(parents=True, exist_ok=True)
    factory = setup(plant, args.out)
    ref = ref_data(args.root / "calibration", "held")
    actor = load_grounded_policy(ck).eval()
    base = None
    all_results = []
    for seed in args.seed:
        archive = gather_starts(factory, ref, ck, actor, seed, args.out / f"baseline_{seed}")
        chosen = [i for i, event in enumerate(archive["sources"]) if event["kind"] in ("pre_loss", "loss", "pre_recapture")]
        if not chosen:
            raise ValueError(f"No mining candidates for {seed}")
        record = real_branches(factory, ref, ck, actor, archive, seed, chosen=chosen, state_fn=contact_state,
                               context_fn=contact_context, steps=20, trace_guards=True, schedule_fn=action_schedules)
        tape, count, events = record
        if base is None:
            base = TransferGuardModel(tape["state"].shape[-1], tape["state_context"].shape[-1], wm["gate"]["limits"]).cuda()
            base.load_state_dict(wm["model"])
        ranking = validate(base, record)
        pairs, coverage = select_pairs(record, ranking)
        summary = dict(seed=seed, candidate_snapshots=count, coverage=coverage, selected=[row for _, row in pairs])
        if pairs:
            selected = {i for i, _ in pairs}
            kept_events = [dict(event, kind="mine_selected" if i in selected else "unused")
                           for i, event in enumerate(events)]
            small_tape, small_count, small_events = subrecord((tape, count, kept_events), ("mine_selected",))
            lookup = {i: row for i, row in pairs}
            small_events = [lookup[i] for i in range(len(events)) if i in selected]
            save_record(args.out / f"seed_{seed}_branches.pt", ck, actor_hash, small_tape, small_count, small_events,
                        archive["limits"])
        all_results.append(summary)
        print(seed, count, coverage, "selected", len(pairs), flush=True)
        save_json(args.out / "mining.json", dict(phase="collecting", seeds=all_results))
    save_json(args.out / "mining.json", dict(phase="finished", seeds=all_results))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
