"""Pair the original action, existing correction authority and a brief early extension."""

import argparse
from pathlib import Path

import numpy as np
import torch

from hero_capture_balance_1208 import CaptureBalance
from hero_standing_feedback_1208 import state as balance_state
from probe_hero_grounded_handoff import configure, load_balance
from probe_hero_loaded_handoff import PROGRESS_FIELDS
from screen_hero_grounded_checkpoints import SupportTrace, support_case
from search_hero_grounded_beam import frame_metrics
from search_hero_supported_transition import AscentFeedback, apply_recipe, ready_for_ascent
from train_hero_fold_1207 import arm, digest, ref_data, setup
from train_hero_grounded_cycle import BalanceResidualPolicy, GroundedRise, early_transfer_window, load_grounded_policy
from train_pure_rl import save_json


CASES = 36
BRANCHES = ("original", "repeat", "gated_feedback", "early_feedback")
AUTHORITY_BRANCHES = (*BRANCHES, "wheel_035", "wheel_060", "wheel_060_knee_030")
TIMING_BRANCHES = BRANCHES[:3]
PROFILE = dict(reward_dual_wheel=True, dual_wheel_settling="weak_capture")
SNAPSHOT_FIELDS = (*PROGRESS_FIELDS, "air_ticks", "air_longest", "one_off_ticks",
                   "one_off_longest", "precarry_air_ticks")


def opening(elapsed, start=680.):
    return early_transfer_window(10. * elapsed, start)


def collect_starts(factory, ref, config, actor, seed, out, horizon, *, include_missed=False,
                   weak_loss_only=False, catch_leads=(), weak_loss_leads=(80, 50)):
    torch.manual_seed(seed)
    env = GroundedRise(factory, CASES, seed, ref, **PROFILE)
    trace = SupportTrace(out)
    try:
        configure(env, config)
        env.e.gyro_noise = 0.
        arm(env, seed)
        trace.begin(env)
        history = []
        first_snapshot, last_snapshot = ((max(0, 53 - max(weak_loss_leads) // 10), 135)
                                         if weak_loss_only else (64, 124))
        if catch_leads:
            first_snapshot = max(0, 69 - max(catch_leads) // 10)
        for _ in range(horizon):
            live = (env.e.phase > 0) & ~env.done
            trace.sample(env, live)
            if first_snapshot <= len(trace.samples) - 1 <= last_snapshot:
                history.append((len(trace.samples) - 1, env.capture(env.ids),
                                {key: getattr(env, key).clone() for key in SNAPSHOT_FIELDS}))
            env.step(actor.actor(env.history.flatten(1))[0].tanh(), horizon + 1)
        report = trace.finish(seed)
        snapshots = {tick: (values, progress) for tick, values, progress in history}
        samples = torch.stack(trace.samples, dim=1).cpu().numpy() if weak_loss_only else None
        wheel_columns = tuple(trace.fields.index(name) for name in ("wheel0_load_bw", "wheel1_load_bw"))
        stop_column = trace.fields.index("guard")
        events, banks, progress = [], [], []
        for case, row in enumerate(report["cases"]):
            first = row["first_low_ms"]
            regular = first is not None and (550 <= first <= 1320 if weak_loss_only else 690 <= first <= 1160)
            if not regular and not include_missed:
                continue
            loss = row["first_loss_ms"]
            times = (dict(before=first - 60, catch=first) if regular else
                     dict(at_680=680, at_740=740, at_800=800))
            if regular and loss is not None:
                times["before_loss"] = loss - 10
            if regular and catch_leads:
                times = {f"lead_{lead}": first - lead for lead in catch_leads}
            if weak_loss_only:
                if loss is None:
                    continue
                hits = np.flatnonzero((samples[case, :, 0] == loss) & (samples[case, :, 1] > 0))
                if not len(hits) or samples[case, hits[0], stop_column]:
                    continue
                load = samples[case, hits[0], wheel_columns]
                if load.min() >= .12:
                    continue
                weak = dict(weak_side=int(load.argmin()), weak_load_bw=float(load.min()))
                times = {name: loss - lead for name, lead in zip(("before", "before_loss"), weak_loss_leads, strict=True)}
            else:
                weak = {}
            for kind, time in times.items():
                tick = time // 10
                if weak_loss_only:
                    hits = np.flatnonzero((samples[case, :, 0] == time) & (samples[case, :, 1] > 0))
                    if not len(hits):
                        continue
                    tick = int(hits[0])
                if tick not in snapshots:
                    continue
                values, state = snapshots[tick]
                if state["done"][case]:
                    continue
                events.append(dict(seed=seed, case=case, seat=row["seat"], kind=kind,
                                   start_ms=time, first_catch_ms=first, original_loss_ms=loss, **weak))
                banks.append({k: v[case] for k, v in values.items()})
                progress.append({k: v[case] for k, v in state.items()})
        if not events:
            raise RuntimeError(f"No live first-load snapshots for seed {seed}")
        stack = lambda rows: {key: torch.stack([row[key] for row in rows]) for key in rows[0]}
        return events, stack(banks), stack(progress), report
    finally:
        env.e.close()


def first_loss(trace, first):
    if first is None:
        return None
    return trace["first_loss_ms"] or trace["guard_ms"]


def compare(events, cases, rewards, labels=BRANCHES, *, measure_recovery=False):
    result = []
    for i, event in enumerate(events):
        branches = {label: cases[j * len(events) + i] for j, label in enumerate(labels)}
        end = event["original_loss_ms"]
        end = min(15, max(1, (end - event["start_ms"]) // 10)) if end is not None else 15
        weights = .9975 ** np.arange(end)
        for j, label in enumerate(labels):
            trajectory_reward = rewards[j * len(events) + i]
            branches[label]["reward_before_original_loss"] = float(trajectory_reward[:end] @ weights)
            if measure_recovery:
                for ms in (110, 300, 600):
                    duration = min(ms // 10, len(trajectory_reward))
                    branches[label][f"return_{ms}_ms"] = float(trajectory_reward[:duration] @ (.9975 ** np.arange(duration)))
        best_original = max(branches[k]["high_ms"] for k in ("original", "repeat"))
        original_losses = [first_loss(branches[k], branches[k]["first_low_ms"]) for k in ("original", "repeat")]
        loss_reference = max((t for t in original_losses if t is not None), default=event["original_loss_ms"] or 0)
        for label in labels[2:]:
            row = branches[label]
            loss = first_loss(row, row["first_low_ms"])
            improved_height = (label.startswith("wheel_") or
                               row["high_peak_mm"] > max(branches[k]["high_peak_mm"] for k in ("original", "repeat")))
            row["rescued"] = (row["high_ms"] >= 120 and row["high_ms"] >= best_original + 50
                              and improved_height
                              and (loss is None or loss > loss_reference))
            if measure_recovery:
                row["sustained_gain"] = row["high_ms"] >= max(120, best_original + 50)
        result.append(dict(event, branches=branches))
        if "early_feedback" in branches:
            early, gated = branches["early_feedback"], branches["gated_feedback"]
            result[-1]["early_gain"] = early["rescued"] and early["high_ms"] >= gated["high_ms"] + 50
    return result


@torch.inference_mode()
def probe(factory, ref, config, actor, poses, seed, out, horizon, *, wheel_authority=False, catch_leads=()):
    out.mkdir()
    events, bank, starting, baseline = collect_starts(factory, ref, config, actor, seed, out / "seated", horizon,
                                                       catch_leads=catch_leads)
    count = len(events)
    labels = TIMING_BRANCHES if catch_leads else AUTHORITY_BRANCHES if wheel_authority else BRANCHES
    profile = dict(PROFILE, dual_wheel_settling="upright_rate") if catch_leads else PROFILE
    env = GroundedRise(factory, count * len(labels), seed, ref, **profile)
    trace = SupportTrace(out / "paired")
    try:
        configure(env, config)
        env.e.gyro_noise = 0.
        pick = env.ids.remainder(count)
        mode = env.ids // count
        env.restore(env.ids, bank, pick)
        if not torch.equal(env.history, bank["history"][pick]):
            raise RuntimeError("Restored board histories differ")
        for key, value in starting.items():
            getattr(env, key).copy_(value[pick])
        env.seat[:] = env.ids.new_tensor([row["seat"] - 1 for row in events])[pick]
        env.init_geometry()
        initial_air = (env.air_longest > 0) | (env.one_off_longest > 0)
        trace.begin(env)
        trace.sample(env, (env.e.phase > 0) & ~env.done)
        measured = balance_state(env)
        feedback = AscentFeedback(env, *poses, measured[:, (0, 1, 7)].clone())
        caught = torch.zeros_like(env.done)
        capture = CaptureBalance(env, *poses, [(1.2, 11., 65., -12.)] * env.n, caught)
        start = env.elapsed.clone()
        handoff = start.clone()
        recipe = env.e.tensor([1.05, .55, .03, .12, 0., 0., 0., 0., 0., 0., 0.]).expand(env.n, -1)
        extra_limit = env.e.tensor([.15, .15, .20, .15, .15, .20])
        if wheel_authority:
            limits = env.e.tensor([[0., 0., 0., 0., 0., 0.]] * len(BRANCHES) + [
                [0., 0., .35, 0., 0., .35], [0., 0., .60, 0., 0., .60],
                [0., .30, .60, 0., .30, .60],
            ])[mode]
        observed = env.history.flatten(1)
        previous = actor.actor(observed)[0].tanh()
        records, rewards, histories, commands = [], [], [], []
        for tick in range(horizon):
            live = (env.e.phase > 0) & ~env.done
            observed = env.history.flatten(1)
            original = actor.actor(observed)[0].tanh()
            center = BalanceResidualPolicy.actor(actor, observed)[0].tanh()
            gate = actor.gate(observed)
            h, loads, gap, _, tilt, rates, dz, _, _, supported = frame_metrics(env)
            age = env.elapsed.clone()
            ready = ready_for_ascent(supported, h, tilt, rates, dz)
            enter = live & ready & ~caught & (mode >= 2)
            capture.arm_lanes(enter, balance_state(env), h)
            handoff[enter] = age[enter]
            wanted = apply_recipe(env, feedback, original, previous, recipe)
            wanted = capture.step(wanted, torch.where(caught, age - handoff, 0))
            raw = wanted - center
            extra = opening(age)[:, None] * (mode >= 3)[:, None] * extra_limit
            limit = gate[:, None] * actor.observation_gain + extra
            if wheel_authority:
                window = early_transfer_window(10. * age, 690., 1150.)[:, None]
                limit = limit.maximum(window * limits)
            clipped = raw.maximum(-limit).minimum(limit)
            action = torch.where((mode >= 2)[:, None], (center + clipped).clamp(-1., 1.), original)
            previous = action
            histories.append(observed.half())
            commands.append(action.half())
            reward, _, _ = env.step(action, horizon + start)
            rewards.append(reward)
            e = env.e
            records.append(torch.column_stack((10 * age, gate, raw, clipped, action,
                                               e.drive, e.wheel_plant.hero_port().driver.value)))
            trace.sample(env, live)
            if tick >= 20 and bool(env.done.all()):
                break
        trace.finish(seed)
        samples = torch.stack(trace.samples, dim=1).cpu().numpy()
        seats = trace.seats
        full_cases = []
        for i, (seat, trial) in enumerate(zip(seats, samples, strict=True)):
            row = support_case(seat, trial)
            loaded = ((trial[:, 2] == 0) & (trial[:, 4:6] == 0).all(1) &
                      (trial[:, 6:8] <= 8).all(1) & (trial[:, 8:10] >= .12).all(1) &
                      (trial[:, 8:10].sum(1) >= .55))
            row["high_peak_mm"] = float(np.where(loaded, trial[:, 3], 0.).max())
            if catch_leads and row["first_loss_ms"] is not None:
                reacquired = np.flatnonzero(loaded & (trial[:, 3] >= 15.) & (trial[:, 0] > row["first_loss_ms"]))
                row["recatch_ms"] = int(trial[reacquired[0], 0]) if reacquired.size else None
            if initial_air[i]:
                for key in ("low_ms", "high_ms", "stand_ms"):
                    row[key] = 0
            full_cases.append(row)
        score = torch.stack(rewards, dim=1).cpu().numpy()
        rows = compare(events, full_cases, score, labels, measure_recovery=bool(catch_leads))
        telemetry = ["action_ms", "gate"]
        telemetry += [f"{name}_{axis}" for name in ("raw_delta", "limited_delta", "submitted", "drive", "port")
                      for axis in range(6)]
        np.savez_compressed(out / "actions.npz", data=torch.stack(records, dim=1).cpu().numpy(),
                            fields=telemetry, reward=score)
        torch.save(dict(physics=config["physics"], sources=events,
                        start={key: value.cpu() for key, value in bank.items()},
                        progress={key: value.cpu() for key, value in starting.items()},
                        history=torch.stack(histories, 1).cpu(), action=torch.stack(commands, 1).cpu()),
                   out / "paired_samples.pt")
        wins = {label: len({row["case"] for row in rows if row["branches"][label]["rescued"]})
                for label in labels[2:]}
        result = dict(seed=seed, baseline=baseline, rows=rows, rescues_by_branch=wins,
                      gated_rescues=wins["gated_feedback"], early_rescues=len({r["case"] for r in rows if r.get("early_gain")}))
        if catch_leads:
            result["recovered_cases"] = sorted({r["case"] for r in rows if r["branches"]["gated_feedback"]["sustained_gain"]})
        return result
    finally:
        env.e.close()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "out", "checkpoint"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--seed", type=int, action="append", required=True)
    cli.add_argument("--horizon", type=int, default=145)
    cli.add_argument("--snapshots-only", action="store_true",
                     help="Collect full seated baselines and save the same-state search inputs")
    cli.add_argument("--include-missed", action="store_true",
                     help="Also sample fixed-time starts for cases the original policy did not catch")
    cli.add_argument("--weak-loss-only", action="store_true",
                     help="Save states 80 and 50 ms before the first weak-wheel contact interruption")
    cli.add_argument("--weak-loss-leads", type=int, nargs=2, metavar="MS", default=(80, 50),
                     help="Test two earlier snapshot times before the first weak-wheel contact interruption")
    cli.add_argument("--wheel-authority", action="store_true",
                     help="Compare a larger allowed wheel correction through 1150 ms, with and without more knee authority")
    cli.add_argument("--catch-leads", type=int, nargs="+", default=[],
                     help="Compare the same bounded correction at these leads before first carriage")
    args = cli.parse_args()
    if args.horizon < 125:
        cli.error("The trace needs to cover the first transfer")
    if args.include_missed and not args.snapshots_only:
        cli.error("--include-missed is only for the wider snapshot search")
    if args.weak_loss_only and (not args.snapshots_only or args.include_missed):
        cli.error("--weak-loss-only requires snapshots only and cases that already reached contact")
    if args.weak_loss_only and (args.weak_loss_leads[0] <= args.weak_loss_leads[1]
                               or any(lead < 10 or lead > 300 or lead % 10 for lead in args.weak_loss_leads)):
        cli.error("Weak-wheel leads must be two descending multiples of 10 ms in the range 10 to 300")
    if args.wheel_authority and args.snapshots_only:
        cli.error("--wheel-authority requires paired simulation")
    if args.catch_leads and (args.snapshots_only or args.wheel_authority or
                            any(lead < 0 or lead > 120 or lead % 10 for lead in args.catch_leads)):
        cli.error("The paired timing probe needs leads in 10 ms increments from 0 to 120")
    plant = args.root / "motor_envelope_1208" / "candidate_frozen"
    config = torch.load(args.checkpoint, map_location="cuda", weights_only=True)
    if config["physics"] != digest(plant / "wheel_plant.json"):
        raise ValueError("The source policy uses a different frozen plant")
    args.out.mkdir(parents=True, exist_ok=False)
    factory = setup(plant, args.out)
    reference = ref_data(args.root / "calibration", "held")
    poses = None if args.snapshots_only else load_balance(args.root, plant)
    actor = load_grounded_policy(config).eval()
    report = dict(phase="evaluating", physics=config["physics"][:12], update=config["updates"],
                  wheel_authority=args.wheel_authority, catch_leads=args.catch_leads, batches=[])
    save_json(args.out / "progress.json", report)
    for seed in args.seed:
        out = args.out / f"seed_{seed}"
        if args.snapshots_only:
            out.mkdir()
            with torch.inference_mode():
                events, bank, starting, baseline = collect_starts(factory, reference, config, actor, seed,
                                                                  out / "seated", args.horizon,
                                                                  include_missed=args.include_missed,
                                                                  weak_loss_only=args.weak_loss_only,
                                                                  weak_loss_leads=args.weak_loss_leads)
            torch.save(dict(physics=config["physics"], sources=events,
                            start={key: value.cpu() for key, value in bank.items()},
                            progress={key: value.cpu() for key, value in starting.items()}),
                       out / "paired_samples.pt")
            batch = dict(seed=seed, baseline=baseline,
                         snapshots_by_seat=[sum(row["seat"] == seat for row in events) for seat in (1, 2, 3)])
            print(seed, batch["snapshots_by_seat"], flush=True)
        else:
            batch = probe(factory, reference, config, actor, poses, seed, out, args.horizon,
                          wheel_authority=args.wheel_authority, catch_leads=args.catch_leads)
            print({key: batch[key] for key in ("seed", "gated_rescues", "early_rescues", "rescues_by_branch")}, flush=True)
        report["batches"].append(batch)
        save_json(args.out / "progress.json", report)
    if args.catch_leads:
        report["decision"] = "recovered_across_seeds" if all(b["recovered_cases"] for b in report["batches"]) else "search"
    elif args.wheel_authority:
        report["decision"] = [branch for branch in AUTHORITY_BRANCHES[2:] if
                              all(batch["rescues_by_branch"][branch] for batch in report["batches"])]
    elif not args.snapshots_only:
        report["decision"] = ("early_feedback" if all(x["early_rescues"] for x in report["batches"]) else
                              "gated_feedback" if all(x["gated_rescues"] for x in report["batches"]) else "search")
    save_json(args.out / "progress.json", dict(report, phase="finished"))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
