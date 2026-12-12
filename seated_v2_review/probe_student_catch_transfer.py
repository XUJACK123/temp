"""Compare bounded corrections around the first catch of a real full-seat rollout."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import torch

from diagnose_student_load_transfer import DIAGNOSTIC_SEED, load_planner, physical_row, scheduled
from probe_seated_contact_mpc import restore, snapshot
from search_seated_geometry_catch import motor_correction, vertical_lever
from train_board_field import FieldEnv, closed_loop, new_policy, save_checkpoint, setup
from train_pure_rl import save_json
from train_recover_ppo import PLANT, POLICY


SEEDS = (DIAGNOSTIC_SEED, 310137)
STARTS = (5, 10)
ARMS = {
    "reference": (0., 0., 0.),
    "repeat_reference": (0., 0., 0.),
    "hip_brake": (2.5, 0., 0.),
    "hip_brake_strong": (5., 0., 0.),
    "light_wheel": (0., 15., 0.),
    "light_wheel_strong": (0., 30., 0.),
    "wheel_pitch": (0., 0., .16),
    "wheel_pitch_reverse": (0., 0., -.16),
    "hip_and_light_wheel": (2.5, 15., 0.),
    "all_three": (2.5, 15., .16),
    "all_three_reverse_wheel": (2.5, 15., -.16),
}

def worlds(factory, n, seed):
    return FieldEnv(factory, n, seed, "C", kind=torch.full((n,), 4, device="cuda"))


def continuous_ms(mask):
    run = torch.zeros_like(mask[0], dtype=torch.long)
    best = run.clone()
    for met in mask:
        run = (run + 1) * met
        best = torch.maximum(best, run)
    return (best - 1).clamp_min(0) * 10


def failure(trace, case, first):
    for tick in range(first + 1, len(trace)):
        row = trace[tick, case]
        if row[34] != 0:
            return "stop_hip" if int(row[34]) & 1 else "stop_other"
        if row[27] or row[28]:
            return "body_contact"
        if row[25:27].min() < .12 or row[25:27].sum() < .55:
            return "wheel_load"
        if row[29] < .015:
            return "height"
    return "window_end"


def supported(env):
    return (env.duration[:, 0] > 0) & ~env.done


def rollout(factory, model, source, seed, start, cases):
    env = worlds(factory, cases, seed)
    policy = closed_loop(model)
    planner, controls = load_planner(factory, env, source)
    histories, actions, rows, holds, snapshots = [], [], [], [], {}
    try:
        # This is the original complete-seat settle, before any six-motor request.
        for _ in range(150):
            if bool(((env.e.phase > 0) | env.done).all()):
                break
            env.step(env.zero, 1500)
        if not bool(((env.e.phase > 0) & (env.elapsed == 0)).all()):
            raise RuntimeError(f"Invalid seated start in seed {seed}")
        for tick in range(150):
            if 42 <= tick < 124:
                snapshots[tick] = snapshot(env, env.ids)
            obs = env.history.flatten(1)
            action = policy(obs, env)
            if start <= tick < 113:
                action = scheduled(env, action, planner, controls)
            histories.append(obs.clone())
            actions.append(action.clone())
            env.step(action, 1500)
            rows.append(physical_row(env))
            holds.append(supported(env))
        return dict(history=torch.stack(histories), actions=torch.stack(actions), trace=torch.stack(rows),
                    holds=torch.stack(holds), roots=snapshots)
    finally:
        planner.close()
        env.e.close()


def collect_roots(original, eligible, first, lead):
    ticks = (first[eligible] + 1 - lead).clamp(42, 123)
    pairs = [(original["roots"][int(tick)], int(case)) for tick, case in zip(ticks, eligible, strict=True)]
    pooled = tuple({key: torch.stack([root[part][key][case] for root, case in pairs])
                    for key in pairs[0][0][part]} for part in range(2))
    return pooled, ticks


def compare(factory, model, original, eligible, first, seed, arms, *, lead=6):
    root, begin = collect_roots(original, eligible, first, lead)
    env = worlds(factory, len(arms) * len(eligible), seed)
    policy = closed_loop(model)
    picks = env.ids % len(eligible)
    cases = eligible[picks]
    env.seat.copy_(cases % 3)
    selectors = env.ids // len(eligible)
    settings = env.e.tensor(list(arms.values()))[selectors]
    damping, wheel_force, wheel_gain = settings.unbind(1)
    histories, actions, rows, holds = [], [], [], []
    try:
        restore(env, env.ids, root, picks)
        for tick in range(48):
            active = (env.e.phase > 0) & ~env.done
            obs = env.history.flatten(1)
            future = begin[picks] + tick
            archived = original["actions"][future.clamp_max(len(original["actions"]) - 1), cases]
            base = torch.where((future < len(original["actions"]))[:, None], archived, policy(obs, env))
            wheel, _, _ = env.e._contact_values()
            vel = env.e.qvel[:, [6, 9]]
            hips = env.e.qpos[:, [7, 10]]
            margin = torch.where(vel > 0, env.hip_range[1] - hips, hips - env.hip_range[0])
            headroom = (1. - margin / .20).clamp(0., 1.)
            hip_torque = -(damping[:, None] * vel * headroom).clamp(-7., 7.)
            deficit = (.24 - wheel).clamp(0., .24) + (wheel.flip((1,)) - wheel).clamp(0., .28)
            leg = -vertical_lever(env.e.wheel_plant) * (wheel_force[:, None] * deficit).repeat_interleave(2, dim=1)
            leg[:, 0::2] += hip_torque
            change = (motor_correction(env.e, leg) / env.e.cap).clamp(-.45, .45)
            change[:, 2::3] = (wheel_gain * env.e.qvel[:, 4]).clamp(-.50, .50)[:, None]
            taper = max(0., min(1., (tick + 1) / 3., (38 - tick) / 8.))
            action = (base + taper * change * active[:, None]).clamp(-1., 1.)
            histories.append(obs.clone())
            actions.append(action.clone())
            env.step(action, 1500)
            holds.append(supported(env))
            rows.append(physical_row(env))
    finally:
        env.e.close()
    reshape = lambda data: torch.stack(data).reshape(len(data), len(arms), len(eligible), *data[0].shape[1:])
    return reshape(histories), reshape(actions), reshape(rows), reshape(holds), begin


def save_progress(out, groups, accepted, state, total):
    by_seat = [sum(parent[1] % 3 == s for parent in accepted) for s in range(3)]
    gate = sum(n >= 2 for n in by_seat) >= 2 and len(groups) >= 2
    save_json(out / "diagnosis.json", dict(state=state, paths=groups, total_branches=total,
        phase="paired_catch", improved_by_seat=by_seat, gate=gate, updated_unix=time.time()))
    return gate


def extract_labels(history, actions, valid, start, until, *, stride=2):
    ticks = torch.arange(len(actions), device=actions.device)
    active = (ticks >= start) & (ticks <= until) & valid
    return history[active][::stride].half().cpu(), actions[active][::stride].half().cpu()


@torch.inference_mode()
def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    if hashlib.sha256((args.inputs / "wheel_plant.json").read_bytes()).hexdigest() != PLANT:
        raise ValueError("Unexpected frozen plant")
    if hashlib.sha256(args.anchor.read_bytes()).hexdigest() != POLICY:
        raise ValueError("Unexpected #305 checkpoint")
    start_time = time.monotonic()
    factory = setup(args.inputs, args.out)
    model = new_policy()
    model.load_state_dict(torch.load(args.anchor, map_location="cuda", weights_only=True)["model"])
    model.eval()
    groups, labels = [], {}
    total = len(SEEDS) * len(STARTS)
    save_progress(args.out, groups, labels, "running", total)
    for seed, start in ((s, st) for s in SEEDS for st in STARTS):
        if time.monotonic() - start_time >= args.seconds:
            break
        torch.manual_seed(seed)
        original = rollout(factory, model, args.sources, seed, start, args.cases)
        holds = original["holds"]
        durations = continuous_ms(holds)
        first = holds.long().argmax(0)
        eligible = (holds.any(0) & (first >= 41) & (first < 123)).nonzero(as_tuple=True)[0]
        failures = Counter(failure(original["trace"], int(i), int(first[i])) for i in eligible.tolist())
        outcomes = {}
        winner = 0
        earliest_baseline = durations.tolist()
        if len(eligible):
            arms = ARMS
            trials = compare(factory, model, original, eligible, first, seed, arms)
            history, action, trace, supported_mask, begin = trials
            measured = continuous_ms(supported_mask)
            pair_noise = (measured[0] - measured[1]).abs()
            baseline = measured[:2].amax(0)
            margin = torch.maximum(2 * pair_noise, torch.full_like(pair_noise, 20))
            ranked = []
            for k, name in enumerate(arms):
                gains = measured[k] >= baseline + margin
                outcomes[name] = dict(hold100=int((measured[k] >= 100).sum()), hold200=int((measured[k] >= 200).sum()),
                    improved=int(gains.sum()), max_ms=int(measured[k].max()))
                if k >= 2:
                    ranked.append(((outcomes[name]["hold200"], outcomes[name]["improved"],
                                    int((measured[k] - baseline).sum())), k))
            winner = max(ranked)[1]
            # Confirm the chosen correction on the same roots in a second rollout.
            name = tuple(arms)[winner]
            _, _, _, confirm, _ = compare(factory, model, original, eligible, first, seed,
                                            dict(reference=(0., 0., 0.), **{name: arms[name]}))
            reproduced = continuous_ms(confirm)
            usable = ((measured[winner] >= 100) & (reproduced[1] >= 100)
                      & (reproduced[1] >= torch.maximum(baseline, reproduced[0]) + margin))
            outcomes[name]["confirmed_gain100"] = int(usable.sum())
            outcomes[name]["confirmed_gain200"] = int((usable & (reproduced[1] >= 200)).sum())
            save_checkpoint(args.out / f"pairs_{seed}_{start:02d}.pt", dict(
                cases=eligible.cpu(), arms=list(arms), begin=begin.cpu(), trace=trace.cpu(),
                original_ms=durations.cpu(), paired_ms=measured.cpu(), confirmed_ms=reproduced.cpu()))
        for case in torch.where(durations >= 100)[0].tolist():
            # Keep only the full-seat action prefix through the first verified 100-ms hold.
            mask = holds[:, case].unfold(0, 11, 1).all(1)
            end = int(mask.long().argmax()) + 10
            valid = original["trace"][:, case, 34] == 0
            x, y = extract_labels(original["history"][:, case], original["actions"][:, case], valid, start, end)
            if len(x) and ((seed, case) not in labels or len(x) > len(labels[seed, case][0])):
                labels[seed, case] = (x, y)
        if len(eligible):
            for offset in torch.where(usable)[0].tolist():
                case = int(eligible[offset])
                mask = supported_mask[:, winner, offset].unfold(0, 11, 1).all(1)
                end = int(mask.long().argmax()) + 10
                x, y = extract_labels(history[:, winner, offset], action[:, winner, offset],
                                      trace[:, winner, offset, 34] == 0, 0, end)
                # Tail examples only extend a complete-seat parent that already has a valid recorded prefix.
                if len(x) and (seed, case) in labels:
                    prefix_x, prefix_y = labels[seed, case]
                    labels[seed, case] = torch.cat((prefix_x, x)), torch.cat((prefix_y, y))
        by_seat = [int((durations[s::3] >= 100).sum()) for s in range(3)]
        groups.append(dict(seed=seed, branch_ms=start * 10, corrected_peak_ms=int(durations.max()),
            baseline_ms=earliest_baseline, accepted_cases=(durations >= 100).nonzero().flatten().tolist(),
            hold100_by_seat=by_seat, first_failure=dict(failures), arms=outcomes,
            winner=tuple(ARMS)[winner] if outcomes else None))
        if labels:
            ordered = sorted(labels.items())
            save_checkpoint(args.out / "labels.pt", dict(x=torch.cat([xy[0] for _, xy in ordered]),
                y=torch.cat([xy[1] for _, xy in ordered]),
                parents=torch.cat([torch.full((len(xy[0]),), source_seed * 1000 + case)
                                   for (source_seed, case), xy in ordered]), seed=DIAGNOSTIC_SEED))
        save_progress(args.out, groups, labels, "running", total)
        print(seed, start * 10, by_seat, dict(failures), outcomes, flush=True)
    save_progress(args.out, groups, labels, "complete", total)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "anchor", "sources", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--cases", type=int, default=36)
    parser.add_argument("--seconds", type=int, default=1200)
    args = parser.parse_args()
    if args.cases < 6 or args.cases % 3 or args.seconds < 1:
        parser.error("Use at least six cases, evenly split across the three presets, and a positive budget")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)


if __name__ == "__main__":
    main()