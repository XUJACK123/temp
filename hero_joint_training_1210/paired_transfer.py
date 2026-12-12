"""Screen bounded transfer corrections and verify them from complete seated starts."""

import argparse
from itertools import product
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch

from probe_hero_grounded_handoff import configure
from probe_hero_handoff_gate import PROFILE, SNAPSHOT_FIELDS
from screen_hero_grounded_checkpoints import SupportTrace
from search_hero_handoff_pulse import evaluate_row
from train_hero_fold_1207 import arm, digest, ref_data, setup, wheel_centers_in_frame
from train_hero_grounded_cycle import GroundedRise, load_grounded_policy
from train_pure_rl import save_json


def interventions(event):
    weak = 3 * event["weak_side"]
    strong = 3 - weak
    patterns = [
        ("weak_knee", (weak + 1,), (.17,)),
        ("other_knee", (strong + 1,), (.17,)),
        ("weak_hip_knee", (weak, weak + 1), (.15, .17)),
        ("weak_hip_knee_opposed", (weak, weak + 1), (.15, -.17)),
        ("weak_wheel", (weak + 2,), (.25,)),
        ("paired_wheels", (weak + 2, strong + 2), (.25, .25)),
        ("hip_knee_wheel", (weak, weak + 1, weak + 2), (.15, .17, .25)),
        ("hip_knee_other_wheel", (weak, weak + 1, weak + 2), (.15, -.17, -.25)),
    ]
    baseline = {"name": "parent", "pulse": [0.] * 6, "duration": 5}
    options = [baseline, baseline]
    for (name, channels, magnitudes), sign, duration in product(patterns, (-1., 1.), (5, 8)):
        pulse = [0.] * 6
        for channel, magnitude in zip(channels, magnitudes, strict=True):
            pulse[channel] = sign * magnitude
        options.append(dict(name=name, pulse=pulse, duration=duration))
    return options


@torch.inference_mode()
def run_lanes(factory, ref, config, actor, archive, seed, lanes, trace, floor_origin=None):
    events = [archive["sources"][index] for index, _ in lanes]
    floor = floor_origin is not None
    env = GroundedRise(factory, len(lanes), seed, ref, **PROFILE)
    try:
        configure(env, config)
        env.e.gyro_noise = 0.
        if floor:
            bank, progress = floor_origin
            indices = [event["case"] for event in events]
        else:
            bank, progress = archive["start"], archive["progress"]
            indices = [index for index, _ in lanes]
        pick = env.ids.new_tensor(indices)
        env.restore(env.ids, bank, pick)
        for key, values in progress.items():
            getattr(env, key).copy_(values[pick.to(values.device)])
        env.seat[:] = env.ids.new_tensor([event["seat"] - 1 for event in events])
        env.init_geometry()
        start = env.ids.new_tensor([event["start_ms"] // 10 + option.get("offset", 0)
                                    for event, (_, option) in zip(events, lanes, strict=True)])
        durations = env.ids.new_tensor([option["duration"] for _, option in lanes])
        pulses = env.history.new_tensor([option["pulse"] for _, option in lanes])
        has_second = any("second" in option for _, option in lanes)
        if has_second:
            seconds = [option.get("second", (0, [0.] * 6)) for _, option in lanes]
            second_starts = env.ids.new_tensor([int(at // 10) for at, _ in seconds])
            second_pulses = env.history.new_tensor([pulse for _, pulse in seconds])
        trace.begin(env)
        trace.sample(env, (env.e.phase > 0) & ~env.done)
        history, rewards, detail, motion = [], [], [], []
        steps = 280 if floor else 165
        stop_at = env.elapsed.clone() + steps + 1
        for tick in range(steps):
            active = (env.e.phase > 0) & ~env.done
            if tick >= 20 and not bool(active.any()):
                break
            observed = env.history.flatten(1)
            relative = env.elapsed - start
            taper = torch.minimum(relative + 1, durations - relative).clamp(0, 2) * .5
            nominal = actor.actor(observed)[0].tanh()
            correction = taper[:, None] * pulses
            if has_second:
                relative = env.elapsed - second_starts
                taper = torch.minimum(relative + 1, 6 - relative).clamp(0, 2) * .5
                correction = correction + taper[:, None] * second_pulses
            action = (nominal + correction).clamp(-1., 1.)
            if floor:
                history.append(observed.clone())
            reward, _, _ = env.step(action, stop_at)
            rewards.append(reward)
            port = env.e.wheel_plant.hero_port()
            hubs = wheel_centers_in_frame(env)
            detail.append(torch.column_stack((hubs[..., 0], env.e.drive / env.e.cap,
                                              port.driver.value / port.caps, action)))
            motion.append(torch.column_stack((hubs.flatten(1), env.e.qvel[:, 2])))
            trace.sample(env, active)
        observations = torch.stack(history, 1).cpu() if floor else None
        return (torch.stack(trace.samples, 1).cpu().numpy(), torch.stack(rewards, 1).cpu().numpy(),
                torch.stack(detail, 1).cpu().numpy(), torch.stack(motion, 1).cpu().numpy(),
                observations, trace.fields)
    finally:
        env.e.close()


@torch.inference_mode()
def complete_starts(factory, ref, config, seed):
    env = GroundedRise(factory, 36, seed, ref, **PROFILE)
    try:
        configure(env, config)
        env.e.gyro_noise = 0.
        arm(env, seed)
        return env.capture(env.ids), {key: getattr(env, key).clone() for key in SNAPSHOT_FIELDS}
    finally:
        env.e.close()


def metrics(path, rewards, telemetry, event):
    return evaluate_row(path, rewards, telemetry, False, event["start_ms"], event["original_loss_ms"])


def score(row):
    return row["high_ms"], row["low_ms"], row["peak_with_load_mm"]


def improved(candidate, parent, refine=False):
    base_high = max(row["high_ms"] for row in parent)
    base_low = max(row["low_ms"] for row in parent)
    high_gain = candidate["high_ms"] >= max(120, base_high + 30)
    repeatable_high = (candidate["high_ms"] >= max(80, base_high + 60)
                       and candidate["low_ms"] >= base_low)
    useful_prefix = (candidate["high_ms"] >= max(30, base_high + 20)
                     and candidate["low_ms"] >= max(100, base_low + 30))
    return ((high_gain or (refine and (repeatable_high or useful_prefix)))
            and candidate["stand_ms"] >= max(row["stand_ms"] for row in parent))


def refinements(entry, parent_first_off=None):
    option = entry["option"]
    candidates = [option]
    for scale, shift in product((.75, 1., 1.25), (-2, -1, 0, 1, 2)):
        candidates.append(dict(option, name="earlier_transfer", offset=shift,
                               pulse=[max(-.35, min(.35, scale * value)) for value in option["pulse"]]))
    start = entry["event"]["start_ms"]
    if parent_first_off is not None and parent_first_off <= start:
        for lead, scale in product((80, 140, 220), (.8, 1.2)):
            earlier = max(0, parent_first_off - lead)
            candidates.append(dict(option, name="before_first_wheel_lift", offset=(earlier - start) // 10,
                                   pulse=[max(-.35, min(.35, scale * value)) for value in option["pulse"]]))
    high = entry["metrics"]["first_high_ms"]
    low = entry["metrics"]["first_low_ms"]
    if high is None and low is None:
        return candidates
    second = max(entry["event"]["start_ms"] + option["duration"] * 10, (high or low + 60) - 30)
    patterns = ((.12, 0., 0., .12, 0., 0.), (0., .15, 0., 0., .15, 0.),
                (0., 0., .16, 0., 0., .16), (0., 0., .12, 0., 0., -.12))
    for pulse, sign, shift in product(patterns, (-1., 1.), (-20, 20)):
        candidates.append(dict(option, name="transfer_and_settle",
                               second=(second + shift, [sign * value for value in pulse])))
    return candidates


def verify_lanes(factory, ref, config, actor, archive, seed, out, trace, origin, entry, *, refine=False):
    event = entry["event"]
    parent = interventions(event)[0]
    pulse = entry["option"]
    lanes = [(entry["index"], option) for option in (parent, parent, pulse, pulse)]
    path, rewards, detail, motion, history, fields = run_lanes(
        factory, ref, config, actor, archive, seed, lanes, trace, floor_origin=origin)
    rows = [metrics(path[i], rewards[i], detail[i], event) for i in range(len(lanes))]
    passed = all(improved(row, rows[:2], refine=refine) for row in rows[2:])
    verification = dict(entry, full_replay=rows, passed=passed)
    if not passed:
        return verification, None
    case = event["case"]
    np.savez_compressed(out / f"case_{case:02d}.npz", trace=path, trace_fields=fields,
                        rewards=rewards, detail=detail, motion=motion)
    lesson = dict(seed=seed, case=case, seat=event["seat"], event=event,
                  correction_start_ms=event["start_ms"] + 10 * pulse.get("offset", 0),
                  history=history[2:], actions=torch.from_numpy(detail[2:, :, -6:]),
                  trace=torch.from_numpy(path[2:]))
    print(f"{seed} case {case} seat {event['seat']} verified: "
          f"{[row['high_ms'] for row in rows]}", flush=True)
    return verification, lesson


def screen_seed(factory, ref, config, actor, seed, banks, out, chunk):
    options_by_case = {}
    screen = []
    trace = SupportTrace(out / "trace")
    for name, archive in banks.items():
        for first in range(0, len(archive["sources"]), chunk):
            indices = range(first, min(first + chunk, len(archive["sources"])))
            lanes = [(i, option) for i in indices for option in interventions(archive["sources"][i])]
            path, rewards, detail, _, _, _ = run_lanes(factory, ref, config, actor, archive, seed, lanes, trace)
            for i, (index, option) in enumerate(lanes):
                event = archive["sources"][index]
                row = metrics(path[i], rewards[i], detail[i], event)
                entry = dict(bank=name, index=index, event=event, option=option, metrics=row)
                screen.append(entry)
                if option["name"] != "parent":
                    options_by_case.setdefault(event["case"], []).append(entry)
            print(f"{seed} {name} snapshots {first + len(indices)}/{len(archive['sources'])}", flush=True)
    save_json(out / "snapshot_screen.json", screen)
    origin = complete_starts(factory, ref, config, seed)
    verified, demonstrations = [], []
    for case, entries in sorted(options_by_case.items()):
        # Full seated replay also checks any wheel-off event before the stored fork.
        candidates = sorted(entries, key=lambda entry: score(entry["metrics"]), reverse=True)[:4]
        candidates = [entry for entry in candidates if entry["metrics"]["high_ms"] >= 90]
        for entry in candidates:
            archive = banks[entry["bank"]]
            verification, lesson = verify_lanes(factory, ref, config, actor, archive, seed, out, trace,
                                                origin, entry)
            verified.append(verification)
            if lesson is not None:
                demonstrations.append(lesson)
                break
    save_json(out / "full_replay.json", verified)
    return demonstrations, dict(seed=seed, snapshots=len(screen) // len(interventions({"weak_side": 0})),
                                snapshot_best_ms=max((entry["metrics"]["high_ms"] for entry in screen), default=0),
                                floor_trials=len(verified), qualified=len(demonstrations),
                                seats=sorted({item["seat"] for item in demonstrations}))


def refine_seed(factory, ref, config, actor, seed, banks, out, first_pass, parents):
    with first_pass.open(encoding="utf-8") as file:
        screening = json.load(file)
    selected = {}
    for entry in sorted(screening, key=lambda row: score(row["metrics"]), reverse=True):
        if entry["option"]["name"] != "parent":
            selected.setdefault((entry["event"]["seat"], entry["event"]["case"]), entry)
    by_seat = ([value for (which, _), value in selected.items() if which == seat] for seat in (1, 2, 3))
    picks = [entry for entries in by_seat for entry in entries[:3]]
    trace = SupportTrace(out / "trace")
    origin = complete_starts(factory, ref, config, seed)
    results, lessons = [], []
    maximum = 0
    for begin in range(0, len(picks), 6):
        group = picks[begin:begin + 6]
        events = [row["event"] for row in group]
        choices = []
        for entry, event in zip(group, events, strict=True):
            previous_off = min((time for time in parents[event["case"]]["wheel_off_ms"] if time is not None),
                               default=None)
            choices.append([*interventions(event)[:2], *refinements(entry, previous_off)])
        lanes = [(i, option) for i, options in enumerate(choices) for option in options]
        path, rewards, detail, _, _, _ = run_lanes(
            factory, ref, config, actor, {"sources": events}, seed, lanes, trace, floor_origin=origin)
        offset = 0
        for base, options in zip(group, choices, strict=True):
            event = base["event"]
            rows = [metrics(path[i], rewards[i], detail[i], event) for i in range(offset, offset + len(options))]
            offset += len(options)
            best = max(row["high_ms"] for row in rows)
            maximum = max(maximum, best)
            qualified = [i for i in range(2, len(rows)) if improved(rows[i], rows[:2], refine=True)]
            for i in sorted(qualified, key=lambda i: score(rows[i]), reverse=True)[:4]:
                entry = dict(base, option=options[i], metrics=rows[i])
                result, lesson = verify_lanes(factory, ref, config, actor, banks[base["bank"]], seed, out,
                                              trace, origin, entry, refine=True)
                results.append(result)
                if lesson is not None:
                    lessons.append(lesson)
                    break
            print(f"{seed} floor refinement case {event['case']} high={best} replicated={len(lessons)}",
                  flush=True)
    save_json(out / "full_replay.json", results)
    return lessons, dict(seed=seed, sources=len(picks), floor_best_ms=maximum, floor_trials=len(results),
                         qualified=len(lessons), seats=sorted({item["seat"] for item in lessons}))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "checkpoint", "paired", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--seed", type=int, action="append", required=True)
    cli.add_argument("--chunk", type=int, default=8)
    cli.add_argument("--refine", type=Path, help="First-pass snapshot results to refine from the floor.")
    args = cli.parse_args()
    if args.chunk < 1:
        cli.error("--chunk must be positive")
    plant = args.root / "motor_envelope_1208" / "candidate_frozen"
    config = torch.load(args.checkpoint, map_location="cuda", weights_only=True)
    if config["physics"] != digest(plant / "wheel_plant.json"):
        raise ValueError("Checkpoint and frozen physics differ")
    args.out.mkdir(parents=True, exist_ok=False)
    factory = setup(plant, args.out)
    ref = ref_data(args.root / "calibration", "held")
    actor = load_grounded_policy(config).eval()
    parents, previous_lessons = {}, []
    if args.refine is not None:
        data = json.loads((args.paired / "early" / "progress.json").read_text(encoding="utf-8"))
        parents = {row["seed"]: row["baseline"]["cases"] for row in data["batches"]}
        previous = torch.load(args.refine / "demonstrations.pt", map_location="cpu", weights_only=True)
        if previous["physics"] != config["physics"]:
            raise ValueError("First-pass demonstrations use different physics")
        previous_lessons = previous["labels"]
    results, demonstrations = [], []
    for seed in args.seed:
        out = args.out / f"seed_{seed}"
        out.mkdir()
        banks = {name: torch.load(args.paired / name / out.name / "paired_samples.pt",
                                  weights_only=True, map_location="cuda")
                 for name in ("early", "later")}
        if any(bank["physics"] != config["physics"] for bank in banks.values()):
            raise ValueError("A snapshot archive uses different physics")
        if args.refine is None:
            lessons, result = screen_seed(factory, ref, config, actor, seed, banks, out, args.chunk)
        else:
            previous = args.refine / out.name / "snapshot_screen.json"
            lessons, result = refine_seed(factory, ref, config, actor, seed, banks, out, previous, parents[seed])
            cases = {lesson["case"] for lesson in lessons}
            carried = [lesson for lesson in previous_lessons
                       if lesson["seed"] == seed and lesson["case"] not in cases]
            for lesson in carried:
                name = f"case_{lesson['case']:02d}.npz"
                copyfile(args.refine / out.name / name, out / name)
            lessons.extend(carried)
            result.update(first_pass_carried=len(carried), qualified=len(lessons),
                          seats=sorted({lesson["seat"] for lesson in lessons}))
        results.append(result)
        demonstrations.extend(lessons)
        seats = sorted({item["seat"] for item in demonstrations})
        status = dict(physics=config["physics"], phase="finished" if len(results) == len(args.seed) else "running",
                      seeds=results, verified_mothers=len(demonstrations), seat_templates=seats,
                      start_training=len(demonstrations) >= 4 and len(seats) >= 2)
        torch.save(dict(physics=config["physics"], labels=demonstrations), args.out / "demonstrations.pt")
        save_json(args.out / "progress.json", status)
        print(result, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
