"""Mine repeatable post-contact actions from paired Hero Warp snapshots."""

import argparse
from collections import Counter
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import torch

from hero_grounded_wm import model_state
from probe_hero_grounded_handoff import configure
from probe_hero_handoff_gate import SNAPSHOT_FIELDS
from screen_hero_grounded_checkpoints import SupportTrace, support_case
from train_hero_fold_1207 import arm, digest, ref_data, setup
from train_hero_grounded_cycle import GroundedRise, load_grounded_policy
from train_pure_rl import save_json
from train_support_reward_ab import AUTHORITY, BLEND_TICKS, Residual, blend_support, still_live
from warp_support_reward import dual_support


CAPTURE_SEEDS = (506011, 506013, 506017, 506019, 506023)
PROBE_STEPS = 40
BATCH_STARTS = 8


@dataclass(frozen=True)
class Pulse:
    joint: int
    delta: float
    ticks: int


PARENT = Pulse(0, 0., 0)
PULSES = (PARENT, PARENT, *(Pulse(joint, delta, ticks) for joint, delta, ticks in
                           product(range(3), (-.15, -.08, .08, .15), (4, 8))))


def baseline_command(original, residual, history, blend, pulse=0.):
    base = original.actor(history)[0].tanh()
    correction = (AUTHORITY * residual.actor(history)[0].tanh() + pulse).clamp(-AUTHORITY, AUTHORITY)
    return (base + (blend.float() / BLEND_TICKS)[:, None] * correction).clamp(-1., 1.)


def select_starts(cases, captures, seats, seed):
    selected = []
    for case, samples in enumerate(cases):
        time, enabled, guard, height, belly, other, gr, gl, fr, fl = samples[:, :10].T
        live = (enabled > 0) & (guard == 0)
        carrying = live & (belly == 0) & (other == 0) & (gr <= 8.) & (gl <= 8.) & (fr >= .12) & (fl >= .12) & (fr+fl >= .55)
        air = live & (((gr > 8.) & (fr < .06)) | ((gl > 8.) & (fl < .06)))
        eligible = carrying & ~np.maximum.accumulate(air)
        low = [int(t) for t in np.flatnonzero(eligible & (height >= 20.) & (height <= 45.))
               if t in captures and captures[t][2][case] > 0]
        if low:
            tick = min(low, key=lambda i: abs(float(height[i])-32.))
            weak = int(fl[tick] < fr[tick])
            selected.append((tick, case, dict(seed=seed, case=case, seat=int(seats[case])+1, phase="low",
                                              start_ms=int(time[tick]), height_mm=float(height[tick]), weak_side=weak)))
        drops = np.flatnonzero(eligible[:-1] & live[1:] & ((fr[1:] < .12) | (fl[1:] < .12)
                                                        | (gr[1:] > 8.) | (gl[1:] > 8.))) + 1
        for loss in drops:
            near = [int(t) for t in range(max(0, loss-6), loss-1)
                    if eligible[t] and 55. <= height[t] <= 80. and t in captures and captures[t][2][case] > 0]
            if near:
                tick = min(near, key=lambda i: abs(loss-i-4))
                weak = int(fl[loss] < fr[loss])
                selected.append((tick, case, dict(seed=seed, case=case, seat=int(seats[case])+1, phase="pre_loss",
                                                  start_ms=int(time[tick]), origin_loss_ms=int(time[loss]),
                                                  height_mm=float(height[tick]), weak_side=weak)))
                break
    return selected


@torch.inference_mode()
def capture_starts(factory, ref, config, original, residual, seed, folder):
    torch.manual_seed(seed)
    env = GroundedRise(factory, 36, seed, ref)
    try:
        configure(env, config)
        env.e.gyro_noise = 0.
        arm(env, seed)
        trace = SupportTrace(folder)
        trace.begin(env)
        captures = {}
        streak, blend = torch.zeros_like(env.ids), torch.zeros_like(env.ids)
        for tick in range(210):
            live = still_live(env)
            state = model_state(env)
            streak, blend = blend_support(state, live, streak, blend)
            trace.sample(env, live)
            eligible = dual_support(state) & live & (state[:, 3] >= .20) & (state[:, 3] <= .80) & (blend > 0)
            if bool(eligible.any()):
                captures[tick] = (env.capture(env.ids), {name: getattr(env, name).clone() for name in SNAPSHOT_FIELDS},
                                  blend.clone(), streak.clone())
            if not bool(live.any()):
                break
            env.step(baseline_command(original, residual, env.history.flatten(1), blend), 1500)
        trace.finish(seed)
        recorded = torch.stack(trace.samples, 1).cpu().numpy()
        selection = select_starts(recorded, captures, trace.seats, seed)
        return [dict(event=event, state={key: value[case] for key, value in captures[tick][0].items()},
                     progress={key: value[case] for key, value in captures[tick][1].items()},
                     blend=captures[tick][2][case], streak=captures[tick][3][case]) for tick, case, event in selection]
    finally:
        env.e.close()


@torch.inference_mode()
def run_pulses(factory, ref, config, original, residual, starts, pulses, seed, folder):
    """Return support rows and synchronized motor/command traces for each action branch."""
    lanes = [(row, pulse) for row, variants in zip(starts, pulses, strict=True) for pulse in variants]
    counts = [len(variants) for variants in pulses]
    if len(set(counts)) != 1:
        raise ValueError("Each identical-state group must have the same number of branches")
    env = GroundedRise(factory, len(lanes), seed, ref)
    try:
        configure(env, config)
        env.e.gyro_noise = 0.
        bank = {key: torch.stack([row["state"][key] for row in starts]) for key in starts[0]["state"]}
        take = env.ids // counts[0]
        env.restore(env.ids, bank, take)
        for key in starts[0]["progress"]:
            values = torch.stack([row["progress"][key] for row in starts])
            getattr(env, key).copy_(values[take])
        env.seat[:] = env.ids.new_tensor([row["event"]["seat"]-1 for row, _ in lanes])
        env.init_geometry()
        blend = torch.stack([row["blend"] for row, _ in lanes])
        streak = torch.stack([row["streak"] for row, _ in lanes])
        widths = env.ids.new_tensor([pulse.ticks for _, pulse in lanes])
        offsets = torch.zeros_like(env.e.drive)
        axes = env.ids.new_tensor([3*row["event"]["weak_side"] + pulse.joint for row, pulse in lanes])
        offsets[env.ids, axes] = env.e.drive.new_tensor([pulse.delta for _, pulse in lanes])
        trace = SupportTrace(folder)
        trace.begin(env)
        trace.sample(env, still_live(env))
        dynamics = []
        for tick in range(PROBE_STEPS):
            live = still_live(env)
            if tick:
                streak, blend = blend_support(model_state(env), live, streak, blend)
            taper = torch.minimum(widths - tick, torch.full_like(widths, tick+1)).clamp(0, 2) * .5
            command = baseline_command(original, residual, env.history.flatten(1), blend, offsets*taper[:, None])
            env.step(command, 1500)
            port = env.e.wheel_plant.hero_port()
            dynamics.append(torch.column_stack((command, env.e.drive/env.e.cap, port.driver.value/port.caps,
                                                env.e.observer.qd)))
            trace.sample(env, live)
        output = trace.finish(seed)["cases"]
        np.savez_compressed(folder / "motor.npz", measured=torch.stack(dynamics, 1).cpu().numpy(),
                            fields=("command", "submitted", "executed", "board_speed"))
        return [[output[i*counts[0]+j] for j in range(counts[0])] for i in range(len(starts))]
    finally:
        env.e.close()


def qualifying(control, changes):
    usual_high = max(row["high_ms"] for row in control)
    usual_low = max(row["low_ms"] for row in control)
    least_high = min(row["high_ms"] for row in changes)
    least_low = min(row["low_ms"] for row in changes)
    return least_high >= max(80, usual_high+30) and least_low >= min(usual_low, 100)


def timings(rows):
    return [{key: row[key] for key in ("low_ms", "high_ms", "first_loss_ms", "first_high_loss_ms",
                                     "guard_ms", "guard_bits", "wheel_off_ms")} for row in rows]


def chunks(items):
    return (items[i:i+BATCH_STARTS] for i in range(0, len(items), BATCH_STARTS))


def diagnose(result):
    counts = Counter()
    for item in result:
        for row in item["baseline"]:
            stop = row["guard_ms"]
            loss = row["first_loss_ms"]
            off = min((t for t in row["wheel_off_ms"] if t is not None), default=None)
            if stop is not None and (loss is None or stop <= loss) and (off is None or stop <= off):
                counts["guard_before_load_loss"] += 1
                if row["guard_bits"] & 8:
                    counts["speed_guard_before_load_loss"] += 1
            elif off is not None and (loss is None or off <= loss):
                counts["wheel_off_first"] += 1
            elif loss is not None:
                counts["load_loss_first"] += 1
            else:
                counts["no_guard_or_loss_in_window"] += 1
    return dict(counts)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "checkpoint", "residual", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    plant = args.root / "motor_envelope_1208" / "candidate_frozen"
    config, checkpoint = [torch.load(path, map_location="cuda", weights_only=True) for path in (args.checkpoint, args.residual)]
    if config["physics"] != digest(plant / "wheel_plant.json") or checkpoint["frozen_model_sha"] != config["physics"]:
        raise ValueError("Stored parent, A residual, and Warp must use the same frozen physics")
    original = load_grounded_policy(config).eval()
    residual = Residual().cuda().eval()
    residual.load_state_dict(checkpoint["model"])
    factory = setup(plant, args.out)
    ref = ref_data(args.root / "calibration", "held")
    starts, covered = [], set()
    counts = Counter()
    for index, seed in enumerate(CAPTURE_SEEDS):
        batch = capture_starts(factory, ref, config, original, residual, seed, args.out / f"capture_{seed}")
        starts.extend(batch)
        covered.update((item["event"]["seed"], item["event"]["case"]) for item in batch)
        counts.update(item["event"]["phase"] for item in batch)
        print("capture", seed, len(batch), "unique starts", len(covered), dict(counts), flush=True)
        if index >= 2 and len(covered) >= 24 and counts["pre_loss"] >= 6:
            break
    if not starts:
        raise RuntimeError("The parent plus A residual did not provide complete support snapshots")
    torch.save(dict(physics=config["physics"], starts=starts), args.out / "starts.pt")
    entries, confirmed = [], []
    for batch_id, selected in enumerate(chunks(starts)):
        rows = run_pulses(factory, ref, config, original, residual, selected, [PULSES]*len(selected),
                          506300+batch_id, args.out / f"probe_{batch_id:02d}")
        finalists = []
        for index, (snapshot, branches) in enumerate(zip(selected, rows, strict=True)):
            ranked = sorted(range(2, len(PULSES)), key=lambda i: (branches[i]["high_ms"], branches[i]["low_ms"]), reverse=True)
            qualifying_branches = [i for i in ranked if qualifying(branches[:2], [branches[i]])]
            record = dict(snapshot["event"], baseline=timings(branches[:2]), best_high=max(r["high_ms"] for r in branches[2:]),
                          best_attempts=[dict(pulse=vars(PULSES[i]), **timings([branches[i]])[0]) for i in ranked[:3]],
                          attempts={"qualified_single": len(qualifying_branches), "total": len(PULSES)-2})
            entries.append(record)
            finalists.extend((snapshot, i) for i in qualifying_branches[:2])
        for k, finalists_batch in enumerate(chunks(finalists)):
            snapshots = [row for row, _ in finalists_batch]
            variants = [(PARENT, PARENT, PULSES[i], PULSES[i]) for _, i in finalists_batch]
            replays = run_pulses(factory, ref, config, original, residual, snapshots, variants,
                                 506400+batch_id*20+k, args.out / f"verify_{batch_id:02d}_{k:02d}")
            for (snapshot, pulse_index), repeated in zip(finalists_batch, replays, strict=True):
                if qualifying(repeated[:2], repeated[2:]):
                    confirmed.append(dict(snapshot["event"], pulse=vars(PULSES[pulse_index]),
                                          baseline=timings(repeated[:2]), modified=timings(repeated[2:])))
        save_json(args.out / "probe_progress.json", dict(processed=len(entries), total=len(starts), confirmed=len(confirmed)))
        print("probe", len(entries), "/", len(starts), "confirmed", len(confirmed), flush=True)
    distinct = {(row["seed"], row["case"]) for row in confirmed}
    seats = sorted({row["seat"] for row in confirmed})
    passed = len(covered) >= 24 and len(distinct) >= 4 and len(seats) >= 2
    report = dict(phase="finished", physics=config["physics"], passed=passed, distinct_starts=len(covered),
                  phase_counts=dict(counts), confirmed_cases=len(distinct), seats=seats, confirmed=confirmed,
                  captures=entries, baseline_diagnosis=diagnose(entries))
    save_json(args.out / "probe_result.json", report)
    print("probe gate", passed, "verified cases", len(distinct), "seats", seats,
          "diagnosis", report["baseline_diagnosis"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
