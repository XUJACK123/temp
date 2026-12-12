"""Test short leg and wheel coordination pulses from paired seated snapshots."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from probe_hero_grounded_handoff import configure
from probe_hero_handoff_gate import PROFILE, SNAPSHOT_FIELDS, opening
from screen_hero_grounded_checkpoints import SupportTrace, support_case
from search_hero_grounded_beam import frame_metrics
from train_hero_fold_1207 import arm, digest, ref_data, setup
from train_hero_grounded_cycle import BalanceResidualPolicy, GroundedRise, load_grounded_policy
from train_pure_rl import save_json


def options(device, seed):
    # All offsets are target commands into the existing servo, not override torques.
    axes = torch.eye(6, device=device)
    signs = torch.cat((axes, -axes))
    linked = axes[:3] + axes[3:]
    opposed = axes[:3] - axes[3:]
    generator = torch.Generator(device=device).manual_seed(seed + 61)
    random = torch.randn((18, 6), generator=generator, device=device).clamp(-1.7, 1.7)
    patterns = torch.cat((signs[:1] * 0., signs[:1] * 0., signs, linked, -linked,
                          opposed, -opposed, random, -random))
    amplitude = patterns.new_tensor([.17, .17, .25, .17, .17, .25])
    steps = torch.where(torch.arange(len(patterns), device=device) % 2 == 0, 5, 8)
    return patterns * amplitude, steps


def knee_recapture_options(pulses, events, with_feedback):
    recipes = [(0., 5, 0, False)] * 2
    recipes += [(a, d, wait, False) for a in (.10, .17, .24) for d in (5, 8) for wait in (0, 2, 4)]
    recipes += [(-.17, d, 0, False) for d in (5, 8)]
    recipes += [(a, d, 0, True) for a in (-.17, .17) for d in (5, 8)]
    if with_feedback:
        # Cross the observed useful knee adjustments with earlier and later feedback entry.
        recipes = recipes[:2] + [(.17, 5, 0, False)]
        recipes += [(a, d, 0, False) for a, d in ((0., 5), (.10, 8), (.17, 5), (.24, 5)) for _ in range(4)]
    patterns = pulses.new_zeros((len(events), len(recipes), 6))
    for i, event in enumerate(events):
        weak = event["weak_side"]
        for j, (amplitude, _, _, same_side) in enumerate(recipes):
            patterns[i, j, 1 + 3 * (weak if same_side else 1 - weak)] = amplitude
    duration = pulses.new_tensor([r[1] for r in recipes], dtype=torch.long).expand(len(events), -1)
    delay = pulses.new_tensor([r[2] for r in recipes], dtype=torch.long).expand_as(duration)
    return patterns, duration, delay


def refine_options(previous, paired, pulses, width, floor, per_seat=None, advance_ms=()):
    """Refine the strongest independent approaches and test actuator authority."""
    ranked = sorted(previous["rows"], key=lambda row: (
        row["best"][0]["high_ms"], row["best"][0]["low_ms"],
        row["best"][0]["peak_with_load_mm"]), reverse=True)
    if per_seat is None:
        chosen = []
        for row in ranked:
            if row["case"] not in {item["case"] for item in chosen} or len(chosen) < 3:
                chosen.append(row)
            if len(chosen) == 10:
                break
    else:
        by_case = {}
        for row in ranked:
            by_case.setdefault(row["case"], row)
        chosen = [row for seat in (1, 2, 3)
                  for row in [item for item in by_case.values() if item["seat"] == seat][:per_seat]]
    key = lambda row: (row["case"], row["kind"], row["start_ms"])
    lookup = {key(row): i for i, row in enumerate(paired["sources"])}
    selected = [lookup[key(row)] for row in chosen]
    pattern, duration, delay, gated = [], [], [], []
    offsets = [(1., 0, 0), (.65, 0, 0), (.84, 0, 0), (1.15, 0, 0),
               (1., -1, 0), (1., 1, 0), (1., 0, 1), (1., 0, 2)]
    offsets.extend((scale, 0, -advance // 10) for advance in advance_ms for scale in (.84, 1.))
    for row in chosen:
        patterns = [pulses[0], pulses[0]]
        durations, waits, limits = [5, 5], [0, 0], [False, False]
        for previous_action in row["best"][:3]:
            pulse = pulses[previous_action["index"]]
            steps = int(width[previous_action["index"]])
            for scale, duration_shift, start_shift in offsets:
                for mode in range(3 if floor else 2):
                    patterns.append(pulse * scale)
                    durations.append(min(8, max(5, steps + duration_shift)))
                    waits.append(start_shift)
                    limits.append(mode)
        pattern.append(torch.stack(patterns))
        duration.append(durations)
        delay.append(waits)
        gated.append(limits)
    return (selected, torch.stack(pattern), pulses.new_tensor(duration).long(),
            pulses.new_tensor(delay).long(), pulses.new_tensor(gated).long())


def extension_options(previous, paired, pulses, per_seat):
    """Follow the best bounded pulse with a second correction before the gate closes."""
    key = lambda row: (row["case"], row["kind"], row["start_ms"])
    lookup = {key(row): i for i, row in enumerate(paired["sources"])}
    candidates = []
    for row in previous["rows"]:
        first = max((o for o in row["options"] if o["early"]),
                    key=lambda o: (o["high_ms"], o["low_ms"], o["peak_with_load_mm"]), default=None)
        if first is not None and first["high_ms"] > 0:
            candidates.append((row, first))
    candidates.sort(key=lambda pair: (pair[1]["high_ms"], pair[1]["low_ms"]), reverse=True)
    best = {}
    for row, first in candidates:
        best.setdefault(row["case"], (row, first))
    cases = [pair for seat in (1, 2, 3) for pair in
             [pair for pair in best.values() if pair[0]["seat"] == seat][:per_seat]]
    if not cases:
        raise ValueError("No previous bounded corrections sustained high support")

    # Joint-only offsets, symmetrical pairs and opposed pairs. Scaling here
    # changes the request reference but never the actual motor protections.
    corrections = pulses[2:26] * .55
    corrections = corrections.repeat_interleave(2, dim=0)
    taps = torch.cat((pulses.new_zeros(6, 6), corrections.repeat(3, 1)))
    modes = [0, 0] + [1, 2] * ((len(taps) - 2) // 2)
    secondary_width = [0] * 6 + [6] * (len(taps) - 6)
    primary, duration, delay, extension = [], [], [], []
    for row, first in cases:
        pulse = pulses.new_tensor(first["pulse"])
        primary.append(torch.cat((pulses.new_zeros(2, 6), pulse.expand(len(taps) - 2, -1))))
        duration.append([0, 0] + [first["duration_ms"] // 10] * (len(taps) - 2))
        delay.append([0, 0] + [first["delay_ms"] // 10] * (len(taps) - 2))
        target = min(900, max(row["start_ms"] + first["delay_ms"] + first["duration_ms"] - 10,
                              (first["first_high_ms"] or 850) - 25))
        slots = [min(910, max(770, target + delta)) for delta in (-20, 0, 20)]
        extension.append([0] * 6 + [
            (slot - row["start_ms"]) // 10 for slot in slots for _ in range(len(corrections))
        ])
    n = len(cases)
    return ([lookup[key(row)] for row, _ in cases], torch.stack(primary), pulses.new_tensor(duration).long(),
            pulses.new_tensor(delay).long(), pulses.new_tensor(modes).long().expand(n, -1),
            taps.expand(n, -1, -1), pulses.new_tensor(secondary_width).long().expand(n, -1),
            pulses.new_tensor(extension).long())


def refine_pair_options(previous, paired, pulses, per_seat):
    """Vary timing and amplitude around actual paired corrections from the floor."""
    key = lambda row: (row["case"], row["kind"], row["start_ms"])
    lookup = {key(row): i for i, row in enumerate(paired["sources"])}
    ranked = sorted(previous["rows"], key=lambda row: row["best"][0]["high_ms"], reverse=True)
    selected = [row for seat in (1, 2, 3) for row in [x for x in ranked if x["seat"] == seat][:per_seat]]
    if not selected:
        raise ValueError("No previously screened correction pair")
    columns = [[] for _ in range(7)]
    timing = [(0, 0, 1., 0), (-1, 0, 1., 0), (1, 0, 1., 0), (0, -2, 1., 0),
              (0, -1, 1., 0), (0, 1, 1., 0), (0, 2, 1., 0), (0, 0, .75, 0),
              (0, 0, 1.25, 0), (0, 0, 1., -2), (0, 0, 1., 2)]
    for row in selected:
        old_loss = max(item["first_loss_ms"] or 0 for item in row["original"])
        options = [option for option in row["options"] if option["second_duration_ms"] and
                   (option["early"] or option["gated"])]
        ranked_options = sorted(options, key=lambda item: (item["high_ms"] >= 80 and
                                (item["first_loss_ms"] or 3000) > old_loss,
                                item["high_ms"], item["low_ms"]), reverse=True)
        unique = {}
        for item in ranked_options:
            signature = (item["delay_ms"], item["second_delay_ms"], tuple(item["second_pulse"]))
            unique.setdefault(signature, item)
            if len(unique) == 2:
                break
        anchors = list(unique.values())
        if len(anchors) != 2:
            raise ValueError("The paired refinement needs two distinct prior candidates per case")
        zero = [0.] * 6
        variants = [(zero, 0, 0, 0, zero, 0, 0)] * 2
        for item in anchors:
            first = item["pulse"], item["duration_ms"] // 10, item["delay_ms"] // 10
            variants.extend((*first, mode, zero, 0, 0) for mode in (1, 2))
        for item in anchors:
            for first_shift, second_shift, scale, width_shift in timing:
                for mode in (1, 2):
                    variants.append((item["pulse"], item["duration_ms"] // 10, item["delay_ms"] // 10 + first_shift,
                                     mode, [value * scale for value in item["second_pulse"]],
                                     item["second_duration_ms"] // 10 + width_shift,
                                     item["second_delay_ms"] // 10 + second_shift))
        for column, values in zip(columns, zip(*variants), strict=True):
            column.append(values)
    first, duration, delay, modes, second, second_width, second_delay = (pulses.new_tensor(x) for x in columns)
    return ([lookup[key(row)] for row in selected], first, duration.long(), delay.long(), modes.long(),
            second, second_width.long(), second_delay.long())


def evaluate_row(trace, reward, detail, history_air, start_ms, original_loss_ms):
    row = support_case(0, trace)
    if history_air:
        for key in ("low_ms", "high_ms", "stand_ms"):
            row[key] = 0
    time, live, guard, height, belly, other, g0, g1, l0, l1, roll, pitch, rr, pr, _ = trace.T
    carrying = (live > 0) & (guard == 0) & (belly == 0) & (other == 0)
    carrying &= (np.maximum(g0, g1) <= 8) & (np.minimum(l0, l1) >= .12) & (l0 + l1 >= .55)
    row["peak_with_load_mm"] = float(height[carrying].max(initial=0.))
    row["history_air"] = bool(history_air)
    window = min(15, max(1, (original_loss_ms - start_ms) // 10)) if original_loss_ms else 15
    ticks = np.flatnonzero((time[:-1] >= start_ms) & (time[:-1] < start_ms + 10 * window))
    row["return_before_baseline_loss"] = float(reward[ticks] @ (.9975 ** np.arange(len(ticks))))
    index = np.flatnonzero((time > start_ms) & (time <= start_ms + 80) & (live > 0))
    index = index[index <= len(detail)]
    if len(index):
        row["activation_diagnostic"] = dict(
            max_wheel_to_com_mm=(1000 * np.abs(detail[index - 1, :2]).max(axis=0)).tolist(),
            max_request_fraction=np.abs(detail[index - 1, 2:8]).max(axis=0).tolist(),
            fraction_steps_at_request_cap=(np.abs(detail[index - 1, 2:8]) >= .99).mean(axis=0).tolist(),
            peak_shaft_estimate_fraction=np.abs(detail[index - 1, 8:14]).max(axis=0).tolist(),
            max_pitch_speed=float(np.abs(pr[index]).max()),
            minimum_load_bw=np.minimum(l0[index], l1[index]).tolist())
    return row


@torch.inference_mode()
def screen(factory, ref, config, actor, archive, seed, out, previous=None, floor=False, early_start=680,
           per_seat=None, search_per_seat=None, second_pulse=False, advance_ms=(), refine_pair=False,
           *, continuation_steps=None, record_history=False, knee_recapture=False, feedback_poses=None):
    device = "cuda"
    paired = torch.load(archive, map_location=device, weights_only=True)
    if paired["physics"] != config["physics"]:
        raise ValueError("Snapshot and policy physics differ")
    pulses, width = options(device, seed)
    selected = [i for i, event in enumerate(paired["sources"])
                if not paired["progress"]["air_longest"][i]
                and not paired["progress"]["one_off_longest"][i]]
    secondary = None
    if second_pulse:
        options_for_pair = refine_pair_options if refine_pair else extension_options
        selected, pulses, width, wait, gated, *secondary = options_for_pair(previous, paired, pulses, per_seat)
    elif previous is None:
        if search_per_seat is not None:
            events = paired["sources"]
            preferred = ("before", "at_740", "catch", "at_680", "before_loss", "at_800")
            selected = [i for seat in (1, 2, 3)
                        for i in sorted((j for j in selected if events[j]["seat"] == seat),
                                        key=lambda j: (preferred.index(events[j]["kind"]), events[j]["case"])
                                        )[:search_per_seat]]
        pulses, width = pulses.expand(len(selected), -1, -1), width.expand(len(selected), -1)
        wait = torch.zeros_like(width)
        gated = wait.clone()
    else:
        selected, pulses, width, wait, gated = refine_options(previous, paired, pulses, width, floor, per_seat, advance_ms)
    events = [paired["sources"][i] for i in selected]
    if not events:
        return dict(seed=seed, eligible=0, rows=[])
    if knee_recapture:
        pulses, width, wait = knee_recapture_options(pulses, events, feedback_poses is not None)
        gated = torch.zeros_like(width)
    torch.manual_seed(seed)
    if floor:
        source = GroundedRise(factory, 36, seed, ref, **PROFILE)
        try:
            configure(source, config)
            source.e.gyro_noise = 0.
            arm(source, seed)
            original_cases = source.ids.new_tensor([event["case"] for event in events])
            start_snapshot = source.capture(original_cases)
            start_progress = {key: getattr(source, key)[original_cases].clone() for key in SNAPSHOT_FIELDS}
        finally:
            source.e.close()
    trials = pulses.shape[1]
    env = GroundedRise(factory, len(events) * trials, seed, ref, **PROFILE)
    trace = SupportTrace(out)
    try:
        configure(env, config)
        env.e.gyro_noise = 0.
        group = env.ids // trials
        pick = env.ids.new_tensor(selected)[group]
        env.restore(env.ids, start_snapshot if floor else paired["start"], group if floor else pick)
        for key, value in (start_progress if floor else paired["progress"]).items():
            getattr(env, key).copy_(value[group if floor else pick])
        env.seat[:] = env.ids.new_tensor([event["seat"] - 1 for event in events])[group]
        env.init_geometry()
        age = env.elapsed.clone()
        event_age = env.ids.new_tensor([event["start_ms"] // 10 for event in events])[group]
        trace.begin(env)
        trace.sample(env, (env.e.phase > 0) & ~env.done)
        rewards, detail, history = [], [], []
        pulse, duration, delay = pulses.flatten(0, 1), width.flatten(), wait.flatten()
        steps = continuation_steps if continuation_steps is not None else (185 if floor else 85)
        expansion = pulses.new_tensor([.15, .15, .20, .15, .15, .20])
        if feedback_poses is not None:
            from hero_capture_balance_1208 import CaptureBalance, state as balance_state

            variant = env.ids % trials
            feedback_index = (variant - 3).remainder(4)
            table = env.e.tensor([[.025, .25, 6., 40.], [.045, .40, 8., 45.],
                                  [.065, .60, 8., 45.], [.080, .75, 10., 55.]])
            capture_height, gain, blend, rise_rate = table[feedback_index].T
            capture = CaptureBalance(env, *feedback_poses,
                                     torch.stack((gain, blend, rise_rate, torch.full_like(gain, -12.)), dim=1),
                                     torch.zeros_like(env.done), ceiling_mm=132.)
            capture_tick = torch.full_like(env.elapsed, -1)
            release_tick = torch.full_like(env.elapsed, -1)
            steady = torch.zeros_like(env.elapsed)
        for step in range(steps):
            active = (env.e.phase > 0) & ~env.done
            observed = env.history.flatten(1)
            base = actor.actor(observed)[0].tanh()
            relative = env.elapsed - event_age - delay
            shape = torch.minimum(relative + 1, duration - relative).clamp(0, 2) * .5
            correction = shape[:, None] * pulse
            engaged = shape > 0
            if secondary is not None:
                tap, length, start_delay = secondary
                relative = env.elapsed - event_age - start_delay.flatten()
                envelope = torch.minimum(relative + 1, length.flatten() - relative).clamp(0, 2) * .5
                correction = correction + envelope[:, None] * tap.flatten(0, 1)
                engaged |= envelope > 0
                allowed = (env.elapsed * 10 >= early_start) & (env.elapsed * 10 < 950)
                correction = torch.where(allowed[:, None], correction, 0.)
                engaged &= allowed
            action = (base + correction).clamp(-1., 1.)
            if previous is not None:
                center = BalanceResidualPolicy.actor(actor, observed)[0].tanh()
                limit = actor.gate(observed)[:, None] * actor.observation_gain
                limit = limit + opening(env.elapsed, early_start)[:, None] * expansion * (gated.flatten() == 2)[:, None]
                action = torch.where((gated.flatten() > 0)[:, None] & engaged[:, None],
                                     (center + (action - center).clamp(-limit, limit)).clamp(-1., 1.), action)
            if feedback_poses is not None:
                height, loads, gaps, _, tilt, rates, dz, _, _, supported = frame_metrics(env)
                loaded = (loads.amin(1) >= .08) & (loads.sum(1) >= .40) & (gaps.amax(1) <= .008)
                enter = (active & (variant >= 3) & (capture_tick < 0) & (env.elapsed - age >= 5)
                         & loaded & (height >= capture_height) & (tilt.abs().amax(1) <= .38)
                         & (rates.abs().amax(1) <= 2.6) & (dz >= -.35))
                capture.arm_lanes(enter, balance_state(env), height)
                capture_tick[enter] = env.elapsed[enter]
                settled = (active & (capture_tick >= 0) & (env.elapsed - capture_tick >= 14) & supported
                           & (height >= .110) & (tilt.abs().amax(1) < .18)
                           & (rates.abs().amax(1) < .75) & (dz.abs() <= .30))
                steady = torch.where(settled, steady + 1, 0)
                release = (release_tick < 0) & (steady >= 3)
                release_tick[release] = env.elapsed[release]
                assisted = capture.step(action, (env.elapsed - capture_tick).clamp_min(0))
                action = torch.where((capture.enabled & (release_tick < 0))[:, None], assisted, action)
            if previous is not None or record_history:
                history.append(observed.half())
            reward, _, _ = env.step(action, age + steps + 1)
            rewards.append(reward)
            _, _, _, line, _, _, _, _, _, _ = frame_metrics(env)
            port = env.e.wheel_plant.hero_port()
            detail.append(torch.column_stack((line, env.e.drive / env.e.cap, port.driver.value / port.caps, action)))
            trace.sample(env, active)
            if step >= 20 and bool(env.done.all()):
                break
        path = torch.stack(trace.samples, dim=1).cpu().numpy()
        reward = torch.stack(rewards, dim=1).cpu().numpy()
        telemetry = torch.stack(detail, dim=1).cpu().numpy()
        np.savez_compressed(out / "telemetry.npz", trace=path, trace_fields=trace.fields,
                            reward=reward, telemetry=telemetry, pulses=pulses.cpu().numpy(),
                            steps=width.cpu().numpy(), delays=wait.cpu().numpy(), gated=gated.cpu().numpy())
        if history:
            torch.save(dict(history=torch.stack(history, 1).cpu(), sources=events), out / "history.pt")
        rows = []
        for i, event in enumerate(events):
            options_rows = []
            for variant in range(trials):
                j = i * trials + variant
                row = evaluate_row(path[j], reward[j], telemetry[j], False,
                                   event["start_ms"], event["original_loss_ms"])
                row.update(index=variant, duration_ms=int(width[i, variant]) * 10,
                           delay_ms=int(wait[i, variant]) * 10, gated=int(gated[i, variant]) == 1,
                           early=int(gated[i, variant]) == 2,
                           pulse=pulses[i, variant].tolist(), seat=event["seat"])
                if feedback_poses is not None:
                    enter, release = int(capture_tick[j]), int(release_tick[j])
                    row.update(feedback_start_ms=None if enter < 0 else enter * 10,
                               release_ms=None if release < 0 else release * 10)
                    if release >= 0:
                        on_policy = path[j].copy()
                        on_policy[on_policy[:, 0] < release * 10, 14] = 0.
                        row["independent_stand_ms"] = support_case(0, on_policy)["stand_ms"]
                if secondary is not None:
                    tap, length, start_delay = secondary
                    row.update(second_pulse=tap[i, variant].tolist(), second_duration_ms=int(length[i, variant]) * 10,
                               second_delay_ms=int(start_delay[i, variant]) * 10)
                options_rows.append(row)
            repro = options_rows[:2]
            best = sorted(options_rows[2:], key=lambda x: (x["high_ms"], x["low_ms"], x["peak_with_load_mm"]),
                          reverse=True)[:4]
            before = max(row["high_ms"] for row in repro)
            loss = max((row["first_loss_ms"] or 0 for row in repro), default=0)
            wins = [row for row in options_rows[2:] if row["high_ms"] >= max(120, before + 50)
                    and row["peak_with_load_mm"] > max(a["peak_with_load_mm"] for a in repro)
                    and (knee_recapture or row["first_loss_ms"] is None or row["first_loss_ms"] > loss)]
            extra = {}
            if secondary is not None:
                reference = max(row["high_ms"] for row in options_rows[2:6])
                extra["single_pulse_reference_ms"] = reference
            rows.append(dict(event, original=repro, best=best, wins=wins, options=options_rows, **extra))
        return dict(seed=seed, eligible=len(events), variations=trials - 2, rows=rows)
    finally:
        env.e.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "out", "checkpoint", "paired"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--refine", type=Path)
    parser.add_argument("--floor-replay", action="store_true")
    parser.add_argument("--early-start-ms", type=int, default=680)
    parser.add_argument("--continuation-steps", type=int,
                        help="Observe recovery for this many 10 ms policy steps after restoration")
    parser.add_argument("--record-history", action="store_true",
                        help="Save board observations for first-pass action comparisons")
    parser.add_argument("--knee-recapture", action="store_true",
                        help="Vary knee corrections from weak-wheel snapshots and score sustained high recapture")
    parser.add_argument("--capture-feedback", action="store_true",
                        help="Try supported ascent feedback after recontact, then return control to the candidate")
    parser.add_argument("--refine-per-seat", type=int,
                        help="Use this many distinct parent trajectories from each seated template")
    parser.add_argument("--search-per-seat", type=int, help="Limit the first pass to this many starts per template")
    parser.add_argument("--second-pulse", action="store_true",
                        help="Pair the winning pulse with a second bounded pulse before the gate closes")
    parser.add_argument("--refine-pair", action="store_true",
                        help="Vary timing and amplitude around an already screened pulse pair")
    parser.add_argument("--advance-ms", type=int, action="append", default=[],
                        help="Also replay the selected first pulses this much earlier from the floor")
    parser.add_argument("--seed", type=int, action="append", required=True)
    args = parser.parse_args()
    if args.continuation_steps is not None and args.continuation_steps < 20:
        parser.error("--continuation-steps must cover at least 200 ms")
    if args.floor_replay and args.refine is None:
        parser.error("--floor-replay needs --refine")
    if args.refine_per_seat is not None and (args.refine_per_seat < 1 or args.refine is None):
        parser.error("--refine-per-seat needs a positive count and --refine")
    if args.search_per_seat is not None and (args.search_per_seat < 1 or args.refine is not None):
        parser.error("--search-per-seat needs a positive count in the first pass")
    if args.knee_recapture and (args.refine is not None or args.floor_replay):
        parser.error("--knee-recapture operates on the first pass from weak-wheel snapshots")
    if args.capture_feedback and not args.knee_recapture:
        parser.error("--capture-feedback requires --knee-recapture")
    if args.second_pulse and (not args.floor_replay or args.refine_per_seat is None):
        parser.error("--second-pulse needs full floor replay and a per-template count")
    if args.refine_pair and not args.second_pulse:
        parser.error("--refine-pair needs a previous two-pulse floor replay")
    if args.advance_ms and (not args.floor_replay or args.second_pulse or
                            any(value < 10 or value % 10 for value in args.advance_ms)):
        parser.error("--advance-ms needs a single-pulse floor refinement in positive multiples of 10 ms")
    plant = args.root / "motor_envelope_1208" / "candidate_frozen"
    config = torch.load(args.checkpoint, map_location="cuda", weights_only=True)
    if config["physics"] != digest(plant / "wheel_plant.json"):
        raise ValueError("Checkpoint and plant physics differ")
    args.out.mkdir(parents=True, exist_ok=False)
    factory = setup(plant, args.out)
    ref = ref_data(args.root / "calibration", "held")
    actor = load_grounded_policy(config).eval()
    feedback_poses = None
    if args.capture_feedback:
        from probe_hero_grounded_handoff import load_balance

        feedback_poses = load_balance(args.root, plant)
    status = dict(phase="searching", physics=config["physics"][:12], update=config["updates"],
                  early_start_ms=args.early_start_ms, floor_replay=args.floor_replay,
                  second_pulse=args.second_pulse, refine_pair=args.refine_pair, advance_ms=args.advance_ms,
                  continuation_steps=args.continuation_steps, knee_recapture=args.knee_recapture,
                  capture_feedback=args.capture_feedback, seeds=[])
    save_json(args.out / "progress.json", status)
    for seed in args.seed:
        name = f"seed_{seed}"
        previous = None
        if args.refine is not None:
            previous = json.loads((args.refine / f"{name}.json").read_text(encoding="utf-8"))
        batch = screen(factory, ref, config, actor, args.paired / name / "paired_samples.pt", seed, args.out / name,
                       previous, args.floor_replay, args.early_start_ms, args.refine_per_seat, args.search_per_seat,
                       args.second_pulse, args.advance_ms, args.refine_pair,
                       continuation_steps=args.continuation_steps, record_history=args.record_history,
                       knee_recapture=args.knee_recapture, feedback_poses=feedback_poses)
        result_path = args.out / f"{name}.json"
        save_json(result_path, batch)
        summary = dict(seed=seed, snapshot_count=batch["eligible"], options=batch.get("variations", 0),
                       successful_mothers=len({row["case"] for row in batch["rows"] if row["wins"]}),
                       gated_successful_mothers=len({row["case"] for row in batch["rows"]
                                                     if any(w["gated"] for w in row["wins"])}),
                       early_successful_mothers=len({row["case"] for row in batch["rows"]
                                                     if any(w["early"] for w in row["wins"])}),
                       bounded_mothers_by_seat=[
                           len({row["case"] for row in batch["rows"] if row["seat"] == seat
                                and any(w["early"] or w["gated"] for w in row["wins"])})
                           for seat in (1, 2, 3)],
                       original_high_ms=max((a["high_ms"] for row in batch["rows"] for a in row["original"]), default=0),
                       best_high_ms=max((a["high_ms"] for row in batch["rows"] for a in row["best"]), default=0),
                       best_low_ms=max((a["low_ms"] for row in batch["rows"] for a in row["best"]), default=0),
                       best_independent_ms=max((a.get("independent_stand_ms", 0) for row in batch["rows"]
                                                for a in row["options"]), default=0))
        status["seeds"].append(summary)
        save_json(args.out / "progress.json", status)
        print(summary, flush=True)
    save_json(args.out / "progress.json", dict(status, phase="finished"))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
