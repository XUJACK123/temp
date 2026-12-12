"""Evaluate saved recovery actors on the current frozen robot from identical seated poses."""

import argparse
import json
from pathlib import Path

import torch

from board_field_env import FieldEnv
from probe_local_high_load import pack
from standing_metrics import upright
from train_board_field import new_policy
from train_fudan_recover import vary_seated_starts
from train_local_support_duration import tail


def make_env(factory, n, seed, interface):
    if interface == "pd":
        return tail.TailEnv(factory, n, seed, tail.CONFIG["ordered"], False)
    return FieldEnv(factory, n, seed, "A", None, course=(0, 0, 0, 0, 100), stress="nominal")


def load_actor(path, interface):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if interface == "pd":
        actor = tail.load_policy(path)
    else:
        weights = state.get("model", state)
        if state.get("policy_type") in ("coordinated_return_phase_v1", "adaptive_balance_supermimic_v1",
                                        "logit_balance_ppo_v1", "knee_assist_balance_ppo_v1",
                                        "late_knee_balance_ppo_v1"):
            from coordinated_return_policy import (AdaptiveBalancePolicy, CoordinatedPhasePolicy,
                                                   KneeAssistBalancePolicy, LateKneeBalancePolicy,
                                                   LogitBalancePolicy)

            policy_classes = {cls.policy_type: cls for cls in
                              (CoordinatedPhasePolicy, AdaptiveBalancePolicy, LogitBalancePolicy,
                               KneeAssistBalancePolicy, LateKneeBalancePolicy)}
            cls = policy_classes[state["policy_type"]]
            actor = cls(new_policy(), weights["timing"].cuda())
            actor.load_state_dict(weights)
        elif "policy.anchor.encoder.0.weight" in weights and "adjust.0.weight" in weights:
            from train_overnight_full_seat_exploration import ExplorePolicy
            from train_recovery_context_gate import ContextPolicy

            actor = ExplorePolicy(ContextPolicy(new_policy(), new_policy())).cuda()
            actor.load_state_dict(weights)
        else:
            actor = new_policy()
            for name in ("encoder", "speed_head", "action_head"):
                prefix = name + "."
                layer = getattr(actor, name)
                layer.load_state_dict({key[len(prefix):]: value for key, value in weights.items()
                                       if key.startswith(prefix)})
    meta = {k: state[k] for k in ("update", "iteration", "step", "physical")
            if isinstance(state.get(k), (int, str))}
    return actor.eval(), meta


@torch.no_grad()
def evaluate(factory, entrants, interface, seeds, per_seed, out, *, leg_profile=None, rollout_steps=1500,
             capture_graph=True):
    states, waits = [], []
    for seed in seeds:
        source = make_env(factory, per_seed, seed, interface)
        try:
            vary_seated_starts(source, seed, None)
            source.forward()
            states.append(source.capture(source.ids))
            waits.append(int(source.e.pre_enable_wait.max()))
        finally:
            source.e.close()
    starts = pack(states)
    width = len(seeds) * per_seed
    env = make_env(factory, len(entrants) * width, seeds[0], interface)
    if not capture_graph:
        env.e.v2_graphs = {}
    try:
        env.restore(env.ids, starts, env.ids % width)
        initial = tail.height_points(env.e).clone()
        arch_count = torch.zeros_like(env.elapsed)
        arched = torch.zeros_like(env.done)
        durations = torch.zeros((env.n, 7), device=env.device, dtype=torch.long)
        longest = torch.zeros_like(durations)
        peak_ground_clearance = torch.zeros_like(env.peak)
        peak_loaded_height = torch.zeros_like(env.peak)
        peak_effective_load = torch.zeros_like(env.peak)
        first3 = torch.full_like(env.elapsed, -1)
        measure_separation = leg_profile is not None and leg_profile.wheel_coherence
        if measure_separation:
            first_separation = env.peak.new_full((env.n,), -1.)
            separation_prefix = torch.zeros_like(env.peak)
            separation_during_load = torch.zeros_like(env.peak)
            separation_load_frames = torch.zeros_like(env.elapsed)
            fixed_late_sum = torch.zeros_like(env.peak)
            fixed_late_separation = env.peak.new_full((env.n,), -1.)
            first_catch_ended = torch.zeros_like(env.done)
            fixed_distance_sum = env.peak.new_zeros((env.n, 3))
            fixed_distance_frames = env.elapsed.new_zeros((env.n, 3))
            wheel_start_x = env.peak.new_zeros((env.n, 2))
            wheel_excursion = env.peak.new_zeros((env.n, 2))
            late_alignment_run = torch.zeros_like(env.elapsed)
            late_alignment_best = torch.zeros_like(env.elapsed)
        if leg_profile is not None:
            bearing_gap_sum = torch.zeros_like(env.peak)
            bearing_frames = torch.zeros_like(env.elapsed)
            aligned_frames = torch.zeros_like(env.elapsed)
            sync_run = torch.zeros_like(env.elapsed)
            sync_peak = torch.zeros_like(env.elapsed)
            first_loss = torch.zeros_like(env.elapsed)
        for t in range(max(waits) + rollout_steps):
            active = (env.e.phase > 0) & ~env.done
            initial.copy_(torch.where((active & (env.elapsed == 0))[:, None],
                                      tail.height_points(env.e), initial))
            commands = []
            for lane, (_, actor, _, _) in enumerate(entrants):
                history = env.history[lane * width:(lane + 1) * width]
                if interface == "pd":
                    command = actor.targets(actor(history[:, -1], history.flatten(1)))
                else:
                    command = actor.actor(history.flatten(1).half().float())[0].tanh()
                commands.append(command)
            _, ended, _ = env.step(torch.cat(commands), tail.HORIZON)
            e = env.e
            w, belly_contacts, forbidden = e._contact_values()
            clearance = e._clearance()
            active = active & ~ended & ~forbidden
            near = env.wheel_ground_gap().amax(1) <= .003
            both = active & near & (w.amin(1) >= .12)
            rear_up = (tail.height_points(e)[:, 0] - initial[:, 0]) >= .020
            arch_count = torch.where(both & rear_up, arch_count + 1, 0)
            arched |= arch_count >= 6
            belly_force = (e.contacts.data.net_forces_w[:, e.belly_contact, 2] / e.weight).clamp_min(0.)
            effective = torch.minimum(w.sum(1), 1 - belly_force)
            valid_load = both & arched
            bearing = both & ~belly_contacts & (w.sum(1) >= .55)
            carried3 = bearing & (clearance >= .003)
            if leg_profile is not None:
                leg_gap_deg = leg_profile.leg_difference_from_qpos(e.qpos).rad2deg()
                bearing_gap_sum += torch.where(bearing, leg_gap_deg, 0.)
                bearing_frames += bearing
                aligned_frames += bearing & (leg_gap_deg <= 20.)
                sync_run = torch.where(carried3 & (leg_gap_deg <= 20.), sync_run + 1, 0)
                sync_peak = torch.maximum(sync_peak, sync_run)
                lost = (durations[:, 2] >= 4) & ~carried3 & (first_loss == 0)
                both_low = (w.amin(1) < .12) & (w.amax(1) < .12)
                loss_checks = torch.column_stack((ended | forbidden, belly_contacts, both_low,
                                                  w[:, 0] < .12, w[:, 1] < .12, w.sum(1) < .55,
                                                  ~near, clearance < .003, torch.ones_like(lost)))
                first_loss = torch.where(lost, loss_checks.long().argmax(1) + 1, first_loss)
            if measure_separation:
                plant = e.wheel_plant
                centers = plant.geom_pos[:, plant.wheels]
                forward = env.rotation(e.qpos[:, 3:7])[:, :, 0]
                separation = ((centers[:, 0] - centers[:, 1]) * forward).sum(1).abs() * 1000.
                x = ((centers - e.qpos[:, None, :3]) * forward[:, None, :]).sum(-1) * 1000.
                wheel_start_x.copy_(torch.where((active & (env.elapsed == 1))[:, None], x, wheel_start_x))
                moved = torch.where((active & (env.elapsed <= 100))[:, None], (x - wheel_start_x).abs(), 0.)
                wheel_excursion = torch.maximum(wheel_excursion, moved)
                time_mask = active[:, None] & torch.column_stack((
                    (env.elapsed >= 30) & (env.elapsed < 60),
                    (env.elapsed >= 60) & (env.elapsed < 80),
                    (env.elapsed >= 80) & (env.elapsed < 100)))
                fixed_distance_sum += separation[:, None] * time_mask
                fixed_distance_frames += time_mask
                late_alignment_run = (late_alignment_run + 1) * (time_mask[:, 2] & (separation <= 100.))
                late_alignment_best = torch.maximum(late_alignment_best, late_alignment_run)
                beyond_first30 = carried3 & (durations[:, 2] >= 4)
                separation_during_load += torch.where(beyond_first30, separation, 0.)
                separation_load_frames += beyond_first30
                separation_prefix = torch.where(carried3, separation_prefix + separation, 0.)
                first_separation = torch.where(carried3 & (durations[:, 2] == 3) & (first_separation < 0.),
                                               separation_prefix / 4., first_separation)
                first_catch_ended |= (first_separation >= 0.) & ~carried3
                in_late_window = beyond_first30 & (durations[:, 2] <= 7) & ~first_catch_ended
                fixed_late_sum = torch.where(carried3, fixed_late_sum + torch.where(in_late_window, separation, 0.), 0.)
                fixed_late_separation = torch.where(
                    in_late_window & (durations[:, 2] == 7) & (fixed_late_separation < 0.),
                    fixed_late_sum / 4., fixed_late_separation)
            attitude = env.angles(e.qpos[:, 3:7])[:, :2]
            standing = active & upright(w, belly_contacts, forbidden, clearance, e.height, attitude, e.qvel[:, 3:6])
            hits = torch.column_stack((valid_load & (effective >= .45), valid_load & (effective >= .50),
                           carried3, bearing & (clearance >= .015), bearing & (clearance >= .080),
                           standing, both))
            durations = torch.where(hits, durations + 1, 0)
            longest = torch.maximum(longest, durations)
            first3 = torch.where((first3 < 0) & (durations[:, 2] >= 6), env.elapsed * 10, first3)
            peak_ground_clearance = torch.maximum(peak_ground_clearance, torch.where(active & ~belly_contacts, clearance, 0.))
            peak_loaded_height = torch.maximum(peak_loaded_height, torch.where(bearing, clearance, 0.))
            peak_effective_load = torch.maximum(peak_effective_load, torch.where(valid_load, effective, 0.))
            if t % 300 == 0:
                tail.status(out, "evaluating", interface=interface, decision=t, total=max(waits)+rollout_steps,
                            entrants=len(entrants))
            if t % 16 == 15 and bool(env.done.all()):
                break
        reports = []
        for lane, (name, _, path, meta) in enumerate(entrants):
            batches = []
            for j, seed in enumerate(seeds):
                s = slice(lane * width + j * per_seed, lane * width + (j + 1) * per_seed)
                ms = (longest[s] - 1).clamp_min(0) * 10
                peak = peak_ground_clearance[s] * 1000
                counts = dict(arch=int(arched[s].sum()), lift20=int((peak >= 20).sum()),
                              share45_20=int((ms[:, 0] >= 20).sum()), share45_50=int((ms[:, 0] >= 50).sum()),
                              transfer50_50=int((ms[:, 1] >= 50).sum()),
                              loaded3_50=int((ms[:, 2] >= 50).sum()), loaded15_50=int((ms[:, 3] >= 50).sum()),
                              loaded80_1000=int((ms[:, 4] >= 1000).sum()), stand3=int((ms[:, 5] >= 3000).sum()),
                              stand10=int((ms[:, 5] >= 10000).sum()), hip=int(((env.reason[s] & 1) != 0).sum()))
                batches.append(dict(seed=seed, n=per_seed, **counts, max_clearance_mm=float(peak.max()),
                                    max_loaded_mm=float(1000 * peak_loaded_height[s].max()),
                                    peak_effective_pct_mean=float(100 * peak_effective_load[s].mean()),
                                    per_case=dict(pose=env.seat[s].tolist(), duration_ms=ms.tolist(),
                                                  reasons=env.reason[s].tolist(), first_loaded3_ms=first3[s].tolist())))
                if leg_profile is not None:
                    seen = bearing_frames[s] > 0
                    total = int(bearing_frames[s].sum())
                    sync_ms = (sync_peak[s] - 1).clamp_min(0) * 10
                    batches[-1]["leg_alignment"] = dict(
                        bearing_cases=int(seen.sum()), bearing_frames=total,
                        mean_gap_deg=float(bearing_gap_sum[s].sum() / total) if total else None,
                        within_20_deg_frames=int(aligned_frames[s].sum()),
                        per_case_mean_gap_deg=(bearing_gap_sum[s] / bearing_frames[s].clamp_min(1.)).tolist(),
                        per_case_bearing_frames=bearing_frames[s].tolist(),
                        synchronized_3mm_50ms=int((sync_ms >= 50).sum()),
                        synchronized_3mm_100ms=int((sync_ms >= 100).sum()),
                        max_synchronized_3mm_ms=int(sync_ms.max()),
                        per_case_synchronized_3mm_ms=sync_ms.tolist(),
                    )
                    loss_names = ("none", "protection", "belly_contact", "both_wheels_low", "wheel_0", "wheel_1",
                                  "total_load", "wheel_gap", "clearance", "other")
                    loss_counts = torch.bincount(first_loss[s], minlength=len(loss_names)).tolist()
                    batches[-1]["first_loss_after_30ms"] = dict(zip(loss_names, loss_counts, strict=True))
                if measure_separation:
                    first = first_separation[s]
                    have_first = first >= 0.
                    later = separation_load_frames[s]
                    have_later = later > 0
                    later_mean = torch.where(have_later, separation_during_load[s] / later.clamp_min(1), -1.)
                    fixed_late = fixed_late_separation[s]
                    sample_counts = env.peak.new_tensor([30., 20., 20.])
                    fixed_distance = torch.where(fixed_distance_frames[s] == sample_counts,
                                                 fixed_distance_sum[s] / sample_counts, -1.)
                    batches[-1]["wheel_separation"] = dict(
                        first_30ms_cases=int(have_first.sum()),
                        median_first_30ms_mm=float(first[have_first].median()) if have_first.any() else None,
                        per_case_first_30ms_mm=first.tolist(),
                        after_30ms_cases=int(have_later.sum()),
                        median_after_30ms_mm=float(later_mean[have_later].median()) if have_later.any() else None,
                        per_case_after_30ms_mm=later_mean.tolist(),
                        cases_40_70ms=int((fixed_late >= 0.).sum()),
                        per_case_40_70ms_mm=fixed_late.tolist(),
                        per_case_elapsed_300_590ms_mm=fixed_distance[:, 0].tolist(),
                        per_case_elapsed_600_790ms_mm=fixed_distance[:, 1].tolist(),
                        per_case_elapsed_800_990ms_mm=fixed_distance[:, 2].tolist(),
                        per_case_late_alignment_ticks=torch.where(fixed_distance[:, 2] >= 0.,
                                                                  late_alignment_best[s], 0).tolist(),
                        per_case_wheel_excursion_1s_mm=wheel_excursion[s].tolist(),
                    )
            reports.append(dict(name=name, interface=interface, path=str(path), sha256=tail.digest(path),
                                metadata=meta, batches=batches))
        return reports
    finally:
        env.e.close()


def main(args):
    roster = json.loads(args.roster.read_text(encoding="utf-8-sig"))
    if tail.digest(args.inputs / "wheel_plant.json") != tail.PHYSICS or tail.digest(args.inputs / "starts.json") != tail.STARTS:
        raise ValueError("Mismatched frozen physical inputs")
    factory = tail.setup(args.inputs, args.out)
    seeds = tuple(args.seeds)
    reports, skipped = [], []
    for interface in ("pd", "direct"):
        entrants = []
        for row in roster:
            if row["interface"] != interface:
                continue
            path = Path(row["path"])
            try:
                actor, meta = load_actor(path, interface)
                entrants.append((row["name"], actor, path, meta))
            except (ImportError, RuntimeError, ValueError, KeyError, OSError) as err:
                skipped.append(dict(row, error=str(err).splitlines()[0]))
        if entrants:
            reports.extend(evaluate(factory, entrants, interface, seeds, args.per_seed, args.out))
            tail.save_json(args.out / "results.json", dict(physics=tail.PHYSICS, starts=tail.STARTS,
                           seeds=seeds, reports=reports, skipped=skipped))
    tail.status(args.out, "complete", evaluated=len(reports), skipped=len(skipped))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("out", "inputs", "roster"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--per-seed", type=int, default=24)
    cli.add_argument("--seeds", type=int, nargs=2, default=(668013, 668029))
    args = cli.parse_args()
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main(args)
