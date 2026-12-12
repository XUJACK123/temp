"""Train a bounded early correction and admit it using independent seated starts."""

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from probe_hero_grounded_handoff import configure
from probe_hero_handoff_gate import PROFILE
from screen_hero_grounded_checkpoints import SupportTrace, review_paired
from train_board_field import collect
from train_hero_fold_1207 import arm, digest, ref_data, setup
from train_hero_grounded_cycle import GroundedRise, load_grounded_policy, verified_balance_bank
from train_pure_rl import save_json, update


PROMOTION_SEEDS = (499443, 499449)
FINAL_SEEDS = (499451, 499457)
PREFIT_SEEDS = (499461, 499463)
EARLY_START = 640
MAX_LR, MIN_LR, LIMIT_KL = 1.5e-6, 3.5e-7, .02


def load_lessons(directory, snapshots, actor, physical, *, additional_sources=()):
    labels, states, progression, sources = [], [], [], []
    device = actor.log_std.device
    inputs = [(p, snapshots) for p in sorted(directory.glob("seed_*.json"))]
    inputs += [(p, saved) for replay, saved in additional_sources for p in sorted(replay.glob("seed_*.json"))]
    included = {}
    for filename, snapshots in inputs:
        directory = filename.parent
        batch = json.loads(filename.read_text(encoding="utf-8"))
        traces = torch.load(directory / filename.stem / "history.pt", weights_only=True)
        saved = torch.load(snapshots / filename.stem / "paired_samples.pt", weights_only=True)
        if saved["physics"] != physical:
            raise ValueError("The correction and training physics differ")
        data = np.load(directory / filename.stem / "telemetry.npz")
        commands = data["telemetry"][..., -6:]
        paths = data["trace"]
        eligible = {}
        for i, row in enumerate(batch["rows"]):
            for win in row["wins"]:
                if not (win["early"] or win["gated"]):
                    continue
                matched = row["options"][win["index"] - 1] if win["early"] else row["original"][0]
                if win["high_ms"] < matched["high_ms"] + 50:
                    continue
                current = eligible.get(row["case"])
                if current is None or win["high_ms"] > current[2]["high_ms"]:
                    eligible[row["case"]] = (i, row, win)
        if not eligible and not additional_sources:
            raise ValueError(f"No replayable correction from seed {batch['seed']}")
        for i, row, win in eligible.values():
            mother = (batch["seed"], row["case"])
            existing = included.get(mother)
            if existing is not None and sources[existing]["high_ms"] >= win["high_ms"]:
                continue
            lane = i * len(row["options"]) + win["index"]
            observed = traces["history"][lane].to(device=device, dtype=torch.float32)
            target = torch.as_tensor(commands[lane], device=device)
            with torch.no_grad():
                full = actor.actor(observed)[0].tanh()
            age = 3000. * observed[:, -1]
            before = row["start_ms"] + win["delay_ms"]
            pulses = (age >= before - 1) & (age < before + win["duration_ms"] - 1)
            if win.get("second_duration_ms", 0):
                second = row["start_ms"] + win["second_delay_ms"]
                pulses |= (age >= second - 1) & (age < second + win["second_duration_ms"] - 1)
            useful = pulses & ((target-full).abs().amax(1) >= .01) & (actor.early_gate(observed) >= .05)
            useful &= torch.as_tensor(paths[lane, :-1, 2] == 0, device=device)
            if useful.sum() < 2:
                continue
            preserve = (age >= EARLY_START) & (age < 950) & ~pulses
            preserve &= torch.as_tensor(paths[lane, :-1, 2] == 0, device=device)
            snapshot = next(k for k, entry in enumerate(saved["sources"])
                            if all(entry[key] == row[key] for key in ("case", "kind", "start_ms")))
            entry = ((observed[useful], target[useful], observed[preserve], full[preserve]),
                     {key: value[snapshot] for key, value in saved["start"].items()},
                     {key: value[snapshot] for key, value in saved["progress"].items()},
                     dict(seed=batch["seed"], case=row["case"], seat=row["seat"],
                          start_ms=row["start_ms"], frames=int(useful.sum()), high_ms=win["high_ms"]))
            if existing is None:
                included[mother] = len(sources)
                for items, value in zip((labels, states, progression, sources), entry, strict=True):
                    items.append(value)
            else:
                for items, value in zip((labels, states, progression, sources), entry, strict=True):
                    items[existing] = value
    if len({row["seed"] for row in sources}) < 2:
        raise ValueError("Both diagnostic seeds need verified, representable action labels")
    stack = lambda rows: {key: torch.stack([row[key] for row in rows]).to(device) for key in rows[0]}
    return labels, stack(states), stack(progression), sources


class HandoffRise(GroundedRise):
    def __init__(self, factory, worlds, seed, ref, bank, progress, records, standing):
        self.handoff_progress = progress
        self.handoff_seat = progress["elapsed"].new_tensor([row["seat"] - 1 for row in records])
        super().__init__(factory, worlds, seed, ref, preload=(bank, progress["elapsed"]),
                         balance_preload=standing, balance_reset_fraction=.10, transition_reset_fraction=.25,
                         match_rollout=True, **PROFILE)

    def reset(self, ids):
        super().reset(ids)
        if self.initial_belly is None:
            return
        restored = ids[self.from_preload[ids]]
        if len(restored):
            picks = self.preload_index[restored]
            for key, value in self.handoff_progress.items():
                getattr(self, key)[restored] = value[picks]
            self.seat[restored] = self.handoff_seat[picks]

    def source(self):
        return self.from_preload.long() + 2 * self.from_balance.long()


@torch.no_grad()
def measured_kl(actor, data, worlds, *, normalized_command_noise=False):
    if not bool(data[7].any()):
        return 0.
    # Match the CUDA matmul shape used at collection. Filtering before the
    # actor forward can change the GEMM kernel and perturb saturated logits.
    h, s = data[0], data[1]
    mean = torch.cat([actor.actor(a.float(), b.float())[0] for a, b in
                      zip(h.split(worlds), s.split(worlds), strict=True)])
    if normalized_command_noise:
        mean = mean.tanh()
    diff = (mean[data[7]] - data[9][data[7]]) / data[10][data[7]]
    return float((.5 * diff.square().sum(1)).mean())


def guarded_update(actor, optimizer, data, supervision, worlds, *, normalized_command_noise=False,
                   max_lr=MAX_LR, min_lr=MIN_LR, candidate_constraint=None):
    if not 0. < min_lr <= max_lr:
        raise ValueError("Guarded PPO requires positive learning-rate bounds")
    before = measured_kl(actor, data, worlds, normalized_command_noise=normalized_command_noise)
    if not math.isfinite(before) or before > 1.e-5:
        raise ValueError(f"Recorded policy and pre-update policy differ, KL={before:.7g}")
    snapshot = {k: p.detach().clone() for k, p in actor.named_parameters() if p.requires_grad}
    optimizer_state = deepcopy(optimizer.state_dict())
    learning_rate = optimizer.param_groups[0]["lr"]
    rng = torch.cuda.get_rng_state()
    measured = []
    constraints = []
    for attempt in range(2):
        try:
            stats = update(actor, optimizer, data, 4096, max_lr, epochs=2, auxiliary_coef=0.,
                           entropy_coef=.002, std_max=.145, supervision=supervision,
                           fixed_behavior_std=True, minimum_lr=min_lr,
                           normalized_command_noise=normalized_command_noise)
            final_kl = measured_kl(actor, data, worlds, normalized_command_noise=normalized_command_noise)
        except FloatingPointError:
            stats, final_kl = {}, math.inf
        measured.append(final_kl if math.isfinite(final_kl) else None)
        allowed = final_kl <= LIMIT_KL
        if allowed and candidate_constraint is not None:
            allowed, diagnostic = candidate_constraint(actor)
            constraints.append(diagnostic)
        if allowed:
            report = dict(stats, pre_update_kl=before, post_update_kl=final_kl, kl_attempts=measured, accepted=True)
            if candidate_constraint is not None:
                report["constraint_attempts"] = constraints
            return report
        with torch.no_grad():
            for key, previous in snapshot.items():
                actor.get_parameter(key).copy_(previous)
        optimizer.load_state_dict(deepcopy(optimizer_state))
        for group in optimizer.param_groups:
            group["lr"] = max(min_lr, .5 * learning_rate)
        if attempt == 0:
            torch.cuda.set_rng_state(rng)
    report = dict(pre_update_kl=before, post_update_kl=measured[-1], kl_attempts=measured, accepted=False,
                  lr=optimizer.param_groups[0]["lr"])
    if candidate_constraint is not None:
        report["constraint_attempts"] = constraints
    return report


@torch.inference_mode()
def evaluate(factory, ref, parent, parent_config, actor, config, out, seeds):
    trace = SupportTrace(out)
    rows = []
    for seed in seeds:
        base, repeat, candidate = review_paired(factory, ref, (parent, parent, actor),
                                                (parent_config, parent_config, config), seed, 1500, trace)
        case_rows = trace.finish(seed)["cases"]
        count = len(case_rows) // 3
        courses = [case_rows[i * count:(i + 1) * count] for i in range(3)]
        durations = [{str(ms): sum(row["high_ms"] >= ms for row in part)
                      for ms in (120, 300, 1000)} for part in courses]
        stable = [i for i, (a, b) in enumerate(zip(base["rise_by_case"], repeat["rise_by_case"], strict=True))
                  if a and b]
        saved = sum(candidate["rise_by_case"][i] for i in stable)
        seats = [sum(x["seat"] == seat and x["high_ms"] >= 120 for x in courses[2]) for seat in (1, 2, 3)]
        accepted = durations[2]["120"] > max(d["120"] for d in durations[:2]) and saved >= .90 * len(stable)
        touched = dict(seed=seed, original=base, repeat=repeat, candidate=candidate, high=durations,
                       retained=saved, eligible_to_retain=len(stable), by_seat=seats, accepted=accepted,
                       clean_stand3=sum(x["stand_ms"] >= 3000 for x in courses[2]),
                       clean_stand10=sum(x["stand_ms"] >= 10000 for x in courses[2]))
        rows.append(touched)
        save_json(out / "batches.json", dict(complete=len(rows), total=len(seeds), evaluations=rows))
        print({k: touched[k] for k in ("seed", "high", "retained", "eligible_to_retain",
                                      "by_seat", "accepted", "clean_stand3", "clean_stand10")}, flush=True)
    return rows


@torch.no_grad()
def command_fit_floor(actor, observed, target):
    """Measure how much label error can be explained by the bounded head."""
    layer = actor.early_transfer[-1]
    weights, bias = layer.weight.clone(), layer.bias.clone()
    try:
        layer.weight.zero_()
        layer.bias.fill_(-20.)
        lower = actor.actor(observed)[0].tanh()
        layer.bias.fill_(20.)
        upper = actor.actor(observed)[0].tanh()
    finally:
        layer.weight.copy_(weights)
        layer.bias.copy_(bias)
    residual = target - target.clamp(lower, upper)
    return dict(unavoidable_command_rmse=float(residual.square().mean().sqrt()),
                representable_frames=int((residual.abs().amax(1) <= .005).sum()),
                label_frames=len(target))


@torch.no_grad()
def collect_seated_anchors(factory, ref, parent, original, actor, seeds):
    """Keep the original decisions on its own full seated trajectories."""
    observations, actions, counts = [], [], []
    for seed in seeds:
        torch.manual_seed(seed)
        env = GroundedRise(factory, 36, seed, ref, **PROFILE)
        try:
            configure(env, original)
            env.e.gyro_noise = 0.
            arm(env, seed)
            by_seat = torch.zeros(3, device=env.device, dtype=torch.long)
            for _ in range(100):
                observed = env.history.flatten(1)
                action = parent.actor(observed)[0].tanh()
                active = (env.e.phase > 0) & ~env.done & (actor.early_gate(observed) > .05)
                if active.any():
                    observations.append(observed[active])
                    actions.append(action[active])
                    by_seat += env.seat[active].bincount(minlength=3)
                env.step(action, 101)
            counts.append(dict(seed=seed, frames_by_seat=by_seat.tolist()))
        finally:
            env.e.close()
    return torch.cat(observations), torch.cat(actions), counts


def correction_preflight(factory, ref, parent, original, actor, config, labels, out, *, fit_only=False,
                         logit_targets=False, seeds=PREFIT_SEEDS, anchor_seeds=()):
    """Separate fitting reachable commands from learning their task return."""
    optimizer = torch.optim.Adam(actor.early_transfer.parameters(), lr=2.e-3)
    replace = [torch.cat([lesson[i] for lesson in labels]) for i in (0, 1, 2, 3)]
    observed, target, preserve, old = replace
    with torch.no_grad():
        means = actor.actor(observed)[0]
        difference = means.tanh() - target
        before = float(difference.square().mean().sqrt())
        target_mean = torch.where(difference.abs() > .003, target.clamp(-.9999, .9999).atanh(), means)
    limits = command_fit_floor(actor, observed, target)
    anchors = None
    if anchor_seeds:
        anchor_obs, anchor_actions, counts = collect_seated_anchors(factory, ref, parent, original, actor, anchor_seeds)
        # Avoid treating an observation close to a demonstrated correction as a negative example.
        scale = anchor_obs.std(dim=0).clamp_min(.04)
        distance = torch.cdist(anchor_obs / scale, observed / scale).amin(dim=1) / math.sqrt(observed.shape[1])
        strength = (distance / distance.quantile(.25).clamp_min(.05)).square().clamp(.05, 1.)
        anchors = dict(counts=counts, size=len(anchor_obs), close=int((strength < .5).sum()))
    for _ in range(240):
        predicted = actor.actor(observed)[0]
        fit = (predicted.tanh()-target).square().mean()
        if logit_targets:
            fit = fit + .08 * torch.nn.functional.smooth_l1_loss(predicted, target_mean, beta=.25)
        keep = ((actor.actor(preserve)[0].tanh()-old).square().mean() if len(preserve)
                else fit.new_zeros(()))
        loss = fit + .35 * keep
        if anchors is not None:
            draw = torch.randint(len(anchor_obs), (384,), device=anchor_obs.device)
            delta = actor.actor(anchor_obs[draw])[0].tanh() - anchor_actions[draw]
            loss = loss + (strength[draw] * delta.square().mean(dim=1)).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite correction fitting loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.early_transfer.parameters(), 1.)
        optimizer.step()
    with torch.no_grad():
        after = (actor.actor(observed)[0].tanh()-target).square().mean().sqrt().item()
        if anchors is not None:
            delta = actor.actor(anchor_obs)[0].tanh() - anchor_actions
            anchors.update(command_rmse=float(delta.square().mean().sqrt()),
                           command_delta_p95=float(delta.abs().amax(1).quantile(.95)))
    frozen = dict(config, model=actor.state_dict(), guided_init=True)
    torch.save(frozen, out / "guided_init.pt")
    status = dict(phase="evaluating", before_command_rmse=before, after_command_rmse=after, logit_targets=logit_targets,
                  supervised_updates=240, ppo_updates=0, seated_anchors=anchors, **limits)
    if fit_only:
        save_json(out / "progress.json", dict(status, phase="fit_finished"))
        return
    save_json(out / "progress.json", status)
    rows = evaluate(factory, ref, parent, original, actor, frozen, out / "paired_eval", seeds)
    status.update(phase="finished", evaluations=rows, promoted=all(row["accepted"] for row in rows),
                  finished_unix=time.time())
    save_json(out / "progress.json", status)


def train(factory, ref, parent, original, actor, config, args, curriculum, out, minutes, iteration, optimizer):
    labels, bank, progress, sources, standing, standing_actions = curriculum
    env = HandoffRise(factory, args.worlds, 499001, ref, bank, progress, sources, standing)
    configure(env, config)
    standing_labels = None
    train_standing = actor.standing_hold is not None and any(p.requires_grad for p in actor.standing_hold.parameters())
    if train_standing:
        state_bank, _, pool = standing
        observations = state_bank["history"].flatten(1).float()
        with torch.no_grad():
            eligible = torch.isfinite(standing_actions).all(1) & (actor.hold_gate(observations) >= .05)
        selected = pool[eligible[pool]]
        if len(selected):
            standing_labels = observations[selected], standing_actions[selected]
    elapsed = 0.
    next_check = 300.
    next_recovery_save = 30.
    snapshots = []
    accepted, rejected = 0, 0
    status = dict(phase="training", physics=config["physics"][:12], training_target_s=minutes * 60.,
                  update=iteration, training_elapsed_s=0., eta_unix=time.time() + minutes * 60.,
                  starts=dict(floor=.65, transfer=.25, standing=.10), lessons=sources,
                  standing_label_samples=0 if standing_labels is None else len(standing_labels[0]))

    def exploration_gate(observed):
        early = actor.early_gate(observed)
        if actor.correction_region is not None:
            early = early * actor.correction_region(observed).squeeze(1)
        return torch.maximum(early, actor.hold_gate(observed)) if train_standing else early

    def persist(name, iteration):
        saved = dict(config, model=actor.state_dict(), updates=iteration, optimizer=optimizer.state_dict(),
                     training_seconds=elapsed, grounded_optimizer=True)
        pending = out / f"{name}.pending"
        torch.save(saved, pending)
        pending.replace(out / f"{name}.pt")
        return saved

    def supervise(net):
        anchors, anchor_actions, targets, requested = [], [], [], []
        for obs, act, keep, keep_act in labels:
            selected = torch.randint(len(obs), (24,), device=obs.device)
            targets.append(obs[selected])
            requested.append(act[selected])
            if len(keep):
                chosen = torch.randint(len(keep), (16,), device=obs.device)
                anchors.append(keep[chosen])
                anchor_actions.append(keep_act[chosen])
        corrected = (net.actor(torch.cat(targets))[0].tanh() - torch.cat(requested)).square().mean()
        if anchors:
            corrected = corrected + .5 * (net.actor(torch.cat(anchors))[0].tanh() - torch.cat(anchor_actions)).square().mean()
        if standing_labels is not None:
            observed, commands = standing_labels
            chosen = torch.randint(len(observed), (192,), device=observed.device)
            corrected = corrected + (net.actor(observed[chosen])[0].tanh() - commands[chosen]).square().mean()
        return .6 * corrected

    save_json(out / "progress.json", status)
    try:
        if minutes == 5:
            with torch.no_grad():
                observed = labels[0][0]
                if args.warm_start_correction is not None:
                    observed = observed.clone()
                    observed[:, -1] = (EARLY_START - 10) / 3000.
                if not torch.equal(actor.actor(observed)[0], parent.actor(observed)[0]):
                    raise RuntimeError("The correction did not exactly preserve the required prefix")
        persist("start", iteration)
        while elapsed < minutes * 60.:
            start = time.monotonic()
            sigma = .08 - .015 * min(1., elapsed / (minutes * 48.))
            with torch.no_grad():
                actor.log_std.fill_(math.log(sigma))
            env.source_reward.zero_()
            data = collect(env, actor, 64, env.episode_target, gamma=.9975, full_precision_history=True,
                           gate_exploration=True, exploration_gate=exploration_gate,
                           min_gate_scale=.50, sample_kind=env.source)
            objective = guarded_update(actor, optimizer, data, supervise, args.worlds)
            iteration += int(objective["accepted"])
            accepted += int(objective["accepted"])
            rejected += int(not objective["accepted"])
            active = torch.bincount(data[11][data[7]], minlength=3).tolist()
            elapsed += time.monotonic() - start
            status.update(update=iteration, training_elapsed_s=elapsed, accepted=accepted, declined=rejected,
                          objective=objective, effective_actor_frames=active,
                          rewards_by_start=env.source_reward.tolist(),
                          eta_unix=time.time() + max(0., minutes * 60. - elapsed))
            if next_recovery_save <= elapsed:
                persist("recovery", iteration)
                next_recovery_save += 30.
            save_json(out / "progress.json", status)
            if args.diagnostic_updates and accepted + rejected >= args.diagnostic_updates:
                save_json(out / "progress.json", dict(status, phase="diagnostic_finished"))
                return config, iteration, False
            if accepted == 0 and rejected >= 3:
                save_json(out / "progress.json", dict(status, phase="update_preflight_failed"))
                return config, iteration, False
            if minutes > 5 and next_check <= elapsed < minutes * 60.:
                name = f"minute_{int(next_check // 60)}"
                frozen = persist(name, iteration)
                status["phase"] = "evaluating"
                save_json(out / "progress.json", status)
                with torch.random.fork_rng(devices=[0]):
                    snapshots.append(dict(checkpoint=name, evaluations=evaluate(
                        factory, ref, parent, original, actor, frozen, out / f"{name}_eval", PROMOTION_SEEDS)))
                next_check += 300.
                status.update(phase="training", snapshots=snapshots)
        final = persist("last", iteration)
        status["phase"] = "evaluating"
        save_json(out / "progress.json", status)
        seeds = PROMOTION_SEEDS if minutes == 5 else FINAL_SEEDS
        rows = evaluate(factory, ref, parent, original, actor, final, out / "final_eval", seeds)
        status.update(phase="finished", evaluations=rows, snapshots=snapshots, finished_unix=time.time(),
                      promoted=all(row["accepted"] for row in rows))
        save_json(out / "progress.json", status)
        return final, iteration, status["promoted"]
    except KeyboardInterrupt:
        persist("recovery", iteration)
        save_json(out / "progress.json", dict(status, phase="interrupted", update=iteration))
        raise
    except Exception as error:
        persist("recovery", iteration)
        save_json(out / "progress.json", dict(status, phase="failed", error=str(error)))
        raise
    finally:
        env.e.close()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "out", "checkpoint", "replay", "snapshots", "standing"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--worlds", type=int, default=384)
    cli.add_argument("--diagnostic-updates", type=int)
    cli.add_argument("--correction-preflight", action="store_true")
    cli.add_argument("--fit-only", action="store_true")
    cli.add_argument("--physical-action-room", action="store_true",
                     help="Use the paired intervention's normalized command bounds without a separate logit cap")
    cli.add_argument("--logit-targets", action="store_true",
                     help="Fit feasible correction labels in both action and Gaussian mean space")
    cli.add_argument("--preflight-seed", type=int, action="append",
                     help="Fresh full seated seed for the fitted correction preflight")
    cli.add_argument("--anchor-seed", type=int, action="append", default=[],
                     help="Use the original actor's full seated trajectories on this seed as preservation examples")
    cli.add_argument("--warm-start-correction", type=Path,
                     help="Initialize only the early head from a qualified fitted correction")
    cli.add_argument("--additional-replay", type=Path, nargs=2, action="append", default=[],
                     metavar=("REPLAY", "SNAPSHOTS"), help="Include extra verified seated parent trajectories")
    args = cli.parse_args()
    if (args.fit_only or args.logit_targets) and not args.correction_preflight:
        cli.error("--fit-only and --logit-targets require --correction-preflight")
    if args.preflight_seed is not None and (not args.correction_preflight or len(set(args.preflight_seed)) < 2):
        cli.error("Use two or more distinct preflight seeds")
    if args.anchor_seed and (not args.correction_preflight or set(args.anchor_seed) &
                             set((*(args.preflight_seed or PREFIT_SEEDS), *PROMOTION_SEEDS, *FINAL_SEEDS))):
        cli.error("Preservation seeds must be separate from frozen evaluation seeds")
    if args.warm_start_correction is not None and args.correction_preflight:
        cli.error("A correction preflight always starts at the original actor")
    original = torch.load(args.checkpoint, map_location="cuda", weights_only=True)
    plant = args.root / "motor_envelope_1208" / "candidate_frozen"
    if original["physics"] != digest(plant / "wheel_plant.json"):
        raise ValueError("Starting weights and frozen physics differ")
    args.out.mkdir(parents=True, exist_ok=False)
    factory = setup(plant, args.out)
    ref = ref_data(args.root / "calibration", "held")
    torch.manual_seed(499001)
    parent = load_grounded_policy(original).eval().requires_grad_(False)
    actor = load_grounded_policy(original)
    actor.requires_grad_(False)
    actor.critic.requires_grad_(True)
    actor.set_early_transfer(EARLY_START, action_room=args.physical_action_room)
    actor.train()
    standing, standing_actions = verified_balance_bank(args.standing, original["physics"])
    curriculum = (*load_lessons(args.replay, args.snapshots, actor, original["physics"],
                                additional_sources=args.additional_replay), standing, standing_actions)
    optimizer = torch.optim.Adam((p for p in actor.parameters() if p.requires_grad), lr=MAX_LR)
    config = dict(original, early_transfer_start_ms=EARLY_START,
                  early_transfer_action_room=args.physical_action_room,
                  reward_profile="dual_wheel_support_weak_capture")
    if args.correction_preflight:
        correction_preflight(factory, ref, parent, original, actor, config, curriculum[0], args.out,
                             fit_only=args.fit_only, logit_targets=args.logit_targets,
                             seeds=tuple(args.preflight_seed or PREFIT_SEEDS), anchor_seeds=args.anchor_seed)
        return
    if args.warm_start_correction is not None:
        proof = json.loads((args.warm_start_correction.parent / "progress.json").read_text(encoding="utf-8"))
        if proof["phase"] != "finished" or not proof["promoted"]:
            raise ValueError("The fitted correction must pass its full seated preflight")
        saved = torch.load(args.warm_start_correction, map_location="cuda", weights_only=True)
        for key in ("physics", "early_transfer_start_ms", "early_transfer_action_room", "updates"):
            if saved.get(key) != config.get(key):
                raise ValueError(f"Fitted correction does not match {key}")
        if any(not torch.equal(value, saved["model"][key]) for key, value in original["model"].items()):
            raise ValueError("Fitted correction modified the original actor or critic")
        prefix = "early_transfer."
        actor.early_transfer.load_state_dict({key.removeprefix(prefix): value for key, value in saved["model"].items()
                                              if key.startswith(prefix)})
        if saved.get("early_correction_region") is not None:
            actor.set_correction_region(**saved["early_correction_region"])
            config["early_correction_region"] = saved["early_correction_region"]
        config["guided_initial_checkpoint"] = str(args.warm_start_correction)
    pilot = args.out / "pilot"
    pilot.mkdir()
    config, iteration, promoted = train(factory, ref, parent, original, actor, config, args, curriculum,
                                        pilot, 5, original["updates"], optimizer)
    if promoted:
        long = args.out / "long"
        long.mkdir()
        if actor.standing_hold is None:
            actor.set_standing_hold()
        actor.standing_hold.requires_grad_(True)
        optimizer.add_param_group(dict(params=actor.standing_hold.parameters(), lr=optimizer.param_groups[0]["lr"]))
        config = dict(config, standing_hold_enabled=True)
        train(factory, ref, parent, original, actor, config, args, curriculum, long, 20, iteration, optimizer)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
