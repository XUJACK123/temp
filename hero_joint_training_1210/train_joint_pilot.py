"""Run matched transfer-only and joint-policy PPO pilots after verified seated lessons."""

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from hero_dual_wheel_reward import audit_settling
from probe_hero_grounded_handoff import configure
from probe_hero_standing_distill import evaluate as evaluate_standing
from screen_hero_grounded_checkpoints import SupportTrace, review_paired, support_case
from search_hero_supported_transition import policy_action_projection
from train_board_field import collect
from train_hero_early_bridge import replayed_support_reward
from train_hero_fold_1207 import digest, ref_data, setup
from train_hero_grounded_cycle import GroundedRise, load_grounded_policy
from train_hero_handoff_policy import measured_kl
from train_pure_rl import save_json, update


WORLDS = 256
SEED = 501173
LR = 1.2e-5
FLOOR_LR = 3.5e-7
ACTOR_MODULES = ("encoder", "speed_head", "action_head", "balance_head", "load_correction",
                 "standing_hold", "early_transfer")
FLOOR_SEEDS = (501211, 501223)
STANDING_SEEDS = (499229, 499241)
STANDING_HELD = [164, 276, 25, 53]


def support_progress(longest_ms):
    low, high, upright = longest_ms.unbind(-1)
    return (.10 * (low / 200.).clamp(max=1.) + .20 * (high / 300.).clamp(max=1.)
            + .20 * (upright / 1000.).clamp(max=1.))


class PilotRise(GroundedRise):
    def __init__(self, *args, progress_scale=0., **kwargs):
        super().__init__(*args, **kwargs)
        self.progress_scale = progress_scale

    def reset(self, ids):
        # A past transition reset must not decide the next full seated template.
        self.seat[ids] = ids % 3
        super().reset(ids)

    def step(self, action, horizon):
        if self.progress_scale == 0.:
            return super().step(action, horizon)
        before = support_progress((self.grounded_longest - 1).clamp_min(0) * 10.)
        reward, ended, timeout = super().step(action, horizon)
        after = support_progress((self.grounded_longest - 1).clamp_min(0) * 10.)
        return reward + self.progress_scale * (after - before) * ~ended, ended, timeout


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def age_ms(history):
    return 3000. * history[..., -1]


def noise_scale(history):
    age = age_ms(history)
    into_transfer = ((age - 500.) / 100.).clamp(0., 1.)
    into_stand = ((age - 2150.) / 100.).clamp(0., 1.)
    return .30 + .70 * into_transfer - .60 * into_stand


def replay_progress(samples):
    x = torch.from_numpy(samples.copy()).float()
    carrying = ((x[..., 1] > 0) & (x[..., 2] == 0) & (x[..., 4:6] == 0).all(-1)
                & (x[..., 6:8].amax(-1) <= 8.) & (x[..., 8:10].amin(-1) >= .12)
                & (x[..., 8:10].sum(-1) >= .55))
    valid = torch.stack((carrying & (x[..., 3] >= 15.), carrying & (x[..., 3] >= 80.),
                         carrying & (x[..., -1] > 0.)), dim=-1)
    ticks = torch.arange(1, x.shape[1] + 1)[None, :, None]
    run = ticks - torch.where(valid, 0, ticks).cummax(1).values
    longest_ms = (run.cummax(1).values - 1).clamp_min(0) * 10.
    values = support_progress(longest_ms)
    credited = torch.diff(values, dim=1, prepend=torch.zeros_like(values[:, :1]))
    return (credited * .9975 ** (ticks[0, :, 0] - 1)).sum(1).tolist()


def read_lessons(demo_path, status, physical, out):
    archive = torch.load(demo_path, map_location="cuda", weights_only=True)
    labels = sorted(archive["labels"], key=lambda row: (row["seat"], row["seed"], row["case"]))
    if archive["physics"] != physical:
        raise ValueError("The lessons use different physics")
    if len({(row["seed"], row["case"]) for row in labels}) < 4 or len({row["seat"] for row in labels}) < 2:
        raise ValueError("Four full-seated, repeatable improvements across two templates are required")
    hold = len(labels) - 2 if labels[-1]["seat"] != labels[-2]["seat"] else len(labels) - 1
    audit = []
    train_h, train_u, dev_h, dev_u = [], [], [], []
    for index, row in enumerate(labels):
        with np.load(demo_path.parent / f"seed_{row['seed']}" / f"case_{row['case']:02d}.npz") as trace:
            rewards = replayed_support_reward(trace["trace"]).tolist()
            progress = replay_progress(trace["trace"])
        time_ms = age_ms(row["history"]).round()
        active = (row["trace"][:, 1:, 1] > 0) & (row["trace"][:, 1:, 2] == 0)
        start = row.get("correction_start_ms", row["event"]["start_ms"])
        valid = active & (time_ms >= start) & (time_ms < min(start + 450, 2100))
        h, u = row["history"][valid], row["actions"][valid]
        if not len(h):
            raise ValueError("A verified replay has no aligned policy observations and commands")
        audit.append(dict(seed=row["seed"], case=row["case"], seat=row["seat"], scores=rewards, progress=progress,
                          frames=len(h), split="dev" if index == hold else "train"))
        dest_h, dest_u = (dev_h, dev_u) if index == hold else (train_h, train_u)
        dest_h.append(h)
        dest_u.append(u)
    def ranks_correctly(row, scale):
        scores = [score + scale * gain for score, gain in zip(row["scores"], row["progress"], strict=True)]
        return min(scores[2:]) > max(scores[:2])

    scale = next((scale for scale in (0., .25, .50, 1., 2.)
                  if all(ranks_correctly(row, scale) for row in audit if row["split"] == "train")), None)
    save_json(out / "reward_audit.json", dict(profile=audit_settling("upright_rate"), paired=audit,
                                              source=status, progress_scale=scale))
    if scale is None or any(not ranks_correctly(row, scale) for row in audit if row["split"] == "dev"):
        raise ValueError("Matched support reward does not rank the verified recoveries above their parents")
    return tuple(torch.cat(part) for part in (train_h, train_u, dev_h, dev_u)), labels[hold], scale


@torch.no_grad()
def make_curriculum(paired, status, excluded, late_file, physical):
    early_banks, early_ticks, early_seats = [], [], []
    for group in status["seeds"]:
        seed = group["seed"]
        path = paired / "later" / f"seed_{seed}" / "paired_samples.pt"
        item = torch.load(path, map_location="cuda", weights_only=True)
        if item["physics"] != physical:
            raise ValueError("The early reset bank uses different physics")
        keep = [i for i, row in enumerate(item["sources"])
                if (seed, row["case"]) != (excluded["seed"], excluded["case"])]
        early_banks.append({key: value[keep] for key, value in item["start"].items()})
        early_ticks.append(item["progress"]["elapsed"][keep])
        early_seats.extend(item["sources"][i]["seat"] - 1 for i in keep)
    early = {key: torch.cat([bank[key] for bank in early_banks]) for key in early_banks[0]}
    ticks = torch.cat(early_ticks)
    late = torch.load(late_file, map_location="cuda", weights_only=True)
    if late["physics"] != physical:
        raise ValueError("The late reset bank uses different physics")
    late_pool = (late["tick"] > 135).nonzero().flatten()
    if not len(late_pool) or not len(ticks):
        raise ValueError("Both transition phases need independently captured reset states")
    # Repeat the complete early pool twice for each stratified late pool draw.
    order = torch.linspace(0, len(late_pool) - 1, len(ticks), device=ticks.device).round().long()
    selected = late_pool[order]
    bank = {key: torch.cat((value, value, late["bank"][key][selected])) for key, value in early.items()}
    bank["recatch_seat"] = torch.cat((ticks.new_tensor(early_seats * 2), late["seat"][selected]))
    return bank, torch.cat((ticks, ticks, late["tick"][selected]))


def command_error(actor, history, target):
    return (actor.actor(history)[0].tanh() - target).square().mean()


def shared_start(config, lessons):
    actor = load_grounded_policy(config).eval().requires_grad_(False)
    h, u, dev_h, dev_u = lessons
    begin = max(0., float(age_ms(h).min().round()) - 40.)
    end = 2130.
    with torch.no_grad():
        limit = .95
        actor.set_recatch_approach(limit, begin, end, command_room=True)
        project = policy_action_projection(actor, heads=("recatch_approach",))
        authority = float((project(h, u, None, None) - u).abs().amax(1).quantile(.99))
        if authority > .03:
            limit = 1.
            actor.set_recatch_approach(limit, begin, end, command_room=True)
            project = policy_action_projection(actor, heads=("recatch_approach",))
            authority = float((project(h, u, None, None) - u).abs().amax(1).quantile(.99))
        before = float(command_error(actor, dev_h, dev_u).sqrt())
    if authority > .03:
        raise ValueError(f"The shared correction head cannot execute the verified targets (P99 {authority:.4f})")
    actor.recatch_approach.requires_grad_(True)
    optimizer = torch.optim.Adam(actor.recatch_approach.parameters(), lr=7e-4)
    for _ in range(360):
        indices = torch.randint(len(h), (384,), device=h.device)
        optimizer.zero_grad(set_to_none=True)
        command_error(actor, h[indices], u[indices]).backward()
        torch.nn.utils.clip_grad_norm_(actor.recatch_approach.parameters(), 1.)
        optimizer.step()
    with torch.no_grad():
        actor.log_std.fill_(math.log(.05))
        after = float(command_error(actor, dev_h, dev_u).sqrt())
    fitted = dict(config, model=actor.state_dict(), recatch_approach_window=(limit, begin, end),
                  recatch_command_room=True)
    return fitted, dict(p99_target_error=authority, dev_rmse_before=before, dev_rmse_after=after,
                        correction_start_ms=begin, correction_end_ms=end, command_room_fraction=limit)


def guarded_step(actor, optimizer, batch, supervision, auxiliary):
    kl_before = measured_kl(actor, batch, WORLDS, normalized_command_noise=True)
    if not math.isfinite(kl_before) or kl_before > 1e-5:
        raise ValueError(f"PPO sample distribution differs from the actor (KL {kl_before:.8g})")
    trainable = [p for p in actor.parameters() if p.requires_grad]
    before = [p.detach().clone() for p in trainable]
    opt_state = deepcopy(optimizer.state_dict())
    cuda_rng = torch.cuda.get_rng_state()
    base = optimizer.param_groups[0]["lr"]
    for attempt in range(2):
        try:
            stats = update(actor, optimizer, batch, 4096, LR, supervision=supervision, epochs=2,
                           fixed_behavior_std=True, auxiliary_coef=auxiliary, minimum_lr=FLOOR_LR,
                           normalized_command_noise=True)
            kl = measured_kl(actor, batch, WORLDS, normalized_command_noise=True)
        except FloatingPointError:
            stats, kl = {}, math.inf
        if math.isfinite(kl) and kl <= .02:
            for group in optimizer.param_groups:
                group["lr"] = stats["lr"] * group["multiplier"]
            return dict(stats, accepted=True, post_kl=kl, attempts=attempt + 1)
        with torch.no_grad():
            for parameter, saved in zip(trainable, before, strict=True):
                parameter.copy_(saved)
        optimizer.load_state_dict(deepcopy(opt_state))
        torch.cuda.set_rng_state(cuda_rng)
        base = max(FLOOR_LR, base * .5)
        for group in optimizer.param_groups:
            group["lr"] = base * group["multiplier"]
    return dict(accepted=False, post_kl=kl if math.isfinite(kl) else None, attempts=2, lr=base)


def train(factory, ref, config, original, lessons, curriculum, anchors, group, attempts, out, progress_scale):
    torch.manual_seed(SEED)
    actor = load_grounded_policy(config).eval().requires_grad_(False)
    for module in (actor.recatch_approach, actor.critic):
        module.requires_grad_(True)
    trainable = list(actor.recatch_approach.parameters()) + list(actor.critic.parameters())
    groups = [dict(params=trainable, lr=LR, multiplier=1.)]
    if group == "B":
        main = []
        for name in ACTOR_MODULES:
            part = getattr(actor, name, None)
            if part is not None:
                part.requires_grad_(True)
                main.extend(part.parameters())
        groups.append(dict(params=main, lr=LR * .25, multiplier=.25))
    optimizer = torch.optim.Adam(groups)
    env = PilotRise(factory, WORLDS, SEED, ref, preload=curriculum, transition_reset_fraction=.30,
                    match_rollout=True, reward_dual_wheel=True, dual_wheel_settling="upright_rate",
                    progress_scale=progress_scale)
    configure(env, config)
    env.init_geometry()
    h, u, dev_h, dev_u = lessons
    anchor_h, anchor_u = anchors
    start = time.monotonic()
    records = []
    phase_examples = {}
    try:
        for step in range(1, attempts + 1):
            batch = collect(env, actor, 64, env.episode_target, gamma=.9975, gae_lambda=.985,
                            gate_exploration=True, exploration_gate=noise_scale,
                            normalized_command_noise=True, full_precision_history=True)
            pre = batch[0][batch[7] & (age_ms(batch[0]) < config["recatch_approach_window"][1])]
            pre = pre[:384]
            with torch.no_grad():
                pre_target = original.actor(pre)[0].tanh() if len(pre) else None

            def supervision(net):
                choices = torch.randint(len(h), (384,), device=h.device)
                standing = torch.randint(len(anchor_h), (192,), device=h.device)
                loss = .8 * command_error(net, h[choices], u[choices])
                loss = loss + .5 * command_error(net, anchor_h[standing], anchor_u[standing])
                if len(pre):
                    loss = loss + .25 * command_error(net, pre, pre_target)
                return loss

            stats = guarded_step(actor, optimizer, batch, supervision, .025 if group == "B" else 0.)
            eligible_history = batch[0][batch[7]]
            eligible = age_ms(eligible_history)
            phase_masks = {"pre": eligible < 550., "transfer": (eligible >= 550.) & (eligible < 2200.),
                           "standing": eligible >= 2200.}
            frames = [int(mask.sum()) for mask in phase_masks.values()]
            for phase, mask in phase_masks.items():
                if phase not in phase_examples and bool(mask.any()):
                    phase_examples[phase] = eligible_history[mask][:192].clone()
            records.append(dict(update=step, **stats, eligible_frames=frames))
            save_json(out / f"group_{group}.json", dict(phase="training", updates=records,
                                                        seconds=time.monotonic() - start))
            if step % 6 == 0 or step == attempts:
                checkpoint = dict(config, model=actor.state_dict(),
                                  updates=config["updates"] + sum(row["accepted"] for row in records))
                torch.save(checkpoint, out / f"{group}_{step:03d}.pt")
                print(group, step, stats, frames, flush=True)
        candidate = load_grounded_policy(checkpoint).eval()
        reference = load_grounded_policy(config).eval()
        with torch.no_grad():
            drift = {phase: float((candidate.actor(obs)[0].tanh() -
                                   reference.actor(obs)[0].tanh()).abs().max())
                     for phase, obs in phase_examples.items()}
            changes = {name: float((tensor - reference.state_dict()[name]).abs().max())
                       for name, tensor in candidate.state_dict().items() if tensor.numel()}
            dev_rmse = float(command_error(actor, dev_h, dev_u).sqrt())
        save_json(out / f"group_{group}.json", dict(phase="finished", updates=records,
                                                    action_drift=drift, parameter_delta=changes, dev_rmse=dev_rmse,
                                                    seconds=time.monotonic() - start))
        return checkpoint
    finally:
        env.e.close()


def assess(factory, ref, parent, candidates, standing, out, *, floor_seeds=FLOOR_SEEDS,
           prefer_complete_stand=False, seated_trace_dir=None):
    configs = dict(parent=parent, repeat=parent, **candidates)
    configs = {name: dict(config, control_parameters=torch.as_tensor(config["control_parameters"], device="cuda"))
               for name, config in configs.items()}
    actors = {name: load_grounded_policy(config).eval() for name, config in configs.items()}
    checks, reg = [], {name: True for name in candidates}
    for seed in floor_seeds:
        if seated_trace_dir is None:
            trace = SupportTrace(out / f"seated_{seed}")
            metrics = review_paired(factory, ref, tuple(actors.values()), tuple(configs.values()), seed, 1500, trace)
            cases = trace.finish(seed)["cases"]
        else:
            with np.load(seated_trace_dir / f"seated_{seed}" / f"seed_{seed}.npz") as archive:
                if tuple(archive["fields"]) != SupportTrace.fields or len(archive["samples"]) != 36*len(actors):
                    raise ValueError(f"Seated trace {seed} does not match the paired actor batch")
                samples, seats = archive["samples"], archive["seats"]
            cases = [support_case(seat, sample) for seat, sample in zip(seats, samples, strict=True)]
            step_rise = ((samples[..., 1] > 0) & (samples[..., 2] == 0)
                         & (samples[..., 3] >= 15.) & (samples[..., 4] == 0)).any(axis=1)
            metrics = [dict(rise_by_case=list(group)) for group in step_rise.reshape(len(actors), 36)]
        rows = {name: cases[i * 36:(i + 1) * 36] for i, name in enumerate(actors)}
        stable = [i for i, (a, b) in enumerate(zip(metrics[0]["rise_by_case"], metrics[1]["rise_by_case"], strict=True))
                  if a and b]
        by_group = {}
        for i, name in enumerate(actors):
            retained = int(sum(metrics[i]["rise_by_case"][j] for j in stable))
            high = [row for row in rows[name] if row["high_ms"] >= 120]
            by_group[name] = dict(retained=retained, reproducible_parent=len(stable), high_120_ms=len(high),
                                  low_100_ms=sum(row["low_ms"] >= 100 for row in rows[name]),
                                  max_high_ms=max(row["high_ms"] for row in rows[name]),
                                  high_300_ms=sum(row["high_ms"] >= 300 for row in high),
                                  seats=sorted({row["seat"] for row in high}),
                                  stands_10s=sum(row["stand_ms"] >= 10000 for row in rows[name]))
        checks.append(dict(seed=seed, groups=by_group))
    held = dict(tick=standing["tick"][STANDING_HELD], seed=standing["seed"][STANDING_HELD],
                height=standing["height"][STANDING_HELD], seat=standing["seat"][STANDING_HELD],
                bank={key: val[STANDING_HELD] for key, val in standing["bank"].items()})
    upright = []
    for seed in STANDING_SEEDS:
        result = evaluate_standing(factory, ref, parent, actors, held, seed, out / f"standing_{seed}", 10, 1050)
        cases = result["cases"]
        baseline = [i for i, (a, b) in enumerate(zip(cases["parent"], cases["repeat"], strict=True))
                    if min(a["stand_ms"], b["stand_ms"]) >= 10000]
        for name in candidates:
            reg[name] &= all(cases[name][i]["stand_ms"] >= 10000 for i in baseline)
        upright.append(dict(seed=seed, reproducible_parent=baseline, **result))
    passes = {}
    standing_reference_available = any(row["reproducible_parent"] for row in upright)
    for name in candidates:
        rows = [check["groups"][name] for check in checks]
        templates = set().union(*(row["seats"] for row in rows))
        passes[name] = (standing_reference_available and reg[name] and len(templates) >= 2 and all(
            row["high_120_ms"] >= 2 and row["retained"] >= .9 * row["reproducible_parent"] for row in rows))
    def rank(name):
        rows = [check["groups"][name] for check in checks]
        if prefer_complete_stand:
            return (min(row["stands_10s"] for row in rows), sum(row["stands_10s"] for row in rows),
                    min(row["high_120_ms"] for row in rows), sum(row["high_300_ms"] for row in rows))
        return (min(row["high_120_ms"] for row in rows), sum(row["high_300_ms"] for row in rows), name == "A")
    winner = max((name for name in candidates if passes[name]), key=rank, default=None)
    return dict(seated=checks, standing=upright, standing_reference_available=standing_reference_available,
                retained_standing=reg, passes=passes, winner=winner)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "checkpoint", "screen", "paired", "standing-bank", "late-bank", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--attempts", type=int, default=36)
    args = cli.parse_args()
    if args.attempts < 1:
        cli.error("--attempts must be positive")
    status = read_json(args.screen / "progress.json")
    if status["phase"] != "finished" or not status["start_training"]:
        raise ValueError("Paired full-seated verification has not passed the training gate")
    parent = torch.load(args.checkpoint, map_location="cuda", weights_only=True)
    standing = torch.load(args.standing_bank, map_location="cuda", weights_only=True)
    plant = args.root / "motor_envelope_1208" / "candidate_frozen"
    physical = digest(plant / "wheel_plant.json")
    if len({physical, status["physics"], parent["physics"], standing["physics"]}) != 1:
        raise ValueError("Policy, lesson and standing archives must share the frozen physics")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(SEED)
    lessons, excluded, progress_scale = read_lessons(args.screen / "demonstrations.pt", status, physical, args.out)
    curriculum = make_curriculum(args.paired, status, excluded, args.late_bank, physical)
    config, fit = shared_start(parent, lessons)
    torch.save(config, args.out / "shared_prefit.pt")
    save_json(args.out / "prefit.json", fit)
    original = load_grounded_policy(parent).eval().requires_grad_(False)
    with torch.no_grad():
        pool = (standing["height"] >= .105) & (standing["tick"] > 220)
        pool[STANDING_HELD] = False
        anchor_h = standing["bank"]["history"][pool].flatten(1)
        if not len(anchor_h):
            raise ValueError("A separate bank of standing action anchors is required")
        anchor_u = original.actor(anchor_h)[0].tanh()
    factory = setup(plant, args.out)
    ref = ref_data(args.root / "calibration", "held")
    candidates = {name: train(factory, ref, config, original, lessons, curriculum,
                              (anchor_h, anchor_u), name, args.attempts, args.out, progress_scale) for name in ("A", "B")}
    result = assess(factory, ref, parent, candidates, standing, args.out)
    save_json(args.out / "result.json", dict(physics=physical, attempts=args.attempts, **result))
    print(result["passes"], result["winner"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
