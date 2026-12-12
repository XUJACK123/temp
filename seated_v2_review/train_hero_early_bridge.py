"""Train the missing seated-to-supported transition while retaining the calibrated stander."""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from hero_dual_wheel_reward import audit_settling, settling_terms
from probe_hero_grounded_handoff import configure
from screen_hero_grounded_checkpoints import SupportTrace, review_paired
from search_hero_supported_transition import policy_action_projection
from train_board_field import collect
from train_hero_fold_1207 import arm, digest, ref_data, setup
from train_hero_grounded_cycle import GroundedRise, load_grounded_policy
from train_hero_handoff_policy import guarded_update
from train_pure_rl import save_json


START_MS, GUIDANCE_END_MS = 650., 1320.
SEEDS = (500093, 500107)
MODES = ("current_range", "early_035", "extended_055", "extended_078")


def replayed_support_reward(samples):
    x = torch.from_numpy(samples.copy()).float()
    active = (x[..., 1] > 0) & (x[..., 2] == 0)
    load, h, gap = x[..., 8:10], x[..., 3] * .001, x[..., 6:8] * .001
    carrying = active & (x[..., 4:6] == 0).all(2) & (gap.amax(2) <= .008)
    carrying &= (load.amin(2) >= .12) & (load.sum(2) >= .55) & (h >= .015)
    t = torch.arange(1, x.shape[1] + 1)[None, :]
    hold = t - torch.where(carrying, 0, t).cummax(1).values
    previous = lambda value: torch.cat((value[:, :1], value[:, :-1]), 1).flatten(0, 1)
    zero = torch.zeros_like(h).flatten()
    carry, balance, clearance, _, imbalance, _, loss = settling_terms(
        load.flatten(0, 1), previous(load), gap.flatten(0, 1), x[..., 4].flatten() > 0,
        x[..., 5].flatten() > 0, h.flatten(), x[..., 10:12].flatten(0, 1), x[..., 12:14].flatten(0, 1),
        zero, zero, hold.flatten(), carrying.cummax(1).values.flatten(), "upright_rate", old_height=previous(h))
    support_score = (carry + balance + clearance - imbalance - loss).reshape_as(h)
    return (support_score * active * .9975 ** (t - 1)).sum(1)


def load_guidance(paths, physical, out, guidance_end_ms):
    examples, audit = [], []
    for folder in paths:
        report = json.loads((folder / "progress.json").read_text())
        data = torch.load(folder / "demonstrations.pt", map_location="cpu", weights_only=True)
        if report["phase"] != "finished" or data["physics"] != physical:
            raise ValueError("Guidance must come from a finished replay on the same plant")
        for group in report["trials"]:
            seed = group["seed"]
            mode_cases = {(row["case"], row["feedback"]): i for i, row in enumerate(group["cases"])}
            with np.load(folder / f"seed_{seed}" / f"seed_{seed}.npz") as trace:
                reward = replayed_support_reward(trace["samples"])
            for row in data["labels"]:
                record = row["metrics"]
                mode, case = record["feedback"], row["case"]
                if row["seed"] != seed or mode not in MODES or record["policy_stand_ms"] < 1000:
                    continue
                if mode == "current_range":
                    continue
                reference = float(reward[mode_cases[case, "current_range"]])
                recovered = float(reward[mode_cases[case, mode]])
                audit.append(dict(seed=seed, case=case, seat=record["seat"], source=folder.name, mode=mode,
                                  training=recovered > reference, base=reference, recovered=recovered))
                if recovered <= reference:
                    continue
                h, u = row["history"].float(), row["actions"].float()
                age = (h[:, -1] * 3000.).round()
                valid = (age > START_MS) & (age <= guidance_end_ms) & (age < record["handoff_ms"])
                examples.append((h[valid], u[valid]))
    save_json(out / "reward_audit.json", dict(profile=audit_settling("upright_rate"), matched=audit))
    if sum(item["training"] for item in audit) < 2 or len({(item["seed"], item["case"])
                                                         for item in audit if item["training"]}) < 2:
        raise ValueError("At least two distinct verified starts must earn more support reward")
    return examples, audit


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "out", "checkpoint"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--bridge", type=Path, required=True, action="append")
    cli.add_argument("--minutes", type=int, default=5)
    cli.add_argument("--eval-seed", type=int, action="append")
    cli.add_argument("--eval-baseline", type=Path)
    cli.add_argument("--transition-bank", type=Path, action="append", default=[])
    cli.add_argument("--transition-fraction", type=float, default=.40)
    cli.add_argument("--guidance-end-ms", type=int, default=int(GUIDANCE_END_MS))
    args = cli.parse_args()
    if args.minutes < 1:
        cli.error("Training needs a positive duration")
    if args.transition_bank and not 0. < args.transition_fraction < 1.:
        cli.error("Transition training must retain complete seated starts")
    end_ms = float(args.guidance_end_ms + 30)
    if not START_MS + 60. <= end_ms < 3000.:
        cli.error("Guidance needs two ramps within the observed enable clock")
    seed, worlds = 500083, 256
    config = torch.load(args.checkpoint, map_location="cuda", weights_only=True)
    plant = args.root / "motor_envelope_1208" / "candidate_frozen"
    if config["physics"] != digest(plant / "wheel_plant.json"):
        raise ValueError("The calibrated standing checkpoint must use the frozen plant")
    args.out.mkdir(parents=True)
    examples, audit = load_guidance(args.bridge, config["physics"], args.out, args.guidance_end_ms)
    observed, target = (torch.cat(columns).cuda() for columns in zip(*examples, strict=True))
    preload = None
    if args.transition_bank:
        sources = [torch.load(path, map_location="cuda", weights_only=True) for path in args.transition_bank]
        if any(item["physics"] != config["physics"] or not len(item["tick"]) for item in sources):
            raise ValueError("Transition banks must contain verified starting states on the frozen plant")
        bank = {name:torch.cat([item["bank"][name] for item in sources]) for name in sources[0]["bank"]}
        bank["recatch_seat"] = torch.cat([item["seat"] for item in sources])
        preload = bank, torch.cat([item["tick"] for item in sources])
    torch.manual_seed(seed)
    original = load_grounded_policy(config).eval().requires_grad_(False)
    actor = load_grounded_policy(config).eval().requires_grad_(False)
    resuming = actor.recatch_approach is not None
    if resuming and (not actor.recatch_command_room or actor.recatch_approach_window[1:] != (START_MS, end_ms)):
        raise ValueError("The continuation needs the same calibrated correction window")
    options = (actor.recatch_approach_window[0],) if resuming else (.85, .95, 1.)
    authority = []
    after_early_window = (observed[:, -1] * 3000.).round() > GUIDANCE_END_MS
    with torch.no_grad():
        reference = original.actor(observed)[0].tanh()
        for allowance in options:
            if not resuming:
                actor.set_recatch_approach(allowance, START_MS, end_ms, command_room=True)
            project = policy_action_projection(actor, heads=("recatch_approach",))
            bounded = project(observed, target, None, None)
            gap = (bounded - target).abs().amax(1)
            by_phase = {name: float(gap[mask].quantile(.99)) for name, mask in
                        (("early", ~after_early_window), ("late", after_early_window)) if bool(mask.any())}
            authority.append(dict(allowance=allowance, error_p99=max(by_phase.values()), p99_by_phase=by_phase,
                                  reachable_fraction=float((gap < .015).float().mean())))
            if authority[-1]["error_p99"] <= .03:
                break
        save_json(args.out / "action_authority.json", authority)
        if authority[-1]["error_p99"] > .03:
            raise ValueError("A substantial part of the demonstrated actions remains out of range")
        torch.testing.assert_close(actor.actor(observed)[0].tanh(), reference, atol=0., rtol=0.)
        keep = observed[:72].clone().repeat(2, 1)
        keep[:72, -1] = .20
        keep[72:, -1] = min(1., (end_ms + 150.) / 3000.)
        kept_command = original.actor(keep)[0]
    actor.recatch_approach.requires_grad_(True)
    actor.critic.requires_grad_(True)
    current = dict(config, recatch_approach_window=(allowance, START_MS, end_ms), recatch_command_room=True)
    status = dict(phase="training", source=str(args.checkpoint), physics=config["physics"],
                  action_authority=authority, guidance_frames=len(observed), late_guidance_frames=int(after_early_window.sum()),
                  guidance=[row for row in audit if row["training"]], training_seconds=0., target_seconds=args.minutes * 60.,
                  transition_states=0 if preload is None else len(preload[1]),
                  late_transition_states=0 if preload is None else int((preload[1] > 135).sum()),
                  transition_fraction=0. if preload is None else args.transition_fraction)
    save_json(args.out / "progress.json", status)
    # Learn the changes that distinguish a successful rise from the starting actor.
    importance = 1. + 2. * ((target - reference).abs().amax(1) > .08)

    def imitation(net):
        indices = torch.multinomial(importance, 384, replacement=True)
        return (net.actor(observed[indices])[0].tanh() - target[indices]).square().mean()

    factory = setup(plant, args.out)
    ref = ref_data(args.root / "calibration", "held")
    env = GroundedRise(factory, worlds, seed, ref, preload=preload, transition_reset_fraction=args.transition_fraction,
                       reward_dual_wheel=True, dual_wheel_settling="upright_rate")
    configure(env, config)
    if preload is None:
        arm(env, seed)
    else:
        env.init_geometry()
    episode_totals = torch.zeros((3, 5), dtype=torch.long, device=actor.log_std.device)

    def count_episode(ids, _ended, _timeout):
        durations = (env.grounded_longest[ids] - 1).clamp_min(0) * 10
        strict = (env.air_longest[ids] == 0) & (env.one_off_longest[ids] == 0)
        tests = torch.column_stack((torch.ones_like(strict), (durations[:, 0] >= 100) & strict,
                                    (durations[:, 1] >= 120) & strict, (durations[:, 1] >= 300) & strict,
                                    (durations[:, 2] >= 3000) & strict))
        source = env.from_preload[ids].long()
        if preload is not None:
            source += env.from_preload[ids] & (preload[1][env.preload_index[ids]] > 135)
        episode_totals.index_add_(0, source, tests.long())
    start = time.monotonic()
    updates = rejected = 0
    save_interval = 60. if args.minutes <= 5 else 300.
    next_save = save_interval
    try:
        optimizer = torch.optim.Adam(actor.recatch_approach.parameters(), lr=7.e-4)
        for _ in range(0 if resuming else 360):
            optimizer.zero_grad(set_to_none=True)
            imitation(actor).backward()
            torch.nn.utils.clip_grad_norm_(actor.recatch_approach.parameters(), 1.)
            optimizer.step()
        torch.save(dict(current, model=actor.state_dict()), args.out / "prefit.pt")
        with torch.no_grad():
            actor.log_std.fill_(math.log(.05))
            status["prefit_action_rmse"] = float((actor.actor(observed)[0].tanh() - target).square().mean().sqrt())
        optimizer = torch.optim.Adam((p for p in actor.parameters() if p.requires_grad), lr=1.2e-5)
        while time.monotonic() - start < args.minutes * 60.:
            env.totals.zero_()
            data = collect(env, actor, 64, env.episode_target, gamma=.9975, gae_lambda=.985,
                           gate_exploration=True, exploration_gate=actor.recatch_approach_allowance,
                           normalized_command_noise=True, full_precision_history=True, on_episode_end=count_episode)
            objective = guarded_update(actor, optimizer, data, lambda net: .8 * imitation(net), worlds,
                                       normalized_command_noise=True, max_lr=1.2e-5)
            updates += int(objective["accepted"])
            rejected += int(not objective["accepted"])
            seated, early, late = episode_totals.tolist()
            status.update(training_seconds=time.monotonic() - start, updates=updates, rejected=rejected,
                          eligible_frames=int(data[7].sum()), floor_resets=int(env.floor_resets),
                          transition_resets=int(env.preload_resets),
                          training_outcomes=dict(seated=seated, transition=[a + b for a, b in zip(early, late, strict=True)],
                                                 transition_early=early, transition_late=late),
                          objective=objective, reward_totals=env.totals.tolist())
            if next_save < args.minutes * 60. and status["training_seconds"] >= next_save:
                checkpoint = args.out / f"minute_{int(next_save // 60)}.pt"
                torch.save(dict(current, model=actor.state_dict(), updates=config["updates"] + updates), checkpoint)
                status["intermediate_checkpoint"] = checkpoint.name
                next_save += save_interval
            save_json(args.out / "progress.json", status)
    finally:
        env.e.close()
    with torch.no_grad():
        torch.testing.assert_close(actor.actor(keep)[0], kept_command, atol=0., rtol=0.)
    torch.save(dict(current, model=actor.state_dict(), updates=config["updates"] + updates), args.out / "last.pt")
    prefit = load_grounded_policy(torch.load(args.out / "prefit.pt", map_location="cuda", weights_only=True)).eval()
    baseline = config
    if args.eval_baseline:
        baseline = torch.load(args.eval_baseline, map_location="cuda", weights_only=True)
        if baseline["physics"] != config["physics"]:
            raise ValueError("Evaluation baseline uses different physics")
        original = load_grounded_policy(baseline).eval().requires_grad_(False)
    actors = (original, original, prefit, actor.eval())
    names = ("start", "start_repeat", "prefit", "last")
    trace = SupportTrace(args.out / "paired")
    status.update(phase="evaluating", evaluations=[])
    save_json(args.out / "progress.json", status)
    for held in args.eval_seed or SEEDS:
        rows = review_paired(factory, ref, actors, (baseline, baseline, current, current), held, 1500, trace)
        status["evaluations"].append(dict(seed=held, rows=dict(zip(names, rows, strict=True))))
        save_json(args.out / "progress.json", status)
        print(held, {name:(row["max_high_without_any_liftoff_ms"],row["stand10_without_any_liftoff"])
                     for name, row in zip(names, rows, strict=True)}, flush=True)
    save_json(args.out / "progress.json", dict(status, phase="finished"))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
