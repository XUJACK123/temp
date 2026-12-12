"""Run a single frozen-prefix Warp short trial with a wheel-center sync cost."""

import argparse
from copy import deepcopy
from pathlib import Path
import time

import numpy as np
import torch

from hero_grounded_wm import model_state
from probe_hero_grounded_handoff import configure
from screen_hero_grounded_checkpoints import SupportTrace, review_paired
from train_board_field import collect
from train_hero_fold_1207 import digest, ref_data, setup, wheel_centers_in_frame
from train_hero_grounded_cycle import GroundedRise, load_grounded_policy
from train_hero_handoff_policy import guarded_update
from train_pure_rl import save_json
from train_support_campaign import (FIT_SEED, STEPS, WORLDS, CampaignEnv, analyze_groups, load_residual,
                                    make_curriculum, preserves_prefix, write_checkpoint)
from train_support_reward_ab import AUTHORITY, EvaluationGate, still_live
from warp_support_reward import audit_examples


EXPLORATION_STD = .23
SYNC_MAX = .002
SYNC_FREE_M = .020
SYNC_FULL_M = .080
HEIGHT_START_M = .035
HEIGHT_FULL_M = .080
EVAL_SEEDS = (507101, 507103, 507107, 507109)


def wheel_skew(env):
    x = wheel_centers_in_frame(env)[..., 0]
    return (x[:, 0] - x[:, 1]).abs()


def sync_cost(skew, previous, height, clear, enabled):
    growing = (3. * (skew - previous).clamp_min(0.)).clamp_max(.020)
    mismatch = ((skew + growing - SYNC_FREE_M) / (SYNC_FULL_M - SYNC_FREE_M)).clamp(0., 1.)
    engaged = ((height - HEIGHT_START_M) / (HEIGHT_FULL_M - HEIGHT_START_M)).clamp(0., 1.)
    return SYNC_MAX * mismatch.square() * engaged * clear * enabled


def audit_sync():
    original = audit_examples()
    cases = {
        "inside_deadband": (.018, .018, .080, True, True),
        "moderate": (.050, .050, .080, True, True),
        "widening": (.050, .030, .080, True, True),
        "closing": (.050, .070, .080, True, True),
        "capped": (.130, .130, .080, True, True),
        "early_low": (.080, .080, .030, True, True),
        "body_contact": (.080, .080, .080, False, True),
        "pre_gate": (.080, .080, .080, True, False),
    }
    values = {name: float(sync_cost(*(torch.tensor(v) for v in case))) for name, case in cases.items()}
    checks = dict(default_reward_unchanged=original["passed"], zero_in_deadband=values["inside_deadband"] == 0.,
                  increasing_penalty=0. < values["moderate"] < values["widening"] < values["capped"],
                  no_extra_cost_when_closing=values["closing"] == values["moderate"],
                  capped=abs(values["capped"] - SYNC_MAX) < 1.e-7,
                  only_after_support=all(values[name] == 0. for name in ("early_low", "body_contact", "pre_gate")))
    return dict(passed=all(checks.values()), checks=checks, costs=values)


class SyncEnv(CampaignEnv):
    def __init__(self, factory, ref, curriculum, original):
        super().__init__(factory, ref, curriculum, original, high_hold_steps=30)
        self.sync_count = 0
        self.sync_total = self.e.drive.new_zeros(())
        self.sync_frames = self.e.drive.new_zeros((), dtype=torch.long)

    def step(self, action, horizon):
        before = wheel_skew(self)
        eligible = still_live(self) & (self.blend > 0)
        reward, ended, timeout = super().step(action, horizon)
        state = model_state(self)
        cost = sync_cost(wheel_skew(self), before, state[:, 3]*.10, state[:, 6:8].amax(1) < .5, eligible & ~ended)
        self.sync_total.add_(cost.sum())
        self.sync_frames.add_((cost > 0.).sum())
        self.sync_count += len(cost)
        return reward-cost, ended, timeout

    def reward_metrics(self):
        return dict(mean_sync_cost=float(self.sync_total)/self.sync_count, penalized_frames=int(self.sync_frames))


class SyncTrace(SupportTrace):
    def begin(self, env):
        super().begin(env)
        self.wheel_skews = []

    def sample(self, env, enabled):
        super().sample(env, enabled)
        self.wheel_skews.append(wheel_skew(env)*1000.)

    def finish(self, seed):
        result = super().finish(seed)
        np.savez_compressed(self.directory / "sync.npz", skew_mm=torch.stack(self.wheel_skews, 1).cpu().numpy())
        return result


def sync_metrics(directory, seed, names):
    with np.load(directory / f"seed_{seed}.npz") as trace, np.load(directory / "sync.npz") as sync:
        data, skew = trace["samples"], sync["skew_mm"]
    results = {}
    for index, name in enumerate(names):
        rows = slice(36*index, 36*(index+1))
        s, x = data[rows], skew[rows]
        good = ((s[..., 1] > 0) & (s[..., 2] == 0) & (s[..., 4:6] == 0).all(-1)
                & (s[..., 6:8].max(-1) <= 8.) & (s[..., 8:10].min(-1) >= .12) & (s[..., 8:10].sum(-1) >= .55))
        moving = good & (s[..., 3] >= 35.)
        high = good & (s[..., 3] >= 80.)
        def describe(mask):
            values = x[mask]
            return dict(frames=len(values), median_mm=float(np.median(values)) if len(values) else None,
                        p90_mm=float(np.quantile(values, .90)) if len(values) else None)
        results[name] = dict(carrying_35mm=describe(moving), carrying_80mm=describe(high))
    return results


def evaluate_run(factory, ref, config, original, initial, saved, out, seeds=EVAL_SEEDS, evaluation_gate=EvaluationGate):
    names = ("parent", "repeat", "initial", *saved)
    actors = (original, original, initial, *saved.values())
    valid, skipped = [], []
    for seed in seeds:
        trace = SyncTrace(out / f"review_{seed}")
        review_paired(factory, ref, actors, (config,)*len(actors), seed, 1500, trace,
                      filter_actions=evaluation_gate(original))
        data = analyze_groups(trace.directory / f"seed_{seed}.npz", names)
        data.update(seed=seed, wheel_sync=sync_metrics(trace.directory, seed, names))
        (valid if data["common_parent_low100"] else skipped).append(data)
        save_json(out / "evaluation.json", dict(batches=valid, invalid_parent_batches=skipped))
        print("review", seed, {name: (row["low100"], row["high120"], row["highest"]) for name, row in data["groups"].items()}, flush=True)
        if len(valid) >= 2:
            break
    qualified = {name: preserves_prefix(valid, name, "high120", 1) for name in saved}
    return valid, qualified, skipped


def inspect_snapshot_skew(factory, ref, config, starts, *, max_worlds=None):
    width = min(len(starts),max_worlds) if max_worlds is not None else len(starts)
    env = GroundedRise(factory, width, 507011, ref)
    try:
        configure(env, config)
        keys = starts[0]["state"]
        results = []
        for offset in range(0,len(starts),width):
            rows = starts[offset:offset+width]
            ids = env.ids[:len(rows)]
            env.restore(ids,{k:torch.stack([row["state"][k] for row in rows]) for k in keys},ids)
            state = model_state(env)[ids]
            skew = wheel_skew(env)[ids]
            heights = state[:,3]*.10
            costs = sync_cost(skew,skew,heights,state[:,6:8].amax(1)<.5,ids>=0)
            loaded = ((state[:,:2].amin(-1)>=.12) & (state[:,:2].sum(-1)>=.55) &
                      (state[:,4:6].amax(-1)<=.08) & (state[:,6:8].amax(-1)<.5))
            results.append((skew,heights,costs,loaded))
        skew,heights,costs,loaded = (torch.cat(group) for group in zip(*results,strict=True))
        phases = [row["event"]["phase"] for row in starts]
        kinds = ("low", "pre_loss", "standing") if "standing" in phases else ("low", "pre_loss")
        return {name: dict(snapshots=int(mask.sum()), median_mm=float(skew[mask].median()*1000.),
                           max_mm=float(skew[mask].max()*1000.), mean_initial_cost=float(costs[mask].mean()),
                           loaded_at_restore=int((loaded & mask).sum()), median_height_mm=float(heights[mask].median()*1000.))
                for name in kinds
                for mask in [env.ids.new_tensor([phase == name for phase in phases], dtype=torch.bool)]}
    finally:
        env.e.close()


def training_arguments():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "checkpoint", "residual", "starts", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--seconds", type=int, default=900)
    return cli


def train(args, *, env_type=SyncEnv, audit_reward=audit_sync, reward_settings=None, label="sync", seeds=EVAL_SEEDS,
          curriculum_builder=None, prepared_environment=None, supervision=None, initializer=None,
          evaluation_gate=EvaluationGate, policy_loader=None, exploration_std=EXPLORATION_STD,
          normalized_command_noise=False, max_lr=3.e-4, min_lr=2.e-5, reuse_prefit=None, rolling=False,
          training_only=False):
    args.out.mkdir(parents=True, exist_ok=False)
    audit = audit_reward()
    save_json(args.out / "reward_audit.json", audit)
    if not audit["passed"]:
        raise ValueError(f"{label} reward audit failed")
    print(label, "reward audit", audit["checks"], flush=True)
    plant = args.root / "motor_envelope_1208" / "candidate_frozen"
    config = torch.load(args.checkpoint, map_location="cuda", weights_only=True)
    capture = torch.load(args.starts, map_location="cuda", weights_only=True)
    if config["physics"] != digest(plant / "wheel_plant.json") or capture["physics"] != config["physics"]:
        raise ValueError("The cached starts, parent and simulation must share the frozen plant")
    original = load_grounded_policy(config).eval().requires_grad_(False)
    load_policy = policy_loader or (lambda path, config: load_residual(path, config["physics"])[0])
    initial = load_policy(args.residual, config)
    if prepared_environment is None:
        factory = setup(plant, args.out)
        ref = ref_data(args.root / "calibration", "held")
    else:
        factory, ref = prepared_environment
    inspection_width = reward_settings.get("worlds") if reward_settings else None
    audit["restored_snapshots_baseline_sync"] = inspect_snapshot_skew(factory,ref,config,capture["starts"],
                                                                    max_worlds=inspection_width)
    save_json(args.out / "reward_audit.json", audit)
    print("restored starts", audit["restored_snapshots_baseline_sync"], flush=True)
    curriculum = (curriculum_builder(capture["starts"]) if curriculum_builder else
                  make_curriculum(capture["starts"], mix=True))
    settings = dict(physics=config["physics"], seed=FIT_SEED, worlds=WORLDS, rollout_steps=STEPS,
                    mix=[.70, .15, .15], action_authority=AUTHORITY, residual_latent_std=exploration_std,
                    sync_max=SYNC_MAX, sync_deadband_mm=SYNC_FREE_M*1000, sync_full_mm=SYNC_FULL_M*1000,
                    start_height_mm=HEIGHT_START_M*1000, full_height_mm=HEIGHT_FULL_M*1000,
                    budget_seconds=args.seconds,device=str(next(original.parameters()).device))
    settings.update(reward_settings or {})
    save_json(args.out / "settings.json", settings)
    torch.manual_seed(FIT_SEED)
    actor = deepcopy(initial)
    with torch.no_grad():
        actor.log_std.fill_(float(np.log(exploration_std)))
    optimizer = torch.optim.Adam((p for p in actor.parameters() if p.requires_grad), lr=max_lr)
    net = 0.
    saved_paths = {}
    if reuse_prefit is not None:
        restored = load_policy(reuse_prefit, config)
        actor.load_state_dict(restored.state_dict(), strict=True)
        metadata = torch.load(reuse_prefit, map_location="cpu", weights_only=True)
        net = float(metadata["elapsed_seconds"])
        with torch.no_grad():
            actor.log_std.fill_(float(np.log(exploration_std)))
        save_json(args.out / "prefit_audit.json", dict(reused_checkpoint=str(reuse_prefit), net_seconds=net))
        target = args.out / "prefit.pt"
        write_checkpoint(target, actor, optimizer, config, [], net, label, 30, 310)
        saved_paths["prefit"] = target
    elif initializer is not None:
        clock = time.monotonic()
        prefit = initializer(actor)
        net = time.monotonic() - clock
        save_json(args.out / "prefit_audit.json", dict(net_seconds=net, **prefit))
        target = args.out / "prefit.pt"
        write_checkpoint(target, actor, optimizer, config, [], net, label, 30, 310)
        saved_paths["prefit"] = target
        print(label, "prefit", prefit, flush=True)
    env = env_type(factory, ref, curriculum, original)
    configure(env, config)
    env.e.gyro_noise = 0.
    env.init_geometry()
    print(label,"training environments ready:",env.n,flush=True)
    rows = []
    marks = iter(sorted(set((min(300, args.seconds), min(600, args.seconds), args.seconds))))
    mark = next(marks, None)
    try:
        while net < args.seconds:
            clock = time.monotonic()
            batch = collect(env, actor, STEPS, 310, gate_exploration=True, exploration_gate=env.update_gate,
                            sample_kind=env.sampled_phase, full_precision_history=True, gamma=.9975, gae_lambda=.985,
                            normalized_command_noise=normalized_command_noise)
            if bool(batch[7].any()):
                stats = guarded_update(actor, optimizer, batch, supervision, env.n, max_lr=max_lr, min_lr=min_lr,
                                       normalized_command_noise=normalized_command_noise)
                # The shared PPO helper clamps log_std. Fixed behavior densities use the sampled std.
                with torch.no_grad():
                    actor.log_std.fill_(float(np.log(exploration_std)))
            else:
                stats = dict(accepted=False, reason="no active post-contact frames")
            net += time.monotonic()-clock
            rows.append(dict(samples=len(batch[0]), active_samples=int(batch[7].sum()),
                             sampled_std=None if not bool(batch[7].any()) else float(batch[10][batch[7]].mean()),
                             phase_samples=torch.bincount(batch[11], minlength=3).tolist(), **stats))
            if rolling and stats["accepted"] and (len(rows) == 1 or len(rows) % 5 == 0):
                temporary = args.out / "rolling.partial.pt"
                write_checkpoint(temporary, actor, optimizer, config, rows, net, label, 30, 310)
                temporary.replace(args.out / "rolling.pt")
            if mark is not None and net >= mark:
                name = f"minute_{mark//60:02d}" if mark % 60 == 0 else f"seconds_{mark:03d}"
                target = args.out / (name + ".pt")
                write_checkpoint(target, actor, optimizer, config, rows, net, label, 30, 310)
                saved_paths[name] = target
                print("saved", name, "net", round(net, 1), "updates", len(rows), flush=True)
                mark = next(marks, None)
            if len(rows) == 1 or len(rows) % 5 == 0 or net >= args.seconds:
                save_json(args.out / "progress.json", dict(phase="trained" if net >= args.seconds else "training",
                          net_seconds=net, checkpoints=list(saved_paths), updates=rows,
                          **env.reward_metrics()))
                print(label, "training", len(rows), round(net, 1), "seconds", flush=True)
    finally:
        env.e.close()
    if training_only:
        return
    saved = {name: load_policy(path, config) for name, path in saved_paths.items()}
    batches, qualified, skipped = evaluate_run(factory, ref, config, original, initial, saved, args.out, seeds,
                                               evaluation_gate)
    save_json(args.out / "result.json", dict(phase="finished", settings=settings, net_seconds=net,
              attempted_updates=len(rows), checkpoints=list(saved_paths), qualified=qualified, evaluation=batches,
              invalid_parent_batches=skipped, **env.reward_metrics()))
    print("finished", qualified, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(training_arguments().parse_args())
