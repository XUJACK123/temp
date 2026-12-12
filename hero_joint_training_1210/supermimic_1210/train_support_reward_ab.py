"""Train two matched Warp PPO residuals behind the frozen #103 support handoff."""

import argparse
from copy import deepcopy
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from board_field_env import STATE_FEATURES
from hero_grounded_wm import model_state
from probe_hero_grounded_handoff import configure
from screen_hero_grounded_checkpoints import SupportTrace, review_paired, support_case
from train_board_field import collect
from train_hero_fold_1207 import digest, ref_data, setup
from train_hero_grounded_cycle import GroundedRise, load_grounded_policy
from train_hero_handoff_policy import guarded_update
from train_pure_rl import save_json
from transfer_reward import NAMES, trace_states
from warp_support_reward import WarpSupportReward, audit_examples, dual_support


AUTHORITY = .18
GATE_TICKS = 3
BLEND_TICKS = 4
LESSON_SEEDS = (502251, 502257)
EVAL_SEEDS = (505211, 505223)
FIT_SEED = 505101
PHASE_MS = 320


def blend_support(state, live, streak, blend):
    held = dual_support(state) & live
    streak = torch.where(held, streak+1, 0)
    blend = ((blend > 0) | (streak >= GATE_TICKS)) * (blend+1).clamp_max(BLEND_TICKS)
    return streak, blend


def still_live(env):
    return (env.e.phase > 0) & ~env.done


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(160, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 6))
        self.critic = nn.Sequential(nn.Linear(160 + STATE_FEATURES, 96), nn.SiLU(), nn.Linear(96, 64),
                                    nn.SiLU(), nn.Linear(64, 1))
        self.log_std = nn.Parameter(torch.full((6,), float(np.log(.14))), requires_grad=False)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        nn.init.zeros_(self.critic[-1].weight)
        nn.init.zeros_(self.critic[-1].bias)

    def actor(self, history, state=None):
        return self.head(history), history.new_zeros((len(history), 3))

    def value(self, history, state):
        return self.critic(torch.cat((history, state), dim=-1))[:, 0]

    def std(self):
        return self.log_std.exp()


class LessonGate:
    """Record paired, duplicated post-contact teacher actions and stable reset snapshots."""

    def __init__(self, reference):
        self.reference = reference
        self.streak = None
        self.blend = None
        self.history, self.targets, self.active = [], [], []
        self.bank, self.ticks, self.seats = [], [], []

    def __call__(self, env, history, actions):
        state = model_state(env)
        live = still_live(env)
        if self.streak is None:
            self.streak = torch.zeros_like(env.ids)
            self.blend = torch.zeros_like(env.ids)
            self.gate_at = torch.zeros_like(env.ids)
        previous = self.blend
        self.streak, self.blend = blend_support(state, live, self.streak, self.blend)
        began = (previous == 0) & (self.blend > 0)
        self.gate_at = torch.where(began, env.elapsed, self.gate_at)
        keep = ((env.ids < 36) & began & (state[:, 3] <= .80)).nonzero().flatten()
        if len(keep):
            self.bank.append(env.capture(keep))
            self.ticks.append(env.elapsed[keep].clone())
            self.seats.append(env.seat[keep].clone())
        ids = env.ids[72:]
        baseline = self.reference.actor(history[ids])[0].tanh()
        blend = self.blend[ids, None].float() / BLEND_TICKS
        delta = actions[ids] - baseline
        actions[ids] = torch.lerp(baseline, actions[ids], blend)
        self.history.append(history[ids].clone())
        self.targets.append(delta.clamp(-AUTHORITY, AUTHORITY))
        self.active.append((live[ids] & (self.blend[ids] > 0) & (10*(env.elapsed[ids]-self.gate_at[ids]) < PHASE_MS)
                            & (delta.abs().amax(1) > .008)))
        return actions


def teacher_quality(control, teacher):
    parent_high = max(row["high_ms"] for row in control)
    parent_low = max(row["low_ms"] for row in control)
    new_high = min(row["high_ms"] for row in teacher)
    new_low = min(row["low_ms"] for row in teacher)
    return ((new_high >= parent_high+20 and new_low >= min(parent_low, 100))
            or (new_low >= parent_low+30 and new_low >= 100 and new_high >= parent_high))


@torch.no_grad()
def build_lessons(factory, ref, config, final, original_actor, trained_actor, out):
    lesson_h, lesson_u, banks, ticks, seats, verified = [], [], [], [], [], []
    for seed in LESSON_SEEDS:
        trace = SupportTrace(out / f"lessons_{seed}")
        gate = LessonGate(original_actor)
        review_paired(factory, ref, (original_actor, original_actor, trained_actor, trained_actor),
                      (config, config, final, final), seed, 230, trace, filter_actions=gate)
        with np.load(trace.directory / f"seed_{seed}.npz") as data:
            cases = [support_case(seat, row) for seat, row in zip(data["seats"], data["samples"], strict=True)]
        h, u, active = map(torch.stack, (gate.history, gate.targets, gate.active))
        for case in range(36):
            control, teacher = [cases[case], cases[case+36]], [cases[case+72], cases[case+108]]
            if teacher_quality(control, teacher):
                ids = [case, case+36]
                mask = active[:, ids]
                if bool(mask.any()):
                    lesson_h.append(h[:, ids][mask])
                    lesson_u.append(u[:, ids][mask])
                    verified.append(dict(seed=seed, case=case, seat=control[0]["seat"],
                                         low_before=[r["low_ms"] for r in control], low_after=[r["low_ms"] for r in teacher],
                                         high_before=[r["high_ms"] for r in control], high_after=[r["high_ms"] for r in teacher],
                                         frames=int(mask.sum())))
        banks.extend(gate.bank)
        ticks.extend(gate.ticks)
        seats.extend(gate.seats)
        print("lesson capture", seed, "verified", len(verified), flush=True)
    if not banks:
        raise ValueError("The parent failed to provide any confirmed support states")
    bank = {key: torch.cat([row[key] for row in banks]) for key in banks[0]}
    bank["recatch_seat"] = torch.cat(seats)
    curriculum = bank, torch.cat(ticks)
    lessons = (torch.cat(lesson_h), torch.cat(lesson_u)) if lesson_h else None
    save_json(out / "teacher_audit.json", dict(verified=verified, reset_snapshots=len(curriculum[1])))
    return lessons, curriculum


class TrainingEnv(GroundedRise):
    transition_fraction = .30

    def __init__(self, factory, worlds, ref, curriculum, original, sustained):
        self.streak = None
        self.original = original
        super().__init__(factory, worlds, FIT_SEED, ref, preload=curriculum, transition_reset_fraction=self.transition_fraction,
                         match_rollout=True)
        self.streak = torch.zeros_like(self.ids)
        self.blend = torch.zeros_like(self.ids)
        self.reward = WarpSupportReward(model_state(self), sustained=sustained)
        self.reset(self.ids)

    def reset(self, ids):
        super().reset(ids)
        if self.streak is not None:
            self.streak[ids] = self.from_preload[ids].long() * (GATE_TICKS-1)
            self.blend[ids] = 0
            self.reward.reset(ids)

    def update_gate(self, history):
        self.streak, self.blend = blend_support(model_state(self), still_live(self), self.streak, self.blend)
        return (self.blend > 0).float()

    def correction_scale(self):
        return 1.

    def step(self, action, horizon):
        current = self.history.flatten(1)
        command = self.original.actor(current)[0].tanh()
        command = (command + (AUTHORITY / BLEND_TICKS) * self.blend[:, None] * self.correction_scale() * action).clamp(-1., 1.)
        was_enabled = (self.blend > 0) & still_live(self)
        _, ended, timeout = super().step(command, horizon)
        parts, terminal = self.reward.step(model_state(self), was_enabled, ended)
        return parts.sum(-1) + terminal, ended, timeout


def initialize(lessons):
    torch.manual_seed(505109)
    actor = Residual().cuda()
    if lessons is None:
        return actor, None
    history, target = lessons
    optimizer = torch.optim.Adam(actor.head.parameters(), lr=5.e-4)
    for _ in range(200):
        ids = torch.randint(len(history), (256,), device=history.device)
        delta = AUTHORITY * actor.actor(history[ids])[0].tanh()
        loss = (delta - target[ids]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        return actor, float((AUTHORITY * actor.actor(history)[0].tanh() - target).square().mean().sqrt())


def fit(factory, ref, config, original, curriculum, initial, group, out, worlds, target_seconds, updates=None):
    torch.manual_seed(FIT_SEED)
    actor = deepcopy(initial)
    optimizer = torch.optim.Adam(actor.parameters(), lr=3.e-4)
    env = TrainingEnv(factory, worlds, ref, curriculum, original, sustained=(group == "B"))
    configure(env, config)
    env.e.gyro_noise = 0.
    env.init_geometry()
    records = []
    start = time.monotonic()
    try:
        while True:
            if updates is None:
                if records and time.monotonic() - start >= target_seconds:
                    break
            elif len(records) >= updates:
                break
            batch = collect(env, actor, 72, 310, gate_exploration=True, exploration_gate=env.update_gate,
                            gamma=.9975, gae_lambda=.985, full_precision_history=True)
            stats = guarded_update(actor, optimizer, batch, None, worlds, max_lr=3.e-4, min_lr=2.e-5)
            selected = int(batch[7].sum())
            records.append(dict(samples=len(batch[0]), active_samples=selected, **stats))
            if len(records) % 4 == 0:
                save_json(out / f"{group}_progress.json", dict(phase="training", updates=records, net_seconds=time.monotonic()-start))
                print("training", group, len(records), selected, round(time.monotonic()-start, 1), flush=True)
        elapsed = time.monotonic()-start
        torch.save(dict(model=actor.state_dict(), group=group, updates=len(records), authority=AUTHORITY,
                        frozen_model_sha=config["physics"], elapsed_seconds=elapsed), out / f"{group}.pt")
        save_json(out / f"{group}_progress.json", dict(phase="trained", updates=records, net_seconds=elapsed))
        return actor.eval(), len(records)
    finally:
        env.e.close()


class EvaluationGate:
    def __init__(self, original):
        self.original = original
        self.streak = None
        self.blend = None

    def correction_scale(self, env, ids):
        return 1.

    def __call__(self, env, history, actions):
        ids = env.ids[72:]
        if self.streak is None:
            self.streak = torch.zeros_like(ids)
            self.blend = torch.zeros_like(ids)
        self.streak, self.blend = blend_support(model_state(env)[ids], still_live(env)[ids], self.streak, self.blend)
        base = self.original.actor(history[ids])[0].tanh()
        actions[ids] = (base + (AUTHORITY / BLEND_TICKS) * self.blend[:, None]
                        * self.correction_scale(env, ids) * actions[ids]).clamp(-1., 1.)
        return actions


def evaluate(factory, ref, config, original, initial, trained, out):
    actors = (original, original, initial, *trained)
    names = ("parent", "repeat", "initial", "A", "B")
    results = []
    for seed in EVAL_SEEDS:
        trace = SupportTrace(out / f"review_{seed}")
        gate = EvaluationGate(original)
        review_paired(factory, ref, actors, (config,)*len(actors), seed, 1500, trace, filter_actions=gate)
        with np.load(trace.directory / f"seed_{seed}.npz") as data:
            names_raw = data["seats"]
            cases = [support_case(seat, row) for seat, row in zip(names_raw, data["samples"], strict=True)]
        parent_reliable = [i for i in range(36) if min(cases[i]["low_ms"], cases[i+36]["low_ms"]) >= 100]
        groups = {}
        for i, name in enumerate(names):
            group = cases[i*36:(i+1)*36]
            groups[name] = dict(low100=sum(r["low_ms"] >= 100 for r in group),
                                high80_any=sum(r["first_high_ms"] is not None for r in group),
                                high120=sum(r["high_ms"] >= 120 for r in group),
                                high300=sum(r["high_ms"] >= 300 for r in group),
                                stand10s=sum(r["stand_ms"] >= 10000 for r in group),
                                longest_high=max(r["high_ms"] for r in group),
                                low_retained=sum(group[k]["low_ms"] >= 100 for k in parent_reliable),
                                speed_stop=sum(bool(r["guard_bits"] & 8) for r in group))
        results.append(dict(seed=seed, repeatable_parent_low100=len(parent_reliable), groups=groups))
        save_json(out / "evaluation.json", dict(phase="evaluating", batches=results))
        print("review", seed, groups, flush=True)
    qualified = {name: all(batch["groups"][name]["low_retained"] >= .9 * batch["repeatable_parent_low100"]
                           and batch["groups"][name]["high120"] >= 1 for batch in results) for name in ("A", "B")}
    save_json(out / "evaluation.json", dict(phase="finished", batches=results, qualified=qualified))
    return results, qualified


def audit_replay(source):
    audit = audit_examples()
    if not audit["passed"]:
        raise ValueError(f"Reward audit failed: {audit['checks']}")
    audit["real_samples"] = []
    for seed in LESSON_SEEDS:
        path = source / f"seed_{seed}" / f"seed_{seed}.npz"
        with np.load(path) as data:
            samples = data["samples"]
        x = trace_states(samples)
        result = {}
        for group in ("A", "B"):
            scorer = WarpSupportReward(x[:, 0], sustained=(group == "B"))
            total = torch.zeros(len(x), len(NAMES))
            terminal = torch.zeros(len(x))
            prior_guard = torch.zeros(len(x), dtype=torch.bool)
            for i, state in enumerate(x.unbind(1)):
                live = torch.from_numpy(samples[:, i, 1] > 0) & ~prior_guard
                stopped = torch.from_numpy(samples[:, i, 2] != 0)
                parts, cost = scorer.step(state, live, stopped)
                total += parts * .9975**i
                terminal += cost * .9975**i
                prior_guard |= stopped
            means = total.reshape(3, 36, -1).mean(1)
            result[group] = {name: dict(zip(NAMES, row.tolist(), strict=True))
                             for name, row in zip(("parent", "minute_30", "handoff"), means, strict=True)}
            for name, score in zip(("parent", "minute_30", "handoff"), (total.sum(1)+terminal).reshape(3, 36).mean(1), strict=True):
                result[group][name]["total"] = float(score)
        audit["real_samples"].append(dict(seed=seed, values=result))
    return audit


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "checkpoint", "final", "handoff", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--worlds", type=int, default=256)
    cli.add_argument("--target-seconds", type=int, default=300)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    audit = audit_replay(args.handoff)
    save_json(args.out / "reward_audit.json", audit)
    print("reward audit", audit["checks"], flush=True)
    plant = args.root / "motor_envelope_1208" / "candidate_frozen"
    original, final = [torch.load(path, map_location="cuda", weights_only=True) for path in (args.checkpoint, args.final)]
    if len({original["physics"], final["physics"], digest(plant / "wheel_plant.json")}) != 1:
        raise ValueError("Replay and training must share the original frozen plant")
    original_actor, teacher = [load_grounded_policy(config).eval().requires_grad_(False) for config in (original, final)]
    factory = setup(plant, args.out)
    ref = ref_data(args.root / "calibration", "held")
    lessons, curriculum = build_lessons(factory, ref, original, final, original_actor, teacher, args.out)
    initial, fit_rmse = initialize(lessons)
    torch.save(initial.state_dict(), args.out / "shared_initial.pt")
    settings = dict(worlds=args.worlds, physics=original["physics"], rollout_steps=72, residual_limit=AUTHORITY,
                    warmup_rmse=fit_rmse, target_seconds_A=args.target_seconds, confirm_ticks=5, fit_seed=FIT_SEED)
    save_json(args.out / "settings.json", settings)
    a, count = fit(factory, ref, original, original_actor, curriculum, initial, "A", args.out, args.worlds, args.target_seconds)
    b, _ = fit(factory, ref, original, original_actor, curriculum, initial, "B", args.out, args.worlds, args.target_seconds, count)
    results, passed = evaluate(factory, ref, original, original_actor, initial.eval(), (a, b), args.out)
    save_json(args.out / "result.json", dict(phase="finished", matched_updates=count, passed=passed, evaluation=results, **settings))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
