"""Run the frozen-prefix Warp curriculum comparison and conditional long campaign."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np
import torch

from hero_grounded_wm import model_state
from probe_hero_grounded_handoff import configure
from screen_hero_grounded_checkpoints import SupportTrace, review_paired, support_case
from train_board_field import collect
from train_hero_fold_1207 import digest, ref_data, setup
from train_hero_grounded_cycle import load_grounded_policy
from train_hero_handoff_policy import guarded_update
from train_pure_rl import save_json
from train_support_reward_ab import (AUTHORITY, EvaluationGate, GATE_TICKS, Residual,
                                     TrainingEnv)
from warp_support_reward import WarpSupportReward, audit_examples


WORLDS = 256
STEPS = 72
SHORT_UPDATES = 28
FIT_SEED = 506091
SHORT_REVIEW = (506101, 506103, 506107, 506109)
LONG_REVIEW = (506151, 506157, 506159, 506163)
FINAL_REVIEW = tuple(range(506201, 506219, 2))


def make_curriculum(starts, mix, late_weight=(1, 1)):
    low = [row for row in starts if row["event"]["phase"] == "low"]
    high = [row for row in starts if row["event"]["phase"] == "pre_loss"]
    if not low or (mix and not high):
        raise ValueError("Both comparison groups need the declared reset states")
    if mix:
        low_weight, high_weight = late_weight
        groups = max((len(low)+low_weight-1)//low_weight, (len(high)+high_weight-1)//high_weight)
        rows = [pool[(group*weight+i) % len(pool)] for group in range(groups)
                for pool, weight in ((low, low_weight), (high, high_weight)) for i in range(weight)]
    else:
        rows = low
    return stack_curriculum(rows)


def stack_curriculum(rows):
    bank = {key: torch.stack([row["state"][key] for row in rows]) for key in rows[0]["state"]}
    device = bank["history"].device
    bank["recatch_seat"] = torch.tensor([row["event"]["seat"]-1 for row in rows], device=device)
    bank["campaign_blend"] = torch.stack([row["blend"] for row in rows])
    bank["campaign_streak"] = torch.stack([row["streak"] for row in rows])
    bank["campaign_is_late"] = torch.tensor([row["event"]["phase"] == "pre_loss" for row in rows], device=device)
    ticks = torch.stack([row["progress"]["elapsed"] for row in rows])
    return bank, ticks


class CampaignEnv(TrainingEnv):
    def __init__(self, factory, ref, curriculum, original, high_hold_steps, *, worlds=None):
        super().__init__(factory,WORLDS if worlds is None else worlds,ref,curriculum,original,sustained=False)
        self.reward = WarpSupportReward(model_state(self), sustained=False, high_hold_steps=high_hold_steps)

    def reset(self, ids):
        super().reset(ids)
        if self.streak is not None:
            resumed = ids[self.from_preload[ids]]
            take = self.preload_index[resumed]
            bank = self.preload[0]
            # The collection gate advances once before the first action from this restored frame.
            self.streak[resumed] = (bank["campaign_streak"][take]-1).clamp_min(GATE_TICKS-1)
            self.blend[resumed] = (bank["campaign_blend"][take]-1).clamp_min(0)

    def sampled_phase(self):
        late = self.preload[0]["campaign_is_late"][self.preload_index]
        return torch.where(self.from_preload, 1 + late.long(), 0)


def write_checkpoint(path, actor, optimizer, config, rows, net_seconds, name, hold_steps, horizon):
    torch.save(dict(model=actor.state_dict(), optimizer=optimizer.state_dict(), physics=config["physics"],
                    parent_updates=config["updates"], authority=AUTHORITY, updates=len(rows), group=name,
                    high_hold_steps=hold_steps, horizon=horizon, elapsed_seconds=net_seconds, rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state()), path)


class FitSession:
    def __init__(self, factory, ref, config, original, curriculum, initial, out, name, hold_steps, horizon,
                 optimizer_state=None):
        torch.manual_seed(FIT_SEED)
        self.actor = deepcopy(initial)
        self.optimizer = torch.optim.Adam(self.actor.parameters(), lr=3.e-4)
        if optimizer_state is not None:
            self.optimizer.load_state_dict(optimizer_state)
        self.env = CampaignEnv(factory, ref, curriculum, original, hold_steps)
        configure(self.env, config)
        self.env.e.gyro_noise = 0.
        self.env.init_geometry()
        self.rows = []
        self.net = 0.
        self.name = name
        self.out = out
        self.config = config
        self.hold_steps = hold_steps
        self.horizon = horizon

    def step(self):
        start = time.monotonic()
        batch = collect(self.env, self.actor, STEPS, self.horizon, gate_exploration=True,
                        exploration_gate=self.env.update_gate, sample_kind=self.env.sampled_phase,
                        full_precision_history=True, gamma=.9975, gae_lambda=.985)
        if bool(batch[7].any()):
            result = guarded_update(self.actor, self.optimizer, batch, None, WORLDS, max_lr=3.e-4, min_lr=2.e-5)
        else:
            result = dict(accepted=False, reason="no active post-contact frames")
        self.net += time.monotonic()-start
        self.rows.append(dict(samples=len(batch[0]), post_contact=int(batch[7].sum()),
                              phase_samples=torch.bincount(batch[11], minlength=3).tolist(), **result))
        if len(self.rows) % 5 == 0:
            self.progress("training")
            print(self.name, len(self.rows), round(self.net, 1), "net seconds", flush=True)

    def progress(self, phase):
        save_json(self.out / f"{self.name}_progress.json", dict(phase=phase, net_seconds=self.net, updates=self.rows))

    def checkpoint(self, name):
        path = self.out / (name + ".pt")
        write_checkpoint(path, self.actor, self.optimizer, self.config, self.rows, self.net, self.name, self.hold_steps,
                         self.horizon)
        return path


def analyze_groups(path, names, number=36, limit=None):
    with np.load(path) as data:
        cases = [support_case(seat, row) for seat, row in zip(data["seats"], data["samples"], strict=True)]
    baseline = [i for i in range(number) if min(cases[i]["low_ms"], cases[i+number]["low_ms"]) >= 100]
    groups = {}
    for index, name in enumerate(names):
        rows = cases[index*number:(index+1)*number]
        if limit is not None:
            rows = rows[:limit]
        high = [row["high_ms"] for row in rows]
        groups[name] = dict(n=len(rows), low100=sum(row["low_ms"] >= 100 for row in rows),
                            retained=sum(rows[i]["low_ms"] >= 100 for i in baseline if i < len(rows)),
                            high120=sum(duration >= 120 for duration in high), high300=sum(duration >= 300 for duration in high),
                            high1000=sum(duration >= 1000 for duration in high),
                            high120_seats=sorted({row["seat"] for row in rows if row["high_ms"] >= 120}),
                            highest=max(high), median_high=float(np.median(high)),
                            stand10s=sum(row["stand_ms"] >= 10000 for row in rows),
                            stand_seats={str(seat): sum(row["seat"] == seat and row["stand_ms"] >= 10000 for row in rows)
                                         for seat in (1, 2, 3)},
                            speed_guard=sum(bool(row["guard_bits"] & 8) for row in rows),
                            first_load_loss_ms=[row["first_loss_ms"] for row in rows])
    return dict(common_parent_low100=len(baseline), groups=groups)


def evaluate(factory, ref, config, original, residuals, seeds, out):
    out.mkdir()
    names = ("parent", "repeat", *residuals)
    actors = (original, original, *residuals.values())
    valid, skipped = [], []
    for seed in seeds:
        trace = SupportTrace(out / f"seed_{seed}")
        review_paired(factory, ref, actors, (config,)*len(actors), seed, 1500, trace,
                      filter_actions=EvaluationGate(original))
        batch = dict(seed=seed, **analyze_groups(trace.directory / f"seed_{seed}.npz", names))
        (valid if batch["common_parent_low100"] else skipped).append(batch)
        save_json(out / "report.json", dict(batches=valid, invalid_parent_batches=skipped))
        print("evaluation", seed, {k: (v["low100"], v["high120"], v["high300"], v["highest"])
                                   for k, v in batch["groups"].items()}, flush=True)
        if len(valid) == 2:
            break
    return valid


def preserves_prefix(batches, name, key, minimum):
    return len(batches) == 2 and all(batch["groups"][name]["retained"] >= .9*batch["common_parent_low100"]
                                    and batch["groups"][name][key] >= minimum for batch in batches)


def short_train(factory, ref, config, original, starts, initial, out):
    models = {}
    for label, mix in (("control", False), ("near_loss", True)):
        session = FitSession(factory, ref, config, original, make_curriculum(starts, mix), initial, out, label, 30, 310)
        try:
            for step in range(1, SHORT_UPDATES+1):
                session.step()
                if step in (14, 28):
                    session.checkpoint(f"{label}_{step:02d}")
            session.progress("finished")
            models[label] = session.actor.eval()
        finally:
            session.env.e.close()
    scores = evaluate(factory, ref, config, original, dict(previous_A=initial.eval(), **models), SHORT_REVIEW, out / "short_review")
    qualified = []
    for name in models:
        seats = {s for batch in scores for s in batch["groups"][name]["high120_seats"]}
        if preserves_prefix(scores, name, "high120", 1) and len(seats) >= 2:
            qualified.append(name)

    def score(name):
        rows = [batch["groups"][name] for batch in scores]
        return min(r["high120"] for r in rows), sum(r["high300"] for r in rows), -sum(r["speed_stop"] for r in rows)

    winner = max(qualified, key=score, default=None)
    save_json(out / "short_result.json", dict(phase="finished", batches=scores, qualified=qualified, selected=winner))
    return winner, models


def long_train(factory, ref, config, original, curriculum, initial, out, stage, hold_steps, horizon, checkpoints, criterion,
               optimizer_state=None):
    session = FitSession(factory, ref, config, original, curriculum, initial, out, stage, hold_steps,
                         horizon, optimizer_state=optimizer_state)
    best, best_passed, stale, observed = None, None, 0, (-1, -1.)
    reports = []
    try:
        for window in range(1, checkpoints+1):
            while session.net < window*900:
                session.step()
            artifact = session.checkpoint(f"{stage}_minute_{window*15:02d}")
            scores = evaluate(factory, ref, config, original, {"candidate": session.actor.eval()}, LONG_REVIEW,
                              out / f"{stage}_review_{window*15:02d}")
            key, minimum = criterion
            passed = preserves_prefix(scores, "candidate", key, minimum)
            ranks = [batch["groups"]["candidate"] for batch in scores]
            rank = (min((row[key] for row in ranks), default=-1), min((row["median_high"] for row in ranks), default=-1))
            stale = 0 if any(now > old for now, old in zip(rank, observed, strict=True)) else stale+1
            observed = tuple(max(a, b) for a, b in zip(observed, rank, strict=True))
            if best is None or rank > best["rank"]:
                best = dict(rank=rank, path=artifact.name)
            if passed and (best_passed is None or rank > best_passed["rank"]):
                best_passed = dict(rank=rank, path=artifact.name)
            reports.append(dict(minute=window*15, scores=scores, rank=rank, passed=passed))
            save_json(out / f"{stage}_result.json", dict(batches=reports, best=best, best_passed=best_passed,
                                                        net_seconds=session.net, consecutive_without_gain=stale))
            if stale >= 2:
                break
        session.progress("finished")
    finally:
        session.env.e.close()
    return best_passed


def frozen_warp_review(factory, ref, config, original, candidate, out):
    """Score the predeclared first 100 seated cases per template on Warp."""
    names = ("parent", "repeat", "candidate")
    selected = {name: {seat: [] for seat in (1, 2, 3)} for name in names}
    folder = out / "warp_review_300"
    folder.mkdir()
    for seed in FINAL_REVIEW:
        trace = SupportTrace(folder / f"seed_{seed}")
        review_paired(factory, ref, (original, original, candidate), (config,)*3, seed, 1500, trace,
                      filter_actions=EvaluationGate(original))
        with np.load(trace.directory / f"seed_{seed}.npz") as data:
            cases = [support_case(seat, row) for seat, row in zip(data["seats"], data["samples"], strict=True)]
        for index, name in enumerate(names):
            for case, row in enumerate(cases[index*36:(index+1)*36]):
                rows = selected[name][row["seat"]]
                if len(rows) < 100:
                    rows.append(dict(case=case, seed=seed, **row))
    totals = {name: {str(seat): dict(n=len(rows), stood_10s=sum(row["stand_ms"] >= 10000 for row in rows))
                     for seat, rows in groups.items()} for name, groups in selected.items()}
    if any(row["n"] != 100 for group in totals.values() for row in group.values()):
        raise ValueError("The final seeds did not yield the allocated 100 cases per template")
    passed = all(row["stood_10s"] >= 2 for row in totals["candidate"].values())
    save_json(folder / "report.json", dict(phase="finished", engine="Warp", passed=passed, totals=totals, cases=selected))
    return dict(report=str(folder / "report.json"), passed=passed)


def load_residual(path, expected_physics):
    checkpoint = torch.load(path, map_location="cuda", weights_only=True)
    if checkpoint.get("physics", checkpoint.get("frozen_model_sha")) != expected_physics:
        raise ValueError(f"The residual at {path} has different physics")
    actor = Residual().cuda().eval()
    actor.load_state_dict(checkpoint["model"])
    return actor, checkpoint.get("optimizer")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "checkpoint", "residual", "probe", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    report = json.loads((args.probe / "probe_result.json").read_text())
    status = dict(phase="short_probe_gate", probe=str(args.probe), probe_passed=report["passed"])
    save_json(args.out / "status.json", status)
    if not report["passed"]:
        print("Pulse gate did not pass; leaving the diagnosis in the probe report", flush=True)
        return
    audit = audit_examples()
    if not audit["passed"]:
        raise ValueError("Reward replay did not pass the existing audit")
    save_json(args.out / "reward_audit.json", audit)
    plant = args.root / "motor_envelope_1208" / "candidate_frozen"
    config = torch.load(args.checkpoint, map_location="cuda", weights_only=True)
    captured = torch.load(args.probe / "starts.pt", map_location="cuda", weights_only=True)
    if config["physics"] != digest(plant / "wheel_plant.json") or captured["physics"] != config["physics"]:
        raise ValueError("The campaign must preserve the frozen plant")
    initial, _ = load_residual(args.residual, config["physics"])
    original = load_grounded_policy(config).eval().requires_grad_(False)
    factory = setup(plant, args.out)
    ref = ref_data(args.root / "calibration", "held")
    winner, models = short_train(factory, ref, config, original, captured["starts"], initial, args.out)
    status.update(phase="short_evaluated", selected=winner)
    save_json(args.out / "status.json", status)
    if winner is None:
        return
    _, optimizer_state = load_residual(args.out / f"{winner}_28.pt", config["physics"])
    curriculum = make_curriculum(captured["starts"], winner == "near_loss")
    first = long_train(factory, ref, config, original, curriculum, models[winner], args.out,
                       "high300", 30, 310, 4, ("high300", 2), optimizer_state)
    status.update(phase="long_high300_evaluated", high300=first)
    save_json(args.out / "status.json", status)
    if first is None:
        return
    actor, optimizer_state = load_residual(args.out / first["path"], config["physics"])
    second = long_train(factory, ref, config, original, curriculum, actor, args.out,
                        "high1000", 100, 310, 2, ("high1000", 1), optimizer_state)
    status.update(phase="long_high1000_evaluated", high1000=second)
    save_json(args.out / "status.json", status)
    if second is None:
        return
    actor, optimizer_state = load_residual(args.out / second["path"], config["physics"])
    third = long_train(factory, ref, config, original, curriculum, actor, args.out,
                       "stand10s", 1000, 1500, 2, ("stand10s", 1), optimizer_state)
    status.update(phase="long_stand10s_evaluated", stand10s=third)
    save_json(args.out / "status.json", status)
    if third is not None:
        candidate, _ = load_residual(args.out / third["path"], config["physics"])
        review = frozen_warp_review(factory, ref, config, original, candidate, args.out)
        phase = "native_closed_loop_review_pending" if review["passed"] else "warp_final_gate_failed"
        save_json(args.out / "status.json", dict(status, phase=phase, warp_final=review))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
