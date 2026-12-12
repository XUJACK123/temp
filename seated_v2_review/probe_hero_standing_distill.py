"""Fit and verify board-only standing continuation on held source trajectories."""

import argparse
import math
from pathlib import Path
import time

import torch

from hero_dual_wheel_reward import audit_settling
from probe_hero_grounded_handoff import configure
from screen_hero_grounded_checkpoints import SupportTrace
from train_board_field import collect
from train_hero_fold_1207 import FoldEnv, digest, ref_data, setup
from train_hero_grounded_cycle import GroundedRise, load_grounded_policy
from train_hero_handoff_policy import MAX_LR, guarded_update
from train_pure_rl import save_json


def lesson_tensors(actor, rows):
    histories, actions, recovery = [], [], []
    device = actor.log_std.device
    for row in rows:
        history = row["history"].to(device=device, dtype=torch.float32)
        usable = (history[:, -1] * 3000 >= 1900) & (actor.hold_gate(history) >= .10)
        histories.append(history[usable])
        actions.append(row["actions"].to(device=device, dtype=torch.float32)[usable])
        recovery.append((torch.arange(len(history), device=device) < 16)[usable])
    return torch.cat(histories), torch.cat(actions), torch.cat(recovery)


def wheel_response_pairs(actor, rows):
    """Compare opposite physical disturbances from the same standing snapshot."""
    origin = {(row["seed"], row["case"], tuple(row["kick"])): row for row in rows}
    pairs = []
    for (seed,case,kick), row in origin.items():
        axis = next((i for i,value in enumerate(kick) if value != 0.), None)
        if axis is None or kick[axis] < 0.:
            continue
        other = origin.get((seed,case,tuple(-value for value in kick)))
        if other is None:
            continue
        limit = min(12,len(row["history"]),len(other["history"]))
        observation_pair = torch.stack((row["history"][:limit],other["history"][:limit])).float().to(actor.log_std.device)
        target = (row["actions"][:limit,(2,5)]-other["actions"][:limit,(2,5)]).float().to(actor.log_std.device)
        eligible = (actor.hold_gate(observation_pair[0]) >= .10) & (actor.hold_gate(observation_pair[1]) >= .10)
        pairs.append((observation_pair[:,eligible],target[eligible]))
    if not pairs or not any(len(target) for _,target in pairs):
        raise ValueError("No paired standing corrections survive the observation gate")
    return torch.cat([frames for frames,_ in pairs],dim=1),torch.cat([target for _,target in pairs])


def train(factory, ref, config, demos, archive, held_seed, worlds, out, progress, *, recovery_targets=False,
          validation_rows=None, paired_wheel_targets=False, right_wheel_drift_limit=None):
    model = load_grounded_policy(config).eval().requires_grad_(False)
    model.critic.requires_grad_(True)
    if right_wheel_drift_limit is not None and (model.standing_hold is None or not recovery_targets):
        raise ValueError("Drift-constrained PPO requires an existing standing correction")
    if model.standing_hold is None or not recovery_targets:
        model.set_standing_hold()
    model.standing_hold.requires_grad_(True)
    optimizer = torch.optim.Adam(model.standing_hold.parameters(), lr=1.e-3)
    train_rows = [row for row in demos if row["seed"] != held_seed] if validation_rows is None else demos
    hold_rows = [row for row in demos if row["seed"] == held_seed] if validation_rows is None else validation_rows
    with torch.no_grad():
        history, target, recovery = lesson_tensors(model, train_rows)
        held_history, held_target, held_recovery = lesson_tensors(model, hold_rows)
        prefix = held_history[:96].clone()
        prefix[:, -1] = .3
        original = model.actor(prefix)[0]
        before = float((model.actor(held_history)[0].tanh() - held_target).square().mean().sqrt())
        paired_history,paired_target = wheel_response_pairs(model,train_rows) if paired_wheel_targets else (None,None)
        if right_wheel_drift_limit is not None:
            anchor_ids = []
            for group in (recovery, ~recovery):
                ids = group.nonzero().flatten()
                if not len(ids):
                    raise ValueError("Both the recovery and steady frames are needed to constrain drift")
                sample = torch.linspace(0, len(ids) - 1, 192, device=ids.device).round().long()
                anchor_ids.append(ids[sample])
            anchor_history = history[torch.cat(anchor_ids)]
            anchor_target = model.actor(anchor_history)[0][:, 2].tanh()
            held_right_target = model.actor(held_history)[0][:, 2].tanh()
    if len(history) < 64 or len(held_history) < 64:
        raise ValueError("The experiment needs supported standing frames in both disjoint source groups")
    permitted = archive["seed"] != held_seed if validation_rows is None else torch.ones_like(archive["seed"],dtype=torch.bool)
    pool = torch.where(permitted & (archive["height"] >= .105) & (archive["tick"] >= 190))[0]
    if len(pool) < 4:
        raise ValueError("Training needs verified dynamic standing snapshots from the training source")
    env = GroundedRise(factory, worlds, held_seed + 90, ref,
                       balance_preload=(archive["bank"], archive["tick"], pool), balance_reset_fraction=1.,
                       reward_dual_wheel=True, dual_wheel_settling="upright_rate" if recovery_targets else "weak_capture")
    configure(env, config)
    priority = recovery.nonzero().flatten() if recovery_targets else None
    if recovery_targets and not len(priority):
        raise ValueError("No verified recovery labels survive the standing gate")

    def right_wheel_drift(net):
        delta = net.actor(anchor_history)[0][:, 2].tanh() - anchor_target
        return delta.reshape(2, -1).mean(1)

    @torch.no_grad()
    def check_drift(net):
        drift = right_wheel_drift(net)
        return bool((drift.abs() <= right_wheel_drift_limit).all()), drift.tolist()

    def imitation(net):
        ids = torch.randint(len(history), (384,), device=history.device)
        if recovery_targets:
            ids[:192] = priority[torch.randint(len(priority), (192,), device=history.device)]
        loss=(net.actor(history[ids])[0].tanh() - target[ids]).square().mean()
        if paired_wheel_targets:
            pick=torch.randint(len(paired_target),(128,),device=history.device)
            plus,minus=paired_history[:,pick]
            relative=net.actor(plus)[0].tanh()[:,(2,5)]-net.actor(minus)[0].tanh()[:,(2,5)]
            loss=loss+.5*(relative-paired_target[pick]).square().mean()
        if right_wheel_drift_limit is not None:
            loss = loss + 4. * right_wheel_drift(net).square().mean()
        return loss

    status = dict(train_frames=len(history), held_frames=len(held_history), initial_rmse=before, target_seconds=300.,
                  priority_frames=0 if priority is None else len(priority),
                  paired_wheel_frames=0 if paired_target is None else len(paired_target))
    if right_wheel_drift_limit is not None:
        status["right_wheel_drift_limit"] = right_wheel_drift_limit
    progress["fit"] = status
    start = time.monotonic()
    try:
        for _ in range(400 if right_wheel_drift_limit is None else 0):
            loss = imitation(model)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.standing_hold.parameters(), 1.)
            optimizer.step()
        fitted_config = dict(config, standing_hold_enabled=True, model=model.state_dict())
        torch.save(fitted_config, out / "prefit.pt")
        with torch.no_grad():
            fitted_rmse = float((model.actor(held_history)[0].tanh() - held_target).square().mean().sqrt())
            model.log_std.fill_(math.log(.04))
        lr = 1.2e-5 if recovery_targets else MAX_LR
        optimizer = torch.optim.Adam((param for param in model.parameters() if param.requires_grad), lr=lr)
        updates = rejected = 0
        next_snapshot = 60.
        env.totals.zero_()
        while time.monotonic() - start < 300.:
            data = collect(env, model, 64, env.episode_target, gamma=.9975, full_precision_history=True,
                           gate_exploration=True, exploration_gate=model.hold_gate, min_gate_scale=.5,
                           normalized_command_noise=recovery_targets)
            if not bool(data[7].any()):
                raise RuntimeError("The standing snapshots produced no eligible policy decisions")
            report = guarded_update(model, optimizer, data, lambda net: .6 * imitation(net), worlds,
                                    normalized_command_noise=recovery_targets, max_lr=lr,
                                    candidate_constraint=None if right_wheel_drift_limit is None else check_drift)
            updates += int(report["accepted"])
            rejected += int(not report["accepted"])
            status.update(fitted_rmse=fitted_rmse, updates=updates, rejected=rejected, last_update=report,
                          training_seconds=time.monotonic() - start,
                          valid_actor_frames=int(data[7].sum()), eta_unix=time.time() + max(0., 300. + start - time.monotonic()))
            totals = env.totals.tolist()
            status["sampled_reward"] = dict(lift=totals[1], balance=totals[2], air_cost=totals[7],
                                            carry=totals[12], sync_cost=totals[13],
                                            imbalance_cost=totals[14], load_loss_cost=totals[16])
            if recovery_targets and next_snapshot < 300. and status["training_seconds"] >= next_snapshot:
                index = int(next_snapshot / 60.)
                torch.save(dict(config, standing_hold_enabled=True, model=model.state_dict(),
                                updates=config["updates"] + updates), out / f"minute_{index}.pt")
                next_snapshot += 60.
            save_json(out / "progress.json", progress)
        with torch.no_grad():
            if not torch.equal(original, model.actor(prefix)[0]):
                raise RuntimeError("Fitting the continuation modified actions before the handoff")
            status["final_rmse"] = float((model.actor(held_history)[0].tanh() - held_target).square().mean().sqrt())
            if right_wheel_drift_limit is not None:
                delta = model.actor(held_history)[0][:, 2].tanh() - held_right_target
                status["held_right_wheel_drift"] = [float(delta[mask].mean()) for mask in (held_recovery, ~held_recovery)]
        return model
    finally:
        env.e.close()


@torch.inference_mode()
def evaluate(factory, ref, config, actors, archive, seed, out, count, ticks):
    matched = torch.where((archive["seed"] == seed) & (archive["height"] >= .115) & (archive["tick"] >= 210))[0]
    if not len(matched):
        raise ValueError(f"No settled supported states for source seed {seed}")
    order = archive["tick"][matched].argsort()
    selected = matched[order[torch.linspace(0, len(matched) - 1, min(count, len(matched)), device=matched.device).long()]]
    torch.manual_seed(seed)
    n = len(selected)
    env = FoldEnv(factory, n * len(actors), seed, ref)
    try:
        configure(env, config)
        env.e.gyro_noise = 0.
        choices = selected.repeat(len(actors))
        env.restore(env.ids, archive["bank"], choices)
        env.seat.copy_(archive["seat"][choices])
        env.elapsed.copy_(archive["tick"][choices])
        env.init_geometry()
        if not torch.equal(env.history, archive["bank"]["history"][choices]):
            raise RuntimeError("Paired continuation starts have different board observations")
        horizon = int(env.elapsed.max()) + ticks + 1
        trace = SupportTrace(out)
        trace.begin(env)
        trace.sample(env, (env.e.phase > 0) & ~env.done)
        for step in range(ticks):
            active = (env.e.phase > 0) & ~env.done
            action = torch.cat([net.actor(state)[0] for net, state in
                                zip(actors.values(), env.history.flatten(1).split(n), strict=True)]).tanh()
            env.step(action, horizon)
            trace.sample(env, active)
            if step % 25 == 24 and bool(env.done.all()):
                break
        result = trace.finish(seed)["cases"]
        rows = {name: result[index * n:(index + 1) * n] for index, name in enumerate(actors)}
        return dict(seats=archive["seat"][selected].tolist(), samples=selected.tolist(), cases=rows,
                    upright_10s={name: sum(row["stand_ms"] >= 10000 for row in batch) for name, batch in rows.items()},
                    best_upright_ms={name: max(row["stand_ms"] for row in batch) for name, batch in rows.items()})
    finally:
        env.e.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "checkpoint", "standing-bank", "demonstrations", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--worlds-per-source", type=int, default=12)
    parser.add_argument("--train-worlds", type=int, default=256)
    parser.add_argument("--held-seed", type=int, required=True)
    args = parser.parse_args()
    config = torch.load(args.checkpoint, map_location="cuda", weights_only=True)
    archive = torch.load(args.standing_bank, map_location="cuda", weights_only=True)
    demo_file = torch.load(args.demonstrations, map_location="cpu", weights_only=True)
    plant = args.root / "motor_envelope_1208" / "candidate_frozen"
    if len({digest(plant / "wheel_plant.json"), config["physics"], archive["physics"], demo_file["physics"]}) != 1:
        raise ValueError("Standing demonstrations and snapshots must share the frozen physics")
    demos = [row for row in demo_file["labels"] if row["metrics"]["stand_ms"] >= 10000]
    sources = sorted({row["seed"] for row in demos})
    if len(sources) < 2 or args.held_seed not in sources or min(args.worlds_per_source, args.train_worlds) < 1:
        raise ValueError("Separate source trajectories are needed for fitting and closed-loop validation")
    args.out.mkdir(parents=True)
    audit = audit_settling("weak_capture")
    save_json(args.out / "reward_audit.json", audit)
    factory = setup(plant, args.out)
    ref = ref_data(args.root / "calibration", "held")
    original = load_grounded_policy(config).eval()
    progress = dict(phase="training", physics=config["physics"][:12], held_seed=args.held_seed,
                    scope="paired starts from already loaded teacher states")
    save_json(args.out / "progress.json", progress)
    candidate = train(factory, ref, config, demos, archive, args.held_seed, args.train_worlds, args.out, progress)
    torch.save(dict(config, standing_hold_enabled=True, model=candidate.state_dict(),
                    updates=config["updates"] + progress["fit"]["updates"]), args.out / "last.pt")
    prefit = load_grounded_policy(torch.load(args.out / "prefit.pt", map_location="cuda", weights_only=True)).eval()
    actors = dict(original_a=original, original_b=original, prefit=prefit, fitted=candidate)
    progress["phase"] = "evaluating"
    save_json(args.out / "progress.json", progress)
    progress["evaluation"] = evaluate(factory, ref, config, actors, archive, args.held_seed, args.out / "paired",
                                      args.worlds_per_source, 1050)
    print(args.held_seed, progress["evaluation"]["upright_10s"], progress["evaluation"]["best_upright_ms"], flush=True)
    save_json(args.out / "progress.json", dict(progress, phase="finished"))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
