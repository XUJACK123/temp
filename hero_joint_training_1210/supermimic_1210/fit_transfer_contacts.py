"""Fit the contact-aware Hero WM and validate once on two untouched seed batches."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from certify_transfer_wm import HORIZON, OPTIONS, gate, minibatch, paired_targets, preference_loss, validate
from supermimic_dynamics import Dynamics
from train_pure_rl import save_json


class TransferContactModel(Dynamics):
    def __init__(self, state_dim, context_dim):
        super().__init__(state_dim, context_dim)
        width = 384
        self.model = nn.Sequential(nn.Linear(state_dim + 32 + 6 + context_dim, width), nn.SiLU(),
                                   nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                   nn.Linear(width, state_dim + 32 + 12 + 1))
        self.wheels = nn.Sequential(nn.Linear(6 + context_dim, 48), nn.SiLU(), nn.Linear(48, 2))
        with torch.no_grad():
            self.model[-1].weight.mul_(.05)
            self.model[-1].bias.zero_()
            self.wheels[-1].weight.mul_(.05)
            self.wheels[-1].bias.zero_()

    def forward(self, state, frame, action, context):
        predicted, observation, motors, failure, contact = super().forward(state, frame, action, context)
        gap_next = predicted[:, 4:6]
        load = predicted[:, :2]
        correction = self.wheels(torch.cat((load, 8. * gap_next, 8. * (gap_next - state[:, 4:6]), context), 1))
        load = F.softplus(12. * (load + correction)) / 12.
        return torch.cat((load, predicted[:, 2:]), 1), observation, motors, failure, contact

    def predict(self, state, frame, action, context):
        return self(state, frame, action, context)

    def loss(self, batch):
        truth = batch["next_state"]
        states = batch["state"]
        frames = batch["history"][:, :, -32:]
        actions = batch["action"]
        contexts = batch["state_context"]
        ended = batch["ended"]
        live = batch.get("live", torch.ones_like(ended)) & ((ended.cumsum(1) - ended.long()) == 0)
        valid = live & ~ended
        state, frame = states[:, 0], frames[:, 0]
        predicted, observations, motors, failures, contacts = [], [], [], [], []
        for tick in range(states.shape[1]):
            state, frame, motor, failure, contact = self.predict(state, frame, actions[:, tick], contexts[:, tick])
            predicted.append(state)
            observations.append(frame)
            motors.append(motor)
            failures.append(failure)
            contacts.append(contact)
        predictions = torch.stack(predicted, 1)
        valid_count = valid.sum().clamp_min(1.)

        def mean_valid(errors):
            return (errors.mean(-1) * valid).sum() / valid_count

        def wheels_error(value):
            load, gap = value[..., :2], value[..., 4:6]
            real_load, real_gap = truth[..., :2], truth[..., 4:6]
            actual_air = ((real_gap > .08) & (real_load < .06)).float()
            air = torch.minimum((gap - .08) / .025, (.06 - load) / .035)
            air_loss = F.binary_cross_entropy_with_logits(air, actual_air, reduction="none",
                                                           pos_weight=air.new_tensor(2.))
            load_loss = F.smooth_l1_loss(load, real_load, beta=.07, reduction="none")
            gap_loss = F.smooth_l1_loss(gap, real_gap, beta=.04, reduction="none")
            return mean_valid(9. * load_loss + 10. * gap_loss + .3 * air_loss)

        teacher, *_ = self(states.flatten(0, 1), frames.flatten(0, 1), actions.flatten(0, 1),
                          contexts.flatten(0, 1))
        force_ports = torch.cat((batch["submitted"], batch["executed"]), -1) / contexts[..., -6:].repeat(1, 1, 2)
        flow = F.smooth_l1_loss(predictions / self.state_scale, truth / self.state_scale,
                               beta=.25, reduction="none")
        obs = F.smooth_l1_loss(torch.stack(observations, 1) / self.frame_scale,
                              batch["next_frame"] / self.frame_scale, beta=.2, reduction="none")
        drive = F.smooth_l1_loss(torch.stack(motors, 1), force_ports, beta=.2, reduction="none")
        belly = F.binary_cross_entropy_with_logits(torch.stack(contacts, 1), truth[..., 6:8], reduction="none")
        fail = self.guard_error(torch.stack(failures, 1), batch, live)
        return (mean_valid(flow) + mean_valid(obs) + .2 * mean_valid(drive) + .25 * mean_valid(belly)
                + fail
                + wheels_error(predictions) + .5 * wheels_error(teacher.reshape_as(truth)))

    @staticmethod
    def guard_error(logits, batch, live):
        fail = F.binary_cross_entropy_with_logits(logits, batch["ended"].float(), reduction="none",
                                                   pos_weight=logits.new_tensor(4.))
        return .2 * (fail * live).sum() / live.sum().clamp_min(1.)


class TransferGuardModel(TransferContactModel):
    def __init__(self, state_dim, context_dim, limits):
        super().__init__(state_dim, context_dim)
        self.register_buffer("hip_limits", torch.tensor(limits["hip"]))
        self.register_buffer("knee_limits", torch.tensor(limits["knee"]))
        self.register_buffer("knee_rest", torch.tensor(limits["knee_rest"]))
        self.use_hard_joints = not (limits["legacy"] or limits["soft"])
        self.use_speed = not limits["legacy"] and limits["board_speed"]
        self.guard_delta = nn.Sequential(nn.Linear(21 + context_dim, 96), nn.SiLU(), nn.Linear(96, 7))
        with torch.no_grad():
            self.guard_delta[-1].weight.mul_(.05)
            self.guard_delta[-1].bias.zero_()

    def predict(self, state, frame, action, context):
        prediction, observation, motors, previous_failure, contact = super().forward(state, frame, action, context)
        # MuJoCo hip position and velocity use the same scalar joint coordinates.
        integrated_hip = state[:, (16, 19)] + .05 * (state[:, (22, 25)] + prediction[:, (22, 25)])
        hip = .50 * (prediction[:, (16, 19)] + integrated_hip)
        knee = observation[:, (10, 12)] + self.knee_rest
        hip_margin = torch.maximum(self.hip_limits[0] - hip, hip - self.hip_limits[1]).amax(1)
        knee_margin = torch.maximum(self.knee_limits[:, 0] - knee, knee - self.knee_limits[:, 1]).amax(1)
        tilt = prediction[:, 8:10].abs().amax(1) - .70
        speed = (20. * observation[:, 13:19].abs() - state.new_tensor([35., 35., 75., 35., 35., 75.])).amax(1)
        basis = torch.stack((hip_margin * 55. if self.use_hard_joints else torch.full_like(tilt, -8.),
                             knee_margin * 55. if self.use_hard_joints else torch.full_like(tilt, -8.),
                             40. * tilt,
                             .6 * speed if self.use_speed else torch.full_like(tilt, -8.),
                             contact[:, 1], torch.full_like(tilt, -7.)), 1).clamp(-12., 12.)
        values = torch.cat((prediction[:, :8], prediction[:, 8:10], hip, knee, observation[:, 13:19],
                            previous_failure[:, None].clamp(-12., 12.), context), 1)
        correction = self.guard_delta(values)
        causes = basis + correction[:, :6]
        fallback = previous_failure + correction[:, 6] - 1.5
        final = torch.logsumexp(torch.cat((causes, fallback[:, None]), 1), 1)
        return prediction, observation, motors, torch.column_stack((final, causes)), contact

    def forward(self, state, frame, action, context):
        prediction, observation, motors, failure, contact = self.predict(state, frame, action, context)
        return prediction, observation, motors, failure[:, 0], contact

    @staticmethod
    def guard_error(logits, batch, live):
        aggregate = logits[..., 0]
        fail = F.binary_cross_entropy_with_logits(aggregate, batch["ended"].float(), reduction="none",
                                                   pos_weight=logits.new_tensor(2.))
        causes = logits[..., 1:]
        known = batch["guard_known"] & live
        bits = torch.arange(causes.shape[-1], device=causes.device)
        truth = (batch["guard"][..., None].long().bitwise_right_shift(bits) & 1).float()
        reason_error = F.binary_cross_entropy_with_logits(causes, truth, reduction="none",
                                                           pos_weight=causes.new_tensor(4.)).mean(-1)
        return 1.2 * (fail * live).sum() / live.sum().clamp_min(1.) + .7 * (reason_error * known).sum() / known.sum().clamp_min(1.)


class TransferMotorTickModel(TransferGuardModel):
    def __init__(self, state_dim, context_dim, limits):
        super().__init__(state_dim, context_dim, limits)
        self.motor_step = nn.Sequential(nn.Linear(state_dim + context_dim + 6 + 11, 112), nn.SiLU(),
                                        nn.Linear(112, 112), nn.SiLU(), nn.Linear(112, 10))
        self.motor_mix = nn.Parameter(torch.full((4,), -1.))
        with torch.no_grad():
            self.motor_step[-1].weight.mul_(.015)
            self.motor_step[-1].bias.zero_()

    def motor_rollout(self, state, coarse, action, context):
        columns = (0, 1, 4, 5)
        last = torch.cat((state[:, columns], state[:, -7:-1]), 1)
        scaled = state.new_tensor([.42, .42, .03, .03, .26, .26, .26, .26, .26, .26])
        phase_history = []
        for tick in range(1, 6):
            phase = tick / 5.
            baseline = torch.lerp(state, coarse, phase)
            feature = torch.cat(((baseline / self.state_scale).clamp(-25., 25.), action, context,
                                 last, torch.full_like(last[:, :1], phase)), 1)
            correction = self.motor_step(feature) * scaled
            high_rate = torch.cat((baseline[:, columns], baseline[:, -7:-1]), 1) + correction
            last = torch.cat((F.softplus(30. * high_rate[:, :2]) / 30., high_rate[:, 2:]), 1)
            phase_history.append(last)
        return torch.stack(phase_history, 1)

    def predict(self, state, frame, action, context):
        prediction, observation, motors, failure, contact = super().predict(state, frame, action, context)
        fine = self.motor_rollout(state, prediction, action, context)[:, -1, :4]
        contact_end = torch.lerp(prediction[:, (0, 1, 4, 5)], fine, self.motor_mix.sigmoid())
        prediction = torch.cat((contact_end[:, :2], prediction[:, 2:4], contact_end[:, 2:], prediction[:, 6:]), 1)
        return prediction, observation, motors, failure, contact

    def fine_loss(self, batch):
        state = batch["state"][:, 0]
        frame = batch["history"][:, 0, -32:]
        action, context = batch["action"][:, 0], batch["state_context"][:, 0]
        coarse, *_ = super().predict(state, frame, action, context)
        actual = batch["motor_tick_state"][:, 0]
        target = torch.cat((actual[..., (0, 1, 4, 5)], actual[..., -7:-1]), -1)
        predicted = self.motor_rollout(state, coarse, action, context)
        scale = state.new_tensor([4., 4., 8., 8., 1., 1., 1., 1., 1., 1.])
        error = F.smooth_l1_loss(predicted * scale, target * scale, beta=.20, reduction="none").mean((1, 2))
        valid = batch["live"][:, 0] & ~batch["ended"][:, 0]
        return (error * valid).sum() / valid.sum().clamp_min(1.)


def with_guards(record):
    tape, count, events = record
    present = "guard" in tape
    return ({**tape, "guard_known": torch.full_like(tape["ended"], present),
             "guard": tape["guard"] if present else torch.zeros_like(tape["ended"], dtype=torch.uint8)}, count, events)


def confidence(scores):
    rank = min(row["accuracy"] or 0. for row in scores)
    load = max(row["wheel_load_mae"] for row in scores)
    recall = min(row["wheel_off"]["recall"] or 0. for row in scores)
    return gate(scores), .45 * rank + .30 * recall - .25 * load


def transfer_readiness(scores):
    quality = []
    for row in scores:
        ratio = (min((row["accuracy"] or 0.) / .85, 1.),
                 min(.12 / max(row["wheel_load_mae"], .001), 1.),
                 min(6. / max(row["wheel_gap_mae_mm"], .001), 1.),
                 min((row["wheel_off"]["recall"] or 0.) / .80, 1.),
                 min((row["wheel_off"]["precision"] or 0.) / .80, 1.))
        quality.append(.5 * min(ratio) + .5 * sum(ratio) / len(ratio))
    return gate(scores), min(quality), sum(quality)


def read_tape(path, physics, actor_hash):
    result = torch.load(path, map_location="cuda", weights_only=True)
    if (result["physics"], result["actor_sha256"]) != (physics, actor_hash):
        raise ValueError(f"Wrong source for {path}")
    return result["tape"], result["count"], result["events"]


def subrecord(record, kind):
    tape, count, events = record
    picks = [index for index, event in enumerate(events) if event["kind"] in kind]
    if not picks:
        return None
    ids = torch.arange(OPTIONS, device=tape["state"].device)[:, None] * count
    ids = (ids + ids.new_tensor(picks)).flatten()
    return {name: value[:, ids] for name, value in tape.items()}, len(picks), [events[i] for i in picks]


def response_loss(model, record, pairs, rng):
    """Fit the difference induced by each action while cancelling shared rollout bias."""
    tape = record[0]
    first, second, returns = pairs
    if not len(returns):
        return next(model.parameters()).new_zeros(())
    pick = torch.randint(len(returns), (72,), generator=rng, device=returns.device)
    lanes = torch.cat((first[pick], second[pick]))
    state = tape["state"][0, lanes].float()
    frame = tape["history"][0, lanes, -32:].float()
    alive = torch.ones_like(state[:, 0])
    true_valid = torch.ones_like(alive, dtype=torch.bool)
    support = (0, 1, 3, 4, 5, 8, 9, 12, 16, 19)
    scale = state.new_tensor([2., 2., 10., 10., 10., 8., 8., 1., 10., 10.])
    loss = state.new_zeros(())
    for tick in range(HORIZON):
        state, frame, _, stopped, _ = model(state, frame, tape["action"][tick, lanes].float(),
                                            tape["state_context"][tick, lanes].float())
        truth = tape["next_state"][tick, lanes].float()
        alive = alive * (1. - stopped.sigmoid())
        true_valid &= ~tape["ended"][tick, lanes]
        a, b = (state[:, support] * scale).chunk(2)
        real_a, real_b = (truth[:, support] * scale).chunk(2)
        a_live, b_live = true_valid.chunk(2)
        valid = a_live & b_live
        contrast = F.smooth_l1_loss(a - b, real_a - real_b, beta=.15, reduction="none").mean(1)
        survival_a, survival_b = alive.chunk(2)
        change = a_live.float() - b_live.float()
        survival_loss = F.smooth_l1_loss(survival_a - survival_b, change, beta=.20)
        loss = loss + (contrast * valid).sum() / valid.sum().clamp_min(1.) + .6 * survival_loss
    return loss / HORIZON


def run_fit(model, opt, train, dev, steps, out, *, refinement=False, counterfactual=False, fine_records=()):
    rng = torch.Generator(device="cuda").manual_seed(503061)
    if not refinement:
        model.fit_scale(minibatch(train, 384, 4, rng))
    targets = [paired_targets(record) for record in train]
    selected, checkpoints, logs = None, None, []
    average = deepcopy(model).requires_grad_(False) if fine_records else None
    for step in range(1, steps + 1):
        length = HORIZON if refinement else 3 if step <= 180 else 5 if step <= 600 else HORIZON
        batch = minibatch(train, 224 if fine_records else 320, length, rng)
        opt.zero_grad(set_to_none=True)
        loss = model.loss(batch)
        if refinement or step > 350:
            choice = (step - 1) % len(train)
            weight = 2.5 if refinement else .40
            loss = loss + weight * preference_loss(model, train[choice][0], targets[choice], rng)
            if counterfactual:
                loss = loss + 3.0 * response_loss(model, train[choice], targets[choice], rng)
        if fine_records:
            loss = loss + 2.5 * model.fine_loss(minibatch(fine_records, 384, 2, rng))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        opt.step()
        if average is not None:
            with torch.no_grad():
                torch._foreach_lerp_(tuple(average.parameters()), tuple(model.parameters()), .025)
        if step % 150 and step != steps:
            continue
        scores = [validate(model, record) for record in dev]
        quality = transfer_readiness(scores) if counterfactual or fine_records else confidence(scores)
        chosen = model
        if average is not None:
            average_scores = [validate(average, record) for record in dev]
            average_quality = transfer_readiness(average_scores)
            if average_quality > quality:
                quality, scores, chosen = average_quality, average_scores, average
        if selected is None or quality > selected:
            selected, checkpoints = quality, deepcopy(chosen.state_dict())
            torch.save(dict(model=checkpoints, step=step), out / "best_dev.pt")
        logs.append(dict(step=step, loss=float(loss.detach()), dev=scores, average=chosen is average))
        print(step, [(round(row["accuracy"] or 0., 4), round(row["wheel_load_mae"], 4),
                      round(row["wheel_off"]["recall"] or 0., 4)) for row in scores], flush=True)
        save_json(out / "wm_progress.json", dict(phase="fitting", step=step, total_steps=steps, latest=logs[-1]))
    model.load_state_dict(checkpoints)
    return logs


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "data", "reward-audit", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("fit-seed", "dev-seed", "blind-seed"):
        cli.add_argument(f"--{name}", type=int, action="append", required=True)
    cli.add_argument("--steps", type=int, default=2700)
    cli.add_argument("--extra-data", type=Path)
    cli.add_argument("--resume-world", type=Path)
    cli.add_argument("--counterfactual", action="store_true")
    cli.add_argument("--blind-data", type=Path)
    cli.add_argument("--fine-data", type=Path)
    cli.add_argument("--fine-seed", type=int, action="append", default=[])
    args = cli.parse_args()
    seeds = args.fit_seed + args.dev_seed + args.blind_seed
    if len(set(seeds)) != len(seeds) or len(args.dev_seed) != 2 or len(args.blind_seed) != 2:
        cli.error("Use disjoint fit, selection and two independent blind seed groups")
    if set(args.fine_seed) & set(args.dev_seed + args.blind_seed):
        cli.error("Fine supervision must exclude development and blind seeds")
    if args.fine_seed and (args.fine_data is None or args.extra_data is None):
        cli.error("Fine supervision requires motor-tick records and guard-labelled records")
    args.out.mkdir(parents=True, exist_ok=False)
    physics = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["physics"]
    actor_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    reward_hash = hashlib.sha256(Path(__file__).with_name("transfer_reward.py").read_bytes()).hexdigest()
    audit_passed = json.loads(args.reward_audit.read_text())["passed"]
    data = {}
    paths = {}
    guard_fit = args.extra_data is not None
    limits = None
    for seed in (*args.fit_seed, *args.dev_seed):
        file = f"seed_{seed}_branches.pt"
        folder = args.extra_data if guard_fit and (args.extra_data / file).exists() else args.data
        paths[str(seed)] = str(folder)
        record = read_tape(folder / file, physics, actor_hash)
        data[seed] = with_guards(record) if guard_fit else record
        if guard_fit and limits is None and folder == args.extra_data:
            limits = torch.load(folder / file, map_location="cpu", weights_only=True)["limits"]
    tape = data[args.fit_seed[0]][0]
    torch.manual_seed(503061)
    dims = tape["state"].shape[-1], tape["state_context"].shape[-1]
    if args.fine_seed:
        model = TransferMotorTickModel(*dims, limits).cuda()
    else:
        model = (TransferGuardModel(*dims, limits) if guard_fit else TransferContactModel(*dims)).cuda()
    if args.resume_world is not None:
        existing = torch.load(args.resume_world, map_location="cuda", weights_only=True)
        if existing["physics"] != physics or existing["gate"]["actor_sha256"] != actor_hash:
            raise ValueError("WM initializer does not match the original plant and policy")
        missing, unexpected = model.load_state_dict(existing["model"], strict=not guard_fit)
        added = ("guard_delta", "hip_limits", "knee_limits", "knee_rest", "motor_step", "motor_mix")
        if unexpected or any(not key.startswith(added) for key in missing):
            raise ValueError("Incompatible WM initializer")
    opt = torch.optim.AdamW(model.parameters(), lr=2.e-4 if args.resume_world else 3.e-4, weight_decay=1e-4)
    fine_records = [read_tape(args.fine_data / f"seed_{seed}_branches.pt", physics, actor_hash) for seed in args.fine_seed]
    logs = run_fit(model, opt, [data[s] for s in args.fit_seed], [data[s] for s in args.dev_seed], args.steps,
                   args.out, refinement=args.resume_world is not None, counterfactual=args.counterfactual,
                   fine_records=fine_records)
    held = []
    for seed in args.blind_seed:
        folder = args.blind_data or (args.extra_data if guard_fit else args.data)
        paths[str(seed)] = str(folder)
        record = read_tape(folder / f"seed_{seed}_branches.pt", physics, actor_hash)
        report = dict(seed=seed, **validate(model, record))
        report["by_phase"] = {}
        for phase, kinds in (("before_loss", ("pre_loss",)), ("loss_and_air", ("loss", "airborne")),
                             ("recapture", ("pre_recapture", "recapture"))):
            subset = subrecord(record, kinds)
            if subset is not None:
                report["by_phase"][phase] = validate(model, subset)
        held.append(report)
    passed = gate(held)
    report = dict(phase="finished", physics=physics, actor_sha256=actor_hash, reward_sha256=reward_hash,
                  reward_audit_passed=audit_passed, horizon_ms=HORIZON*10, target_agreement=.85,
                  fit_seeds=args.fit_seed, dev_seeds=args.dev_seed, validation=held, steps=logs,
                  passed=passed, policy_training_allowed=bool(audit_passed and passed),
                  data_path=str(args.data), data_paths=paths, limits=limits, counterfactual=args.counterfactual,
                  fine_seeds=args.fine_seed,
                  architecture="two_rate_contact" if args.fine_seed else
                  "contact_and_guard" if guard_fit else "motor_and_contact_state")
    torch.save(dict(physics=physics, model=model.state_dict(), gate=report), args.out / "hero_transfer_wm.pt")
    save_json(args.out / "world_gate.json", report)
    print("WM blind", [(row["seed"], row["accuracy"], row["wheel_load_mae"], row["wheel_off"]) for row in held],
          "passed", passed, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
