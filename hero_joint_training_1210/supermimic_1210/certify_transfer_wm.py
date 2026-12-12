"""Fit Hero transition dynamics and certify the actual transfer-reward ranking."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from hero_grounded_wm import model_state
from probe_hero_grounded_handoff import configure
from supermimic_dynamics import Dynamics
from train_hero_fold_1207 import digest, ref_data, setup
from train_hero_grounded_cycle import GroundedRise, load_grounded_policy
from train_pure_rl import save_json
from transfer_reward import TransferReward


FIT_SEEDS = (502203, 502211)
DEV_SEEDS = (502217, 502219)
CERT_SEEDS = (502221, 502223)
HORIZON = 8
OPTIONS = 17


def select_events(archive, limit=6):
    picks = []
    for seat in (1, 2, 3):
        distinct = {}
        for i, event in enumerate(archive["sources"]):
            if event["seat"] == seat:
                distinct[event["case"]] = i
        rows = list(distinct.values())
        if len(rows) > limit:
            rows = [rows[i] for i in torch.linspace(0, len(rows)-1, limit).round().long().tolist()]
        picks.extend(rows)
    if not picks:
        raise ValueError("No independent load-transfer starts")
    return picks


def pulses(event, device):
    weak = event["weak_side"] * 3
    eye = torch.eye(6, device=device)
    hip, knee, wheel = eye[weak:weak+3]
    other_knee = eye[4-weak]
    same_wheels = eye[2] + eye[5]
    offsets = torch.stack((.16*hip, .19*knee, .22*wheel, .18*other_knee, .14*same_wheels,
                           .14*hip+.16*knee, .14*hip-.16*knee, .16*knee+.19*wheel))
    return torch.cat((offsets[:1]*0., offsets, -offsets))


@torch.no_grad()
def real_branches(factory, ref, config, actor, archive, seed, *, chosen=None,
                  state_fn=model_state, context_fn=None, pulse_fn=pulses, steps=24, trace_guards=False,
                  trace_motor_ticks=False, schedule_fn=None):
    chosen = select_events(archive) if chosen is None else chosen
    events = [archive["sources"][i] for i in chosen]
    count = len(events)
    env = GroundedRise(factory, count*OPTIONS, seed, ref)
    try:
        configure(env, config)
        env.e.gyro_noise = 0.
        pick = env.ids.new_tensor(chosen).repeat(OPTIONS)
        env.restore(env.ids, archive["start"], pick)
        for field, values in archive["progress"].items():
            getattr(env, field).copy_(values[pick])
        env.seat[:] = env.ids.new_tensor([event["seat"]-1 for event in events]).repeat(OPTIONS)
        env.init_geometry()
        if schedule_fn is None:
            action_delta = torch.stack([pulse_fn(event, env.device) for event in events], dim=1).flatten(0, 1)
        else:
            scheduled = torch.stack([schedule_fn(event, env.device, steps) for event in events], dim=2).flatten(1, 2)
        context = env.e.cap.expand(env.n, -1) if context_fn is None else context_fn(env)
        stop = env.elapsed.clone() + 80
        tape = []
        motor_states, motor_drives = [], []

        def observe_motor_tick(substep):
            if (substep + 1) % 4 == 0:
                env.e.contacts.update()
                motor_states.append(state_fn(env).half())
                motor_drives.append(env.e.wheel_plant.hero_port().driver.value.half())

        if trace_motor_ticks:
            env.e.observe_contact_step = observe_motor_tick
        for step in range(steps):
            h = env.history.flatten(1).clone()
            base = actor.actor(h)[0].tanh()
            if schedule_fn is None:
                strength = max(0., min(step+1, 8-step, 2)) * .5
                command = (base + strength * action_delta).clamp(-1., 1.)
            else:
                command = (base + scheduled[step]).clamp(-1., 1.)
            state = state_fn(env)
            live = (env.e.phase > 0) & ~env.done
            _, ended, _ = env.step(command, stop)
            tape.append(dict(state=state.half(), next_state=state_fn(env).half(), history=h.half(),
                             next_frame=env.history[:, -1].half(), action=command.half(),
                             state_context=context.half(), submitted=env.e.drive.half(),
                             executed=env.e.motor_response.value.half(), live=live, ended=ended.clone()))
            if trace_guards:
                tape[-1]["guard"] = torch.where(ended, env.reason, 0).to(torch.uint8)
            if trace_motor_ticks:
                if len(motor_states) != 5:
                    raise RuntimeError("Expected five 2 ms states per 10 ms policy decision")
                tape[-1]["motor_tick_state"] = torch.stack(motor_states, dim=1)
                tape[-1]["motor_tick_drive"] = torch.stack(motor_drives, dim=1)
                motor_states.clear()
                motor_drives.clear()
        data = {key: torch.stack([item[key] for item in tape]) for key in tape[0]}
        return data, count, events
    finally:
        env.e.close()


def minibatch(records, size, length, rng):
    samples = []
    for record in records:
        tape, _, _ = record
        eligible = tape["live"][:-length+1].nonzero()
        if not len(eligible):
            continue
        select = torch.randint(len(eligible), (max(1, size//len(records)),), generator=rng,
                               device=eligible.device)
        ticks, lanes = eligible[select].T
        steps = ticks[:, None] + torch.arange(length, device=ticks.device)
        samples.append({key: value[steps, lanes[:, None]] for key,value in tape.items()})
    if not samples:
        raise ValueError("No live WM transitions in training split")
    return {key: torch.cat([sample[key] for sample in samples]).float()
            if samples[0][key].is_floating_point() else torch.cat([sample[key] for sample in samples])
            for key in samples[0]}


def contacts(state):
    load, gap = state[..., :2], state[..., 4:6]
    wheel_off = ((gap > .08) & (load < .06)).any(-1)
    low = (load.amin(-1) < .12) & (load.sum(-1) < .72)
    return wheel_off, low


def event_quality(actual, predicted):
    positives = int(actual.sum())
    predicted_count = int(predicted.sum())
    hits = int((actual & predicted).sum())
    return dict(events=positives, recall=hits/positives if positives else None,
                precision=hits/predicted_count if predicted_count else None)


class ContactDynamics(Dynamics):
    """Keep the shared WM architecture and supervise the weak-wheel transition directly."""

    @staticmethod
    def wheel_loss(prediction, truth, valid):
        load = prediction[:, :2]
        gap = prediction[:, 4:6]
        actual_load = truth[:, :2]
        actual_gap = truth[:, 4:6]
        off = ((actual_gap > .08) & (actual_load < .06)).float()
        off_logit = torch.minimum((.06 - load) / .035, (gap - .08) / .03)
        event = F.binary_cross_entropy_with_logits(off_logit, off, reduction="none",
                                                   pos_weight=off.new_tensor(2.))
        loads = F.smooth_l1_loss(load, actual_load, beta=.055, reduction="none")
        gaps = F.smooth_l1_loss(gap, actual_gap, beta=.035, reduction="none")
        return ((12. * loads + 5. * gaps + .25 * event).mean(1) * valid).sum() / valid.sum().clamp_min(1.)

    def loss(self, batch):
        base = super().loss(batch)
        states = batch["state"]
        frames = batch["history"][:, :, -32:]
        actions = batch["action"]
        contexts = batch["state_context"]
        truth = batch["next_state"]
        valid = batch["ended"].cumsum(1) == 0
        single, *_ = self(states.flatten(0, 1), frames.flatten(0, 1), actions.flatten(0, 1),
                         contexts.flatten(0, 1))
        one_step = self.wheel_loss(single, truth.flatten(0, 1), valid.flatten())
        state, frame = states[:, 0], frames[:, 0]
        rollout = []
        for tick in range(states.shape[1]):
            state, frame, *_ = self(state, frame, actions[:, tick], contexts[:, tick])
            rollout.append(state)
        multi_step = self.wheel_loss(torch.stack(rollout, 1).flatten(0, 1), truth.flatten(0, 1), valid.flatten())
        return base + .5 * one_step + multi_step


@torch.no_grad()
def validate(model, record):
    tape, count, events = record
    profile = TransferReward()
    state = tape["state"][0].float()
    frame = tape["history"][0, :, -32:].float()
    actual_memory = profile.initial_memory(state)
    predicted_memory = actual_memory.clone()
    actual = state.new_zeros(len(state))
    forecast = actual.clone()
    alive = torch.ones_like(actual, dtype=torch.bool)
    predicted_alive = alive.clone()
    air = torch.zeros_like(alive)
    air_pred = air.clone()
    unloaded = air.clone()
    unloaded_pred = air.clone()
    load_error, gap_error = [], []
    for i in range(HORIZON):
        state, frame, _, stopped, _ = model(state, frame, tape["action"][i].float(),
                                            tape["state_context"][i].float())
        truth = tape["next_state"][i].float()
        truth_parts, actual_memory = profile.whole_step(truth, actual_memory)
        pred_parts, predicted_memory = profile.whole_step(state, predicted_memory)
        done = tape["ended"][i]
        pred_done = stopped.sigmoid() >= .5
        actual += .9975**i * alive * torch.where(done, -.04, truth_parts.sum(1))
        forecast += .9975**i * predicted_alive * torch.where(pred_done, -.04, pred_parts.sum(1))
        a, w = contacts(truth)
        p, q = contacts(state)
        air |= a & alive
        air_pred |= p & predicted_alive
        unloaded |= w & alive
        unloaded_pred |= q & predicted_alive
        alive &= ~done
        predicted_alive &= ~pred_done
        load_error.append((truth[:, :2]-state[:, :2]).abs().mean())
        gap_error.append((truth[:, 4:6]-state[:, 4:6]).abs().mean()*100.)
    actual = actual.reshape(OPTIONS, count)
    forecast = forecast.reshape_as(actual)
    left, right = torch.triu_indices(OPTIONS, OPTIONS, 1, device=actual.device)
    before = actual[left] - actual[right]
    after = forecast[left] - forecast[right]
    decisive = before.abs() > .006
    consistent = (before.sign() == after.sign()) & decisive
    cases = []
    for i, event in enumerate(events):
        pairs = int(decisive[:, i].sum())
        correct = int(consistent[:, i].sum())
        cases.append(dict(case=event["case"], seat=event["seat"], pairs=pairs, correct=correct))
    comparisons, agreement = int(decisive.sum()), int(consistent.sum())
    return dict(comparisons=comparisons, accuracy=agreement/comparisons if comparisons else None,
                usable_cases=sum(row["pairs"] > 0 for row in cases), cases=cases,
                wheel_load_mae=float(torch.stack(load_error).mean()),
                wheel_gap_mae_mm=float(torch.stack(gap_error).mean()),
                wheel_off=event_quality(air, air_pred), unload=event_quality(unloaded, unloaded_pred))


def gate(rows):
    def credible(row):
        event = row["wheel_off"]
        return (row["comparisons"] >= 12 and row["usable_cases"] >= 2
                and row["accuracy"] >= .85 and row["wheel_load_mae"] <= .12 and row["wheel_gap_mae_mm"] <= 6.
                and event["events"] >= 3 and (event["recall"] or 0.) >= .80
                and (event["precision"] or 0.) >= .80)
    return len(rows) == 2 and all(credible(row) for row in rows)


@torch.no_grad()
def paired_targets(record):
    tape, count, _ = record
    profile = TransferReward()
    initial = tape["state"][0].float()
    memory = profile.initial_memory(initial)
    score = initial.new_zeros(len(initial))
    alive = torch.ones_like(score, dtype=torch.bool)
    for i in range(HORIZON):
        terms, memory = profile.whole_step(tape["next_state"][i].float(), memory)
        done = tape["ended"][i]
        score += .9975**i * alive * torch.where(done, -.04, terms.sum(1))
        alive &= ~done
    truth = score.reshape(OPTIONS, count)
    first, second = torch.triu_indices(OPTIONS, OPTIONS, 1, device=truth.device)
    delta = truth[first]-truth[second]
    pair, case = (delta.abs() > .006).nonzero(as_tuple=True)
    return first[pair]*count+case, second[pair]*count+case, delta[pair, case]


def preference_loss(model, tape, pairs, rng):
    first, second, delta = pairs
    if not len(delta):
        return next(model.parameters()).new_zeros(())
    picks = torch.randint(len(delta), (96,), device=delta.device, generator=rng)
    lanes = torch.cat((first[picks], second[picks]))
    state = tape["state"][0, lanes].float()
    frame = tape["history"][0, lanes, -32:].float()
    reward = TransferReward()
    memory = reward.initial_memory(state)
    total = state.new_zeros(len(state))
    alive = torch.ones_like(total)
    for tick in range(HORIZON):
        state, frame, _, failure, _ = model(state, frame, tape["action"][tick, lanes].float(),
                                            tape["state_context"][tick, lanes].float())
        terms, memory = reward.whole_step(state, memory)
        survived = 1. - failure.sigmoid()
        total = total + .9975**tick * alive * (terms.sum(1)*survived - .04*(1.-survived))
        alive = alive * survived
    a, b = total.chunk(2)
    return torch.nn.functional.smooth_l1_loss((a-b) / .04, delta[picks] / .04)


def fit(model, fit_records, dev_records, steps, rank_weight):
    device = next(model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(502228)
    model.fit_scale(minibatch(fit_records, 192, 4, rng))
    contact_calibrated = isinstance(model, ContactDynamics)
    opt = torch.optim.Adam(model.parameters(), lr=2.5e-4 if contact_calibrated else 4.e-4)
    paired = [paired_targets(record) for record in fit_records] if rank_weight else []
    best, weights, logs = None, None, []
    for i in range(1, steps+1):
        tape = minibatch(fit_records, 192, 4 if i <= 150 else 8, rng)
        opt.zero_grad(set_to_none=True)
        loss = model.loss(tape)
        if paired:
            choice = (i-1) % len(fit_records)
            loss = loss + rank_weight * preference_loss(model, fit_records[choice][0], paired[choice], rng)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        opt.step()
        if i % 100 and i != steps:
            continue
        scores = [validate(model, record) for record in dev_records]
        if contact_calibrated:
            adequacy = min(min((row["accuracy"] or 0.)/.85, .12/max(row["wheel_load_mae"], .001),
                               (row["wheel_off"]["recall"] or 0.)/.80,
                               (row["wheel_off"]["precision"] or 0.)/.80) for row in scores)
        else:
            adequacy = min(row["accuracy"] or 0. for row in scores)
        quality = (gate(scores), adequacy, -sum(row["wheel_load_mae"] for row in scores))
        if best is None or quality > best:
            best, weights = quality, deepcopy(model.state_dict())
        logs.append(dict(step=i, loss=float(loss.detach()), dev=scores))
        print(i, [(round(r["accuracy"], 4) if r["accuracy"] is not None else None,
                   r["comparisons"], round(r["wheel_load_mae"], 4),
                   round(r["wheel_off"]["recall"] or 0., 4)) for r in scores], flush=True)
    model.load_state_dict(weights)
    return logs


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "checkpoint", "snapshots", "reward-audit", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--steps", type=int, default=600)
    cli.add_argument("--reuse-branches", type=Path)
    cli.add_argument("--init-model", type=Path)
    cli.add_argument("--rank-weight", type=float, default=0.)
    cli.add_argument("--calibrate-contact", action="store_true")
    cli.add_argument("--fit-seed", type=int, action="append")
    cli.add_argument("--dev-seed", type=int, action="append")
    cli.add_argument("--cert-seed", type=int, action="append")
    args = cli.parse_args()
    if args.steps < 1:
        cli.error("--steps must be positive")
    fit_seeds = tuple(args.fit_seed or FIT_SEEDS)
    dev_seeds = tuple(args.dev_seed or DEV_SEEDS)
    cert_seeds = tuple(args.cert_seed or CERT_SEEDS)
    seeds = fit_seeds + dev_seeds + cert_seeds
    if len(set(seeds)) != len(seeds) or len(dev_seeds) != 2 or len(cert_seeds) != 2:
        cli.error("Use disjoint training seeds and two dev and certification seeds per split")
    audit_passed = json.loads(args.reward_audit.read_text())["passed"]
    plant = args.root / "motor_envelope_1208" / "candidate_frozen"
    config = torch.load(args.checkpoint, map_location="cuda", weights_only=True)
    if config["physics"] != digest(plant / "wheel_plant.json"):
        raise ValueError("The checkpoint uses different physics")
    args.out.mkdir(parents=True, exist_ok=False)
    factory = setup(plant, args.out)
    ref = ref_data(args.root / "calibration", "held")
    actor = load_grounded_policy(config).eval()
    records = {}
    torch.manual_seed(502228)
    for seed in seeds:
        source = args.reuse_branches / f"seed_{seed}_branches.pt" if args.reuse_branches else None
        if source is not None and source.exists():
            item = torch.load(source, map_location="cuda", weights_only=True)
            records[seed] = item["tape"], item["count"], item["events"]
        else:
            archive = torch.load(args.snapshots / f"seed_{seed}" / "paired_samples.pt",
                                 map_location="cuda", weights_only=True)
            if archive["physics"] != config["physics"]:
                raise ValueError("Snapshot physics differs")
            records[seed] = real_branches(factory, ref, config, actor, archive, seed)
        tape, count, events = records[seed]
        torch.save(dict(tape={key: value.cpu() for key, value in tape.items()}, count=count, events=events),
                   args.out / f"seed_{seed}_branches.pt")
        print("Warp seed", seed, "independent snapshots", count, flush=True)
    tape = records[fit_seeds[0]][0]
    dynamics = ContactDynamics if args.calibrate_contact else Dynamics
    model = dynamics(tape["state"].shape[-1], tape["state_context"].shape[-1]).cuda()
    if args.init_model is not None:
        initial = torch.load(args.init_model, map_location="cuda", weights_only=True)
        if initial["physics"] != config["physics"]:
            raise ValueError("WM initializer uses different physics")
        model.load_state_dict(initial["model"])
    journal = fit(model, [records[seed] for seed in fit_seeds], [records[seed] for seed in dev_seeds],
                  args.steps, args.rank_weight)
    held = [dict(seed=seed, **validate(model, records[seed])) for seed in cert_seeds]
    report = dict(phase="finished", physics=config["physics"],
                  actor_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                  reward_sha256=hashlib.sha256(Path(__file__).with_name("transfer_reward.py").read_bytes()).hexdigest(),
                  reward_audit_passed=audit_passed, target_agreement=.85, horizon_ms=HORIZON*10,
                  fit_seeds=fit_seeds, dev_seeds=dev_seeds, validation=held, steps=journal,
                  rank_weight=args.rank_weight, contact_calibrated=args.calibrate_contact,
                  passed=gate(held), policy_training_allowed=bool(audit_passed and gate(held)))
    save_json(args.out / "world_gate.json", report)
    torch.save(dict(physics=config["physics"], model=model.state_dict(), gate=report),
               args.out / "hero_transfer_wm.pt")
    print("WM certificate", [(row["seed"], row["accuracy"], row["comparisons"], row["wheel_off"])
                            for row in held], "passed", report["passed"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
