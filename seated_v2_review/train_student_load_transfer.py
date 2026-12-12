"""Train a single six-request actor from complete seats using paired corrective supervision."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from train_board_field import closed_loop, counts, gpu, run_eval, save_checkpoint, setup
from train_pure_rl import save_json, update
from train_recover_ppo import ANCHOR, COUNTERS, HORIZON, PLANT, POLICY, RecoverEnv
from train_recover_ppo import initial_model, qualifies, review_seated, sample

DEV = (310211, 310223)
HELD = (310411, 310423)
LR = 3e-5
TRAIN = 310301
COUNTERS = COUNTERS + ("first_belly_load", "best_transfer", "milestones", "attempts", "limits")
MILESTONES = ((0, 11, .20), (0, 21, .35), (0, 31, .50), (1, 101, 1.),
              (2, 301, 2.), (2, 1001, 4.))


class TransferEnv(RecoverEnv):
    def __init__(self, factory, n, seed, short_fraction):
        self.short_fraction = short_fraction
        super().__init__(factory, n, seed, stress="nominal")

    def reset(self, ids):
        super().reset(ids)
        if not hasattr(self, "limits"):
            self.first_belly_load = self.peak.clone()
            self.best_transfer = self.peak.clone()
            self.milestones = torch.zeros((self.n, len(MILESTONES)), dtype=torch.bool, device=self.device)
            self.attempts = torch.zeros_like(self.ids)
            self.limits = torch.empty_like(self.ids)
        short = (ids // 3) % 4 < int(4 * self.short_fraction)
        short_limits = torch.randint(120, 161, (len(ids),), device=self.device, generator=self.rng)
        self.limits[ids] = torch.where(short, short_limits, HORIZON)
        # Stagger actual pre-enable settling. Keep the original minimum wait and action clock.
        self.e.pre_enable_wait[ids] += torch.randint(0, 41, (len(ids),), device=self.device, generator=self.rng)
        self.first_belly_load[ids] = 0.
        self.best_transfer[ids] = 0.
        self.milestones[ids] = False

    def abdomen_load(self):
        e = self.e
        return e.contacts.data.net_forces_w[:, e.belly_contact, 2].reshape(self.n, -1).clamp_min(0.).sum(1) / e.weight

    def step(self, action, horizon):
        active = (self.e.phase > 0) & ~self.done
        start = active & (self.elapsed == 0)
        self.attempts += start
        self.first_belly_load.copy_(torch.where(start, self.abdomen_load(), self.first_belly_load))
        _, ended, truncated = super().step(action, self.limits.clamp_max(horizon))
        wheels, _, forbidden = self.e._contact_values()
        load = torch.minimum(wheels.amin(1) / .12, wheels.sum(1) / .55).clamp(0., 1.)
        unloaded = ((self.first_belly_load - self.abdomen_load())
                    / self.first_belly_load.clamp_min(.1)).clamp(0., 1.)
        valid = active & ~ended & ~forbidden
        record = torch.maximum(self.best_transfer, load * unloaded * valid)
        reward = .5 * (record - self.best_transfer)
        self.best_transfer.copy_(record)
        reward += ((.010 * (self.duration[:, 0] > 0)) + (.015 * (self.duration[:, 1] > 0))
                   + (.020 * (self.duration[:, 2] > 0)))
        for index, (signal, samples, bonus) in enumerate(MILESTONES):
            met = self.duration[:, signal] >= samples
            reward += bonus * (met & ~self.milestones[:, index])
            self.milestones[:, index] |= met
        return reward, ended, truncated


@torch.no_grad()
def anchor_labels(factory, model):
    kinds = torch.arange(48, device="cuda") % 2
    env = RecoverEnv(factory, 48, TRAIN + 1, stress="light", kind=kinds)
    seen, requests = [], []
    try:
        for tick in range(500):
            history = env.history.flatten(1).half().float()
            action = closed_loop(model)(history, env)
            active = (env.e.phase > 0) & ~env.done
            if tick % 4 == 0:
                seen.append(history[active].clone())
                requests.append(action[active].clone())
            env.step(action, HORIZON)
        return torch.cat(seen), torch.cat(requests)
    finally:
        env.e.close()


def teaching_loss(examples, anchors):
    def loss(net):
        x, y = examples
        h, target = anchors
        chosen = torch.randint(len(h), (512,), device=h.device)
        predicted = net.actor(x)[0].tanh()
        retained = net.actor(h[chosen])[0].tanh()
        return .10 * F.smooth_l1_loss(predicted, y, beta=.1) + .20 * F.mse_loss(retained, target[chosen])
    return loss


def paired(before, after):
    result = {}
    for key, field, threshold in (("lift", "lift", 1), ("low100", "low_ms", 100), ("low200", "low_ms", 200),
                                  ("load1000", "support_ms", 1000), ("stand10", "upright_ms", 10000)):
        left = before[field]
        right = after[field]
        result[key] = dict(new=sum(b >= threshold > a for a, b in zip(left, right, strict=True)),
                           retained=sum(a >= threshold and b >= threshold for a, b in zip(left, right, strict=True)),
                           lost=sum(a >= threshold > b for a, b in zip(left, right, strict=True)))
    return result


def review(factory, model, seeds, *, full, original=None, capture_alignment=False):
    seated = [review_seated(factory, model, seed, horizon=HORIZON if full else 160,
                            capture_alignment=capture_alignment) for seed in seeds]
    if not full:
        return dict(seated=seated)
    stand = run_eval(factory, closed_loop(model), ANCHOR, [0, 1] * 24, 1200,
                     wheel_stiction=False)
    result = dict(seated=seated, standing=counts(stand), standing_raw=stand)
    if original is not None:
        for row, base in zip(seated, original["seated"], strict=True):
            row["paired"] = paired(base["raw"], row["raw"])
        result["standing_paired"] = paired(original["standing_raw"], stand)["stand10"]
    return result


def ranking(evaluation):
    rows = evaluation["seated"]
    return tuple(sum(row["score"][key] for row in rows) for key in
                 ("stand10", "stand3", "load1000", "low200", "low100", "lift"))


def run_stage(args, factory, anchor, samples, status, phase, net, original, *, initial_review=None):
    long = phase == "long"
    duration = args.long_seconds if long else args.short_seconds
    out = args.out / phase
    out.mkdir(exist_ok=True)
    env = TransferEnv(factory, args.worlds, TRAIN + long, .25 if long else .75)
    aux = teaching_loss(samples, anchor_labels(factory, anchor))
    optimizer = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad), lr=LR, fused=True)
    net_seconds = 0.
    number = 0
    stage_best = None
    stale = 0
    next_full = 900 if long else duration / 2
    resumes = out / "resume.pt"
    if resumes.exists():
        checkpoint = torch.load(resumes, weights_only=True, map_location="cuda")
        if checkpoint["worlds"] != args.worlds or checkpoint["phase"] != phase:
            raise ValueError("Resume experiment does not match")
        net.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        env.restore(env.ids, checkpoint["env"], env.ids)
        for name, values in checkpoint["counters"].items():
            getattr(env, name).copy_(values)
        env.rng.set_state(checkpoint["rng"].cpu())
        env.e.random.set_state(checkpoint["plant_rng"].cpu())
        torch.set_rng_state(checkpoint["cpu_rng"].cpu())
        torch.cuda.set_rng_state(checkpoint["cuda_rng"].cpu())
        net_seconds, number = checkpoint["net_seconds"], checkpoint["update"]
        next_full, stale = checkpoint["next_full"], checkpoint["stale"]
        del checkpoint
        if (out / "best.pt").exists():
            stage_best = torch.load(out / "best.pt", weights_only=True, map_location="cpu")["review"]

    def publish_review(full, initial=False):
        nonlocal stage_best, stale, next_full
        status(state="evaluating", phase=phase, update=number, net_seconds=net_seconds,
               remaining_net_seconds=max(0., duration - net_seconds))
        if initial and not long:
            current = initial_review if initial_review is not None else original
        else:
            current = review(factory, net, DEV, full=full, original=original)
        save_json(out / f"review_{number:04d}.json", current)
        if full and current["standing"]["stand10"] >= 44:
            better = stage_best is None or ranking(current) > ranking(stage_best)
            if better:
                stage_best = current
                save_checkpoint(out / "best.pt", dict(model=net.state_dict(), review=current, update=number))
            if long:
                stale = 0 if better else stale + 1
        elif long and full:
            stale += 1
        if full and net_seconds >= next_full:
            next_full += 900 if long else duration / 2
        info = dict(frozen_update=number, seated=[row["score"] for row in current["seated"]])
        if full:
            info["standing10"] = current["standing"]["stand10"]
        status(**info)

    try:
        if number == 0:
            publish_review(True, initial=True)
        while net_seconds < duration and (not long or stale < 2):
            began = time.monotonic()
            batch, collected = sample(env, net, min(524288, args.worlds * 32))
            losses = update(net, optimizer, batch, 16384, LR, entropy_coef=.01,
                            auxiliary_coef=0., supervision=aux)
            del batch
            number += 1
            net_seconds += time.monotonic() - began
            status(state="training", phase=phase, update=number, net_seconds=net_seconds,
                   remaining_net_seconds=max(0., duration - net_seconds), losses=losses,
                   starts_by_seat=[int(env.attempts[i::3].sum()) for i in range(3)],
                   sigma=net.std().detach().tolist(), enabled_frames=collected,
                   saturation=(env.saturated_channels.sum(0) / env.action_frames.sum().clamp_min(1)).tolist(),
                   training_outcomes=env.episodes.sum(0).tolist())
            full = net_seconds >= min(next_full, duration)
            if full or number % 4 == 0:
                publish_review(full)
                save_checkpoint(resumes, dict(model=net.state_dict(), optimizer=optimizer.state_dict(),
                    update=number, phase=phase, worlds=args.worlds, env=env.capture(env.ids),
                    counters={name: getattr(env, name) for name in COUNTERS}, net_seconds=net_seconds,
                    rng=env.rng.get_state(), plant_rng=env.e.random.get_state(),
                    cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                    next_full=next_full, stale=stale))
        if net_seconds >= duration:
            save_checkpoint(out / "last.pt", dict(model=net.state_dict(), update=number))
        if (out / "best.pt").exists():
            net.load_state_dict(torch.load(out / "best.pt", map_location="cuda", weights_only=True)["model"])
        return stage_best
    finally:
        env.e.close()


def run(args):
    args.out.mkdir(exist_ok=True)
    if hashlib.sha256((args.inputs / "wheel_plant.json").read_bytes()).hexdigest() != PLANT:
        raise ValueError("Unexpected frozen plant")
    if hashlib.sha256(args.anchor.read_bytes()).hexdigest() != POLICY:
        raise ValueError("Unexpected #305 checkpoint")
    state = dict(worlds=args.worlds, started_unix=time.time())

    def status(**changes):
        state.update(changes)
        now = time.time()
        state["updated_unix"] = now
        state["gpu"] = gpu()
        if state.get("state") == "training":
            state["projected_net_end_unix"] = now + state["remaining_net_seconds"]
        save_json(args.out / "status.json", state)

    try:
        diagnose = json.loads((args.diagnostic / "diagnosis.json").read_bytes())
        if diagnose["state"] != "complete":
            raise RuntimeError("Diagnostic job has not completed")
        status(state="diagnostic_complete", corrections_by_seat=diagnose["improved_by_seat"])
        if not diagnose["gate"]:
            status(state="diagnostic_gate_failed", finished_unix=time.time())
            return
        status(state="baseline_evaluation", phase="short", update=0)
        factory = setup(args.inputs, args.out)
        weight = torch.load(args.anchor, weights_only=True, map_location="cuda")["model"]
        anchor = initial_model(weight, False).eval()
        net = initial_model(weight, False)
        net.encoder.requires_grad_(False)
        net.speed_head.requires_grad_(False)
        labels = torch.load(args.diagnostic / "labels.pt", weights_only=True, map_location="cuda")
        x, y = labels["x"].float(), labels["y"].float()
        if x.shape != (len(y), 160) or y.shape != (len(x), 6) or not len(y):
            raise ValueError("Invalid student-state demonstrations")
        if not bool(torch.isfinite(x).all() & torch.isfinite(y).all() & (y.abs() <= 1.).all()):
            raise ValueError("Invalid six-request labels")
        original = review(factory, anchor, DEV, full=True)
        save_json(args.out / "baseline.json", original)
        if original["standing"]["stand10"] < 44:
            raise RuntimeError("#305 standing baseline failed its frozen gate")
        learned = run_stage(args, factory, anchor, (x, y), status, "short", net, original)
        status(short_finished_unix=time.time())
        if learned is None or not qualifies(learned):
            status(state="short_complete", reason="development_gate", finished_unix=time.time())
            return
        status(state="held_out", phase="short")
        baseline_held = review(factory, anchor, HELD, full=True)
        held = review(factory, net, HELD, full=True, original=baseline_held)
        save_json(args.out / "held_out.json", held)
        if not qualifies(held):
            status(state="short_complete", reason="held_out_gate", finished_unix=time.time())
            return
        status(state="long_starting", phase="long", remaining_net_seconds=args.long_seconds)
        run_stage(args, factory, anchor, (x, y), status, "long", net, original)
        status(state="long_complete", finished_unix=time.time())
    except Exception as exc:
        status(state="failed", error=str(exc), finished_unix=time.time())
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "anchor", "diagnostic", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--worlds", type=int, default=73728)
    parser.add_argument("--short-seconds", type=int, default=1800)
    parser.add_argument("--long-seconds", type=int, default=3600)
    args = parser.parse_args()
    if args.worlds < 12 or args.worlds % 12 or min(args.short_seconds, args.long_seconds) < 1:
        parser.error("Use a positive budget and a multiple of 12 worlds")
    torch.set_float32_matmul_precision("high")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)


if __name__ == "__main__":
    main()
