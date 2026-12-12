"""Train one full-seated recovery policy with matched Gaussian PPO experiments."""

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import itertools
import json
from pathlib import Path
import time

import torch

from probe_seated_contact_mpc import restore
from search_seated_precatch import SEEDS
from train_board_field import FieldEnv, closed_loop, collect, counts, gpu, new_policy, report
from train_board_field import run_eval, save_checkpoint, setup
from train_pure_rl import log_probability, save_json, update


DT = .010
HORIZON = 1500
WINDOW = 64
LR = 8e-5
DEV = (295913, 295927)
HELD = (295951, 295967)
TRAIN = 295901
ANCHOR = 281211
STICTION = dict(static_scale=[.8, 1.4], extra_nm=[.015, .040], duration_steps=[2, 8],
                latest_arm_step=35, probability_per_wheel=.35)
PLANT = "4fa5a5425b3ae92f54d5681bb6d5dbdb10615695d814def732b4ec02141daa8c"
POLICY = "620bd16dc597d0f86a2af672bfb33381c162be4d2473ce467c55e18ed4c15e34"
LEGS = (0, 1, 3, 4)
STOP_NAMES = ("hip", "knee_or_pressure", "tilt", "speed", "forbidden_contact",
              "observer", "invalid_start", "nonfinite")
METRICS = ("n", "lift", "low100", "low200", "low300", "load1000", "stand3", "stand10")
COUNTERS = ("flags", "duration", "longest", "longest_stance_start", "elapsed", "support_steps",
            "fast_support_steps", "lifted", "was_loaded", "past_belly", "recontact", "failed", "done",
            "reason", "first", "peak", "saturation", "initial_height", "height_record", "previous",
            "previous2", "hip_side", "travel", "episodes", "saturated_channels", "action_frames")


def positive_reward(initial, peak, height, target, angles, wheel, available, grounded, lift_scale):
    height = torch.nan_to_num(height, nan=0., posinf=0., neginf=0.)
    progress = ((height - initial) / .080).clamp(0., 1.)
    record = torch.where(available, torch.maximum(peak, progress), peak)
    lifted = lift_scale * (record - peak)
    vertical = ((height - initial) / (target - initial).clamp_min(.001)).clamp(0., 1.)
    upright = (-angles.square().sum(1) / .261799388**2).exp()
    shared = torch.minimum(wheel.amin(1) / .12, wheel.sum(1) / .55).clamp(0., 1.)
    standing = torch.where(available & grounded, 2. * DT * vertical * upright * shared, 0.)
    return lifted, standing, record


def action_cost(action, last, last2):
    change = (-.1 * DT * (action - last).square().sum(1)).clamp_min(-DT)
    smooth = (-.1 * DT * (action - 2 * last + last2)[:, LEGS].square().sum(1)).clamp_min(-DT)
    return change + smooth


class RecoverEnv(FieldEnv):
    def __init__(self, factory, n, seed, *, penalty=False, lift_scale=1., stress="nominal", kind=None):
        self.penalty = penalty
        self.lift_scale = lift_scale
        self.sampled_commands = None
        super().__init__(factory, n, seed, "C", course=(0, 0, 0, 0, 100), stress=stress, kind=kind,
                         perturb_bridge=stress in ("combined", "final"),
                         wheel_stiction=stress in ("wheel_mixture", "stiction", "final"))

    def reset(self, ids):
        super().reset(ids)
        if not hasattr(self, "initial_height"):
            self.initial_height = self.peak.clone()
            self.height_record = self.peak.clone()
            self.previous = self.zero.clone()
            self.previous2 = self.zero.clone()
            self.hip_side = self.elapsed.clone()
            self.travel = self.peak.clone()
            # Cumulative per-world statistics survive ordinary episode resets.
            self.episodes = torch.zeros(self.n, len(METRICS), dtype=torch.long, device=self.device)
            self.saturated_channels = self.zero.clone()
            self.action_frames = self.elapsed.clone()
        for field in (self.initial_height, self.height_record, self.previous, self.previous2, self.hip_side,
                      self.travel):
            field[ids] = 0.

    def step(self, action, horizon):
        e = self.e
        active = (e.phase > 0) & ~self.done
        starting = active & (self.elapsed == 0)
        # Sample the settled abdomen height before the first active command.
        self.initial_height.copy_(torch.where(starting, e._clearance(), self.initial_height))
        _, ended, timeout = super().step(action, horizon)
        wheel, belly, other = e._contact_values()
        angles = self.angles(e.qpos[:, 3:7])[:, :2]
        valid = active & ~ended
        lifted, standing, peak = positive_reward(self.initial_height, self.height_record, e._clearance(), e.height,
                                                angles, wheel, valid, ~(belly | other), self.lift_scale)
        self.height_record.copy_(peak)
        reward = lifted + standing
        if self.penalty:
            reward += torch.where(valid, action_cost(action, self.previous, self.previous2), 0.)
            self.previous2.copy_(torch.where(active[:, None], self.previous, self.previous2))
            self.previous.copy_(torch.where(active[:, None], action, self.previous))
        side = ((e.qpos[:, [7, 10]] < self.hip_range[0]) | (e.qpos[:, [7, 10]] > self.hip_range[1])).long()
        self.hip_side |= (side[:, 0] + 2 * side[:, 1]) * (ended & ((self.reason & 1) != 0))
        self.travel.copy_(torch.maximum(self.travel, torch.where(active, e.qpos[:, :2].norm(dim=1), 0.)))
        submitted = e.drive / e.cap
        self.saturated_channels += ((submitted.abs() >= .99) & active[:, None]).float()
        self.action_frames += active
        if self.sampled_commands is not None:
            stride = max(1, self.n // 192)
            self.sampled_commands.append((submitted[::stride].clone(), active[::stride].clone()))
        times = (self.longest - 1).clamp_min(0)
        achievements = torch.stack((self.done, self.lifted, times[:, 0] >= 10, times[:, 0] >= 20,
                                    times[:, 0] >= 30, times[:, 1] >= 100, times[:, 2] >= 300,
                                    times[:, 2] >= 1000), 1)
        self.episodes += (ended | timeout)[:, None] & achievements
        return reward, ended, timeout


def summarized(row, indices):
    result = counts(row, indices)
    result.update(low100=sum(row["low_ms"][i] >= 100 for i in indices),
                  low200=sum(row["low_ms"][i] >= 200 for i in indices))
    return result


@torch.no_grad()
def review_seated(factory, model, seed, n=72, *, stress="light", horizon=HORIZON, capture_alignment=False):
    torch.manual_seed(seed)
    env = RecoverEnv(factory, n, seed, stress=stress)
    try:
        policy = closed_loop(model)
        trace = None
        phase = None
        if capture_alignment:
            from right_knee_alignment import AlignmentTrace
            trace = AlignmentTrace(env)
            if capture_alignment == "phase":
                from right_leg_phase import PhaseTrace
                phase = PhaseTrace(env)
        for tick in range(horizon + 160):
            if trace is not None:
                active = trace.before()
            if phase is not None:
                phase.before()
            env.step(policy(env.history.flatten(1), env), horizon)
            if trace is not None:
                trace.after(active)
            if phase is not None:
                phase.after(active)
            if tick % 8 == 7 and bool(env.done.all()):
                break
        row = report(env)
        if row["partial"]:
            raise RuntimeError("Frozen full-seated evaluation ended before all episodes completed")
        summary = summarized(row, list(range(n)))
        poses = [summarized(row, [i for i in range(n) if row["seat"][i] == seat]) for seat in range(3)]
        row["hip_side"] = env.hip_side.cpu().tolist()
        row["travel_mm"] = (1000. * env.travel).cpu().tolist()
        if trace is not None:
            row.update(trace.result())
        if phase is not None:
            row.update(phase.result())
        stops = Counter(code for code in row["stop_bits"] if code)
        causes = {name: sum(count for code, count in stops.items() if code & (1 << i))
                  for i, name in enumerate(STOP_NAMES)}
        return dict(seed=seed, stress=stress, score=summary, poses=poses, stops=causes,
                    max_travel_mm=max(row["travel_mm"]), raw=row)
    finally:
        env.e.close()


def review(factory, model, seeds, roots):
    with torch.random.fork_rng(devices=[0]), torch.no_grad():
        seated = [review_seated(factory, model, seed) for seed in seeds]
        standing = run_eval(factory, closed_loop(model), ANCHOR, [0, 1] * 24, 1200,
                            wheel_stiction=False, done_check_every=8)
        catch = review_catches(factory, model, roots)
    return dict(seated=seated, standing=counts(standing), standing_raw=standing, catch=catch)


@torch.no_grad()
def review_catches(factory, model, roots):
    results = []
    for seed, saved in zip(SEEDS, roots, strict=True):
        n = len(saved[0]["history"])
        env = FieldEnv(factory, n, seed, "C", course=(0, 0, 0, 0, 100), wheel_stiction=False)
        try:
            restore(env, env.ids, saved, env.ids)
            for _ in range(130):
                env.step(closed_loop(model)(env.history.flatten(1), env), 225)
            values = ((env.longest[:, 0] - 1).clamp_min(0) * 10).cpu().tolist()
            results.append(dict(seed=seed, n=n, best200=sum(x >= 200 for x in values),
                                max_ms=max(values), best_ms=values))
        finally:
            env.e.close()
    return results


def rank(reviewed):
    rows = reviewed["seated"]
    total = tuple(sum(row["score"][key] for row in rows) for key in ("stand10", "stand3", "load1000", "low200"))
    coverage = sum(pose["low200"] > 0 for row in rows for pose in row["poses"])
    return (*total, coverage, reviewed["standing"]["stand10"])


def qualifies(reviewed, metric="low200"):
    return reviewed["standing"]["stand10"] >= 44 and all(
        sum(pose[metric] >= 3 for pose in row["poses"]) >= 2 for row in reviewed["seated"])


def robustness_screen(factory, model, seed):
    names = ("nominal", "wheel_gain", "wheel_grip", "wheel_floor", "stiction", "spring", "delay")
    rows = {name: review_seated(factory, model, seed, stress=name) for name in names}
    baseline = rows["nominal"]["raw"]
    losses = {}
    for name, row in rows.items():
        data = row["raw"]
        losses[name] = dict(stand10=sum(a >= 10000 > b for a, b in zip(
            baseline["upright_ms"], data["upright_ms"], strict=True)),
            low200=sum(a >= 200 > b for a, b in zip(baseline["low_ms"], data["low_ms"], strict=True)))
    return dict(rows=rows, losses=losses)


def compact(reviewed):
    rows = [{key: val for key, val in row.items() if key != "raw"} for row in reviewed["seated"]]
    return dict(seated=rows, standing=reviewed["standing"],
                catch=[{key: value for key, value in row.items() if not isinstance(value, list)}
                       for row in reviewed["catch"]])


def initial_model(weight, expanded):
    torch.manual_seed(TRAIN)
    model = new_policy()
    model.load_state_dict({key: value for key, value in weight.items() if not key.startswith("critic.")},
                          strict=False)
    with torch.no_grad():
        if expanded:
            model.log_std.clamp_min_(torch.tensor(.30).log().item())
    return model


@torch.no_grad()
def probe(factory, anchor, model, branch, out):
    seed = 295991
    env = RecoverEnv(factory, 72, seed)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    frames = []
    same = 0.
    try:
        if not torch.allclose(env.e.cap, env.e.tensor([20., 20., 2., 20., 20., 2.])):
            raise RuntimeError("Unexpected board request limits")
        if abs(env.e.ramp_s - .2) > 1e-6 or abs(env.e.step_dt - DT) > 1e-6:
            raise RuntimeError("Unexpected ramp or control period")
        for _ in range(275):
            h = env.history.flatten(1).half().float()
            mu, _ = model.actor(h)
            expected, _ = anchor.actor(h)
            same = max(same, float((mu - expected).abs().max()))
            z = mu + model.std() * torch.randn(mu.shape, generator=generator, device=mu.device)
            enabled = (env.e.phase > 0).clone()
            elapsed = env.elapsed.clone()
            _, ended, _ = env.step(z.tanh(), HORIZON)
            frames.append(torch.cat((elapsed[:, None], enabled[:, None], mu, z, z.tanh(), env.e.drive,
                                     env.e.motor_response.value * env.e.motor_effectiveness,
                                     env.e._clearance()[:, None], ended[:, None], env.reason[:, None]), 1))
        raw = torch.stack(frames).cpu()
        save_checkpoint(out / f"probe_{branch}.pt", dict(samples=raw,
                        fields=("enabled_tick", "enabled", "mean[6]", "latent[6]", "request_normalized[6]",
                                "submitted_nm[6]", "delayed_drive_nm[6]", "clearance_m", "terminated", "stop_bits")))
        ranges = []
        for lo, hi in ((0, 20), (20, 60), (60, 120)):
            x = raw[(raw[:, :, 1] > 0) & (raw[:, :, 0] >= lo) & (raw[:, :, 0] < hi)]
            if len(x):
                ranges.append(dict(ms=[lo * 10, hi * 10], frames=len(x),
                                   submitted=torch.quantile(x[:, 20:26], torch.tensor([.1, .5, .9]), dim=0).tolist(),
                                   delayed=torch.quantile(x[:, 26:32], torch.tensor([.1, .5, .9]), dim=0).tolist()))
            else:
                ranges.append(dict(ms=[lo * 10, hi * 10], frames=0))
        return dict(mean_error=same, windows=ranges, lift=int(env.lifted.sum()), stops=Counter(env.reason.cpu().tolist()))
    finally:
        env.e.close()


def check_rewards(device):
    initial = torch.zeros(4, device=device)
    peak = initial.clone()
    angles = torch.zeros(4, 2, device=device)
    enabled = torch.ones_like(peak, dtype=torch.bool)
    height = torch.tensor([0., .08, .08, .15], device=device)
    wheel = torch.zeros_like(angles)
    wheel[-1] = .5
    supported = wheel.amin(1) > 0
    totals = peak.clone()
    for step in range(100):
        oscillation = height.clone()
        if step % 2:
            oscillation[2] = 0.
        lift, stand, peak = positive_reward(initial, peak, oscillation, .15, angles, wheel, enabled, supported, 1.)
        if not bool(((lift >= 0.) & (stand >= 0.)).all()):
            raise RuntimeError("Positive task reward produced a negative value")
        totals += lift + stand
    expected = totals.new_tensor([0., 1., 1., 3.])
    if not torch.allclose(totals, expected, atol=1e-5):
        raise RuntimeError(f"Unexpected reward sanity checks: {totals.tolist()}")
    return totals.tolist()


def smoke(factory, model):
    env = RecoverEnv(factory, 96, TRAIN)
    replica = deepcopy(model)
    try:
        inactive = collect(env, replica, WINDOW, HORIZON)
        if bool(inactive[7].any()):
            raise RuntimeError("Actor included samples before the board became active")
        batch = collect(env, replica, WINDOW, HORIZON)
        valid = batch[7]
        if not bool(valid.any()):
            raise RuntimeError("No effective action frames after enable")
        with torch.no_grad():
            mu = replica.actor(batch[0][valid].float())[0]
            ratio = (log_probability(batch[3][valid], mu, replica.std()) - batch[8][valid]).exp()
        ratio_error = float((ratio - 1.).abs().max())
        if ratio_error >= 1e-4:
            raise RuntimeError("Initial PPO probability ratio does not reproduce behavior")
        losses = update(replica, torch.optim.Adam(replica.parameters(), lr=LR), batch, 2048, LR,
                        entropy_coef=.01, auxiliary_coef=0.)
        grad = replica.log_std.grad
        if grad is None or not bool(torch.isfinite(grad).all()) or not bool((grad.abs() > 0.).all()):
            raise RuntimeError("Six-channel exploration gradients are inactive or nonfinite")
        return dict(frames=int(valid.sum()), ratio_error=ratio_error, std_gradient=grad.tolist(), losses=losses)
    finally:
        env.e.close()


def sample(env, model, quota, *, steps=WINDOW, horizon=HORIZON, **collection):
    chunks = []
    active_total = 0
    effective = 0
    for _ in range(12):
        data = collect(env, model, steps, horizon, **collection)
        valid = data[7].nonzero(as_tuple=True)[0]
        active_total += len(valid)
        if len(valid):
            take = min(quota - effective, len(valid))
            if take < len(valid):
                valid = valid[torch.randperm(len(valid), device=env.device)[:take]]
            chunks.append(tuple(field[valid] for field in data))
            effective += take
        del data
        if effective == quota:
            return (chunks[0] if len(chunks) == 1 else tuple(map(torch.cat, zip(*chunks)))), active_total
    raise RuntimeError("Insufficient enabled decisions across 12 sequential windows")


def save_resume(path, model, opt, env, number, manifest, spent, *, counters=COUNTERS):
    payload = dict(model=model.state_dict(), optimizer=opt.state_dict(), update=number, manifest=manifest,
                   env=env.capture(env.ids), counters={key: getattr(env, key) for key in counters},
                   rng=env.rng.get_state(), plant_rng=env.e.random.get_state(),
                   cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(), spent=spent)
    if "action_interface" in manifest:
        payload["action_interface"] = manifest["action_interface"]
    save_checkpoint(path, payload)


def train_group(args, factory, weight, roots, phase, expanded, status, baseline, *, parent=None):
    folder = args.out / phase
    folder.mkdir(exist_ok=True)
    model = initial_model(weight, expanded)
    if parent is not None:
        model.load_state_dict(parent["model"])
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    penalty = phase == "C" or (parent is not None and parent["manifest"]["phase"] == "C")
    env = RecoverEnv(factory, args.worlds, TRAIN, penalty=penalty, lift_scale=args.lift_scale)
    quota = args.effective_frames
    config = dict(phase=phase, expanded=expanded, worlds=args.worlds, effective_frames=quota,
                  plant=PLANT, anchor=POLICY, updates=args.updates, lift_scale=args.lift_scale, penalty=penalty)
    try:
        best_path = folder / "best.pt"
        resume = folder / "resume.pt"
        spent = 0.
        if resume.exists():
            saved = torch.load(resume, map_location="cuda", weights_only=True)
            if saved["manifest"] != config:
                raise ValueError("The resume checkpoint has a different experiment configuration")
            model.load_state_dict(saved["model"])
            opt.load_state_dict(saved["optimizer"])
            env.restore(env.ids, saved["env"], env.ids)
            for key, value in saved["counters"].items():
                getattr(env, key).copy_(value)
            env.rng.set_state(saved["rng"].cpu())
            env.e.random.set_state(saved["plant_rng"].cpu())
            torch.set_rng_state(saved["cpu_rng"].cpu())
            torch.cuda.set_rng_state(saved["cuda_rng"].cpu())
            completed = saved["update"]
            spent = saved.get("spent", 0.)
            del saved
        else:
            completed = 0
            first = dict(model=model.state_dict(), update=0, manifest=config, review=baseline)
            save_checkpoint(folder / "start.pt", first)
            save_checkpoint(best_path, first)

        best = rank(torch.load(best_path, map_location="cpu", weights_only=True)["review"])
        began = time.monotonic()
        elapsed = lambda: spent + max(0., time.monotonic() - began)
        long = phase == "long"
        next_review = (int(spent) // 900 + 1) * 900
        last = None
        last_update = completed
        numbers = itertools.count(completed) if long else range(completed, args.updates + 1)
        for number in numbers:
            window = None
            if number > completed and (not long or elapsed() < 3600.):
                started = time.monotonic()
                diagnostic = number in (1, 4, 10, 20, args.updates) or number % 10 == 0
                env.sampled_commands = [] if diagnostic else None
                window, decisions = sample(env, model, quota)
                losses = update(model, opt, window, 16384, LR, entropy_coef=.01, auxiliary_coef=0.)
                total_active = max(1, number * quota)
                enabled_rate = decisions / max(.001, time.monotonic() - started)
                trained = dict(zip(METRICS, env.episodes.sum(0).tolist()))
                saturation = (env.saturated_channels.sum(0) / env.action_frames.sum().clamp_min(1)).tolist()
                eta = (elapsed() / number) * (args.updates - number)
                status(phase=phase, state="training", update=number, target_updates=None if long else args.updates,
                       eta_seconds=max(0., 3600. - elapsed()) if long else eta,
                       enabled_frames=decisions, trained_frames=total_active, enabled_per_sec=enabled_rate,
                       sigma=model.std().tolist(), losses=losses, sampled=trained,
                       saturation=saturation)
                if diagnostic:
                    command, active = (torch.cat(parts) for parts in zip(*env.sampled_commands))
                    if bool(active.any()):
                        status(action_quantiles=torch.quantile(
                            command[active], command.new_tensor([.1, .5, .9]), dim=0).tolist(),
                            quantile_update=number)
                    env.sampled_commands = None
                del window
                save_resume(resume, model, opt, env, number, config, elapsed())
                last_update = number
            if long:
                at_review = number == 0 or elapsed() >= next_review or elapsed() >= 3600.
            else:
                at_review = number in (0, 10, 20, 40, args.updates)
            if not at_review:
                continue
            destination = folder / f"review_{last_update:03}.json"
            if destination.exists():
                reviewed = json.loads(destination.read_bytes())
            else:
                status(phase=phase, state="evaluating", update=last_update,
                       target_updates=None if long else args.updates)
                reviewed = baseline if last_update == 0 else review(factory, model, DEV, roots)
                save_json(destination, reviewed)
            if last_update > 0:
                payload = dict(model=model.state_dict(), update=last_update, manifest=config, review=reviewed)
                save_checkpoint(folder / f"update_{last_update:03}.pt", payload)
                if rank(reviewed) > best:
                    best = rank(reviewed)
                    save_checkpoint(best_path, payload)
            last = compact(reviewed)
            status(frozen=last, frozen_update=last_update,
                   best_update=torch.load(best_path, map_location="cpu", weights_only=True)["update"])
            if long:
                if elapsed() >= 3600.:
                    break
                if number > 0:
                    next_review = (int(elapsed()) // 900 + 1) * 900
        selected = torch.load(best_path, map_location="cpu", weights_only=True)
        save_json(folder / "result.json", dict(best_update=selected["update"], best=compact(selected["review"]),
                                              final=last, rank=rank(selected["review"])))
        return selected
    finally:
        env.e.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("anchor", type=Path)
    parser.add_argument("snapshots", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--worlds", type=int, default=73728)
    parser.add_argument("--updates", type=int, default=40)
    parser.add_argument("--effective-frames", type=int, default=524288)
    parser.add_argument("--lift-scale", type=float, choices=(.5, 1.), default=1.)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.worlds < 96 or args.worlds % 3 or args.updates < 1 or not 64 <= args.effective_frames <= args.worlds * WINDOW:
        parser.error("Use a positive update budget, balanced worlds and a feasible frame quota")
    if hashlib.sha256((args.inputs / "wheel_plant.json").read_bytes()).hexdigest() != PLANT:
        raise ValueError("Unexpected frozen dynamics")
    if hashlib.sha256(args.anchor.read_bytes()).hexdigest() != POLICY:
        raise ValueError("Unexpected #305 checkpoint")
    args.out.mkdir(parents=True, exist_ok=True)
    state = dict(worlds=args.worlds, phase="preflight", state="starting", update=0, completed_groups={})

    def status(**fields):
        state.update(fields, updated_unix=time.time(), gpu=gpu())
        save_json(args.out / "status.json", state)
        print(state["phase"], state["state"], state.get("update"), flush=True)

    status()
    try:
        factory = setup(args.inputs, args.out, wheel_stiction=STICTION)
        weight = torch.load(args.anchor, map_location="cuda", weights_only=True)["model"]
        anchor = new_policy().eval()
        anchor.load_state_dict(weight)
        roots = [torch.load(args.snapshots / f"hold_candidates_{seed}.pt", map_location="cuda",
                            weights_only=True)["captured"] for seed in SEEDS]
        if sum(len(item[0]["history"]) for item in roots) != 86:
            raise RuntimeError("Unexpected legacy capture cohort size")
        sanity = check_rewards("cuda")
        probes = {}
        for label in ("A", "B"):
            model = initial_model(weight, label == "B")
            probes[label] = probe(factory, anchor, model, label, args.out)
            if probes[label]["mean_error"] != 0. or not probes[label]["windows"][0]["frames"]:
                raise RuntimeError("Exploration probe did not reproduce the original deterministic mean")
        check = smoke(factory, model)
        baseline = review(factory, anchor, DEV, roots)
        if baseline["standing"]["stand10"] != 48:
            raise RuntimeError(f"Frozen #305 standing control changed: {baseline['standing']['stand10']}/48")
        save_json(args.out / "preflight.json", dict(reward_sanity=sanity, probes=probes, smoke=check,
                                                   baseline=baseline))
        status(state="preflight_pass", frozen=compact(baseline), frozen_update=0)
        if args.preflight_only:
            return

        models = {}
        for phase in ("A", "B", "C"):
            expanded = phase == "B" or (phase == "C" and rank(models["B"]["review"]) > rank(models["A"]["review"]))
            status(phase=phase, state="training", update=0, frozen=compact(baseline), frozen_update=0,
                   best_update=0, target_updates=args.updates, eta_seconds=None)
            models[phase] = train_group(args, factory, weight, roots, phase, expanded, status, baseline)
            state["completed_groups"][phase] = dict(best_update=models[phase]["update"],
                                                    best=compact(models[phase]["review"]), expanded=expanded)
            status()
        phase = max(models, key=lambda key: rank(models[key]["review"]))
        picked = models[phase]
        model = new_policy().eval()
        model.load_state_dict(picked["model"])
        status(phase="held_out", state="evaluating", selected=phase, best_update=picked["update"])
        held = review(factory, model, HELD, roots)
        verdict = ("independent_300" if qualifies(held, "stand10") else
                   "long_qualified" if qualifies(held) else "needs_diagnosis")
        save_checkpoint(args.out / "selected.pt", picked)
        save_json(args.out / "held_out.json", dict(selected=phase, best_update=picked["update"],
                                                  verdict=verdict, review=held))
        if verdict == "long_qualified":
            status(phase="long", state="training", update=0, target_updates=None, eta_seconds=3600.,
                   frozen=compact(picked["review"]), frozen_update=0)
            picked = train_group(args, factory, weight, roots, "long", picked["manifest"]["expanded"],
                                 status, picked["review"], parent=picked)
            model.load_state_dict(picked["model"])
            status(phase="post_long", state="evaluating", best_update=picked["update"])
            held = review(factory, model, (296011, 296023), roots)
            verdict = "independent_300" if qualifies(held, "stand10") else "long_complete"
            save_checkpoint(args.out / "selected.pt", picked)
            save_json(args.out / "post_long.json", dict(best_update=picked["update"], verdict=verdict, review=held))
        if verdict == "independent_300":
            status(phase="robustness", state="evaluating")
            sensitivity = robustness_screen(factory, model, 296039)
            save_json(args.out / "robustness.json", sensitivity)
            status(phase="independent_300", state="evaluating")
            independent = review_seated(factory, model, 295999, n=300, stress="final")
            save_json(args.out / "independent_300.json", independent)
        elif verdict == "needs_diagnosis":
            comparison = {}
            for group in models:
                result = json.loads((args.out / group / "result.json").read_bytes())
                comparison[group] = dict(best=result["best"], final=result["final"],
                                         initial_exploration=probes["B" if models[group]["manifest"]["expanded"] else "A"])
            save_json(args.out / "diagnosis.json", comparison)
        status(phase=verdict, state="complete", held_out=compact(held))
    except Exception as error:
        status(state="failed", error=str(error))
        raise


if __name__ == "__main__":
    main()

