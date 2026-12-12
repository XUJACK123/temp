"""Train the seated recovery locally using verified trajectories and an audited reward."""
import argparse
from dataclasses import asdict, replace
import gc
import json
from pathlib import Path
import subprocess
import time

import torch

from fudan_recover_explore import collect, update
import train_fudan_tail_first_v11 as tail
import verify_fudan_wrench_replay as seated
import verify_fudan_stitched_lift as lifted
from search_fudan_loaded_lift import starts as supported_starts
from search_fudan_seated_transfer import spawn


REVIEWS = (2, 30, 60, 90)
HOLDOUT = (657471, 657479)
AUDIT_SEEDS = (657451, 657457)
CONFIG = replace(tail.CONFIG["sustain_real_transfer"], tail=.03, transfer=.18, front=.20, weak=.025,
                 geometry=.02, recovery=.025, sustained_transfer_budget=0., lr=.00007,
                 short_min=620, short_max=840, std_floor=1.10)
EXTRA_TERMS = ("sustained_unload", "front_recovery_after_transfer", "loaded_height", "loaded_upright_time")


class LoadedTransferEnv(tail.TailEnv):
    def __init__(self, factory, n, seed, config, training):
        self.curriculum = None
        super().__init__(factory, n, seed, CONFIG, training)
        self.record = self.peak.new_zeros((n, 3))
        self.unload_ticks = self.elapsed.new_zeros(n)
        self.extra_total = self.peak.new_zeros((n, len(EXTRA_TERMS)))
        self.extra_cumulative = self.peak.new_zeros(len(EXTRA_TERMS))

    def use_curriculum(self, bank):
        self.curriculum = {key: value.to(self.device) for key, value in bank.items()}
        self.pool = {(mode, seat): ((self.curriculum["sample.mode"] == mode) &
                    (self.curriculum["sample.seat"] == seat)).nonzero().flatten()
                     for mode in (1, 2) for seat in range(3)}
        if any(not len(pool) for pool in self.pool.values()):
            raise ValueError("The trained curriculum needs both transfer phases for every seated template")

    def reset(self, ids):
        super().reset(ids)
        if hasattr(self, "record"):
            self.record[ids] = 0.
            self.unload_ticks[ids] = 0
            self.extra_total[ids] = 0.
        if self.curriculum is None:
            return
        # 3/20 repeat the preparation, 2/20 repeat the early loaded phase.
        mode = ((ids // 3) % 20)
        assignments, sources = [], []
        for skill, mask in ((1, mode < 3), (2, (mode >= 3) & (mode < 5))):
            for seat in range(3):
                worlds = ids[mask & (self.seat[ids] == seat)]
                if worlds.numel():
                    pool = self.pool[skill, seat]
                    draws = torch.randint(len(pool), (len(worlds),), device=self.device, generator=self.rng)
                    assignments.append(worlds)
                    sources.append(pool[draws])
        if not assignments:
            return
        worlds, selected = torch.cat(assignments), torch.cat(sources)
        bank = self.curriculum
        horizon = self.horizon[worlds].clone()
        self.restore(worlds, bank, selected, forward=False)
        for name, value in tail.counters(self).items():
            key = "counter." + name
            if key in bank:
                value[worlds] = bank[key][selected]
        for name, value in self.sequence.data().items():
            value[worlds] = bank["seq." + name][selected]
        self.horizon[worlds] = horizon
        self.record[worlds] = bank["reward.record"][selected]
        self.unload_ticks[worlds] = bank["reward.unload_ticks"][selected]

    def step(self, actions, horizon=None):
        valid = (self.e.phase > 0) & ~self.done
        reward, ended, timeout = super().step(actions, horizon)
        e = self.e
        wheel, belly_contact, other = e._contact_values()
        both = valid & ~ended & ~other & (wheel.amin(1) >= .12) & (self.wheel_ground_gap().amax(1) <= .003)
        belly = self.belly_force()
        share = torch.minimum(self.sequence.filtered[:, :2].sum(1), 1. - self.sequence.filtered[:, 2])
        tail_done = self.sequence.times[:, 0] >= 0
        shifted = both & tail_done & (wheel.sum(1) >= .50) & (belly <= .50)
        self.unload_ticks.copy_(torch.where(shifted, self.unload_ticks + 1, 0))
        unload = ((share - .48) / .28).clamp(0., 1.) * (self.unload_ticks >= 6)

        clearance = e._clearance()
        heights = tail.height_points(e) - self.sequence.origin
        recovery = ((heights[:, 1] - self.sequence.front_anchor - .003) / .020).clamp(0., 1.)
        recovery *= ((share - .50) / .16).clamp(0., 1.) * (self.unload_ticks >= 6)
        bearing = both & (wheel.sum(1) >= .55) & ~belly_contact
        height = ((clearance - .001) / .024).clamp(0., 1.) * bearing
        new = torch.column_stack((unload, recovery, height))
        gain = (new - self.record).clamp_min(0.)
        self.record.add_(gain)
        angles = self.angles(e.qpos[:, 3:7])[:, :2]
        balanced = (-angles.square().sum(1) / (.26 ** 2) - .15 * e.qvel[:, 3:5].square().sum(1)).exp()
        maintained = (bearing & (clearance >= .003)) * balanced * .0025
        extra = torch.column_stack((gain * gain.new_tensor([.34, .22, .45]), maintained))
        self.extra_total.add_(extra)
        self.extra_cumulative.add_(extra.sum(0))
        return reward + extra.sum(1), ended, timeout


class SnapshotAudit:
    def __init__(self, width):
        self.width = width
        self.bank = []
        self.last = None
        self.late_sampled = None

    def __call__(self, env):
        self.last = env.extra_total.detach().clone()
        if self.late_sampled is None:
            self.late_sampled = torch.zeros_like(env.done)
        guided = (env.ids >= self.width) & (env.ids < 2 * self.width)
        live = guided & ~env.done & (env.e.phase > 0) & (env.sequence.times[:, 0] >= 0)
        prepared = live & (env.sequence.times[:, 1] < 0) & (env.elapsed >= 350) & (env.elapsed < 455)
        prepared &= (env.elapsed % 20 == 0)
        wheels, _, other = env.e._contact_values()
        share = torch.minimum(wheels.sum(1), 1. - env.belly_force())
        late = live & ~self.late_sampled & ~other & (env.unload_ticks >= 6) & (share >= .50)
        self.late_sampled |= late
        ids = (prepared | late).nonzero().flatten()
        if not ids.numel():
            return
        data = env.capture(ids)
        data.update({"counter." + k: v[ids] for k, v in tail.counters(env).items() if v.ndim and len(v) == env.n})
        data.update({"seq." + k: v[ids] for k, v in env.sequence.data().items()})
        data.update({"reward.record": env.record[ids], "reward.unload_ticks": env.unload_ticks[ids],
                     "sample.seat": env.seat[ids], "sample.mode": 1 + late[ids].long()})
        self.bank.append({key: value.cpu() for key, value in data.items()})


def read(path):
    return json.loads(path.read_text())


def audit_reward(factory, root, parent, entry, out):
    width = 24
    paths = read(root / "contact_path_seated/contact_path.json")
    plans = read(root / "actual_loaded_prefix_full_review/candidate_recipes.json")
    scoring, snapshots = [], []
    seated_class, lifted_class = seated.TailEnv, lifted.TailEnv
    seated.TailEnv = LoadedTransferEnv
    try:
        for panel, seed in enumerate(AUDIT_SEEDS):
            tail.status(out, "reward_audit", seed=seed, net_seconds=0.)
            state = spawn(factory, seed, width)
            states = {k: v.repeat((3,) + (1,) * (v.ndim - 1)) for k, v in state.items()}
            neutral = torch.arange(3 * width, device="cuda") < width
            mix = torch.zeros((3 * width, 3), device="cuda")
            mix[2 * width:] = 1.
            obs = SnapshotAudit(width)
            rows, _, _ = seated.replay(factory, parent, states, paths, plans[panel], seed, student=entry,
                                      student_fraction=mix, zero_output=neutral, observer=obs, brake=2.5)
            values = obs.last.cpu()
            groups = {}
            for i, tag in enumerate(("zero_output", "physical_transfer", "learned_entry")):
                q = rows[width * i:width * (i + 1)]
                part = values[width * i:width * (i + 1)]
                groups[tag] = dict(total=sum(a["reward"] for a in q) / width,
                    total_max=max(a["reward"] for a in q), extra=dict(zip(EXTRA_TERMS, part.mean(0).tolist())),
                    transfer=sum(a["transfer"] for a in q), lift=sum(a["lift"] for a in q))
            zero, guide, original = (groups[k] for k in ("zero_output", "physical_transfer", "learned_entry"))
            passed = zero["total_max"] < .015 and guide["transfer"] >= 3 and guide["total"] > original["total"] + .08
            scoring.append(dict(seed=seed, passed=passed, groups=groups))
            snapshots.extend(obs.bank)

        # Score uninterrupted motion from separate physically verified 75% support starts.
        observed = []
        def instrument(*args):
            env = LoadedTransferEnv(*args)
            observed.append(env.extra_total)
            return env

        lifted.TailEnv = instrument
        folder = root / "search_loaded_lift_v3_retry"
        choices = read(folder / "paired_review.json")
        origins = read(folder / "initial_state_origins.json")
        # The established continuation reference is the folder used by the remote stitch replay.
        source_dirs = {Path(r["source"]).parent.name for rows in origins for r in rows if "tick" in r}
        if len(source_dirs) != 1:
            raise ValueError("The sampled carry route must use a single archived frontier")
        frontier_path = root / next(iter(source_dirs))
        carry = []
        if (frontier_path / "paired_review.json").is_file():
            earlier = read(frontier_path / "paired_review.json")
            for panel, snapshot in enumerate(supported_starts(root / "support_dynamics_probe")):
                phase, expected, switch = lifted.initial_transition(frontier_path, earlier[panel], origins[panel], snapshot)
                # Include every persisted candidate so the three known long hold cases are present.
                result = lifted.replay(factory, snapshot, phase, expected, switch, choices[panel], 656301 + panel)
                values = observed[-1].cpu()
                for i, group in enumerate(result):
                    for j, row in enumerate(group):
                        if row["loaded_lift_ms"] >= 50 and not row["stop_reason"]:
                            carry.append(dict(panel=panel, seat=j + 1, ms=row["loaded_lift_ms"],
                                              extra=dict(zip(EXTRA_TERMS, values[i * 3 + j].tolist()))))
        accepted = all(a["passed"] for a in scoring) and len({a["seat"] for a in carry}) >= 2 and all(
            a["extra"]["loaded_height"] > 0. and a["extra"]["loaded_upright_time"] > 0. for a in carry)
        tail.save_json(out / "reward_audit.json", dict(passed=accepted, full_seated=scoring, loaded_carry=carry))
        if not accepted:
            raise RuntimeError("Actual seated, transfer and carried-lift reward ordering did not pass")
        bank = {key: torch.cat([r[key] for r in snapshots]) for key in snapshots[0]}
        if any(not ((bank["sample.mode"] == m) & (bank["sample.seat"] == s)).any()
               for m in (1, 2) for s in range(3)):
            raise ValueError("Physical curriculum capture missed a seated template")
        torch.save(bank, out / "verified_curriculum.pt")
        return bank
    finally:
        seated.TailEnv, lifted.TailEnv = seated_class, lifted_class


class HeldNoise:
    def __init__(self, env, seed):
        self.env = env
        self.block = torch.full_like(env.elapsed, -1)
        self.bias = torch.zeros_like(env.latest)
        self.group = ((env.ids // 3) % 4 == 3)
        self.rng = torch.Generator(device=env.device).manual_seed(seed)

    def __call__(self, sample):
        env = self.env
        on = self.group & (env.e.phase > 0) & ~env.done & (env.elapsed >= 80) & (env.elapsed < 800)
        block = torch.where(on, (env.elapsed - 80) // 10, -1)
        refresh = on & (self.block != block)
        bias = .28 * torch.randn(self.bias.shape, generator=self.rng, device=env.device)
        self.bias.copy_(torch.where(refresh[:, None], bias, self.bias))
        self.block.copy_(block)
        return sample + self.bias * on[:, None]


def temperature():
    try:
        query = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                               check=True, capture_output=True, text=True, timeout=4)
        return int(query.stdout.splitlines()[0].strip())
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "server", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--verified-audit", action="store_true")
    args = parser.parse_args()
    out, root = args.out, args.server
    out.mkdir(parents=True, exist_ok=True)
    start = root / "start_tail.pt"
    if tuple(map(tail.digest, (start, args.inputs / "wheel_plant.json", args.inputs / "starts.json"))) != (
            tail.PARENT, tail.PHYSICS, tail.STARTS):
        raise ValueError("Archived checkpoint or frozen physical inputs differ from the verified server run")
    torch.set_num_threads(1)
    torch.manual_seed(657467)
    tail.save_json(out / "manifest.json", dict(worlds=args.worlds, net_budget_s=5400, review_minutes=REVIEWS,
                    review_seeds=HOLDOUT, physical=tail.PHYSICS, starts=tail.STARTS, checkpoint=str(start),
                    checkpoint_sha256=tail.PARENT, reward=asdict(CONFIG), extra_terms=EXTRA_TERMS,
                    curriculum=[.75, .15, .10], sigma=[1.20,1.20,1.17,1.20,1.20,1.17], held_noise_sigma=.28))
    net, updates = 0., 0
    try:
        with torch.cuda.stream(torch.cuda.Stream()):
            factory = tail.setup(args.inputs, out)
            baseline, actor = tail.load_policy(start), tail.load_policy(start)
            if args.verified_audit:
                if not read(out / "reward_audit.json")["passed"]:
                    raise RuntimeError("Archived reward validation failed")
                bank = torch.load(out / "verified_curriculum.pt", map_location="cpu", weights_only=True)
            else:
                bank = audit_reward(factory, root, tail.load_policy(root / "run_audited/round_05/probe_02.pt"),
                                    baseline, out)
            optim = actor.optimizers()
            with torch.no_grad():
                actor.std.copy_(actor.std.new_tensor([1.20,1.20,1.17,1.20,1.20,1.17]))
            for handle in optim:
                for group in handle.param_groups:
                    group["lr"] = CONFIG.lr
            tail.status(out, "preparing", net_seconds=net, worlds=args.worlds)
            env = LoadedTransferEnv(factory, args.worlds, 657467, CONFIG, True)
            env.use_curriculum(bank)
            env.reset(env.ids)
            noise = HeldNoise(env, 657469)
            best = None
            next_save, temp, hot = 300., None, 0
            for minute in REVIEWS:
                while net < minute * 60:
                    torch.cuda.synchronize()
                    begin = time.monotonic()
                    data, sigma, _ = collect(env, actor, 32, exploration_transform=noise)
                    frames = len(data[0])
                    stats = update(actor, optim, data, sigma, std_floor=CONFIG.std_floor, lr_cap=CONFIG.lr)
                    del data, sigma
                    torch.cuda.synchronize()
                    used = time.monotonic() - begin
                    net += used
                    updates += 1
                    if net >= next_save:
                        tail.save(out, "latest.pt", actor, optim, updates, net)
                        next_save += 300.
                    if updates == 1 or updates % 8 == 0:
                        temp = temperature()
                        hot = hot + 1 if temp is not None and temp >= 84 else 0
                    if hot >= 2:
                        tail.save(out, "latest.pt", actor, optim, updates, net)
                        tail.status(out, "cooling", net_seconds=net, update=updates, temperature=temp, worlds=args.worlds)
                        while temp is not None and temp > 75:
                            time.sleep(15.)
                            temp=temperature()
                        hot=0
                    tail.status(out, "training", net_seconds=net, update=updates, worlds=args.worlds,
                                frames_per_s=frames/used, std=stats["std"], kl=stats["kl"], temperature=temp,
                                events=env.event_totals.tolist(), reward_extra=dict(zip(EXTRA_TERMS, env.extra_cumulative.tolist())),
                                eta=time.time()+max(0.,5400.-net))
                point = tail.save(out, f"minute_{minute:03d}.pt", actor, optim, updates, net)
                tail.save(out, "latest.pt", actor, optim, updates, net)
                tail.status(out, "evaluating", minute=minute, net_seconds=net, update=updates, worlds=args.worlds)
                limits = (6 * 100 + 50, 36) if minute == 2 else (1500, 72)
                seeds = (657463,657467) if minute == 2 else HOLDOUT
                rows = tail.review(factory, [baseline, actor], seeds, limits[1], decisions_after_enable=limits[0])
                result = dict(minute=minute, net_seconds=net, update=updates, batches=rows)
                tail.save_json(out / f"eval_{minute:03d}.json", result)
                after = [r["rows"][1] for r in rows]
                score = (min(r["lift"] for r in after), sum(r["lift"] for r in after),
                         min(r["transfer"] for r in after), -sum(r["hip"] for r in after))
                if minute != 2 and all(tail.keeps(b) for b in rows) and (best is None or score > best):
                    best = score
                    tail.save_json(out / "selected.json", dict(checkpoint=str(point), **result))
                gc.collect()
                torch.cuda.empty_cache()
            env.e.close()
        tail.status(out, "complete", net_seconds=net, update=updates, worlds=args.worlds)
    except Exception as error:
        tail.status(out, "failed", net_seconds=net, update=updates, worlds=args.worlds, error=str(error))
        raise


if __name__ == "__main__":
    main()
