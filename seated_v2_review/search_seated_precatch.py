"""Search bounded six-motor timing from reachable states before the first load transfer."""

import argparse
from collections import deque
import hashlib
from pathlib import Path
import time

import torch

from diagnose_seated_teacher_prefix import load_requests
from probe_seated_contact_mpc import restore, snapshot
from search_seated_catch_hold import seated_env
from train_board_field import closed_loop, new_policy, save_checkpoint, setup
from train_pure_rl import save_json
from train_seated_catch_direct import DirectCatch


SWITCH_LEAD = 10
HORIZON = 54
KNOT = 3
SEEDS = (308611, 308619)
MODES = {"right_knee": (1,), "hips_knees": (0, 1, 3, 4), "all_motors": tuple(range(6))}


def training_requests(path):
    teacher = torch.load(path, weights_only=True, map_location="cuda")
    donor = teacher["donor"].long()
    clock = (300. * teacher["history"][:, -1].float()).round().long()
    if teacher["seed"] in SEEDS or not ((0 <= clock) & (clock < 226)).all():
        raise ValueError("The earlier contexts must use separate training trajectories")
    commands = torch.zeros((226, 384, 6), device="cuda")
    known = torch.zeros((226, 384), dtype=torch.bool, device="cuda")
    commands[clock, donor] = teacher["action"].float()
    known[clock, donor] = True
    return teacher["seed"], commands, known


def captures(factory, seed, commands, known):
    torch.manual_seed(seed)
    env = seated_env(factory, commands.shape[1], seed)
    history = deque(maxlen=SWITCH_LEAD + 1)
    rows = []
    age = 0
    try:
        while not bool(env.done.all()):
            step = env.elapsed.clamp_max(len(commands) - 1)
            has_input = known[step, env.ids] & (env.e.phase > 0) & ~env.done
            if age >= 115:
                history.append(snapshot(env, env.ids))
            env.step(torch.where(has_input[:, None], commands[step, env.ids], 0.), 225)
            first = ((env.first[:, 1] == env.elapsed) & (env.duration[:, 0] == 1) & has_input).nonzero().flatten()
            if len(history) == history.maxlen and len(first):
                root = tuple({name: value[first].clone() for name, value in x.items()} for x in history[0])
                rows.append((first, root))
            age += 1
    finally:
        env.e.close()
    if not rows:
        return None, None
    cases = torch.cat([r[0] for r in rows])
    root = tuple({name: torch.cat([r[1][i][name] for r in rows]) for name in rows[0][1][i]} for i in range(2))
    return cases, root


def nominal(factory, seed, cases, root, commands, known, policy):
    env = seated_env(factory, len(cases), seed)
    values = []
    try:
        restore(env, env.ids, root, env.ids)
        for _ in range(HORIZON):
            h = env.history.flatten(1)
            base = policy(h, env)
            clock = env.elapsed.clamp_max(len(commands) - 1)
            prefix = (env.first[:, 1] < 0) & known[clock, cases]
            action = torch.where(prefix[:, None], commands[clock, cases], base).clamp(-1., 1.)
            values.append(action)
            env.step(action, 225)
        return torch.stack(values, dim=1)
    finally:
        env.e.close()


def rollout(env, root, actions, *, export=False):
    count = actions.shape[1]
    restore(env, env.ids, root, env.ids % count)
    enabled = torch.zeros_like(env.done)
    dropped = torch.zeros_like(env.done)
    duration = torch.zeros_like(env.elapsed)
    quality = env.peak.new_zeros(env.n)
    boundary = env.peak.new_zeros(env.n)
    trace = []
    actions = actions.flatten(0, 1)
    for frame in range(HORIZON):
        action = actions[:, frame]
        if export:
            trace.append((env.history.flatten(1).half().clone(), action.half().clone(), (~dropped & ~env.done).clone()))
        env.step(action, 225)
        contact = (env.duration[:, 0] > 0) & ~env.done
        dropped |= enabled & ~contact
        enabled |= contact
        duration += contact & ~dropped
        if frame % 3 == 2:
            wheel, belly, other = env.e._contact_values()
            height = env.e._clearance()
            angular_rate = env.e.qvel[:, 3:5].abs().amax(1)
            load = (wheel.amin(1) / .12).clamp(0., 1.) * (wheel.sum(1) / .55).clamp(0., 1.)
            quality += load * (height / .025).clamp(0., 1.) * (~belly & ~other & ~dropped & ~env.done)
            boundary += (angular_rate + 4. * (-env.e.qvel[:, 2]).clamp_min(0.)) * contact * ~dropped
    score = 12. * duration + 2. * enabled + .4 * quality - .08 * boundary
    return score.view(-1, count), duration.view(-1, count), trace


def tune(factory, seed, root, baseline, paths, rounds, motors, center, publish):
    count = len(baseline)
    env = seated_env(factory, paths * count, seed)
    selected = torch.arange(count, device="cuda")
    rng = torch.Generator(device="cuda").manual_seed(seed + 900 + len(motors))
    scope = torch.zeros(6, device="cuda")
    scope[list(motors)] = 1.
    try:
        for i in range(rounds):
            noise = torch.randn((paths, count, HORIZON // KNOT, 6), device="cuda", generator=rng)
            noise = .55 * noise + .25 * noise.roll(1, 2) + .20 * noise[:, :, :1]
            scale = torch.linspace(.06, .75 * .91 ** i, paths, device="cuda")[:, None, None, None]
            residual = (center + scale * noise * scope).clamp(-1.8, 1.8)
            residual[0] = center
            residual[1].zero_()
            candidate = (baseline + residual.repeat_interleave(KNOT, dim=2)).clamp(-1., 1.)
            score, duration, _ = rollout(env, root, candidate)
            winner = score.argmax(0)
            center = residual[winner, selected].clone()
            hold = duration[winner, selected] * 10
            publish(dict(round=i + 1, cases=count, worlds=env.n, hold100=int((hold >= 100).sum()),
                         hold300=int((hold >= 300).sum()), longest_ms=int(hold.max())))
        return center
    finally:
        env.e.close()


@torch.inference_mode()
def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    digest = hashlib.sha256((args.inputs / "wheel_plant.json").read_bytes()).hexdigest()
    source = torch.load(args.parent, weights_only=True, map_location="cuda")
    initial = torch.load(args.initial, weights_only=True, map_location="cuda")
    labels = torch.load(args.refined / "training_corrections.pt", weights_only=True, map_location="cuda")
    if any(data["plant_sha256"] != digest for data in (source, initial, labels)):
        raise ValueError("Expected a single frozen plant for all snapshots")
    factory = setup(args.inputs, args.out)
    anchor = new_policy().eval()
    anchor.load_state_dict(source["model"])
    model = DirectCatch(anchor, labels["history"], labels["train_root"]["history"].flatten(1)).cuda().eval()
    model.load_state_dict(initial["model"])
    policy = closed_loop(model)
    groups = {"groups": {}, "state": "running"}

    def status(**values):
        groups.update(values, updated_unix=time.time())
        save_json(args.out / "search.json", groups)

    for group in (*map(str, SEEDS), "training"):
        status(stage="capture", group=group)
        is_training = group == "training"
        if is_training:
            seed, commands, known = training_requests(args.teacher / "seated_teacher.pt")
        else:
            seed = int(group)
            commands, known = load_requests(args.teacher / f"requests_load_transfer_{seed}.npz", 72, "cuda")
            commands = (commands / commands.new_tensor((20., 20., 2., 20., 20., 2.))).clamp(-1., 1.)
        cases, root = captures(factory, seed, commands, known)
        if root is None:
            raise RuntimeError(f"No earlier reachable snapshots were found in {group}")
        baseline = nominal(factory, seed, cases, root, commands, known, policy)
        zero = baseline.new_zeros((len(cases), HORIZON // KNOT, 6))
        row = dict(seed=seed, cases=cases.cpu().tolist(), rounds=[])
        groups["groups"][group] = row
        residuals = [zero]

        def report(mode, values):
            row["rounds"].append(dict(mode=mode, **values))
            status(stage="search", group=group, mode=mode)
            print(group, mode, values, flush=True)

        for mode, motors in MODES.items():
            rounds = args.rounds if mode == "all_motors" else 2
            start = residuals[-1] if mode == "all_motors" else zero
            residuals.append(tune(factory, seed, root, baseline, args.paths, rounds, motors, start,
                                  lambda data: report(mode, data)))
        control = (baseline + torch.stack(residuals).repeat_interleave(KNOT, 2)).clamp(-1., 1.)
        env = seated_env(factory, len(control) * len(cases), seed)
        trials, scores = [], []
        try:
            for _ in range(2):
                torch.manual_seed(seed + 127)
                score, hold, _ = rollout(env, root, control)
                trials.append(hold.clone())
                scores.append(score.clone())
        finally:
            env.e.close()
        robust = torch.stack(trials).amin(0) * 10
        row["paired"] = {name: dict(n=len(cases), hold100=int((v >= 100).sum()), hold300=int((v >= 300).sum()),
                                   longest_ms=int(v.max()), duration_ms=v.cpu().tolist())
                         for name, v in zip(("baseline", *MODES), robust, strict=True)}
        status(stage="paired_complete", group=group)
        cpu_root = tuple({key: value.cpu() for key, value in part.items()} for part in root)
        if not is_training:
            save_checkpoint(args.out / f"hold_candidates_{seed}.pt", dict(captured=cpu_root, cases=cases.cpu()))
            continue
        selectors = torch.stack(scores).amin(0).argmax(0)
        index = torch.arange(len(cases), device="cuda")
        valid = robust[selectors, index] >= 100
        chosen = control[selectors, index]
        env = seated_env(factory, len(cases), seed)
        try:
            _, holds, trajectory = rollout(env, root, chosen.unsqueeze(0), export=True)
        finally:
            env.e.close()
        h, a, active = [torch.stack(x) for x in zip(*trajectory, strict=True)]
        mask = active & valid & (holds[0] >= 10)
        save_checkpoint(args.out / "training_corrections.pt", dict(seed=seed, plant_sha256=digest,
                        history=h[mask].cpu(), action=a[mask].cpu(), donor=cases.cpu(),
                        train_root=cpu_root[0]))
        row["labels"] = int(mask.sum())
        row["label_sources"] = int(mask.any(0).sum())
    status(state="complete", stage="complete", group=None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "parent", "initial", "refined", "teacher", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--paths", type=int, default=384)
    parser.add_argument("--rounds", type=int, default=8)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(parser.parse_args())
