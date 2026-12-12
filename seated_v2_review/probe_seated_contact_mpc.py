"""Optimize contact recovery separately for each complete seated rollout."""

import argparse
import json
from pathlib import Path

import torch

from search_seated_checkpoint_beam import TRACKED
from train_board_field import FieldEnv, closed_loop, new_policy, report, setup
from train_pure_rl import save_json


def contact_score(env, settle):
    e = env.e
    wheel, belly, other = e._contact_values()
    height = e._clearance()
    gap = env.wheel_ground_gap().amax(1).clamp_min(0.)
    height_credit = (height / .022).clamp(0., 1.)
    common = (wheel.amin(1) / .12).clamp(0., 1.) * (wheel.sum(1) / .55).clamp(0., 1.)
    near = (-gap / .016).exp()
    ground = common * near * ~other
    angle_rate = e.qvel[:, 3:5].square().sum(1).sqrt()
    posture = env.angles(e.qpos[:, 3:7])[:, :2].abs().amax(1)
    rate_cost = .34 * (angle_rate / 6.).square().clamp_max(3.)
    rate_cost += .26 * (-e.qvel[:, 2] / .35).clamp(0., 3.)
    rate_cost += .38 * ((posture - .35) / .35).clamp(0., 1.)
    value = ground * (height_credit * ~belly + .13) - rate_cost * height_credit * near
    if settle:
        hips = e.qpos[:, [7, 10]]
        projected = hips + .06 * e.qvel[:, [6, 9]]
        margin = torch.minimum(projected - env.hip_range[0], env.hip_range[1] - projected).amin(1)
        hip_risk = ((.10 - margin) / .10).clamp(0., 3.).square()
        torso_risk = ((posture + .045 * angle_rate - .56) / .15).clamp(0., 3.).square()
        loaded = (wheel.amin(1) >= .12) & (wheel.sum(1) >= .55) & ~belly & ~other
        vertical = (e.qvel[:, 2].abs() / .40).clamp_max(2.)
        quiet = 1. - .33 * (angle_rate / 4.).clamp_max(3.) - .33 * vertical
        value += 1.6 * loaded * height_credit * quiet - .36 * hip_risk - .30 * torso_risk
    return value * (~env.done & (e.phase > 0)) - .75 * (env.reason != 0)


def snapshot(env, ids):
    return env.capture(ids), {name: getattr(env, name)[ids].clone() for name in TRACKED}


def restore(env, ids, saved, picks):
    values, counters = saved
    env.restore(ids, values, picks)
    for name, values in counters.items():
        getattr(env, name)[ids] = values[picks]


def log_steps(env, commands, limit, record):
    for action in commands:
        if record is not None:
            record.append((env.history.detach().half().cpu(), action.detach().half().cpu(),
                           ((env.e.phase > 0) & ~env.done).cpu()))
        env.step(action, limit)


def replay(factory, initial, actions, seed, export=False):
    torch.manual_seed(seed + 11)
    n = len(actions[0])
    env = FieldEnv(factory, n, seed, "C", kind=torch.full((n,), 4, device="cuda"), stress="light")
    restore(env, env.ids, initial, env.ids)
    trace = [] if export else None
    log_steps(env, actions, 225, trace)
    result = report(env)
    env.e.close()
    return result, trace


def select_routes(rows, cases):
    selected = [
        max(range(len(rows)), key=lambda i: (rows[i]["low_ms"][case], rows[i]["peak_mm"][case]))
        for case in range(cases)
    ]
    merged = {key: [rows[route][key][case] for case, route in enumerate(selected)]
              for key, value in rows[0].items() if isinstance(value, list) and len(value) == cases}
    merged["partial"] = any(rows[route]["partial"] for route in set(selected))
    return merged, selected


@torch.inference_mode()
def trial(factory, anchor, plan, args, seed, export=False, evidence=None):
    torch.manual_seed(seed)
    n, paths = args.cases, args.paths
    count = n * paths
    env = FieldEnv(factory, count, seed, "C", kind=torch.full((count,), 4, device="cuda"), stress="light")
    origin = env.ids[:n]
    scenario = env.ids % n
    initial = snapshot(env, origin)
    env.e.close()
    del env
    # Run the unmodified seated prefix once, then duplicate the reachable state per case.
    prime = FieldEnv(factory, n, seed, "C", kind=torch.full((n,), 4, device="cuda"), stress="light")
    restore(prime, prime.ids, initial, prime.ids)
    actions = []
    for _ in range(140):
        if bool(((prime.e.phase > 0) | prime.done).all()):
            break
        actions.append(prime.zero.clone())
        prime.step(prime.zero, 225)
    for tick in range(args.prefix):
        action = plan[prime.seat, tick].clone()
        prime.step(action, 225)
        actions.append(action)
    start = snapshot(prime, prime.ids)
    prime.e.close()
    del prime
    env = FieldEnv(factory, count, seed, "C", kind=torch.full((count,), 4, device="cuda"), stress="light")
    restore(env, env.ids, start, scenario)
    previous = actions[-1]
    rng = torch.Generator(device=env.device).manual_seed(seed + 81)
    for tick in range(args.prefix, args.stop, args.commit):
        root = snapshot(env, origin)
        restore(env, env.ids, root, scenario)
        noise = torch.randn((paths, n, 6), device=env.device, generator=rng)
        scale = torch.linspace(.1, .85, paths, device=env.device)[:, None, None]
        base = plan[env.seat[:n], min(tick, plan.size(1) - 1)]
        actor = anchor(env.history[origin].flatten(1), env)
        proposals = (base + scale * noise).clamp(-1., 1.)
        proposals[1::4] = (previous + .45 * noise[1::4]).clamp(-1., 1.)
        proposals[2::4] = (actor + .35 * noise[2::4]).clamp(-1., 1.)
        proposals[0], proposals[1], proposals[2] = base, previous, actor
        commands = proposals.flatten(0, 1)
        if args.settle:
            landing = plan[env.seat[:n], min(tick + args.lookahead - 1, plan.size(1) - 1)]
            follow = torch.lerp(proposals, landing, .65)
            follow[1::4] = (actor + .24 * noise[1::4]).clamp(-1., 1.)
            follow[2::4] = proposals[2::4]
            follow[3::4] = (landing + .34 * noise[3::4]).clamp(-1., 1.)
            follow[0] = landing
            follow = follow.flatten(0, 1)
        score = torch.zeros_like(env.peak)
        before = env.longest[:, 0].clone()
        for i in range(args.lookahead):
            command = follow if args.settle and i >= args.commit else commands
            env.step(command, 225)
            score += contact_score(env, args.settle)
            if i + 1 == args.commit:
                committed = snapshot(env, env.ids)
        score += .52 * env.duration[:, 0].clamp_max(30)
        score += .36 * (env.longest[:, 0] - before)
        score -= 4. * (env.reason != 0)
        if args.settle:
            # Continuous contact and an upright terminal state outrank a short load spike.
            score += 1.6 * env.duration[:, 0].clamp_max(27)
            score += 1.25 * (env.longest[:, 0] - before)
            score -= 7. * (env.reason != 0)
        winners = score.reshape(paths, n).argmax(0) * n + origin
        restore(env, origin, committed, winners)
        previous = commands[winners].clone()
        actions.extend([previous] * args.commit)
    predicted = (10 * (env.longest[origin, 0] - 1).clamp_min(0)).cpu().tolist()
    env.e.close()
    del env
    direct, trace = replay(factory, initial, actions, seed, export=export)
    direct["predicted_low_ms"] = predicted
    if evidence is not None:
        repeated, _ = replay(factory, initial, actions, seed)
        direct["repeat_low_ms"] = repeated["low_ms"]
        direct["repeat_peak_mm"] = repeated["peak_mm"]
        packed = tuple({key: value.cpu() for key, value in part.items()} for part in initial)
        torch.save(dict(initial=packed, actions=torch.stack(actions).cpu(), seed=seed), evidence)
    summary = [sum(x >= 100 for x in direct["low_ms"][seat::3]) for seat in range(3)]
    summary_row = dict(seed=seed, low100_by_seat=summary, max_low_ms=max(direct["low_ms"]),
                       max_loaded_mm=max(direct["peak_mm"]), predicted_max_low_ms=max(predicted))
    if evidence is not None:
        summary_row["repeat_max_low_ms"] = max(direct["repeat_low_ms"])
        summary_row["repeat_low_differences"] = sum(a != b for a, b in zip(
            direct["low_ms"], direct["repeat_low_ms"], strict=True))
    print(json.dumps(summary_row), flush=True)
    return direct, summary, trace


@torch.inference_mode()
def run(args):
    factory = setup(args.inputs, args.out)
    actor = new_policy()
    actor.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location="cuda")["model"])
    anchor = closed_loop(actor)
    archives = [json.loads(path.read_bytes()) for path in (args.archive, *args.alternate)]
    if any(archive["knot_ms"] != 10 for archive in archives):
        raise ValueError("Expected 10 ms archived requests")
    plans = [torch.tensor(archive["best_controls"], device="cuda")[:1].expand(3, -1, -1)
             for archive in archives]
    if any(args.prefix > plan.shape[1] for plan in plans):
        raise ValueError("The prefix must fit every archived request sequence")
    groups = []
    for seed in args.qualification_seeds:
        rows = []
        for route, plan in enumerate(plans):
            evidence = args.out / f"replay_{seed}_{route}.pt" if args.audit_replay else None
            result, _, _ = trial(factory, anchor, plan, args, seed, evidence=evidence)
            save_json(args.out / f"route_{seed}_{route}.json", result)
            rows.append(result)
        row, selected = select_routes(rows, args.cases)
        by_seat = [sum(ms >= 100 for ms in row["low_ms"][seat::3]) for seat in range(3)]
        groups.append(dict(seed=seed, cases=row, low100_by_seat=by_seat, selected_route=selected))
        save_json(args.out / "progress.json", dict(groups=groups))
    passed = all(sum(n >= 3 for n in group["low100_by_seat"]) >= 2 for group in groups)
    save_json(args.out / "qualification.json", dict(passed=passed, groups=groups))
    if passed:
        samples = []
        for route, plan in enumerate(plans):
            row, _, trace = trial(factory, anchor, plan, args, args.seed, export=True)
            h, action, active = map(torch.stack, zip(*trace, strict=True))
            keep = active & torch.tensor(row["low_ms"])[None, :].ge(100)
            donors = torch.arange(args.cases).expand_as(keep)[keep] + args.cases * route
            samples.append((h[keep].flatten(1), action[keep], donors))
        history, action, donors = map(torch.cat, zip(*samples, strict=True))
        if not len(history):
            raise RuntimeError("The independent training rollouts did not generate a successful demonstration")
        torch.save(dict(scope="seated_forward_train_only", seed=args.seed, history=history,
                        action=action, donor=donors), args.out / "seated_teacher.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("inputs", "checkpoint", "archive", "out"):
        parser.add_argument(path, type=Path)
    parser.add_argument("--cases", type=int, default=72)
    parser.add_argument("--paths", type=int, default=24)
    parser.add_argument("--prefix", type=int, default=68)
    parser.add_argument("--stop", type=int, default=165)
    parser.add_argument("--commit", type=int, default=2)
    parser.add_argument("--lookahead", type=int, default=7)
    parser.add_argument("--seed", type=int, default=301311)
    parser.add_argument("--qualification-seeds", type=int, nargs=2, default=(301401, 301409))
    parser.add_argument("--alternate", type=Path, action="append", default=[])
    parser.add_argument("--settle", action="store_true")
    parser.add_argument("--audit-replay", action="store_true",
                        help="Store identical complete starts and actions and directly replay them twice")
    args = parser.parse_args()
    if args.cases != 72 or args.paths < 4 or not 0 < args.commit < args.lookahead or args.stop <= args.prefix:
        parser.error("Use 72 seated cases, at least four paths, and a positive lookahead beyond the committed prefix")
    if args.seed in args.qualification_seeds:
        parser.error("Qualification and teacher sampling must use disjoint seeds")
    args.out.mkdir(parents=True, exist_ok=False)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)
