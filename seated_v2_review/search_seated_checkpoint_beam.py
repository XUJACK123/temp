"""Search reachable seated transitions by branching from simulated motor histories."""

import argparse
import json
from pathlib import Path

import torch

from search_board_field_prefix import qualify, stance_blend
from train_board_field import FieldEnv, closed_loop, new_policy, setup
from train_pure_rl import save_json


TRACKED = ("flags", "duration", "longest", "longest_stance_start", "elapsed", "support_steps",
           "fast_support_steps", "lifted", "was_loaded", "past_belly", "recontact", "failed",
           "done", "reason", "first", "peak", "saturation")


def metrics(env, target, start, settle):
    e = env.e
    wheel, belly, other = e._contact_values()
    gap = env.wheel_ground_gap().clamp_min(0.)
    q = e.qpos[:, [7, 8, 10, 11]]
    fraction = ((q - start) / (target - start)).clamp(-.5, 1.)
    knee = fraction[:, [1, 3]]
    hip = fraction[:, [0, 2]]
    height = e._clearance()
    tilt = env.angles(e.qpos[:, 3:7])[:, :2].abs().amax(1)
    support = env.load_transfer(wheel, other)
    motion = (e.qvel[:, [6, 7, 9, 10]].square().mean(1).sqrt() / 12.).clamp_max(2.)
    potential = (height / .035).clamp(0., 1.) * (1. - gap.amax(1) / .035).clamp(0., 1.)
    real = .38 * env.longest[:, 0].clamp_max(40) + .05 * env.longest[:, 1].clamp_max(100)
    real += (env.peak / .025).clamp(0., 2.)
    cost = .18 * motion + .22 * ((tilt - .52) / .18).clamp(0., 1.)
    scores = torch.stack((
        1.7 * knee.amin(1) + .6 * knee.mean(1) + .4 * hip.mean(1) + .15 * potential,
        1.4 * knee[:, 0] + .4 * knee[:, 1] + .5 * hip.mean(1) + .4 * potential,
        1.1 * knee[:, 1] + .5 * knee[:, 0] + .7 * hip.mean(1) + .5 * potential,
        .55 * knee.amin(1) + .9 * hip.mean(1) + 1.5 * potential + .4 * support), dim=1)
    scores += (real - cost - 20. * env.done)[:, None]
    # Keep a recovery lineage that favors present support over a previous brief touch.
    scores[:, 3] += .34 * env.duration[:, 0].clamp_max(18) + 1.5 * support * potential
    score = real + .3 * potential + .18 * fraction.mean(1) - 2. * (env.reason != 0)
    if settle:
        near_ground = (1. - gap.amax(1) / .02).clamp(0., 1.)
        unloaded = (height / .025).clamp(0., 1.) * near_ground
        roll_pitch_rate = e.qvel[:, 3:5].square().sum(1).sqrt()
        kinetic_cost = (roll_pitch_rate / 5.).square().clamp_max(4.)
        kinetic_cost += .6 * (-e.qvel[:, 2] / .35).clamp(0., 2.)
        usable = 1.8 * support * potential - unloaded * kinetic_cost
        scores += usable[:, None]
        scores[:, 3] += .6 * env.duration[:, 0].clamp_max(16)
        score += .4 * usable
    return scores, score, knee


def choose(scores, seat_count, width):
    streams = scores.reshape(-1, seat_count, scores.size(1))
    _, indices = streams.topk(width, dim=0)
    seats = torch.arange(seat_count, device=scores.device)
    return (indices * seat_count + seats[None, :, None]).transpose(1, 2).reshape(-1, seat_count)


@torch.inference_mode()
def run(args):
    factory = setup(args.inputs, args.out)
    model = new_policy()
    model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location="cuda")["model"])
    policy = closed_loop(model)
    n = args.worlds
    stress = "nominal" if args.replicas == 1 else "light"
    env = FieldEnv(factory, n, args.seed, "C", kind=torch.full((n,), 4, device="cuda"), stress=stress)
    e = env.e
    state = json.loads(args.witnesses.read_bytes())["3.7246_-3.68"]
    witness = next(row for row in state if row["target_mm"] == 20. and row["native_hold"]["contiguous_2wheel_ms"] >= 100)
    target = e.tensor(witness["native_qpos"])[[7, 8, 10, 11]]
    while not bool((e.phase > 0).all()):
        env.step(env.zero, 300)
        if bool(env.done.any()):
            raise RuntimeError("Invalid initial seated pose")
    start = e.qpos[:, [7, 8, 10, 11]].clone()
    rng = torch.Generator(device=env.device).manual_seed(args.seed)
    actions = e.qpos.new_zeros((n, args.segments, 6))
    previous = env.zero.clone()
    best = e.qpos.new_zeros((3, args.segments, 6))
    champion = e.qpos.new_full((3,), -torch.inf)
    replicas = args.replicas
    candidates = n // (3 * replicas)
    groups = env.ids // (3 * replicas)
    replicate = env.ids // 3 % replicas
    rounds = []
    archived = json.loads(args.baseline.read_bytes())
    seed_controls = e.tensor(archived["commands"])
    warm_controls = None
    if args.warm:
        warm = json.loads(args.warm.read_bytes())
        if warm["knot_ms"] != 10:
            raise ValueError("Refinement requires 10 ms archived requests")
        warm_controls = e.tensor(warm["best_controls"])
    for segment in range(args.segments):
        t = env.elapsed.float()
        direction = ((target[[0, 2]] - e.qpos[:, [7, 10]]) * e.plant.sign).sign()
        noise = torch.rand((candidates, 3, 6), generator=rng, device=env.device) * 2. - 1.
        noise = noise[groups, env.seat]
        biased = noise.clone()
        biased[:, [1, 4]] = -.65 + .5 * noise[:, [1, 4]]
        direction = direction.reshape(candidates, replicas, 3, 2)[:, 0][groups, env.seat]
        biased[:, [0, 3]] = -biased[:, [1, 4]] + direction * (.35 + .7 * noise[:, [0, 3]])
        proposal = (previous + .55 * noise).clamp(-1., 1.)
        if replicas == 1:
            choice = env.ids
        else:
            choice = groups
        proposal[choice % 4 == 0] = biased[choice % 4 == 0]
        proposal[choice % 4 == 1] = noise[choice % 4 == 1]
        mixed = choice % 4 == 2
        proposal[mixed] = torch.lerp(previous[mixed], biased[mixed], .65)
        proposal[choice % 8 == 3] = previous[choice % 8 == 3]
        action = proposal.clamp(-1., 1.)
        if segment == 0:
            # Include early hip-only and early knee-only actions in the same population.
            hip_only = (choice % 8 == 0).nonzero().flatten()[:, None]
            knee_only = (choice % 8 == 1).nonzero().flatten()[:, None]
            action[hip_only, [1, 4]] = 0.
            action[knee_only, [0, 3]] = -action[knee_only, [1, 4]]
        before = (t < 20)[:, None]
        freeze = (choice % 12 >= 9)[:, None] & before
        # Keep copies of the slow ramp seeds during the first two branch points.
        old = seed_controls[env.seat, (t * 10. / archived["knot_ms"]).long().clamp_max(seed_controls.size(1)-1)]
        action = torch.where(freeze, old, action)
        if warm_controls is not None:
            seed_tick = min(segment * args.window, warm_controls.size(1) - 1)
            seed_action = warm_controls[env.seat, seed_tick]
            if segment < args.prefix_windows:
                action = seed_action
            else:
                close = (seed_action + .27 * noise).clamp(-1., 1.)
                close_mask = choice % 4 == 0
                archived_mask = choice % 12 == 3
                action[close_mask] = close[close_mask]
                action[archived_mask] = seed_action[archived_mask]
        actions[:, segment] = action
        for _ in range(args.window):
            wheel, belly, other = e._contact_values()
            loaded = (wheel.amin(1) >= .12) & (wheel.sum(1) >= .55) & ~belly & ~other
            mix = stance_blend(env, e._clearance(), loaded, gate_stance=args.gate_stance)
            current = torch.lerp(action, policy(env.history.flatten(1), env), mix[:, None])
            env.step(current, 300)
        scores, value, fraction = metrics(env, target, start, args.settle)
        repeated = value.reshape(candidates, replicas, 3)
        leading = (.55 * repeated.mean(1) + .45 * repeated.amin(1)).max(0)
        champions = leading.indices * 3 * replicas + env.seat[:3]
        improved = leading.values > champion
        best = torch.where(improved[:, None, None], actions[champions], best)
        champion = torch.maximum(leading.values, champion)
        row = dict(window=segment + 1, elapsed_ms=(segment + 1) * args.window * 10,
                   eligible=int((env.longest[:, 0] >= 11).sum()), active=int((~env.done).sum()),
                   max_loaded_mm=float(env.peak.max() * 1000.),
                   max_low_ms=int((env.longest[:, 0] - 1).clamp_min(0).max() * 10),
                   best_both_knee_fraction=float(fraction.amin(1).max()))
        rounds.append(row)
        print(json.dumps(row), flush=True)
        save_json(args.out / "beam.json", dict(seed=args.seed, window_steps=args.window, rounds=rounds,
                                                controls=best.tolist(), command_period_ms=args.window * 10))
        if segment + 1 < args.prefix_windows:
            previous = action
            continue
        repeated = scores.reshape(candidates, replicas, 3, scores.size(1))
        robust = (.7 * repeated.mean(1) + .3 * repeated.amin(1)).flatten(0, 1)
        parents = choose(robust, 3, args.width)
        # Expand each candidate to its own full set of independently perturbed states.
        parents = ((parents[:, None, :] // 3 * replicas
                    + torch.arange(replicas, device=env.device)[None, :, None]) * 3
                   + env.seat[None, None, :3]).flatten()
        branch = (groups % (len(parents) // (3 * replicas)) * replicas + replicate) * 3 + env.seat
        source = parents[branch]
        state = env.capture(parents)
        for name in TRACKED:
            field = getattr(env, name)
            field.copy_(field[source])
        env.restore(env.ids, state, branch)
        actions = actions[source].clone()
        start, previous = start[source].clone(), action[source].clone()
    env.e.close()
    # Replay from full seated state without transferring any search states.
    # Integer action intervals reproduce the piecewise-constant input sampling.
    dense = best.repeat_interleave(args.window, dim=1)
    ramp = e.tensor([[190., 10.]] * 3)
    save_json(args.out / "prefix_search.json", dict(best_controls=dense.tolist(), best_ramp=ramp.tolist(),
                                                    knot_ms=10, rounds=[], gate_stance=args.gate_stance))
    qualify(args, factory, policy, dense, ramp, 1., archived)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "checkpoint", "witnesses", "baseline", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--worlds", type=int, default=6144)
    parser.add_argument("--segments", type=int, default=18)
    parser.add_argument("--window", type=int, default=9)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--replicas", type=int, default=1)
    parser.add_argument("--seed", type=int, default=298201)
    parser.add_argument("--qualification-seeds", type=int, nargs=2, default=(298301, 298303))
    parser.add_argument("--wheel-stiction-profile", type=Path)
    parser.add_argument("--warm", type=Path)
    parser.add_argument("--prefix-windows", type=int, default=0)
    parser.add_argument("--gate-stance", action="store_true",
                        help="Delay blending into the standing policy while the body is still tilted")
    parser.add_argument("--settle", action="store_true",
                        help="Prioritize low angular speed and arrest downward velocity after unloading")
    args = parser.parse_args()
    group_size = 3 * max(1, args.replicas)
    if (args.replicas < 1 or args.worlds % group_size or args.worlds // group_size < 4 * args.width
            or args.segments * args.window >= 190):
        parser.error("Use equal populations per seat with sufficient branches and at most 189 enabled steps")
    if not 0 <= args.prefix_windows < args.segments or (args.prefix_windows and args.warm is None):
        parser.error("A fixed prefix requires an archive and must leave part of the trajectory free")
    args.out.mkdir(parents=True, exist_ok=False)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)
