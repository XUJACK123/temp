"""Test earlier and deeper folding with the existing Hero target controller."""

import argparse
from itertools import product
from pathlib import Path

import torch

from train_hero_fold_1207 import FoldEnv, arm, geometry, new_policy, ref_data, setup
from train_pure_rl import save_json


def programs():
    yield dict(start=100, end=101, time_factor=1., ahead=0., depth=1., empirical=0.)
    for (start, end), depth, empirical, (rate, ahead) in product(
            ((0, 49), (20, 54)), (1., 1.3, 1.6), (.25, .65, 1.), ((.8, 0.), (1., 4.))):
        yield dict(start=start, end=end, time_factor=rate, ahead=ahead,
                   depth=depth, empirical=empirical)


def configure_fold(env, recipe):
    for index, key in ((2, "time_factor"), (3, "ahead"), (4, "depth"), (8, "empirical")):
        env.parameter[:, index] = recipe[key]


def blend_fold(env, action, start, end):
    age = env.elapsed.float()
    weight = torch.minimum((age - start) / 5., (end - age) / 7.).clamp(0., 1.)
    weight = weight.square() * (3. - 2. * weight)
    if not bool(weight.any()):
        return action
    return action.lerp(env.targets(age), weight[:, None])


@torch.inference_mode()
def rollouts(factory, reference, actor, checkpoint, recipes, count, seed, ticks, *,
             capture=False):
    torch.manual_seed(seed)
    env = FoldEnv(factory, len(recipes) * count, seed, reference)
    env.e.ramp_s = checkpoint["startup_ramp_ms"] * .001
    try:
        env.parameter[:] = checkpoint["control_parameters"]
        env.apply_control()
        arm(env, seed)
        lanes = env.ids % count
        if len(recipes) > 1:
            env.restore(env.ids, env.capture(env.ids[:count]), lanes)
            env.init_geometry()

        def values(key):
            return env.e.tensor([row[key] for row in recipes]).repeat_interleave(count)

        start, end = values("start"), values("end")
        env.parameter[:, 2] = values("time_factor")
        env.parameter[:, 3] = values("ahead")
        env.parameter[:, 4] = values("depth")
        env.parameter[:, 8] = values("empirical")
        min_reach = env.peak.new_full((env.n,), .5)
        at_fold_gap = min_reach.clone()
        peak_fold_step = env.elapsed.new_zeros(env.n)
        records = []
        for _ in range(ticks):
            age = env.elapsed.float()
            history = env.history.flatten(1)
            raw = actor.actor(history)[0].tanh()
            action = blend_fold(env, raw, start, end)
            if capture:
                records.append((history.clone(), action.clone(), ~env.done & (age >= 0), age.clone()))
            env.step(action, ticks + 1)
            u, v, *_ = geometry(env)
            hub = u + v
            reach = hub.norm(dim=-1).amax(1)
            gap = (hub[:, 0, 0] - hub[:, 1, 0]).abs()
            improvement = (~env.done) & (env.elapsed >= 20) & (env.elapsed <= 57) & (reach < min_reach)
            min_reach.copy_(torch.where(improvement, reach, min_reach))
            at_fold_gap.copy_(torch.where(improvement, gap, at_fold_gap))
            peak_fold_step.copy_(torch.where(improvement, env.elapsed, peak_fold_step))
            if bool(env.done.all()):
                break
        duration = ((env.longest - 1).clamp_min(0) * 10).cpu()
        results = []
        for number, recipe in enumerate(recipes):
            cut = slice(number * count, (number + 1) * count)
            depth = min_reach[cut].cpu() * 1000.
            gap_mm = at_fold_gap[cut].cpu() * 1000.
            metrics = duration[cut]
            results.append(dict(program=recipe, seed=seed, n=count,
                shortest_leg_mm=depth.tolist(), gap_at_shortest_mm=gap_mm.tolist(),
                shortest_leg_ms=(peak_fold_step[cut] * 10).tolist(),
                median_reach_mm=float(depth.median()), median_gap_mm=float(gap_mm.median()),
                shallow=int(env.folded[cut].sum()), deep=int(env.deep_folded[cut].sum()),
                low100=int((metrics[:, 0] >= 100).sum()), low200=int((metrics[:, 0] >= 200).sum()),
                high1000=int((metrics[:, 1] >= 1000).sum()), stand3000=int((metrics[:, 2] >= 3000).sum()),
                peak_mm=(env.peak[cut] * 1000.).tolist(),
                low_ms=metrics[:, 0].tolist(), high_ms=metrics[:, 1].tolist(),
                terminal_ms=(env.elapsed[cut] * 10).tolist(), reasons=env.reason[cut].tolist()))
        if capture:
            frames = tuple(torch.stack(x, dim=1) for x in zip(*records, strict=True))
            return results, frames, env.deep_folded.clone()
        return results
    finally:
        env.e.close()


def rank(row):
    return (row["low200"], row["low100"], row["deep"], row["shallow"],
            -(row["median_reach_mm"] + .5 * row["median_gap_mm"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("inputs", "reference", "checkpoint", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    factory = setup(args.inputs, args.out)
    training = ref_data(args.reference, "train")
    held = ref_data(args.reference, "held")
    checkpoint = torch.load(args.checkpoint, map_location="cuda", weights_only=True)
    actor = new_policy()
    actor.load_state_dict(checkpoint["model"])
    actor.eval()
    recipes = list(programs())
    screen = rollouts(factory, training, actor, checkpoint, recipes, 9, 479131, 148)
    save_json(args.out / "screen.json", screen)
    # Keep a folding candidate even if a longer support burst favors another motion.
    deepest = max(screen[1:], key=lambda row: (row["deep"], row["shallow"],
                                               -row["median_reach_mm"]))
    best = max(screen[1:], key=rank)
    finalists = [recipes[0], best["program"]]
    if deepest["program"] != best["program"]:
        finalists.append(deepest["program"])
    report = []
    for seed in (479153, 479167):
        # Use identical world indices and sensor RNG streams for every finalist.
        pair = []
        for candidate in finalists:
            pair.extend(rollouts(factory, held, actor, checkpoint, [candidate], 18, seed, 170))
        report.append(pair)
        save_json(args.out / "heldout.json", report)
        print(seed, [(r["median_reach_mm"], r["shallow"], r["deep"], r["low100"],
                      max(r["low_ms"])) for r in pair], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
