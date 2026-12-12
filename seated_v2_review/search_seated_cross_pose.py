"""Compare archived take-off motions across the three actual seated templates."""

import argparse
from itertools import product
import json
from pathlib import Path

import torch

from probe_seated_contact_mpc import restore
from search_board_field_prefix import qualify, rollout
from search_seated_coordinated_prefix import settled_starts
from train_board_field import FieldEnv, closed_loop, new_policy, setup
from train_pure_rl import save_json


def retime(commands, multipliers, start=0):
    time = torch.arange(commands.shape[1], device=commands.device)
    source = torch.where(time[None, :] > start, start + (time - start) * multipliers[:, None], time[None, :])
    lo = source.long().clamp_max(commands.shape[1] - 2)
    batch = torch.arange(len(commands), device=commands.device)[:, None]
    weight = (source - lo).clamp(0., 1.)[:, :, None]
    return torch.lerp(commands[batch, lo], commands[batch, lo + 1], weight)


def archived_options(original):
    sources = [
        ("seat_1", original[0]),
        ("seat_2", original[1]),
        ("seat_3", original[2]),
        ("seat_1_25pct_seat_3", torch.lerp(original[0], original[2], .25)),
        ("seat_1_75pct_seat_3", torch.lerp(original[0], original[2], .75)),
    ]
    profiles = [(name, speed, commands) for name, commands in sources for speed in (.90, .95, 1., 1.05, 1.10)]
    options = torch.cat((original[None, :, :, :], retime(
        torch.stack([row[2] for row in profiles]),
        original.new_tensor([row[1] for row in profiles]),
    )[:, None, :, :].expand(-1, 3, -1, -1)))
    names = [("seat_specific_reference", 1.), *((row[0], row[1]) for row in profiles)]
    return options, names


def phase_options(original, selected):
    options, _ = archived_options(original)
    seats = torch.arange(3, device=original.device)
    previous = options[original.new_tensor(selected, dtype=torch.long), seats]
    # Resample the six requests only after the initial approach, with shared timing across sides.
    ratios = [(1., 1., 1.), *(p for p in product((.84, 1., 1.16), repeat=3) if p != (1., 1., 1.))]
    data = previous.transpose(1, 2).reshape(18, previous.shape[1], 1)
    variants = []
    for triplet in ratios:
        speed = original.new_tensor(triplet).repeat(6)
        variants.append(retime(data, speed, start=60).reshape(3, 6, -1).transpose(1, 2))
    names = [("hip_knee_wheel", ratio) for ratio in ratios]
    return torch.stack(variants), names, previous


@torch.inference_mode()
def run(args):
    source = json.loads(args.archive.read_bytes())
    if source["knot_ms"] != 10:
        raise ValueError("Expected archived requests sampled every 10 ms")
    args.out.mkdir(parents=True, exist_ok=False)
    factory = setup(args.inputs, args.out)
    model = new_policy()
    model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location="cuda")["model"])
    policy = closed_loop(model)
    original = torch.as_tensor(source["best_controls"], device="cuda", dtype=torch.float32)
    if original.ndim != 3 or original.shape[0] != 3 or original.shape[2] != 6:
        raise ValueError("Expected one six-channel profile per seated template")
    if args.refine:
        prior = json.loads(args.refine.read_bytes())
        options, names, control = phase_options(original, prior["selected"])
    else:
        options, names = archived_options(original)
        control = original
    width = 72
    initial, settle = settled_starts(factory, args.seed, width)
    n = len(options) * width
    env = FieldEnv(factory, n, args.seed, "C", kind=torch.full((n,), 4, device="cuda"))
    try:
        restore(env, env.ids, initial, env.ids % width)
        ramp = env.e.tensor([[190., 10.]]).repeat(3, 1)
        values = rollout(env, policy, options[env.ids // width, env.seat], 1., ramp[env.seat],
                         gate_stance=True, load_transfer=True, loaded_clearance=True)
        holds = (env.longest[:, 0] - 1).clamp_min(0).reshape(len(options), width // 3, 3)
        values = values.reshape_as(holds)
        scores = ((holds >= 10).sum(1) * 1e6 + (holds >= 3).sum(1) * 1e3 + values.mean(1))
        selected = scores.argmax(0)
        by_seat = []
        for (name, speed), windows in zip(names, holds.tolist(), strict=True):
            arms = list(zip(*windows, strict=True))
            by_seat.append(dict(profile=name, speed=speed, longest_ms=[10 * max(row) for row in arms],
                                support_30ms=[sum(x >= 3 for x in row) for row in arms],
                                support_100ms=[sum(x >= 10 for x in row) for row in arms]))
        winners = [by_seat[i] for i in selected.tolist()]
        save_json(args.out / "cross_pose.json", dict(settle_steps=settle, seed=args.seed, arms=by_seat,
                                                    selected=selected.tolist(), selected_arms=winners,
                                                    refine_from=args.refine.name if args.refine else None))
        print(dict(selected=selected.tolist(), selected_arms=winners), flush=True)
        picked = options[selected, torch.arange(3, device=env.device)]
    finally:
        env.e.close()

    args.gate_stance = True
    args.baseline_gate_stance = True
    baseline = dict(commands=control.tolist(), knot_ms=10, ramp=ramp.tolist())
    qualify(args, factory, policy, picked, ramp, 1., baseline)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "checkpoint", "archive", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seed", type=int, default=306513)
    parser.add_argument("--qualification-seeds", type=int, nargs=2, default=(306611, 306619))
    parser.add_argument("--refine", type=Path, help="refine the selected cross-template motions after 600 ms")
    parser.add_argument("--wheel-stiction-profile", type=Path)
    arguments = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(arguments)
