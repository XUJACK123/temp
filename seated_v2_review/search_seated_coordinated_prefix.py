"""Search coordinated six-channel requests before and through initial seated load transfer."""

import argparse
import json
from pathlib import Path

import torch

from probe_seated_contact_mpc import restore, snapshot
from search_board_field_prefix import qualify, rollout
from train_board_field import FieldEnv, closed_loop, new_policy, report, setup
from train_pure_rl import save_json


@torch.inference_mode()
def settled_starts(factory, seed, n):
    torch.manual_seed(seed)
    env = FieldEnv(factory, n, seed, "C", kind=torch.full((n,), 4, device="cuda"))
    try:
        for tick in range(140):
            if bool((env.e.phase > 0).all()):
                return snapshot(env, env.ids), tick
            env.step(env.zero, 225)
        raise RuntimeError("Some search starts did not enable after the nominal zero-output settle")
    finally:
        env.e.close()


def smooth_design(t, knots):
    controls = len(knots) - 1
    index = torch.searchsorted(knots, t.contiguous(), right=True).sub(1).clamp(0, controls - 1)
    alpha = ((t - knots[index]) / (knots[index + 1] - knots[index])).clamp(0., 1.)
    alpha = alpha.square() * (3. - 2. * alpha)
    basis = torch.zeros(len(t), len(knots), device=t.device)
    basis.scatter_(1, index[:, None], (1. - alpha)[:, None])
    basis.scatter_(1, index[:, None] + 1, alpha[:, None])
    return basis[:, :controls]


@torch.inference_mode()
def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    factory = setup(args.inputs, args.out)
    model = new_policy()
    model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location="cuda")["model"])
    policy = closed_loop(model)
    archive = json.loads(args.archive.read_bytes())
    if archive["knot_ms"] != 10:
        raise ValueError("Expected a 10 ms archived prefix")
    replicas = 4
    per_variant = 3 * replicas
    groups = args.worlds // per_variant
    initial, settled_ticks = settled_starts(factory, args.seed, per_variant)
    env = FieldEnv(factory, args.worlds, args.seed, "C", kind=torch.full((args.worlds,), 4, device="cuda"))
    try:
        e = env.e
        archived = e.tensor(archive["best_controls"])
        route = json.loads(args.path_selection.read_bytes())["route"]
        choose = torch.tensor(route, device=env.device, dtype=torch.bool)
        base = torch.where(choose[:, None, None], archived, archived[:1].expand_as(archived))
        t = torch.arange(base.size(1), device=env.device, dtype=base.dtype) * 10.
        basis = smooth_design(t, e.tensor([0., 90., 200., 320., 460., 625., 780.]))
        group = env.ids // per_variant
        slots = env.ids % per_variant
        ramp = e.tensor([[190., 10.]]).repeat(3, 1)
        center = torch.zeros(3, basis.size(1), 6, device=env.device)
        winner = center.clone()
        best_score = torch.full((3,), -torch.inf, device=env.device)
        history = []
        generator = torch.Generator(device=env.device).manual_seed(args.seed + 1)

        for iteration in range(args.rounds):
            restore(env, env.ids, initial, slots)
            noise = torch.randn((groups, *center.shape), device=env.device, generator=generator)
            gain = max(.19, .64 * .73 ** iteration)
            proposals = (center + gain * noise).clamp(-1.6, 1.6)
            proposals[0] = winner
            proposals[1].zero_()
            # Keep some broad signed samples while retaining the current best profile.
            proposals[2:groups // 5] = (.9 * noise[2:groups // 5]).clamp(-1.6, 1.6)
            modified = (base + torch.einsum("tf,gsfc->gstc", basis, proposals)).clamp(-1., 1.)
            controls = modified[group, env.seat]
            deepest = torch.zeros_like(e.qpos[:, 8])

            def measure(current, _action, valid):
                in_window = valid & (current.elapsed <= 72)
                deepest.copy_(torch.minimum(deepest, torch.where(in_window, e.qpos[:, 8], 0.)))

            outcome = rollout(env, policy, controls, 1., ramp[env.seat], load_transfer=True,
                              loaded_clearance=True, gate_stance=True, demonstration=measure)
            crossed = deepest < -2.74
            outcome += 21. * crossed + 12. * ((-deepest - 2.64) / .19).clamp(0., 1.)
            paired = outcome.reshape(groups, replicas, 3)
            robust = .55 * paired.mean(1) + .45 * paired.amin(1)
            top = robust.topk(8, dim=0)
            seats = env.seat[:3]
            change = top.values[0] > best_score
            winner = torch.where(change[:, None, None], proposals[top.indices[0], seats], winner)
            best_score = torch.maximum(best_score, top.values[0])
            center = .70 * winner + .30 * proposals[top.indices, seats].mean(0)
            row = report(env)
            result = dict(round=iteration + 1, worlds=args.worlds, best_robust_score=best_score.tolist(),
                          crossed_by_seat=[int(crossed[i::3].sum()) for i in range(3)],
                          deepest_rad=[float(deepest[i::3].min()) for i in range(3)],
                          max_hold_ms=max(row["low_ms"]), hold100=sum(ms >= 100 for ms in row["low_ms"]))
            history.append(result)
            selected = (base + torch.einsum("tf,sfc->stc", basis, winner)).clamp(-1., 1.)
            save_json(args.out / "coordinated_search.json", dict(rounds=history, settle_ms=settled_ticks * 10,
                                                                 knot_ms=10, best_controls=selected.tolist()))
            print(json.dumps(result), flush=True)
    finally:
        env.e.close()
    args.gate_stance = True
    qualify(args, factory, policy, selected, ramp, 1., json.loads(args.baseline.read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "checkpoint", "archive", "path_selection", "baseline", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--worlds", type=int, default=1536)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=305113)
    parser.add_argument("--qualification-seeds", type=int, nargs=2, default=(305211, 305219))
    parser.add_argument("--wheel-stiction-profile", type=Path)
    args = parser.parse_args()
    if args.worlds < 192 or args.worlds % 12 or args.rounds <= 0:
        parser.error("Use a positive search budget and at least 16 variants over twelve paired starts")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)
