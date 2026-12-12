"""Test a geometry-based low catch in the frozen simulator from complete seated starts."""

import argparse
import json
from pathlib import Path

import torch

from search_board_field_prefix import qualify, rollout
from train_board_field import FieldEnv, closed_loop, new_policy, report, setup
from train_pure_rl import save_json


def vertical_lever(plant):
    joints = [plant.joints[i] for i in (0, 1, 3, 4)]
    centers = plant.geom_pos[:, plant.wheels].repeat_interleave(2, dim=1)
    offset = centers - plant.anchors[:, joints]
    return torch.linalg.cross(plant.axes[:, joints], offset, dim=-1)[..., 2]


def motor_correction(e, leg_torque):
    knee = leg_torque[:, 1::2] * e.plant.linkage(e.qpos[:, 7:]) * e.plant.sign
    hip = leg_torque[:, 0::2] * e.plant.sign - knee
    correction = torch.zeros_like(e.qpos[:, 7:])
    correction[:, [0, 3]] = hip
    correction[:, [1, 4]] = knee
    return correction


def geometric_feedback(env, targets, feedforward, reference_pitch, gains, *, entered_steps=None, preload=False):
    e = env.e
    plant = e.wheel_plant
    target = gains[:, 0].round().long()
    kp = gains[:, 1:2] * e.tensor([24., 32., 24., 32.])
    blend = gains[:, 2]
    gap_gain = gains[:, 3:4]
    start = gains[:, 4].round().long()
    gate_gap = gains[:, 5]
    wheel_pitch_gain = gains[:, 6:7]
    latched = torch.zeros_like(env.done)
    entered = torch.zeros_like(env.elapsed)
    def adjust(current, base, wheel, height, _loaded):
        gap = current.wheel_ground_gap()
        support_started = height > .004
        if preload:
            support_started |= wheel.amax(1) >= .04
        near = (gap.amax(1) < gate_gap) & support_started & (current.elapsed >= start)
        begin = ~latched & near
        entered.copy_(torch.where(begin, current.elapsed, entered))
        if entered_steps is not None:
            enter = begin & (blend > 0.) & (entered_steps < 0)
            entered_steps.copy_(torch.where(enter, current.elapsed, entered_steps))
        latched.logical_or_(begin)
        ramp = ((current.elapsed - entered + 1) / 4.).clamp(0., 1.)
        mix = (latched * ramp * blend)[:, None]
        if preload:
            mix = torch.where((height <= .004)[:, None], mix.clamp_max(.30), mix)

        q = e.qpos[:, 7:]
        leg = (0, 1, 3, 4)
        correction = kp * (targets[target] - q[:, leg]) - .27 * kp.sqrt() * e.qvel[:, 6:][:, leg]
        # Lower the higher wheel through the existing actuators. Physics receives no extra body forces.
        gap_error = (gap - gap.amin(1, keepdim=True)).clamp(0., .035)
        downward = -(gap_gain * gap_error).repeat_interleave(2, dim=1)
        correction += (vertical_lever(plant) * downward).clamp(-6., 6.)
        motor = feedforward[target] + motor_correction(e, correction)
        output = torch.lerp(base, (motor / e.cap).clamp(-1., 1.), mix)
        pitch = current.angles(e.qpos[:, 3:7])[:, 1:2]
        tilt_rate = (pitch - reference_pitch[target, None] + .08 * e.qvel[:, 4:5]).clamp(-.5, .5)
        output[:, 2::3] = base[:, 2::3] + mix * wheel_pitch_gain * tilt_rate
        return output.clamp(-1., 1.)

    return adjust


def early_wheel_feedback(env, targets, feed, pitch, gains, *, entered_steps=None):
    e = env.e
    late_gains = gains.clone()
    late_gains[:, 4:6] = e.tensor([61., .045])
    posture = geometric_feedback(env, targets, feed, pitch, late_gains, entered_steps=entered_steps)
    previous_gap = env.wheel_ground_gap().clone()

    def adjust(current, base, wheel, height, loaded):
        gap = current.wheel_ground_gap()
        rising_gap = (gap - previous_gap).clamp(0., .010) * 5.
        previous_gap.copy_(gap)
        near = (current.elapsed >= gains[:, 4].round().long()) & (current.elapsed < 61) & (height < .035)
        excess = (gap + rising_gap - gap.amin(1, keepdim=True) - .002).clamp(0., .045)
        active = near & (excess.amax(1) > 0.) & (gains[:, 3] > 0.) & (gains[:, 2] > 0.)
        if entered_steps is not None:
            entered_steps.copy_(torch.where(active & (entered_steps < 0), current.elapsed, entered_steps))
        downward = -(gains[:, 2:4].prod(dim=1, keepdim=True) * excess).repeat_interleave(2, dim=1)
        joint = (vertical_lever(e.wheel_plant) * downward).clamp(-6., 6.)
        correction = (motor_correction(e, joint) / e.cap).clamp(-.35, .35)
        return (posture(current, base, wheel, height, loaded) + active[:, None] * correction).clamp(-1., 1.)

    return adjust


@torch.inference_mode()
def held_ablation(factory, policy, controls, best, targets, feed, pitch, seed, feedback):
    torch.manual_seed(seed)
    n = 72
    env = FieldEnv(factory, 3 * n, seed, "C", kind=torch.full((3 * n,), 4, device="cuda"))
    try:
        original = env.capture(env.ids[:n])
        env.restore(env.ids, original, env.ids % n)
        variant = env.ids // n
        gains = best[env.seat].clone()
        gains[variant == 0, 2] = 0.
        gains[variant == 1, 3] = 0.
        entry = torch.full_like(env.elapsed, -1)
        first_gaps = torch.full_like(env.e.qpos[:, :2], float("nan"))
        ramp = env.e.tensor([[190., 10.]]).expand(env.n, -1)

        def at_lift(current, _action, valid):
            first_frame = valid & (current.elapsed == current.first[:, 0])
            first_gaps.copy_(torch.where(first_frame[:, None], current.wheel_ground_gap(), first_gaps))

        rollout(env, policy, controls[env.seat], 1., ramp, gate_stance=True, demonstration=at_lift,
                adjust_action=feedback(env, targets, feed, pitch, gains, entered_steps=entry))
        row = report(env)
        result = {}
        for arm, name in enumerate(("archived", "pose_only", "pose_and_wheel_gap")):
            seats = []
            for seat in range(3):
                ids = list(range(arm * n + seat, (arm + 1) * n, 3))
                durations = [row["low_ms"][i] for i in ids]
                gaps = first_gaps[ids]
                gaps = gaps[torch.isfinite(gaps).all(1)]
                active = entry[ids]
                active = active[active >= 0]
                seats.append(dict(lift=sum(row["lift"][i] for i in ids), n=len(ids),
                                  max_hold_ms=max(durations), hold100=sum(ms >= 100 for ms in durations),
                                  feedback_activated=len(active),
                                  median_feedback_start_ms=float(active.float().median()) * 10 if len(active) else None,
                                  median_lift_wheel_gap_mm=(1000. * gaps.median(0).values).tolist() if len(gaps) else None))
            result[name] = seats
        return dict(seed=seed, arms=result)
    finally:
        env.e.close()


@torch.inference_mode()
def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    factory = setup(args.inputs, args.out)
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cuda")
    model = new_policy()
    model.load_state_dict(checkpoint["model"])
    policy = closed_loop(model)
    archive = json.loads(args.archive.read_bytes())
    if archive["knot_ms"] != 10:
        raise ValueError("Expected a 10 ms full-seated reference")

    torch.manual_seed(args.seed)
    n, repeats = args.worlds, 4
    groups = n // (3 * repeats)
    env = FieldEnv(factory, n, args.seed, "C", kind=torch.full((n,), 4, device="cuda"))
    e = env.e
    poses = json.loads(args.poses.read_bytes())["3.7246_-3.68"]
    source = [next(row for row in poses if row["target_mm"] == height) for height in (20, 30)]
    if any(row["native_hold"]["contiguous_2wheel_ms"] < 500 for row in source):
        raise ValueError("The geometric catch requires verified supported poses")
    if args.extra_poses:
        additional = json.loads(args.extra_poses.read_bytes())
        for height in (20, 30):
            choices = [row for rows in additional.values() for row in rows if row["target_mm"] == height
                       and row.get("native_hold", {}).get("contiguous_2wheel_ms", 0) >= 500
                       and row["native_hold"]["min_clearance_mm"] >= 15.]
            if not choices:
                raise ValueError(f"No verified additional hold at {height} mm")
            lower_tilt = min(choices, key=lambda row: row["native_hold"]["peak_tilt_deg"])
            reserved_torque = min(choices, key=lambda row: max(map(abs, row["required_motor_nm"])))
            source.append(lower_tilt)
            if reserved_torque is not lower_tilt:
                source.append(reserved_torque)
    poses = e.tensor([row["native_hold"]["settled_qpos"] for row in source])
    targets = poses[:, [7, 8, 10, 11]]
    pitch = env.angles(poses[:, 3:7])[:, 1]
    feed = e.tensor([row["required_motor_nm"] for row in source])
    save_json(args.out / "target_poses.json", source)
    controls = e.tensor(archive["best_controls"])
    routes = torch.stack((controls[:1].expand_as(controls), controls))
    ramp = e.tensor([[190., 10.]]).expand(n, -1)
    group = env.ids // (3 * repeats)
    original_cases = env.ids[:3 * repeats]
    original = env.capture(original_cases)
    lo = e.tensor([0., .20, 0., 0., 56., .012, -.8])
    hi = e.tensor([len(source) - 1, 1.35, .95, 2600., 118., .045, .8])
    if args.preload_feedback:
        lo[2], lo[4] = .08, 52.
        hi[2], hi[4], hi[5] = .62, 79., .055
    if args.early_wheel_planting:
        lo[2], lo[4], lo[5] = .08, 25., .045
        hi[2], hi[3], hi[4] = .75, 4400., 38.

    def feedback(current, targets, feed, pitch, gains, *, entered_steps=None):
        if args.early_wheel_planting:
            return early_wheel_feedback(current, targets, feed, pitch, gains, entered_steps=entered_steps)
        return geometric_feedback(current, targets, feed, pitch, gains, entered_steps=entered_steps,
                                  preload=args.preload_feedback)
    best_score = torch.full_like(e.qpos[0, :3], -torch.inf)
    best_params = ((lo + hi) * .5).repeat(3, 1)
    best_routes = torch.zeros_like(env.seat[:3])
    history = []

    for iteration in range(args.rounds):
        env.reset(env.ids)
        env.restore(env.ids, original, env.ids % len(original_cases))
        params = lo + torch.rand((groups, 3, len(lo)), device=env.device, generator=env.rng) * (hi - lo)
        route = torch.randint(2, (groups, 3), generator=env.rng, device=env.device)
        params[0], route[0] = best_params, best_routes
        params[1:3] = best_params
        params[1, :, 2] = 0.  # Archived prelude only.
        params[2, :, 3] = 0.  # Same pose-target gains, without gap correction.
        route[1:3] = best_routes
        if iteration:
            params[3:groups // 2] = (best_params + .45 * (params[3:groups // 2] - (lo + hi) / 2)).clamp(lo, hi)
        applied = params[group, env.seat]
        commands = routes[route[group, env.seat], env.seat]
        quality = rollout(env, policy, commands, 1., ramp, load_transfer=True, loaded_clearance=True,
                          gate_stance=True,
                          adjust_action=feedback(env, targets, feed, pitch, applied))
        paired = quality.reshape(groups, repeats, 3)
        value = .5 * paired.mean(1) + .5 * paired.amin(1)
        leader = value.max(0)
        improve = leader.values > best_score
        best_score = torch.maximum(best_score, leader.values)
        best_params = torch.where(improve[:, None], params[leader.indices, env.seat[:3]], best_params)
        best_routes = torch.where(improve, route[leader.indices, env.seat[:3]], best_routes)
        stats = report(env)
        row = dict(round=iteration + 1, worlds=n, low100=sum(ms >= 100 for ms in stats["low_ms"]),
                   max_hold_ms=max(stats["low_ms"]), max_height_mm=max(stats["peak_mm"]),
                   matched_reference_and_pose_only=[stats["low_ms"][i * len(original_cases):(i + 1) * len(original_cases)]
                                                    for i in (0, 1, 2)])
        history.append(row)
        save_json(args.out / "geometry_search.json", dict(rounds=history, gains=best_params.tolist(),
                                                          route=best_routes.tolist()))
        print(json.dumps(row), flush=True)
    selected = routes[best_routes, env.seat[:3]]
    env.e.close()
    ablation = held_ablation(factory, policy, selected, best_params, targets, feed, pitch, args.seed + 34, feedback)
    save_json(args.out / "ablation.json", ablation)
    args.gate_stance = True
    qualify(args, factory, policy, selected, ramp[:3], 1., json.loads(args.baseline.read_bytes()),
            feedback=lambda current: feedback(current, targets, feed, pitch, best_params[current.seat]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "checkpoint", "archive", "poses", "baseline", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--worlds", type=int, default=576)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=304103)
    parser.add_argument("--qualification-seeds", type=int, nargs=2, default=(304211, 304219))
    parser.add_argument("--wheel-stiction-profile", type=Path)
    parser.add_argument("--extra-poses", type=Path,
                        help="Add dynamically verified poses from a native forward-lean screen")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preload-feedback", action="store_true",
                      help="Allow bounded feedback while the belly and a wheel still share the load")
    mode.add_argument("--early-wheel-planting", action="store_true",
                      help="Address differential wheel lift before the torso starts rising")
    args = parser.parse_args()
    if args.worlds < 144 or args.worlds % 12:
        parser.error("Use at least 12 controller variants across four clones and three seats")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)
