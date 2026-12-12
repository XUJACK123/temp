"""Screen simulated wheel-load feedback for keeping both wheels loaded after take-off."""

import argparse
from itertools import product
import json
from pathlib import Path

import torch

from probe_seated_contact_mpc import restore
from search_board_field_prefix import qualify, rollout
from search_seated_coordinated_prefix import settled_starts
from search_seated_cross_pose import archived_options
from search_seated_geometry_catch import motor_correction, vertical_lever
from train_board_field import FieldEnv, closed_loop, new_policy, setup
from train_pure_rl import save_json


def load_feedback(env, options, *, activation=None):
    preload, vertical_gain, balance_gain, threshold = options[:, :4].unbind(1)
    filtered = torch.zeros_like(env.e.qpos[:, :2])
    integral = torch.zeros_like(threshold)
    latched = torch.zeros_like(env.done)
    wheel_pitch_anchor = torch.zeros_like(threshold)
    wheel_pitch_latched = torch.zeros_like(env.done)

    def control(current, base, wheel, height, _loaded):
        raw = wheel.clamp(0., 1.2)
        filtered.lerp_(raw, .55)
        wheel_gap = current.wheel_ground_gap()
        local = ((current.elapsed >= 71) & (current.elapsed < 155)
                 & (wheel_gap.amax(1) <= .006) & (height <= .090))
        minimum_height = threshold
        if options.shape[1] == 6:
            integral_gain, fall_band = options[:, 4:].unbind(1)
            minimum_height = threshold - fall_band * latched
            latched.copy_(local & (height >= minimum_height))
        engaged = local & (height >= minimum_height)
        taper = ((height - minimum_height) / .006).clamp(0., 1.)
        deficit = (.68 - filtered.sum(1)).clamp(0., .50)
        imbalance = (filtered.flip((1,)) - filtered).clamp(0., .32)
        downward = preload[:, None] + vertical_gain[:, None] * deficit[:, None] + balance_gain[:, None] * imbalance
        if options.shape[1] == 6:
            error = .68 - filtered.sum(1)
            integral.copy_(torch.where(engaged, (.94 * integral + .01 * error).clamp(0., .08), 0.))
            downward = downward + (integral_gain * integral)[:, None]
        # Jz maps a joint rate to global wheel-center vertical speed. Multiply by a desired downward force.
        joint_effort = (-vertical_lever(current.e.wheel_plant) * downward.repeat_interleave(2, dim=1)).clamp(-8., 8.)
        offset = (motor_correction(current.e, joint_effort) / current.e.cap).clamp(-.45, .45)
        offset *= (engaged * taper)[:, None]
        if options.shape[1] == 7:
            rate_gain, pitch_step, wheel_cap = options[:, 4:].unbind(1)
            angle = current.angles(current.e.qpos[:, 3:7])[:, 1]
            rolling = local & (height >= .012) & (wheel.amin(1) >= .035) & (current.elapsed >= 78)
            wheel_pitch_anchor.copy_(torch.where(rolling & ~wheel_pitch_latched, angle, wheel_pitch_anchor))
            wheel_pitch_latched.logical_or_(rolling)
            error = (angle - wheel_pitch_anchor + pitch_step).clamp(-.25, .25)
            request = (rate_gain * (current.e.qvel[:, 4] + 8. * error)).clamp(-wheel_cap, wheel_cap)
            offset[:, 2::3] += (rolling * request)[:, None]
        if activation is not None:
            activation.logical_or_(((current.e.phase > 0) & ~current.done) & (offset.abs().amax(1) > .01))
        return (base + offset).clamp(-1., 1.)

    return control


@torch.inference_mode()
def run(args):
    archive = json.loads(args.archive.read_bytes())
    if archive["knot_ms"] != 10:
        raise ValueError("Expected archived requests every 10 ms")
    selection = json.loads(args.cross_pose.read_bytes())["selected"]
    args.out.mkdir(parents=True, exist_ok=False)
    factory = setup(args.inputs, args.out)
    model = new_policy()
    model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location="cuda")["model"])
    policy = closed_loop(model)
    original = torch.as_tensor(archive["best_controls"], device="cuda", dtype=torch.float32)
    profiles, _ = archived_options(original)
    controls = profiles[torch.as_tensor(selection, device="cuda"), torch.arange(3, device="cuda")]
    parent = None
    if args.refine:
        rows = json.loads(args.refine.read_bytes())["selected_arms"]
        parent = original.new_tensor([[row["preload_n"], row["common_n_per_fraction"],
                                      row["differential_n_per_fraction"], .001 * row["activate_height_mm"]]
                                     for row in rows])
        if args.wheel_pitch:
            labels = [(0., 0., 0.), *product((-.13, -.075, -.035, .035, .075, .13), (0., .10), (.45, .80))]
            wheel = original.new_tensor(labels)[:, None, :].expand(-1, 3, -1)
            options = torch.cat((parent[None].expand(len(labels), -1, -1), wheel), dim=2)
        else:
            labels = [(1., 0., 0.), *(row for row in product(
                (.85, 1., 1.15), (0., 650., 1450.), (0., .006)) if row != (1., 0., 0.))]
            scale = original.new_tensor(labels)
            options = torch.cat((scale[:, None, :1] * parent[None, :, :3],
                                 parent[None, :, 3:4].expand(len(labels), -1, -1),
                                 scale[:, None, 1:].expand(-1, 3, -1)), dim=2)
        width = 72
    else:
        labels = [(0., 0., 0., .014)]
        labels.extend((preload, common, differential, height)
                      for preload, common, differential, height in product(
                          (0., 28., 55.), (0., 135.), (0., 150., 300.), (.007, .014))
                      if preload or common or differential)
        options = original.new_tensor(labels)[:, None, :].expand(-1, 3, -1)
        width = 48
    initial, settle = settled_starts(factory, args.seed, width)
    n = len(options) * width
    env = FieldEnv(factory, n, args.seed, "C", kind=torch.full((n,), 4, device="cuda"))
    try:
        restore(env, env.ids, initial, env.ids % width)
        ramp = env.e.tensor([[190., 10.]]).repeat(3, 1)
        activation = torch.zeros_like(env.done)
        scores = rollout(env, policy, controls[env.seat], 1., ramp[env.seat], gate_stance=True,
                         load_transfer=True, loaded_clearance=True,
                         adjust_action=load_feedback(env, options[env.ids // width, env.seat], activation=activation))
        hold = (env.longest[:, 0] - 1).clamp_min(0).reshape(len(options), width // 3, 3)
        brief = (hold >= 3).sum(1)
        eligible = (hold >= 10).sum(1)
        merit = 1e6 * eligible + 1e3 * brief + scores.reshape_as(hold).mean(1)
        selected = merit.argmax(0)
        used = activation.reshape(len(options), width // 3, 3).sum(1)
        arms = [dict(parameters=values, screen_option=label, longest_ms=longest, support_30ms=short,
                     support_100ms=long, activated=acted)
                for values, label, longest, short, long, acted in zip(
                    options.tolist(), labels, (10 * hold.amax(1)).tolist(), brief.tolist(),
                    eligible.tolist(), used.tolist(), strict=True)]
        winners = [arms[i] for i in selected.tolist()]
        save_json(args.out / "wheel_load_screen.json", dict(seed=args.seed, settle_steps=settle,
                                                            cases_per_seat=width // 3, selected=selected.tolist(),
                                                            arms=arms, selected_arms=winners))
        print(dict(selected=selected.tolist(), selected_arms=winners), flush=True)
    finally:
        env.e.close()
    args.gate_stance = True
    args.baseline_gate_stance = True
    base = dict(commands=controls.tolist(), knot_ms=10, ramp=ramp.tolist())
    baseline_feedback = None if parent is None else lambda current: load_feedback(current, parent[current.seat])
    qualify(args, factory, policy, controls, ramp, 1., base,
            feedback=lambda current: load_feedback(current, options[selected[current.seat], current.seat]),
            baseline_feedback=baseline_feedback)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "checkpoint", "archive", "cross_pose", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seed", type=int, default=306913)
    parser.add_argument("--qualification-seeds", type=int, nargs=2, default=(307011, 307019))
    parser.add_argument("--wheel-stiction-profile", type=Path)
    parser.add_argument("--refine", type=Path, help="test load feedback with accumulation and height hysteresis")
    parser.add_argument("--wheel-pitch", action="store_true", help="test wheel response while retaining leg feedback")
    arguments = parser.parse_args()
    if arguments.wheel_pitch and not arguments.refine:
        parser.error("--wheel-pitch requires --refine")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(arguments)
