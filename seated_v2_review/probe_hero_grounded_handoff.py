"""Screen contact-preserving leg actions using paired seated Warp rollouts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hero_capture_balance_1208 import CaptureBalance
from hero_standing_feedback_1208 import state as capture_state
from screen_hero_grounded_checkpoints import SupportTrace, first_time, longest_ms
from train_hero_fold_1207 import arm, digest, ref_data, setup
from train_hero_grounded_cycle import GroundedRise, load_grounded_policy
from train_pure_rl import save_json


CASES = 36
LEG_AXES = (0, 1, 3, 4)


def profile(name, **settings):
    return dict(name=name, **settings)


def default_profiles():
    profiles = [profile("base"), profile("repeat")]
    for joint in ("hip", "knee"):
        for offset in (-.22, -.10, .10, .22):
            profiles.append(profile(f"left_{joint}_{offset:+.2f}", **{joint: offset}))
        profiles.append(profile(f"hold_left_{joint}", **{f"hold_{joint}": .5}))
    for offset in (-.35, .35):
        profiles.append(profile(f"left_wheel_{offset:+.2f}", wheel=offset))
        for knee in (-.16, .16):
            profiles.append(profile(f"left_knee_{knee:+.2f}_wheel_{offset:+.2f}", knee=knee, wheel=offset))
    return profiles


def configure(env, ck):
    env.parameter[:] = ck["control_parameters"]
    env.apply_control()
    env.e.ramp_s = ck["startup_ramp_ms"] * .001


def hold_position(env, action, axis, factor):
    e = env.e
    q = e._reported_positions(e.qpos[:, 7:])[:, axis]
    center = env.inner.reference[..., axis]
    scale = env.inner.scale[..., axis]
    target = ((q - center) / scale).clamp(-1., 1.)
    action[:, axis] += factor * (target - action[:, axis])


def soften_startup_knee(env, action, tick):
    hold_position(env, action, 1, .5 * max(0., min(1., (16 - tick) / 5.)))
    return action.clamp_(-1., 1.)


def axle_target_jacobian(env):
    plant = env.e.wheel_plant
    joints = [plant.joints[i] for i in LEG_AXES]
    centers = plant.geom_pos[:, plant.wheels].repeat_interleave(2, dim=1)
    lever = centers - plant.anchors[:, joints]
    derivative = torch.linalg.cross(plant.axes[:, joints], lever, dim=-1)
    derivative *= env.inner.scale[..., LEG_AXES, None]
    return derivative.reshape(env.n, 2, 2, 3)


def adjust(env, action, tick, options):
    blend = ((tick - options["start"]) / 3).clamp(0., 1.)
    blend *= ((options["end"] - tick) / 4).clamp(0., 1.)
    action[:, 3:] += blend[:, None] * options["motion"]
    hold_position(env, action, 3, blend * options["hold_hip"])
    hold_position(env, action, 4, blend * options["hold_knee"])
    e = env.e
    height = e._clearance()
    load, belly, other = e._contact_values()
    pitch = env.angles(e.qpos[:, 3:7])[:, 1]
    if options["use_extension"]:
        jacobian = axle_target_jacobian(env)[..., 2]
        risk = ((.40 - load) / .38).clamp(0., 1.)
        risk *= ((.080 - height) / .055).clamp(0., 1.)[:, None]
        requested = options["extension"] * risk * blend[:, None]
        downward = -requested[:, :, None] * jacobian / (jacobian.square().sum(2, keepdim=True) + .02**2)
        action[:, LEG_AXES] += downward.flatten(1).clamp(-.34, .34)
    brake_gate = ((tick - options["brake_start"]) / 4).clamp(0., 1.)
    brake_gate *= ((height - .018) / .024).clamp(0., 1.)
    brake_gate *= (load.amin(1) >= .06) & (load.sum(1) >= .40) & ~(belly | other)
    response = ((pitch + .06 * e.qvel[:, 4]) / .28).clamp(-1., 1.)
    action[:, (2, 5)] += (options["brake_gain"] * brake_gate * response)[:, None]
    return action.clamp_(-1., 1.)


def option_values(env, profiles, cases=CASES):
    lane = env.ids // cases
    def setting(name, default=0.):
        return env.e.tensor([p.get(name, default) for p in profiles])[lane]

    return dict(motion=torch.stack((setting("hip"), setting("knee"), setting("wheel")), dim=1),
                hold_hip=setting("hold_hip"), hold_knee=setting("hold_knee"),
                start=setting("start", 43), end=setting("end", 66),
                brake_start=setting("brake_start", 64), brake_gain=setting("brake_gain"),
                extension=.001*torch.stack((setting("right_mm"), setting("left_mm")), dim=1),
                use_extension=any("left_mm" in p or "right_mm" in p for p in profiles))


def ground_summary(rows, samples, seed, name):
    elapsed, enabled, guard, height, belly, other, r_gap, l_gap, r_load, l_load = samples[:, :, :10].transpose(2, 0, 1)
    active = (enabled > 0) & (guard == 0)
    off = ((r_gap > 8) & (r_load < .06)) | ((l_gap > 8) & (l_load < .06))
    supported = (active & (belly == 0) & (other == 0) & (r_gap <= 8) & (l_gap <= 8)
                 & (r_load >= .12) & (l_load >= .12) & (r_load + l_load >= .55))
    for index, row in enumerate(rows):
        row.update(rise15=bool((active[index] & (belly[index] == 0) & (height[index] >= 15)).any()),
                   high_peak_mm=float(np.where(supported[index], height[index], 0.).max()),
                   low_after_recontact_ms=longest_ms(elapsed[index], supported[index] & (height[index] >= 15)),
                   high_after_recontact_ms=longest_ms(elapsed[index], supported[index] & (height[index] >= 80)),
                   first_off_by_650_ms=first_time(elapsed[index], active[index] & off[index] & (elapsed[index] <= 650)))
    return dict(seed=seed, name=name, rise15=sum(p["rise15"] for p in rows),
                off_until_650=sum(p["first_off_by_650_ms"] is not None for p in rows),
                strict_low100=sum(p["low_ms"] >= 100 for p in rows),
                strict_high120=sum(p["high_ms"] >= 120 for p in rows),
                strict_high300=sum(p["high_ms"] >= 300 for p in rows),
                strict_high_max=max(p["high_ms"] for p in rows),
                supported_peak_mm=max(p["high_peak_mm"] for p in rows),
                supported_low100=sum(p["low_after_recontact_ms"] >= 100 for p in rows),
                high_max=max(p["high_after_recontact_ms"] for p in rows),
                max_stand=max(p["stand_ms"] for p in rows),
                guards=sum(p["guard_ms"] is not None for p in rows),
                cases=rows)


@torch.no_grad()
def replay(factory, reference, ck, actor, seed, profiles, fork, ticks, out, balance):
    torch.manual_seed(seed)
    trace = SupportTrace(out / f"seed_{seed}")
    origin = GroundedRise(factory, CASES, seed, reference)
    try:
        configure(origin, ck)
        trace.begin(origin)
        arm(origin, seed, on_step=lambda: trace.sample(origin, origin.e.phase > 0))
        for tick in range(fork):
            active = (origin.e.phase > 0) & ~origin.done
            action = actor.actor(origin.history.flatten(1))[0].tanh()
            origin.step(soften_startup_knee(origin, action, tick), ticks)
            trace.sample(origin, active)
        start = origin.capture(origin.ids)
        counters = {name: getattr(origin, name).clone()
                    for name in ("elapsed", "done", "reason", "duration", "longest")}
        at_fork = origin.history.clone()
    finally:
        origin.e.close()

    env = GroundedRise(factory, CASES * len(profiles), seed, reference)
    try:
        configure(env, ck)
        picks = env.ids % CASES
        env.restore(env.ids, start, picks)
        for name, value in counters.items():
            getattr(env, name).copy_(value[picks])
        if not torch.equal(env.history, at_fork[picks]):
            raise RuntimeError("The paired branches have different observation histories")
        env.init_geometry()
        trace.samples = [row[picks] for row in trace.samples]
        trace.seats = env.seat.cpu().numpy()
        options = option_values(env, profiles)
        capture = None
        if balance is not None:
            recipes = [p.get("capture", [0., 8., 0., 0.]) for p in profiles]
            caught = torch.zeros_like(env.done)
            capture = CaptureBalance(env, *balance, [p for p in recipes for _ in range(CASES)], caught)
            threshold = env.e.tensor([p.get("capture_mm", 10000.)*.001 for p in profiles])[env.ids // CASES]
            omega = env.e.tensor([p.get("capture_omega", 2.3) for p in profiles])[env.ids // CASES]
            started = torch.zeros_like(env.elapsed)
        for tick in range(fork, ticks):
            active = (env.e.phase > 0) & ~env.done
            action = actor.actor(env.history.flatten(1))[0].tanh()
            action = adjust(env, action, tick, options)
            if capture is not None:
                e = env.e
                current = capture_state(env)
                load, belly, other = e._contact_values()
                height = e._clearance()
                ready = (active & ~caught & (height >= threshold) & ~(belly | other)
                         & (load.amin(1) >= .09) & (load.sum(1) >= .50)
                         & (env.wheel_ground_gap().amax(1) <= .008) & (current[:, 5:7].abs().amax(1) <= .30)
                         & (current[:, 8:10].abs().amax(1) <= omega) & (current[:, 4].abs() <= .78))
                capture.arm_lanes(ready, current, height)
                started[ready] = env.elapsed[ready]
                action = capture.step(action, torch.where(caught, env.elapsed - started, 0))
            env.step(action, ticks)
            trace.sample(env, active)
            if tick % 30 == 0 and bool(env.done.all()):
                break
        report = trace.finish(seed)
        with np.load(trace.directory / f"seed_{seed}.npz") as archive:
            samples = archive["samples"]
        results = []
        for i, settings in enumerate(profiles):
            case_slice = slice(i * CASES, (i + 1) * CASES)
            summary = ground_summary(report["cases"][case_slice], samples[case_slice], seed, settings["name"])
            if capture is not None:
                summary["captures"] = int(caught[case_slice].sum())
            results.append(summary)
        return results
    finally:
        env.e.close()


def load_balance(root, plant):
    poses = {}
    frozen = json.loads((plant / "wheel_plant.json").read_text(encoding="utf-8"))
    for directory in ("stance_low_1208", "stance_aligned_1208", "supported_ascent_1208"):
        evidence = root / directory
        if json.loads((evidence / "wheel_plant.json").read_text(encoding="utf-8")) != frozen:
            raise ValueError(f"{directory} was generated with different physics")
        if directory != "supported_ascent_1208":
            values = json.loads((evidence / "poses.json").read_text(encoding="utf-8"))
            poses.update({row["height_mm"]: row for row in values})
    gains = json.loads((root / "supported_ascent_1208" / "fit.json").read_text(encoding="utf-8"))
    return [poses[gain["height_mm"]] for gain in gains], gains


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--seed", type=int, action="append", required=True)
    cli.add_argument("--profiles", type=Path)
    cli.add_argument("--ticks", type=int, default=135)
    cli.add_argument("--fork", type=int, default=42)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    plant = args.root / "motor_envelope_1208" / "candidate_frozen"
    ck = torch.load(args.checkpoint, map_location="cuda", weights_only=True)
    if ck["physics"] != digest(plant / "wheel_plant.json"):
        raise ValueError("The paired probe requires the checkpoint's frozen plant")
    factory = setup(plant, args.out)
    reference = ref_data(args.root / "calibration", "held")
    actor = load_grounded_policy(ck).eval()
    profiles = json.loads(args.profiles.read_text(encoding="utf-8-sig")) if args.profiles else default_profiles()
    balance = load_balance(args.root, plant) if any("capture_mm" in p for p in profiles) else None
    results = []
    for seed in args.seed:
        batch = replay(factory, reference, ck, actor, seed, profiles, args.fork, args.ticks, args.out, balance)
        results.extend(batch)
        save_json(args.out / "progress.json", dict(phase="evaluating", physics=ck["physics"][:12],
                                                 profiles=profiles, results=results, ticks=args.ticks))
        for row in batch:
            print({k: v for k, v in row.items() if k != "cases"}, flush=True)
    save_json(args.out / "progress.json", dict(phase="finished", physics=ck["physics"][:12],
                                             profiles=profiles, results=results, ticks=args.ticks))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
