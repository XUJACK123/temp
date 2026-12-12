"""Reconstruct the documented stand-up and repair its two contact losses."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp

from hero_capture_balance_1208 import CaptureBalance
from hero_standing_feedback_1208 import state as capture_state
from probe_hero_grounded_handoff import (
    LEG_AXES, adjust, axle_target_jacobian, configure, ground_summary, hold_position, load_balance, option_values,
)
from screen_hero_grounded_checkpoints import SupportTrace
from train_hero_fold_1207 import FoldEnv, arm, digest, ref_data, setup
from train_pure_rl import save_json


def profiles(early_only):
    cases = [{"name": "archive"}, {"name": "archive_repeat"}]
    for hold, end in product((.25, .40, .55, .70, .85), (12, 16, 21)):
        cases.append(dict(name=f"knee_{hold}_{end}", early=hold, early_end=end))
    if early_only:
        return cases
    for hold, legs, window in product((.4, .55, .7), ((8, 12), (12, 20), (16, 26)), ((50, 68), (55, 73), (57, 78))):
        left, right = legs
        start, end = window
        cases.append(dict(name=f"down_{hold}_{left}_{right}_{start}_{end}", early=hold, early_end=16,
                          left_mm=left, right_mm=right, start=start, end=end))
    for hold, joint, offset in product((.4, .55, .7), ("hip", "knee", "wheel"), (-.18, .18)):
        cases.append(dict(name=f"late_{hold}_{joint}_{offset}", early=hold, early_end=16,
                          start=53, end=73, **{joint: offset}))
    return cases


def action_for_tape(env, reference, tick, options, early_options, timing):
    phase = torch.full_like(timing["early"], tick)
    for start, end, slow in timing["retime"]:
        phase -= torch.minimum((tick - start).clamp_min(0.), end - start) * slow
    before = phase.long().clamp(0, len(reference)-2)
    action = reference[before].lerp(reference[before+1], (phase-before).clamp(0., 1.)[:, None])
    early_blend = ((timing["early_end"] - tick) / 5).clamp(0., 1.)
    hold_position(env, action, 1, timing["early"] * early_blend)
    hold_position(env, action, 0, timing["early_hip"] * early_blend)
    if early_options is not None and tick < 30:
        action = adjust(env, action, tick, early_options)
    return adjust(env, action, tick, options)


def project_floor(env, action, tick, projection):
    e = env.e
    gate = ((tick - projection["start"]) / 4).clamp(0., 1.)
    gate *= ((projection["end"] - tick) / 6).clamp(0., 1.)
    gate *= projection["gain"]
    height = e._clearance()
    gate *= ((projection["ceiling"] - height) / .025).clamp(0., 1.)
    jacobian = axle_target_jacobian(env)
    front, down = jacobian[..., 0], jacobian[..., 2]
    q = e._reported_positions(e.qpos[:, 7:])[:, LEG_AXES]
    normalized = (q - env.inner.reference[..., LEG_AXES]) / env.inner.scale[..., LEG_AXES]
    target = (action[:, LEG_AXES] - normalized).reshape(env.n, 2, 2)
    lever = e.wheel_plant.geom_pos[:, e.wheel_plant.wheels] - e.qpos[:, None, :3]
    world_spin = torch.bmm(env.rotation(e.qpos[:, 3:7]), e.qvel[:, 3:6, None]).squeeze(2)
    base_vz = e.qvel[:, 2, None] + torch.linalg.cross(world_spin[:, None, :], lever, dim=2)[..., 2]
    predicted = env.wheel_ground_gap() + projection["lead"][:, None] * base_vz
    predicted += projection["response"][:, None] * (down * target).sum(2)
    error = (predicted - projection["gap"][:, None]).clamp_min(0.)
    direction = down - projection["forward"][:, None, None] * (
        (front * down).sum(2, keepdim=True) / (front.square().sum(2, keepdim=True) + .015**2)) * front
    step = error[:, :, None] * direction / (
        projection["response"][:, None, None] * (down * direction).sum(2, keepdim=True) + .02**2)
    action[:, LEG_AXES] -= gate[:, None] * step.reshape(env.n, 4).clamp(-.70, .70)
    return action.clamp_(-1., 1.)


def center_recovery(env, action, tick, options):
    e, plant = env.e, env.e.wheel_plant
    age = tick - options["start"]
    blend = (age / options["blend"]).clamp(0., 1.)
    wheels = plant.geom_pos[:, plant.wheels]
    heading = plant.xmat[:, plant.base, :2, 0]
    heading = heading / heading.norm(dim=1, keepdim=True).clamp_min(1.e-6)
    com = wp.to_torch(e.data.subtree_com)[:, plant.base, :2]
    error = ((com[:, None] - wheels[..., :2]) * heading[:, None]).sum(2)
    ahead = (error + options["offset"][:, None]).clamp(-.12, .12)
    height = e._clearance()
    desired = ((age - options["pause"]).clamp_min(0.) * options["speed"] * .01).clamp_max(.115)
    allowed = (1 - (error.abs().amax(1) - options["progress_margin"]).clamp_min(0.) / .095).clamp(0., 1.)
    desired *= allowed
    gap = env.wheel_ground_gap()
    fore_delta = (.30 * ahead).clamp(-.028, .028)
    down_delta = (.30 * (desired - height)[:, None] + gap).clamp(-.006, .030)
    lever = axle_target_jacobian(env)
    fore = (lever[..., :2] * heading[:, None, None]).sum(3)
    vertical = lever[..., 2]
    xx = fore.square().sum(2) + .025**2
    zz = vertical.square().sum(2) + .025**2
    xz = (fore * vertical).sum(2)
    det = xx * zz - xz.square()
    along = (zz * fore_delta + xz * down_delta) / det
    up = (-xz * fore_delta - xx * down_delta) / det
    correction = (fore * along[..., None] + vertical * up[..., None]).flatten(1).clamp(-.38, .38)
    q = e._reported_positions(e.qpos[:, 7:])[:, LEG_AXES]
    target = action.clone()
    target[:, LEG_AXES] = (q - env.inner.reference[..., LEG_AXES]) / env.inner.scale[..., LEG_AXES] + correction
    pitch = env.angles(e.qpos[:, 3:7])[:, 1]
    wheel_velocity = options["wheel_gain"] * error.mean(1) + options["pitch_gain"] * (
        pitch + .095 * e.qvel[:, 4])
    target[:, (2, 5)] = (wheel_velocity[:, None] * plant.forward).clamp(-.87, .87)
    return action.lerp(target.clamp_(-1., 1.), blend[:, None])


@torch.inference_mode()
def run(factory, ref, ck, demo, variants, out, ticks, repeats, balance=None):
    seed, case = demo["seed"], demo["case"]
    torch.manual_seed(seed)
    src = FoldEnv(factory, 84, seed, ref)
    try:
        configure(src, ck)
        arm(src, seed)
        snapshot = src.capture(src.ids[case:case+1])
        phase_at_start = int(src.elapsed[case])
        initial_error = float((src.history[case].flatten() - demo["history"][0]).abs().max())
    finally:
        src.e.close()
    env = FoldEnv(factory, len(variants) * repeats, seed, ref)
    try:
        configure(env, ck)
        env.restore(env.ids, snapshot, torch.zeros_like(env.ids))
        env.elapsed.fill_(phase_at_start)
        env.seat.fill_(case % 3)
        env.init_geometry()
        trace = SupportTrace(out)
        trace.begin(env)
        trace.sample(env, (env.e.phase > 0) & ~env.done)
        lane = env.ids // repeats
        def setting(name, default=0.):
            return env.e.tensor([x.get(name, default) for x in variants])[lane]

        timing = dict(early=setting("early"), early_end=setting("early_end", 16),
                      early_hip=setting("early_hip"),
                      retime=[(setting("slow_start", 48), setting("slow_end", 78), setting("slow")),
                              (setting("early_slow_start", 0), setting("early_slow_end", 16),
                               setting("early_slow"))])
        options = option_values(env, variants, cases=repeats)
        projection = None
        if any("project" in spec for spec in variants):
            projection = dict(gain=setting("project"), start=setting("project_start", 44),
                              end=setting("project_end", 96), ceiling=setting("project_ceiling", 80.) * .001,
                              lead=.001 * setting("project_lead", 25.), response=setting("project_response", .35),
                              gap=.001 * setting("project_gap", 2.), forward=setting("project_forward", .6))
        recover = None
        if any("center_start" in spec for spec in variants):
            recover = dict(start=setting("center_start", ticks + 1), blend=setting("center_blend", 9.),
                           offset=setting("center_offset", 0.) * .001, speed=setting("center_speed", 120.) * .001,
                           pause=setting("center_pause", 5),
                           progress_margin=setting("center_margin", 60.) * .001,
                           wheel_gain=setting("center_wheel", 4.), pitch_gain=setting("center_pitch", -2.))
        early_options = None
        if any(any(field in spec for field in ("early_left_mm", "early_right_mm")) for spec in variants):
            early_variants = [dict(start=spec.get("early_start", 0), end=spec.get("early_end", 16),
                                   left_mm=spec.get("early_left_mm", 0.), right_mm=spec.get("early_right_mm", 0.))
                              for spec in variants]
            early_options = option_values(env, early_variants, cases=repeats)
        capture = None
        if balance is not None:
            recipes = [spec.get("capture", [0., 10., 0., 0.]) for spec in variants]
            caught = torch.zeros_like(env.done)
            captured_at = torch.full_like(env.elapsed, -1)
            capture = CaptureBalance(env, *balance, [entry for entry in recipes for _ in range(repeats)], caught)
            capture_at = setting("capture_tick", ticks + 1)
            minimum_height = setting("capture_mm", -2.) * .001
            minimum_load = setting("capture_load", .10)
            max_rate = setting("capture_rate", 3.0)
        for tick in range(ticks):
            active = (env.e.phase > 0) & ~env.done
            action = action_for_tape(env, demo["action"], tick, options, early_options, timing)
            if projection is not None:
                action = project_floor(env, action, tick, projection)
            if recover is not None:
                action = center_recovery(env, action, tick, recover)
            if capture is not None:
                current = capture_state(env)
                height = env.e._clearance()
                load, _, other = env.e._contact_values()
                ready = (active & ~caught & (tick >= capture_at) & (height >= minimum_height)
                         & (env.wheel_ground_gap().amax(1) <= .006)
                         & (load.amin(1) >= minimum_load) & (load.sum(1) >= .42) & ~other
                         & (current[:, 5:7].abs().amax(1) < .33)
                         & (current[:, 8:10].abs().amax(1) < max_rate))
                capture.arm_lanes(ready, current, height)
                captured_at[ready] = env.elapsed[ready]
                action = capture.step(action, torch.where(caught, env.elapsed-captured_at, 0))
            env.step(action, ticks + 1)
            trace.sample(env, active)
            if tick % 30 == 0 and bool(env.done.all()):
                break
        report = trace.finish(seed)
        with np.load(out / f"seed_{seed}.npz") as archive:
            samples = archive["samples"]
        rows = []
        for index, spec in enumerate(variants):
            selection = slice(repeats*index, repeats*(index+1))
            result = ground_summary(report["cases"][selection], samples[selection], seed, spec["name"])
            result["off_until_200"] = sum(
                any(event is not None and event <= 200 for event in row["wheel_off_ms"])
                for row in result["cases"])
            if capture is not None:
                result["capture_ms"] = [
                    None if tick < 0 else tick * 10 for tick in captured_at[selection].tolist()
                ]
            result["spec"] = spec
            rows.append(result)
        return dict(phase="finished", physics=ck["physics"][:12], source_seed=seed, source_case=case,
                    initial_observation_error=initial_error, ticks=ticks, repeats=repeats, results=rows)
    finally:
        env.e.close()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--demo", type=int, choices=(0, 1), default=0)
    cli.add_argument("--ticks", type=int, default=146)
    cli.add_argument("--repeats", type=int, default=3)
    cli.add_argument("--profiles", type=Path)
    cli.add_argument("--early-only", action="store_true")
    args = cli.parse_args()
    variants = (json.loads(args.profiles.read_text(encoding="utf-8-sig")) if args.profiles else
                profiles(args.early_only))
    if not variants or args.repeats < 1:
        cli.error("At least one profile and one repeat are required")
    root = args.root
    ck = torch.load(root/"standing_campaign_1208"/"long"/"start.pt", map_location="cuda", weights_only=True)
    demo = torch.load(root/"capture_balance_demos_1208"/f"demonstration_{args.demo}.pt",
                      map_location="cuda", weights_only=True)
    plant = root/"motor_envelope_1208"/"candidate_frozen"
    if ck["physics"] != demo["physics"] or ck["physics"] != digest(plant/"wheel_plant.json"):
        raise ValueError("The demonstration, checkpoint and frozen plant must match")
    if not 1 <= args.ticks <= len(demo["action"]):
        cli.error("Replay duration exceeds the archived action sequence")
    args.out.mkdir(parents=True, exist_ok=False)
    balance = load_balance(root, plant) if any("capture_tick" in spec for spec in variants) else None
    result = run(setup(plant, args.out), ref_data(root/"calibration", "held"),
                 ck, demo, variants, args.out/"support", args.ticks, args.repeats, balance)
    save_json(args.out/"progress.json", result)
    print("Initial observation maximum error:", result["initial_observation_error"], flush=True)
    for row in result["results"]:
        print({k: v for k, v in row.items() if k not in ("spec", "cases")}, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
