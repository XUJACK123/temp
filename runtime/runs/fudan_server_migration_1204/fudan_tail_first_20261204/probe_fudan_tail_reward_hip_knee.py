"""Replay bounded approaches from the supported tail pose to the load-transfer estimates."""
import argparse
from itertools import product
import json
from pathlib import Path

import torch

from board_field_env import setup
import coordination_target_control as pd
from fudan_recover import HORIZON, SIDE_ORDER
from probe_fudan_tail_transfer_path import restore, starts
from train_fudan_recover import load_policy
from train_fudan_tail_first_v7 import CONFIG, TailEnv, action, status
from train_pure_rl import save_json


def pose_estimates(folder, belly_fraction):
    by_seat = json.loads((folder / "inverse_support.json").read_text())
    transfer = []
    for seat in by_seat:
        valid = [row for row in seat if row["valid"]]
        if not valid:
            raise ValueError("A seated template has no usable support estimate")
        transfer.append(min(valid, key=lambda row: abs(row["belly_fraction"] - belly_fraction)))
    if len(transfer) != 3:
        raise ValueError("Expected support estimates for three seated templates")
    return transfer


@torch.no_grad()
def replay(factory, actor, seed, snapshot, onset_by_seat, poses, motor, arms, *, full_seated,
           compare_legs=False, reward_profile="ordered"):
    batch = len(snapshot["history"])
    env = TailEnv(factory, batch * len(arms), seed, CONFIG[reward_profile], False)
    state = dict(snapshot)
    for key, value in env.sequence.data().items():
        state.setdefault("seq." + key, value.new_zeros((batch, *value.shape[1:])))
    restore(env, state)
    e = env.e
    controller = e.coordination_target_controller
    conf = e.tensor(arms).repeat_interleave(batch, 0)
    blend, rise_steps, feedforward, wheel_speed, onset_offset = conf[:, :5].unbind(1)
    start = onset_by_seat[env.seat] if full_seated else env.elapsed.clone()
    target_q = e.tensor(poses)[env.seat]
    target_motor = e.tensor(motor)[env.seat]
    model_side = e.plant.sign
    wheels = list(pd.WHEELS)
    hips = list(pd.HIPS)
    knees = list(pd.KNEES)
    leg_mode = conf[:, 5] if compare_legs else None
    target_pose = (target_q - controller.reference) / controller.scale
    plant = e.wheel_plant
    lateral_axis = plant.xmat[:, plant.base, :, 1]
    wheel_axes = plant.axes[:, [plant.joints[i] for i in wheels]]
    forward_sign = (wheel_axes * lateral_axis[:, None, :]).sum(2).sign()
    target_pose[:, wheels] = forward_sign * wheel_speed[:, None] / controller.scale[wheels]
    apply_feedforward = any(arm[2] for arm in arms)
    peak_share = torch.zeros_like(env.peak)
    reward_total = torch.zeros_like(env.peak)
    unsupported_reward = torch.zeros_like(env.peak)
    strides = 120 if not full_seated else int(e.pre_enable_wait.max()) + 225
    for _ in range(strides):
        reference = action(actor, env)[:, SIDE_ORDER]
        steps = env.elapsed - start - onset_offset
        phase = (steps / rise_steps).clamp(0., 1.)
        phase = phase.square() * (3. - 2. * phase)
        phase *= ((78. - steps) / 12.).clamp(0., 1.) * blend
        if apply_feedforward:
            q = e._reported_positions(e.qpos[:, 7:])
            spring, _ = e.plant.spring(q, torch.zeros_like(q))
            steady_virtual = pd.motor_to_joint(target_motor, e.plant.linkage(q), model_side)
            steady_virtual[:, knees] += spring
            correction = steady_virtual / (pd.LEG_KP * controller.scale)
            correction[:, wheels] = 0.
            target = target_pose + correction * feedforward[:, None]
        else:
            target = target_pose
        weight = phase[:, None]
        if compare_legs:
            weight = weight.expand(-1, 6).clone()
            delayed_knee = ((steps - 8.) / rise_steps).clamp(0., 1.)
            weight[:, wheels] = 0.
            weight[:, hips] *= (leg_mode != 2)[:, None]
            weight[:, knees] *= torch.where(leg_mode == 3, delayed_knee, leg_mode != 1)[:, None]
        goals = reference.lerp(target, weight).clamp(controller.minimum, controller.maximum)
        reward, _, _ = env.step(goals[:, SIDE_ORDER], HORIZON)
        wheel, _, other = e._contact_values()
        reward_total += reward
        unsupported_reward += torch.where(wheel.amin(1) <= .02, env.last_terms.sum(1).abs(), 0.)
        valid = (e.phase > 0) & ~env.done & ~other & (wheel.amin(1) >= .12) & (env.sequence.times[:, 0] >= 0)
        support = torch.minimum(wheel.sum(1), 1. - env.belly_force())
        peak_share.copy_(peak_share.maximum(torch.where(valid, support, 0.)))

    rows = []
    for i, arm in enumerate(arms):
        ix = slice(i * batch, (i + 1) * batch)
        times = env.sequence.times[ix]
        rows.append(dict(arm=list(arm), tail=int((times[:, 0] >= 0).sum()),
                         transfer=int((times[:, 1] >= 0).sum()), lift=int((times[:, 2] >= 0).sum()),
                         hip=int(((env.reason[ix] & 1) != 0).sum()),
                         sustained_share_pct=100 * float(env.sequence.share_best[ix].mean()),
                         peak_share_pct=100 * float(peak_share[ix].mean()), time_ms=times.cpu().tolist(),
                         reward_mean=float(reward_total[ix].mean()),
                         unsupported_reward_max=float(unsupported_reward[ix].max())))
    e.close()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "checkpoint", "inverse", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--early", action="store_true", help="Intervene before supported tail rise")
    parser.add_argument("--belly-fraction", type=float, default=.50)
    parser.add_argument("--full-feedforward", action="store_true")
    parser.add_argument("--compare-legs", action="store_true", help="Separate hip and knee target corrections")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    estimates = pose_estimates(args.inverse, args.belly_fraction)
    save_json(args.out / "target_estimates.json", estimates)
    poses = [row["qpos"][7:] for row in estimates]
    motor = [row["motor_nm"] for row in estimates]
    with torch.cuda.stream(torch.cuda.Stream()):
        factory = setup(args.inputs, args.out)
        actor = load_policy(args.checkpoint)
        seed = 655651
        full, tail, onset = starts(factory, actor, 12, seed)
        snapshot = full if args.early else tail
        baseline = (0., 18., 0., 0., 0.)
        timing = (-24., -16., -8.) if args.early else (0., 9.)
        feedforward = (.45, 1.) if args.full_feedforward else (0., .45)
        arms = [baseline, *product((.40, .75, 1.), (10., 24.), feedforward, (-9., 0., 9.), timing)]
        if args.compare_legs:
            arms = [(*baseline, 0.), *((gain, rise, ff, 0., start, mode)
                    for gain, rise, ff, start, mode in product((.4, .8), (10., 24.), feedforward, timing, range(4)))]
            baseline = arms[0]
        status(args.out, "tail_pose_bridge", early=args.early)
        rows = replay(factory, actor, seed, snapshot, onset, poses, motor, arms,
                      full_seated=args.early, compare_legs=args.compare_legs)
        save_json(args.out / "pose_arms.json", rows)
        sorted_rows = sorted(rows[1:], key=lambda r: (r["tail"] >= .9 * rows[0]["tail"], r["lift"],
                                                      r["transfer"], -r["hip"], r["sustained_share_pct"],
                                                      r["peak_share_pct"]), reverse=True)
        if args.compare_legs:
            picked = [baseline, *(next(r["arm"] for r in sorted_rows if r["arm"][5] == mode)
                                  for mode in range(4))]
        else:
            picked = [baseline, *(r["arm"] for r in sorted_rows[:5])]
        batches = []
        for seed in (655657, 655663):
            status(args.out, "full_seated_bridge", seed=seed)
            full, _, _ = starts(factory, actor, 36, seed)
            batches.append(dict(seed=seed, rows=replay(factory, actor, seed, full, onset, poses,
                                                       motor, picked, full_seated=True,
                                                       compare_legs=args.compare_legs)))
        save_json(args.out / "full_seated.json", batches)
        status(args.out, "pose_bridge_complete")


if __name__ == "__main__":
    main()
