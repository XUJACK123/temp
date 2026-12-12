"""Pair the learned policy with balance feedback after the policy has perturbed a recovered state."""

import argparse
import json
from pathlib import Path

import torch

from hero_capture_balance_1208 import CaptureBalance
from hero_standing_feedback_1208 import state
from probe_hero_grounded_handoff import configure, load_balance
from train_hero_fold_1207 import digest, ref_data, setup
from train_hero_grounded_cycle import BalanceResidualPolicy, GroundedRise, load_grounded_policy
from train_pure_rl import save_json


BOARD_GROUPS = {
    "policy": (),
    "truth": (),
    "imu": ("imu",),
    "planar": ("planar",),
    "planar_position": ("position",),
    "planar_velocity": ("velocity",),
    "planar_yaw": ("heading",),
    "planar_zero_velocity": ("position", "heading", "velocity_zero"),
    "vertical": ("vertical",),
    "legs": ("legs",),
    "wheels": ("wheels",),
    "board": ("imu", "planar", "vertical", "legs", "wheels"),
    "board_no_vertical": ("imu", "planar", "legs", "wheels"),
    "board_zero_vertical": ("imu", "planar", "vertical_zero", "legs", "wheels"),
    "board_calibrated_vertical": ("imu", "planar", "vertical_calibrated", "legs", "wheels"),
    "board_no_planar": ("imu", "vertical", "legs", "wheels"),
}


def observed_planar_state(anchor, frame):
    delta_yaw = -torch.atan2(frame[:, 27], 1. + frame[:, 28])
    yaw = anchor[:, 2] + delta_yaw
    c, s = yaw.cos(), yaw.sin()
    dx, dy = (-.2 * frame[:, 25:27]).unbind(1)
    position = anchor[:, :2] + torch.stack((c*dx-s*dy, s*dx+c*dy), 1)
    return position, .5 * frame[:, 29:31], yaw


def observed_balance_state(env, actor, observed, true_state, masks, leg_scale, leg_bias):
    frame = observed[:, -32:]
    gx, gy, gz = frame[:, 3:6].unbind(1)
    roll = torch.atan2(-gy, -gz)
    pitch = gx.clamp(-1., 1.).asin()
    measured = true_state.clone()
    use_imu = masks["imu"]
    measured[use_imu, 5] = roll[use_imu]
    measured[use_imu, 6] = pitch[use_imu]
    measured[use_imu, 8:11] = 4. * frame[use_imu, :3]
    use_planar = masks["planar"]
    position, velocity, yaw = observed_planar_state(env.anchor, frame)
    pos_mask = use_planar | masks["position"]
    speed_mask = use_planar | masks["velocity"]
    yaw_mask = use_planar | masks["heading"]
    measured[pos_mask, :2] = position[pos_mask]
    measured[speed_mask, 2:4] = velocity[speed_mask]
    measured[yaw_mask, 7] = yaw[yaw_mask]
    measured[masks["velocity_zero"], 2:4] = 0.
    use_vertical = masks["vertical"]
    measured[use_vertical, 4] = .8 * actor.support_estimator(observed[use_vertical])[:, 2]
    measured[masks["vertical_zero"], 4] = 0.
    use_calibrated = masks["vertical_calibrated"]
    estimates = actor.support_estimator(observed[use_calibrated])
    raised = ((estimates[:, 1] - .80) / .50).clamp(0., 1.)
    # Fit showed a positive speed bias at low height and negative bias near equilibrium.
    corrected_speed = .8 * estimates[:, 2] - (.060 - .115 * raised)
    measured[use_calibrated, 4] = (corrected_speed * (1. - .8 * raised)).clamp(-.25, .25)
    use_legs = masks["legs"]
    measured[use_legs, 11:15] = frame[use_legs, 9:13] * leg_scale + leg_bias
    measured[use_legs, 15:19] = 20. * frame[use_legs][:, (13, 14, 16, 17)]
    use_wheels = masks["wheels"]
    measured[use_wheels, 19:21] = -20. * frame[use_wheels][:, (15, 18)]
    return measured


@torch.inference_mode()
def paired(factory, reference, config, archive, poses, gains, seed, rate, entry, sigmas, board, board_modes):
    torch.manual_seed(seed)
    actor = load_grounded_policy(config).eval()
    groups = [(archive["height_band"] == band).nonzero().flatten() for band in archive["height_band"].unique()]
    starts = torch.cat([
        ids[torch.linspace(0, len(ids) - 1, min(8, len(ids)), device=ids.device).round().long()]
        for ids in groups
    ])
    if board:
        delays = (360,) + (0,) * (len(board_modes)-1)
    else:
        delays = (360, 0, 3, 6) if not sigmas else (360,) + (0,) * len(sigmas)
    env = GroundedRise(factory, len(starts) * len(delays), seed, reference,
                       reward_dual_wheel=True, dual_wheel_settling="stand_capture")
    try:
        configure(env, config)
        e = env.e
        e.gyro_noise = 0.
        picks = starts.repeat(len(delays))
        env.restore(env.ids, archive["bank"], picks)
        env.elapsed.copy_(archive["tick"][picks])
        env.seat.copy_(archive["seat"][picks])
        env.past_belly.copy_(e._contact_values()[1])
        env.init_geometry()
        entered = torch.zeros_like(env.done)
        delay = env.ids.new_tensor(delays).repeat_interleave(len(starts))
        mode = env.ids // len(starts)
        masks = {key: torch.isin(mode, env.ids.new_tensor(
            [i for i, name in enumerate(board_modes) if key in BOARD_GROUPS[name]]))
                 for key in dict.fromkeys(k for selected in BOARD_GROUPS.values() for k in selected)} if board else None
        leg_scale = e.tensor(board["leg_pos"]["scale"]) if board else []
        leg_bias = e.tensor(board["leg_pos"]["bias"]) if board else []
        deviation = e.tensor((0., *sigmas) if sigmas else (0.,) * len(delays)).repeat_interleave(len(starts))
        noise_rng = torch.Generator(device=e.device).manual_seed(seed + 1)
        control = e.tensor([[1.20, 5., rate, entry]]).expand(env.n, -1)
        feedback = CaptureBalance(env, poses, gains, control, entered)
        score = e.qpos.new_zeros(env.n)
        batches = []
        horizon = env.elapsed.clone() + 360
        off = torch.zeros_like(env.done)
        for tick in range(360):
            load, belly, other = e._contact_values()
            height = e._clearance()
            off |= (env.wheel_ground_gap().amax(1) > .008) & ~env.done
            ready = (delay == tick) & ~env.done & ~off & ~belly & ~other
            ready &= (load.amin(1) >= .10) & (load.sum(1) >= .50) & (height > .040)
            observed = env.history.flatten(1)
            measured = state(env)
            if board:
                measured = observed_balance_state(env, actor, observed, measured, masks, leg_scale, leg_bias)
            feedback.arm_lanes(ready, measured, height)
            baseline = actor.actor(observed)[0].tanh()
            action = feedback.step(baseline, (tick - delay).clamp_min(0), measurement=measured)
            if sigmas:
                # All branches see the same random numbers scaled by their exploration sigma.
                draw = torch.randn((len(starts), 6), generator=noise_rng, device=e.device).repeat(len(delays), 1)
                sampled = (action.clamp(-.999999, .999999).atanh() + draw * deviation[:, None]).tanh()
                action = torch.where((entered & (deviation > 0.))[:, None], sampled, action)
            elif not board and tick % 3 == 1:
                gate = actor.gate(observed)
                center = BalanceResidualPolicy.actor(actor, observed)[0].tanh()
                expressible = (action.sub(center).abs() <= actor.observation_gain * gate[:, None] + .005).all(1)
                keep = entered & ~env.done & ~off & ~belly & ~other & (load.amin(1) >= .10)
                keep &= (height > .040) & (gate > .08) & expressible & (tick > delay)
                ids = env.ids[keep]
                if len(ids):
                    batches.append(dict(ids=ids.cpu(), bank={k: v.cpu() for k, v in env.capture(ids).items()},
                                        action=action[ids].cpu(), tick=env.elapsed[ids].cpu(),
                                        height=height[ids].cpu(), seat=env.seat[ids].cpu()))
            reward, _, _ = env.step(action, horizon)
            score += reward
            if bool(env.done.all()):
                break
        duration = ((env.grounded_longest.T - 1).clamp_min(0) * 10).cpu()
        low, high, upright = duration
        score = score.cpu()
        clean = ((env.air_longest == 0) & (env.one_off_longest == 0)).cpu()
        source = env.ids.cpu() % len(starts)
        better_standing = (upright >= 300) & (upright >= upright[source] + 200)
        better_support = (high >= 300) & (high >= high[source] + 200) & (upright >= upright[source])
        wins = clean & entered.cpu() & (better_standing | better_support)
        wins &= score > score[source]
        # Keep one recovery branch per starting state so repeated labels do not dominate.
        ranking = (upright * 3601 + high).masked_fill(~wins, -1).reshape(len(delays), -1)
        best = ranking.argmax(dim=0)
        wins &= (env.ids.cpu() // len(starts)) == best[source]
        accepted = []
        for block in batches:
            keep = wins[block["ids"]]
            if keep.any():
                accepted.append(dict(**{key: block[key][keep] for key in ("action", "tick", "height", "seat")},
                    bank={key: value[keep] for key, value in block["bank"].items()}))
        rows = [dict(index=int(picks[i]), delay_ms=10 * int(delay[i]), engaged=bool(entered[i]),
                     clean=bool(clean[i]), reward=float(score[i]), low_ms=int(low[i]),
                     high_ms=int(high[i]), stand_ms=int(upright[i]), accepted=bool(wins[i]),
                     sigma=float(deviation[i]), board_mode=board_modes[int(mode[i])]
                     if board else None) for i in range(env.n)]
        return rows, accepted
    finally:
        env.e.close()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "out", "checkpoint", "bank"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=499063)
    cli.add_argument("--rate", type=float, default=0.)
    cli.add_argument("--entry", type=float, default=0.)
    cli.add_argument("--sigma", type=float, action="append", default=[])
    cli.add_argument("--compare-board", type=Path)
    cli.add_argument("--board-mode", choices=tuple(name for name in BOARD_GROUPS if name != "policy"),
                     action="append")
    args = cli.parse_args()
    if any(sigma < 0. or sigma > .5 for sigma in args.sigma):
        cli.error("Exploration sigma must be between zero and .5")
    if args.compare_board and args.sigma:
        cli.error("Compare board observations and exploration separately")
    plant = args.root / "motor_envelope_1208" / "candidate_frozen"
    archive = torch.load(args.bank, map_location="cuda", weights_only=True)
    config = torch.load(args.checkpoint, map_location="cuda", weights_only=True)
    if digest(plant / "wheel_plant.json") != archive["physics"] or config["physics"] != archive["physics"]:
        raise ValueError("The recovery states, actor and plant must match")
    args.out.mkdir(parents=True, exist_ok=False)
    poses, gains = load_balance(args.root, plant)
    factory = setup(plant, args.out)
    reference = ref_data(args.root / "calibration", "held")
    board = json.loads(args.compare_board.read_text()) if args.compare_board else None
    modes = ("policy", *(args.board_mode or ("truth", "imu", "board")))
    rows, batches = paired(factory, reference, config, archive, poses, gains, args.seed,
                           args.rate, args.entry, args.sigma, board, modes)
    usable = sum(len(x["action"]) for x in batches)
    if batches:
        bank = {key: torch.cat([block["bank"][key] for block in batches]) for key in batches[0]["bank"]}
        fields = {key: torch.cat([block[key] for block in batches]) for key in ("action", "tick", "height", "seat")}
        band = torch.bucketize(fields["height"], fields["height"].new_tensor([.060, .090, .120]))
        torch.save(dict(physics=archive["physics"], bank=bank, height_band=band,
                        supervised=torch.ones(usable, dtype=torch.bool), **fields), args.out / "feedback_bank.pt")
    save_json(args.out / "progress.json", dict(phase="finished", seed=args.seed, rows=rows,
                                               usable_frames=usable, update=config["updates"],
                                               rate_mm_per_s=args.rate, entry_mm=args.entry))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
