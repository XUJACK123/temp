"""Contrast the 30-minute policy's predicted and observed low-to-high transfer."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from collect_transfer_contacts import contact_context, contact_state, gather_starts
from fit_transfer_contacts import TransferGuardModel
from probe_hero_grounded_handoff import configure
from screen_hero_grounded_checkpoints import support_case
from supermimic_dynamics import GAMMA
from train_hero_fold_1207 import digest, ref_data, setup
from train_hero_grounded_cycle import GroundedRise, load_grounded_policy
from train_pure_rl import save_json
from transfer_reward import NAMES, TransferReward, replay


SEEDS = (502251, 502257)
NAMES_POLICY = ("parent", "repeat", *(f"minute_{i:02d}" for i in range(5, 31, 5)))


def summarize_full_replays(run):
    cases = {name: [] for name in NAMES_POLICY}
    for seed in SEEDS:
        path = run / "final_review" / f"seated_{seed}" / f"seed_{seed}.npz"
        with np.load(path) as archive:
            samples = archive["samples"]
            seats = archive["seats"]
        scores = replay(samples)
        for index, name in enumerate(NAMES_POLICY):
            for case in range(36):
                pos = index*36 + case
                row = support_case(seats[pos], samples[pos])
                cases[name].append(dict(row, seed=seed, case=case+1, score=scores[pos]))
    stats = {}
    for name, rows in cases.items():
        first_low = [row["first_low_ms"] for row in rows if row["first_low_ms"] is not None]
        first_high = [row["first_high_ms"] for row in rows if row["first_high_ms"] is not None]
        loaded = [row["low_ms"] for row in rows]
        stats[name] = dict(n=len(rows), attempted_low=len(first_low), attempted_high=len(first_high),
                           low100=sum(ms >= 100 for ms in loaded), max_low=max(loaded),
                           high120=sum(row["high_ms"] >= 120 for row in rows),
                           high_max=max(row["high_ms"] for row in rows), repeat_stand=sum(row["stand_ms"] >= 10000 for row in rows),
                           guard_counts=dict(Counter(row["guard_bits"] for row in rows)),
                           reward=float(np.mean([row["score"]["total"] for row in rows])),
                           term=float(np.mean([row["score"]["terminal"] for row in rows])),
                           reward_parts={key: float(np.mean([row["score"]["components"][key] for row in rows]))
                                         for key in NAMES})
    return stats


def mean_pair(values, selected):
    pair = values.reshape(2, -1)[..., selected]
    return [float(lane.float().mean()) for lane in pair]


def paired_returns(values, selected):
    before, after = values.reshape(2, -1)[..., selected]
    return after - before


@torch.inference_mode()
def short_comparison(factory, ref, cfg, actors, wm, archive, seed):
    starts = [i for i, event in enumerate(archive["sources"]) if event["kind"] in ("pre_loss", "approach", "loss")]
    env = GroundedRise(factory, 2*len(starts), seed, ref)
    reward = TransferReward()
    try:
        configure(env, cfg)
        env.e.gyro_noise = 0.
        indices = env.ids.new_tensor(starts).repeat(2)
        env.restore(env.ids, archive["start"], indices)
        for field, values in archive["progress"].items():
            getattr(env, field).copy_(values[indices])
        env.seat[:] = env.ids.new_tensor([archive["sources"][i]["seat"]-1 for i in starts]).repeat(2)
        env.init_geometry()
        state = contact_state(env)
        context = contact_context(env)
        count = len(starts)
        enforce = ((state[:count, 3] >= .12) & (state[:count, 3] <= .80)
                   & (state[:count, :2].amin(1) >= .06) & (state[:count, :2].sum(1) >= .40)
                   & (state[:count, 6:8].amax(1) == 0) & ~env.done[:count])
        picks = []
        seen = set()
        for i in enforce.nonzero().flatten().tolist():
            case = archive["sources"][starts[i]]["case"]
            if case not in seen:
                seen.add(case)
                picks.append(i)
        if not picks:
            raise RuntimeError(f"No eligible paired low support for seed {seed}")
        history = env.history.flatten(1).clone()
        frame = history[:, -32:]
        true_mem = reward.initial_memory(state)
        wm_mem = true_mem.clone()
        imagined_mem = true_mem.clone()
        imagined_state = state.clone()
        true_alive = torch.ones(len(state), device=state.device, dtype=torch.bool)
        wm_alive = state.new_ones(len(state))
        imagined_alive = wm_alive.clone()
        true_total, wm_total, imagined_total = wm_alive.new_zeros((3, len(state))).unbind()
        reward_parts = state.new_zeros((len(state), len(NAMES)))
        low_run, high_run, low_best, high_best = state.new_zeros((4, len(state))).unbind()
        early_loss = torch.zeros_like(true_alive)
        for tick in range(32):
            board = env.history.flatten(1)
            command = torch.cat([actor.actor(lane)[0].tanh() for actor, lane in zip(actors, board.split(count), strict=True)])
            _, stopped, _ = env.step(command, env.elapsed.new_full((len(state),), 1500))
            true = contact_state(env)
            true_alive = true_alive & ((env.e.phase > 0) | stopped)
            still = true_alive & ~stopped
            full = (true[:, :2].amin(1) >= .12) & (true[:, :2].sum(1) >= .55) & (true[:, 4:6].amax(1) <= .08) & (true[:, 6:8].amax(1) == 0)
            low_run = (low_run + 1.) * (still & full & (true[:, 3] >= .15))
            high_run = (high_run + 1.) * (still & full & (true[:, 3] >= .80))
            low_best = torch.maximum(low_best, low_run)
            high_best = torch.maximum(high_best, high_run)
            if tick < 8:
                parts, true_mem = reward.whole_step(true, true_mem)
                reward_parts = reward_parts + GAMMA**tick * parts * still[:, None]
                true_total = true_total + GAMMA**tick * true_alive * torch.where(stopped, -.04, parts.sum(1))
                early_loss = early_loss | (true_alive & ~full)

                state, frame, _, stopped_wm, _ = wm(state, frame, command, context)
                parts, wm_mem = reward.whole_step(state, wm_mem)
                chance = 1. - stopped_wm.sigmoid()
                wm_total = wm_total + GAMMA**tick * wm_alive * (chance * parts.sum(1) - .04*(1.-chance))
                wm_alive = wm_alive * chance

                simulated_action = torch.cat([actor.actor(lane)[0].tanh()
                                              for actor, lane in zip(actors, history.split(count), strict=True)])
                imagined_state, new_frame, _, failure, _ = wm(imagined_state, history[:, -32:], simulated_action, context)
                history = torch.cat((history[:, 32:], new_frame), 1)
                parts, imagined_mem = reward.whole_step(imagined_state, imagined_mem)
                chance = 1. - failure.sigmoid()
                imagined_total = imagined_total + GAMMA**tick * imagined_alive * (chance * parts.sum(1) - .04*(1.-chance))
                imagined_alive = imagined_alive * chance
            true_alive = still
        real_delta = paired_returns(true_total, picks)
        wm_delta = paired_returns(wm_total, picks)
        decis = real_delta.abs() > .006
        return dict(seed=seed, pairs=len(picks), true_80ms=mean_pair(true_total, picks),
                    wm_same_actions_80ms=mean_pair(wm_total, picks), wm_closed_loop_80ms=mean_pair(imagined_total, picks),
                    cmp_decisive=int(decis.sum()), cmp_agree=int((decis & (real_delta.sign() == wm_delta.sign())).sum()),
                    wm_prefers_30_warp_prefers_103=int(((wm_delta > .006) & (real_delta < -.006)).sum()),
                    warp_prefers_30=int((real_delta > .006).sum()), warp_prefers_103=int((real_delta < -.006).sum()),
                    early_loss_rate=mean_pair(early_loss, picks), low_100ms_rate=mean_pair(low_best >= 11, picks),
                    high_120ms_rate=mean_pair(high_best >= 13, picks),
                    reward_parts_80ms={key: mean_pair(reward_parts[:, i], picks) for i, key in enumerate(NAMES)})
    finally:
        env.e.close()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "checkpoint", "run", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    full = summarize_full_replays(args.run)
    print("complete seated", {key: {k: row[k] for k in ("low100", "attempted_high", "reward")}
                              for key, row in full.items()}, flush=True)
    cfg, after, world = [torch.load(path, map_location="cuda", weights_only=True) for path in
                         (args.checkpoint, args.run / "minute_30.pt", args.run / "active_wm.pt")]
    plant = args.root / "motor_envelope_1208" / "candidate_frozen"
    if len({cfg["physics"], after["physics"], world["physics"], digest(plant / "wheel_plant.json")}) != 1:
        raise ValueError("The diagnosis requires the same verified frozen physics")
    source = torch.load(args.run / "minute_30_resume.pt", map_location="cuda", weights_only=True)
    weights = source["world"]
    dims = (len(weights["state_scale"]), weights["model.0.weight"].shape[1] - len(weights["state_scale"]) - 32 - 6)
    model = TransferGuardModel(*dims, world["certificate"]["limits"]).cuda().eval()
    model.load_state_dict(weights)
    factory = setup(plant, args.out)
    ref = ref_data(args.root / "calibration", "held")
    actors = [load_grounded_policy(ck).eval() for ck in (cfg, after)]
    paired = []
    for seed in SEEDS:
        archive = gather_starts(factory, ref, cfg, actors[0], seed, args.out / f"low_start_{seed}", include_approach=True)
        row = short_comparison(factory, ref, cfg, actors, model, archive, seed)
        paired.append(row)
        print(row, flush=True)
    save_json(args.out / "analysis.json", dict(full_seated=full, paired_low_start=paired))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
