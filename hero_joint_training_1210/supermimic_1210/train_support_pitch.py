"""Probe and train early correction of loaded pitch with a frozen seated prefix."""

from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
import torch

from hero_grounded_wm import model_state
from probe_hero_grounded_handoff import configure
from probe_hero_handoff_gate import SNAPSHOT_FIELDS
from probe_support_campaign import baseline_command
from train_hero_fold_1207 import arm, digest, ref_data, setup
from train_hero_grounded_cycle import GroundedRise, load_grounded_policy
from train_pure_rl import save_json
from train_support_campaign import load_residual, make_curriculum
from train_support_reward_ab import blend_support, still_live
from train_support_sync import train, training_arguments
from train_support_unload import (HOLD_REDUCTION, LOSS_MAX, SYNC_EARLY, SYNC_TAIL, TREND_MAX,
                                  UnloadEnv, UnloadReward, synthetic_audit, unit)
from warp_support_reward import dual_support


FORECAST = .030
PITCH_MAX = .003
HOLD_PITCH_REDUCTION = .75
HEIGHT_LO, HEIGHT_HI = .045, .075
CAPTURE_SEEDS = (509011, 509013, 509017)
REVIEW_SEEDS = (509101, 509103, 509107, 509109)
MIX = [.50, .20, .30]


def pitch_terms(pitch, rate, height, valid):
    envelope = torch.maximum(pitch.abs(), (pitch + FORECAST * rate).abs())
    risk = unit((envelope - math.radians(8.)) / math.radians(10.))
    severity = risk * unit((height-HEIGHT_LO)/(HEIGHT_HI-HEIGHT_LO)) * valid
    return PITCH_MAX * severity.square(), 1. - HOLD_PITCH_REDUCTION * severity


class PitchReward(UnloadReward):
    def __init__(self, env, impulse):
        super().__init__(env, impulse)
        self.pitch_total = env.e.qpos.new_zeros(())
        self.pitch_frames = env.e.qpos.new_zeros((), dtype=torch.long)

    def shape_hold(self, state, valid, parts, hold_weight):
        height = state[:, 3] * .10
        cost, pitch_hold = pitch_terms(state[:, 9], state[:, 14]*10., height, valid)
        # Preserve the roll term of the original tilt cost and use the stronger of roll or pitch.
        weak = unit((state[:, :2].amin(-1)-.06)/.06)
        total = unit((state[:, :2].sum(-1)-.40)/.15)
        gap = unit((.012-state[:, 4:6].amax(-1)*.10)/.004)
        load = torch.minimum(weak, total) * gap * (state[:, 6:8].amax(-1) < .5)
        roll_cost = (.004 * unit((height-.065)/.030) * (.10+.90*load)
                     * unit((state[:, 8].abs()-math.radians(8.))/math.radians(17.)).square() * valid)
        parts[:, 4] = -torch.maximum(roll_cost, cost)
        self.pitch_total.add_(cost.sum())
        self.pitch_frames.add_((cost>0.).sum())
        return torch.minimum(hold_weight, pitch_hold)


class PitchEnv(UnloadEnv):
    transition_fraction = .50
    reward_type = PitchReward

    def reward_metrics(self):
        return dict(**super().reward_metrics(), mean_pitch_cost=float(self.reward.pitch_total)/self.reward.samples,
                    pitch_frames=int(self.reward.pitch_frames))


def audit_reward(path):
    checks, _ = synthetic_audit()
    names = ("stable", "tip_early", "recovery", "too_low", "pre_gate", "opposite_sign")
    inputs = ([5., -5.8, -9., -15., -15., 5.8], [.4, -6.4, 4., -6.4, -6.4, 6.4],
              [.155, .103, .103, .030, .103, .103], [1, 1, 1, 1, 0, 1])
    pitch, rate, height, valid = (torch.tensor(x) for x in inputs)
    cost, hold = pitch_terms(pitch.deg2rad(), rate, height, valid)
    synthetic = dict(zip(names, [[float(c), float(h)] for c, h in zip(cost, hold, strict=True)], strict=True))
    with np.load(path / "review_508203/seed_508203.npz") as capture:
        trace = capture["samples"][108+24]
    time = trace[:, 0]
    ids = [int(np.flatnonzero(time == t)[0]) for t in (1000, 1010, 1020, 1030, 1040, 1060, 1070)]
    s = torch.from_numpy(trace[ids])
    costs, weights = pitch_terms(s[:, 11], s[:, 13], s[:, 3]*.001, (s[:, 1]>0) & (s[:, 2]==0))
    actual = {str(int(row[0])): dict(height_mm=float(row[3]), pitch_deg=float(row[11].rad2deg()),
                                    rate_rad_s=float(row[13]), cost=float(c), hold_weight=float(w))
              for row, c, w in zip(s, costs, weights, strict=True)}
    checks.update(no_change_stable_low_and_pre_gate=all(synthetic[key] == [0., 1.] for key in ("stable", "too_low", "pre_gate")),
                  recovery_penalty_smaller=synthetic["recovery"][0] < synthetic["tip_early"][0],
                  mirrored_sign=synthetic["tip_early"] == synthetic["opposite_sign"],
                  early_actual_warning=actual["1020"]["hold_weight"] < .40 and actual["1020"]["height_mm"] > 80.,
                  bounded_pitch=.002 < float(cost.max()) <= PITCH_MAX+1e-7)
    return dict(passed=all(checks.values()), checks=checks, synthetic=synthetic, old_best_60ms=actual)


def capture_pitch_starts(factory, ref, config, original, residual, seed):
    torch.manual_seed(seed)
    env = GroundedRise(factory, 36, seed, ref)
    found = torch.zeros_like(env.ids, dtype=torch.bool)
    collected = []
    try:
        configure(env, config)
        env.e.gyro_noise = 0.
        arm(env, seed)
        streak, blend = torch.zeros_like(env.ids), torch.zeros_like(env.ids)
        for _ in range(160):
            live = still_live(env)
            s = model_state(env)
            streak, blend = blend_support(s, live, streak, blend)
            _, hold = pitch_terms(s[:, 9], s[:, 14]*10., s[:, 3]*.10, live)
            eligible = (dual_support(s) & live & (blend > 0) & ~found & (s[:, 3] >= .55) &
                        (s[:, 3] <= 1.10) & (hold < .80) & (s[:, 14].abs() > .13))
            ids = eligible.nonzero(as_tuple=True)[0]
            if len(ids):
                found[ids] = True
                snapshot = env.capture(ids)
                progress = {name: getattr(env, name)[ids] for name in SNAPSHOT_FIELDS}
                for index, lane in enumerate(ids.tolist()):
                    event = dict(seed=seed, case=lane, seat=int(env.seat[lane])+1, phase="pre_loss",
                                 start_ms=int(env.elapsed[lane])*10, height_mm=float(s[lane,3])*100,
                                 pitch_deg=float(s[lane,9].rad2deg()), pitch_rate=float(s[lane,14])*10)
                    collected.append(dict(event=event, state={key: value[index] for key, value in snapshot.items()},
                                          progress={key: value[index] for key, value in progress.items()},
                                          blend=blend[lane].clone(), streak=streak[lane].clone()))
            env.step(baseline_command(original, residual, env.history.flatten(1), blend), 1500)
    finally:
        env.e.close()
    return collected


def probe_actions(factory, ref, config, original, residual, starts):
    if not starts:
        return []
    hip = np.array([1, 0, 0, -1, 0, 0])
    knee = np.array([0, 1, 0, 0, -1, 0])
    pulses = [("original_a", np.zeros(6)), ("original_b", np.zeros(6))]
    pulses.extend((f"{name}_{level:+.2f}", axis * level) for name, axis in
                  (("hip", hip), ("knee", knee), ("hip_and_knee", (hip+knee)))
                  for level in (-.12, -.06, .06, .12))
    count = len(pulses)
    env = GroundedRise(factory, len(starts)*count, 509019, ref)
    try:
        configure(env, config)
        env.e.gyro_noise = 0.
        restore = {key: torch.stack([row["state"][key] for row in starts]) for key in starts[0]["state"]}
        take = env.ids // count
        env.restore(env.ids, restore, take)
        for key in starts[0]["progress"]:
            getattr(env, key).copy_(torch.stack([row["progress"][key] for row in starts])[take])
        env.seat[:] = env.ids.new_tensor([row["event"]["seat"]-1 for row in starts])[take]
        env.init_geometry()
        blend = torch.stack([row["blend"] for row in starts])[take]
        streak = torch.stack([row["streak"] for row in starts])[take]
        offsets = env.e.qpos.new_tensor(np.asarray([offset for _, offset in pulses]))[env.ids%count]
        position, carrying, pitch = [], [], []
        for tick in range(10):
            if tick:
                streak, blend = blend_support(model_state(env), still_live(env), streak, blend)
            taper = (0.5, 1., 1., 1., .5)[tick] if tick < 5 else 0.
            env.step(baseline_command(original, residual, env.history.flatten(1), blend, offsets*taper), 1500)
            physical = model_state(env)
            ok = dual_support(physical) & still_live(env)
            carrying.append(ok)
            position.append(100.*physical[:, 3])
            pitch.append((physical[:, 9]+.30*physical[:, 14]).abs().rad2deg())
        carrying = torch.stack(carrying, -1)
        position = torch.stack(position, -1)
        pitch = torch.stack(pitch, -1)
        rows = torch.stack((carrying.sum(-1)*10., torch.where(carrying, position, 0.).amax(-1),
                            pitch[:, 2:].mean(-1)), -1).reshape(len(starts), count, 3).cpu().tolist()
        output = []
        for start, branches in zip(starts, rows, strict=True):
            support = max(branch[0] for branch in branches[:2])
            peak = max(branch[1] for branch in branches[:2])
            tilt = min(branch[2] for branch in branches[:2])
            improved = [pulses[i][0] for i, (loaded, height, angle) in enumerate(branches) if i >= 2
                        and loaded >= min(80, support) and height >= peak-5. and angle <= tilt-2.]
            output.append(dict(event=start["event"], improved=improved,
                               branches={name: dict(supported_ms=row[0], supported_peak_mm=row[1], mean_projected_pitch_deg=row[2])
                                         for (name, _), row in zip(pulses, branches, strict=True)}))
        return output
    finally:
        env.e.close()


@torch.inference_mode()
def prepare(args):
    config = torch.load(args.checkpoint, map_location="cuda", weights_only=True)
    plant = args.root / "motor_envelope_1208/candidate_frozen"
    old = torch.load(args.starts, map_location="cuda", weights_only=True)
    physics = digest(plant / "wheel_plant.json")
    if config["physics"] != physics or old["physics"] != physics:
        raise ValueError("The pulse probe and snapshots require the same frozen simulation")
    original = load_grounded_policy(config).eval()
    residual, _ = load_residual(args.residual, physics)
    folder = args.out.with_name(args.out.name + "_probe")
    folder.mkdir(exist_ok=True)
    factory = setup(plant, folder)
    ref = ref_data(args.root / "calibration", "held")
    fresh = []
    for seed in CAPTURE_SEEDS:
        rows = capture_pitch_starts(factory, ref, config, original, residual, seed)
        fresh.extend(rows)
        print("pitch capture", seed, len(rows), "total", len(fresh), flush=True)
    by_time = sorted(fresh, key=lambda row: row["event"]["start_ms"])
    inspected = []
    for seat in (1, 2, 3):
        inspected.extend([row for row in by_time if row["event"]["seat"] == seat][:6])
    branches = probe_actions(factory, ref, config, original, residual, inspected)
    lows = [row for row in old["starts"] if row["event"]["phase"] == "low"]
    late = fresh if fresh else [row for row in old["starts"] if row["event"]["phase"] == "pre_loss"]
    report = dict(physics=physics, fresh_snapshots=len(fresh), late_pool=len(late), low_pool=len(lows),
                  seats=dict(Counter(row["event"]["seat"] for row in fresh)),
                  probed=len(branches), improved=sum(bool(row["improved"]) for row in branches), branches=branches)
    save_json(folder / "probe.json", report)
    filename = folder / "starts.pt"
    torch.save(dict(physics=physics, starts=[*lows, *late]), filename)
    args.starts = filename
    print("pitch probe improved", report["improved"], "of", report["probed"], flush=True)
    return report, (factory, ref)


def main():
    parser = training_arguments()
    parser.add_argument("--prior-run", type=Path, required=True)
    parser.add_argument("--prepared", type=Path)
    args = parser.parse_args()
    audit = audit_reward(args.prior_run)
    if not audit["passed"]:
        print(audit, flush=True)
        raise ValueError("The pitch audit did not pass")
    environment = None
    if args.prepared is None:
        probe, environment = prepare(args)
    else:
        probe = json.loads((args.prepared / "probe.json").read_text(encoding="utf-8"))
        args.starts = args.prepared / "starts.pt"
    audit["action_probe"] = {key: value for key, value in probe.items() if key != "branches"}
    train(args, env_type=PitchEnv, audit_reward=lambda: audit, label="pitch", seeds=REVIEW_SEEDS,
          prepared_environment=environment,
          curriculum_builder=lambda starts: make_curriculum(starts, mix=True, late_weight=(2, 3)),
          reward_settings=dict(mix=MIX, pitch_forecast_ms=30, pitch_penalty_cap=PITCH_MAX,
                               pitch_hold_reduction=HOLD_PITCH_REDUCTION, sync_max=SYNC_EARLY+SYNC_TAIL,
                               sync_full_mm=170., trend_cap=TREND_MAX, extra_loss_cap=LOSS_MAX,
                               max_hold_reduction=HOLD_REDUCTION, residual_start_sha=digest(args.residual)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
