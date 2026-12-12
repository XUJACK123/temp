"""Train post-contact corrections with an early unloading reward in Warp."""

import json
from pathlib import Path

import numpy as np
import torch

from hero_grounded_wm import model_state
from supermimic_contact_impulse import ContactImpulse
from train_support_campaign import CampaignEnv
from train_support_sync import train, training_arguments, wheel_skew
from train_hero_fold_1207 import digest
from warp_support_reward import WarpSupportReward, audit_examples


TREND_MAX = .0035
LOSS_MAX = .004
HEIGHT_START = .035
HEIGHT_FULL = .080
HOLD_REDUCTION = .85
SYNC_EARLY = .0022
SYNC_TAIL = .0016
EVAL_SEEDS = (508201, 508203, 508207, 508209)


def unit(value):
    return value.clamp(0., 1.)


def reward_terms(previous_load, load, previous_gap, gap, previous_skew, skew, height, valid, history_ready):
    total = load.sum(-1)
    weak = load.amin(-1)
    fast_drop = unit((previous_load.sum(-1) - total - .30) / .40)
    weak_drop = unit((previous_load.amin(-1) - weak - .06) / .24)
    opening = unit(((gap - previous_gap).amax(-1) - .00015) / .00045)
    low_total = unit((.60 - total) / .30)
    warning = fast_drop * weak_drop * torch.maximum(opening, low_total) * history_ready
    lost = torch.maximum(.6 * unit((.18 - weak) / .18), unit((.55 - total) / .40))
    engaged = valid * unit((height - HEIGHT_START) / (HEIGHT_FULL - HEIGHT_START))
    unload = engaged * torch.maximum(TREND_MAX * warning, LOSS_MAX * lost)
    hold_weight = 1. - HOLD_REDUCTION * engaged * torch.maximum(warning, lost)

    growth = (3. * (skew - previous_skew).clamp_min(0.)).clamp_max(.015) * history_ready
    effective = skew + growth
    sync = engaged * (SYNC_EARLY * unit((effective - .020) / .060).square()
                      + SYNC_TAIL * unit((effective - .080) / .090))
    return unload, sync, hold_weight, warning * engaged


class UnloadReward(WarpSupportReward):
    def __init__(self, env, impulse):
        super().__init__(model_state(env), sustained=False, high_hold_steps=30)
        self.env, self.impulse = env, impulse
        self.previous_load = env.e.qpos.new_zeros((env.n, 2))
        self.previous_gap = self.previous_load.clone()
        self.previous_skew = self.previous_load[:, 0].clone()
        self.has_history = torch.zeros_like(self.previous_skew, dtype=torch.bool)
        self.cost_totals = env.e.qpos.new_zeros(3)
        self.cost_frames = env.e.qpos.new_zeros(3, dtype=torch.long)
        self.samples = 0

    def reset(self, ids):
        super().reset(ids)
        self.has_history[ids] = False

    def shape_hold(self, state, valid, parts, hold_weight):
        return hold_weight

    def extra_support_credit(self, state, valid):
        return 0.

    def step(self, state, active, stopped):
        parts, terminal = super().step(state, active, stopped)
        load = self.impulse.average[:, :2].clamp_min(0.)
        gap = state[:, 4:6] * .10
        skew = wheel_skew(self.env)
        valid = active & ~stopped & (state[:, 6:8].amax(-1) < .5)
        unload, sync, hold_weight, warning = reward_terms(self.previous_load, load, self.previous_gap, gap,
                                                         self.previous_skew, skew, state[:, 3]*.10,
                                                         valid, self.has_history)
        self.previous_load.copy_(load)
        self.previous_gap.copy_(gap)
        self.previous_skew.copy_(skew)
        self.has_history.fill_(True)

        # A suppressed increment still advances the hold record, so unloading cannot recycle old credit.
        hold_weight = self.shape_hold(state, valid, parts, hold_weight)
        forgone_hold = parts[:, 3] * (1.-hold_weight)
        parts[:, 3] = parts[:, 3]*hold_weight + self.extra_support_credit(state, valid)
        costs = torch.stack((unload, sync, forgone_hold), dim=-1)
        self.cost_totals.add_(costs.sum(0))
        self.cost_frames.add_((costs > 0.).sum(0))
        self.samples += len(costs)
        terminal = terminal - unload - sync
        return parts, terminal


class UnloadEnv(CampaignEnv):
    reward_type = UnloadReward

    def __init__(self, factory, ref, curriculum, original, *, worlds=None):
        super().__init__(factory,ref,curriculum,original,high_hold_steps=30,worlds=worlds)
        impulse = ContactImpulse(self.e)
        self.e.observe_contact_step = impulse
        self.e.capture_contact_impulses = True
        self.reward = self.reward_type(self, impulse)

    def reward_metrics(self):
        unload, sync, hold = (self.reward.cost_totals/self.reward.samples).tolist()
        loss_frames, sync_frames, hold_frames = self.reward.cost_frames.tolist()
        return dict(mean_unload_cost=unload, mean_sync_cost=sync, mean_forgone_hold=hold,
                    unload_frames=loss_frames, penalized_frames=sync_frames, suppressed_hold_frames=hold_frames)


def array_terms(load, gap_mm, skew_mm, height_mm, valid):
    load, gap, skew, height, valid = (torch.as_tensor(np.asarray(x), dtype=torch.float32) for x in
                                      (load, gap_mm, skew_mm, height_mm, valid))
    previous = lambda seq: torch.cat((seq[:1], seq[:-1]))
    history = torch.arange(len(load)) > 0
    return reward_terms(previous(load), load, previous(gap)*.001, gap*.001, previous(skew)*.001, skew*.001,
                        height*.001, valid, history)


def replay_terms(time, load, gap_mm, skew_mm, height_mm):
    unload, sync, hold, warning = array_terms(load, gap_mm, skew_mm, height_mm, np.ones(len(time), bool))
    return {str(int(t)): dict(unload=float(u), sync=float(s), hold_multiplier=float(h), warning=float(w))
            for t, u, s, h, w in zip(time, unload, sync, hold, warning, strict=True)}


def synthetic_audit():
    cases = {
        "stable_156mm": ([.53, .52], [.54, .51], [.1, .1], [.1, .1], 18, 18, 156, True, True),
        "normal_force_settling": ([1.1, 1.0], [.56, .52], [.2, .2], [.1, .2], 18, 18, 135, True, True),
        "fast_unload_with_opening": ([1.08, .92], [.65, .50], [.22, .02], [.90, .18], 124, 140, 139, True, True),
        "single_wheel_unloaded": ([.60, .60], [.9, .02], [.2, .2], [.2, 1.5], 100, 100, 142, True, True),
        "airborne": ([.65, .5], [.0, .0], [.9, .2], [2., 3.], 140, 157, 150, True, True),
        "aligned_again": ([.20, .65], [.42, .65], [1., .2], [.3, .1], 45, 15, 140, True, True),
        "pre_gate": ([1.08, .92], [.65, .50], [.22, .02], [.90, .18], 124, 140, 139, False, True),
        "after_snapshot": ([1.08, .92], [.65, .50], [.22, .02], [.90, .18], 140, 140, 139, True, False),
        "skew_109": ([.6, .6], [.6, .6], [.2, .2], [.2, .2], 109, 109, 140, True, True),
        "skew_140": ([.6, .6], [.6, .6], [.2, .2], [.2, .2], 140, 140, 140, True, True),
        "skew_190": ([.6, .6], [.6, .6], [.2, .2], [.2, .2], 190, 190, 140, True, True),
    }
    values = {}
    for name, (last, load, old_gap, gap, old_skew, skew, height, valid, history) in cases.items():
        args = (last, load, np.asarray(old_gap)*.001, np.asarray(gap)*.001, old_skew*.001, skew*.001,
                height*.001, valid, history)
        values[name] = dict(zip(("unload", "sync", "hold_multiplier", "warning"),
                                (float(v) for v in reward_terms(*(torch.tensor(a, dtype=torch.float32) for a in args))), strict=True))
    a = values
    checks = dict(base_reward_audit=audit_examples()["passed"],
                  stable_target_and_settling_untouched=all(a[key] == dict(unload=0., sync=0., hold_multiplier=1., warning=0.)
                                                            for key in ("stable_156mm", "normal_force_settling", "aligned_again", "pre_gate")),
                  anticipates_while_both_loaded=a["fast_unload_with_opening"]["warning"] > .8,
                  suppresses_hold=a["fast_unload_with_opening"]["hold_multiplier"] < .25,
                  single_and_dual_loss_ordered=0. < a["single_wheel_unloaded"]["unload"] < a["airborne"]["unload"] <= LOSS_MAX+1e-7,
                  no_artificial_drop_on_snapshot=a["after_snapshot"]["warning"] == 0.,
                  stronger_sync_at_observed_skew=.002 < a["skew_109"]["sync"] < a["skew_140"]["sync"] < a["skew_190"]["sync"],
                  sync_cap=abs(a["skew_190"]["sync"] - SYNC_EARLY-SYNC_TAIL) < 1e-7)
    return checks, values


def audit_reward(source, replay):
    checks, synthetic = synthetic_audit()
    coverage = []
    for seed in (507101, 507103):
        directory = source / f"review_{seed}"
        with np.load(directory / f"seed_{seed}.npz") as capture, np.load(directory / "sync.npz") as sync:
            samples = capture["samples"][144:180]
            seats = capture["seats"][144:180]
            skew = sync["skew_mm"][144:180]
        before, after, safe_seats = 0, 0, set()
        for s, x, seat in zip(samples, skew, seats, strict=True):
            clear = (s[:, 1] > 0) & (s[:, 2] == 0) & (s[:, 4:6].max(-1) == 0.)
            carrying = clear & (s[:, 3] >= 15.) & (s[:, 6:8].max(-1) <= 8.) & (s[:, 8:10].min(-1) >= .12) & (s[:, 8:10].sum(-1) >= .55)
            latched = np.maximum.accumulate(np.r_[False, False, False, carrying[2:-1] & carrying[1:-2] & carrying[:-3]])
            _, _, hold, _ = array_terms(s[:, 8:10], s[:, 6:8], x, s[:, 3], clear & latched)
            safe = carrying[:-3] & carrying[1:-2] & carrying[2:-1] & carrying[3:] & latched[:-3] & (s[:-3, 3] >= 35)
            if safe.any():
                safe_seats.add(int(seat)+1)
                before += int(safe.sum())
                after += int((safe & (hold.numpy()[:-3] >= .95)).sum())
        coverage.append(dict(seed=seed, stable_supported_ticks=before, unchanged_ticks=after, seats=sorted(safe_seats),
                             force_measurement="10 ms boundary-sample proxy"))
        if seed == 507101:
            s, x = samples[24], skew[24]
            selected = (s[:, 0] >= 1040.) & (s[:, 0] <= 1120.)
            t = s[selected]
            original = replay_terms(t[:, 0], t[:, 8:10], t[:, 6:8], x[selected], t[:, 3])

    report = json.loads((replay / "diagnosis.json").read_text(encoding="utf-8"))
    with np.load(replay / "replay.npz") as track:
        ms = track["ms"]
        frames = track["frames"]
        k = len(track["initial_qpos"]) + len(track["initial_qvel"])
    time = np.arange(1050, 1130, 10)
    averaged = []
    gaps = []
    for t in time:
        interval = [frame for frame in report["warp"] if t-10 < frame["ms"] <= t]
        if len(interval) != 20:
            raise ValueError("The replay audit requires all 20 substeps per 10 ms sample")
        averaged.append(np.mean([row["loads_bw"] for row in interval], axis=0))
        gaps.append(interval[-1]["gap_mm"])
    indices = [int(np.flatnonzero(ms == t)[0]) for t in time]
    sampled = frames[indices]
    closed = replay_terms(time, averaged, gaps, abs(sampled[:, k+9]-sampled[:, k+10]), sampled[:, k])
    checks.update(original_warning_at_1080=original["1080"]["warning"] >= .8 and original["1070"]["warning"] < .15,
                  averages_show_early_warning=closed["1080"]["warning"] >= .5 and closed["1070"]["warning"] < .15,
                  full_loss_stronger_than_warning=closed["1110"]["unload"] > closed["1100"]["unload"]
                  > closed["1090"]["unload"] > closed["1080"]["unload"],
                  stable_real_frames_preserved=all(row["stable_supported_ticks"] > 0 and row["unchanged_ticks"] >=
                                                  .90 * row["stable_supported_ticks"] for row in coverage),
                  multiple_seats=len(set.union(*(set(row["seats"]) for row in coverage))) >= 2)
    return dict(passed=all(checks.values()), checks=checks, synthetic=synthetic, original_10ms_proxy=original,
                same_start_rerun_averaged_substeps=closed, stable_real_frames=coverage)


if __name__ == "__main__":
    parser = training_arguments()
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--loss-replay", type=Path, required=True)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.audit_only:
        audit = audit_reward(args.source_run, args.loss_replay)
        print(json.dumps(audit, indent=2))
        raise SystemExit(0 if audit["passed"] else 1)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(args, env_type=UnloadEnv, audit_reward=lambda: audit_reward(args.source_run, args.loss_replay),
              reward_settings=dict(sync_max=SYNC_EARLY+SYNC_TAIL, sync_full_mm=170., trend_cap=TREND_MAX,
                                   extra_loss_cap=LOSS_MAX, max_hold_reduction=HOLD_REDUCTION,
                                   load_average_window_ms=10, residual_start_sha=digest(args.residual)),
              label="unload", seeds=EVAL_SEEDS)
