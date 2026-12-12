"""Shared differentiable Hero reward and replay audit for low-to-high transfer."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch


class TransferReward:
    bootstrap_imagination = False
    memory_dim = 6
    support_column = 3

    def termination_cost(self, memory):
        return memory[..., 0].new_full(memory.shape[:-1], .04)

    def initial_memory(self, state):
        return state.new_zeros((*state.shape[:-1], self.memory_dim))

    def whole_step(self, state, memory):
        best_height, best_finish, low_spent, carry_steps, high_steps, high_best = memory.unbind(-1)
        low_load = state[..., :2].amin(-1)
        total_load = state[..., :2].sum(-1)
        height = state[..., 3] * .10
        gap = state[..., 4:6].amax(-1) * .10
        free = (1. - state[..., 6:8].clamp(0., 1.)).prod(-1)
        balance_speed = state[..., 13:15].abs().amax(-1) * 10.
        pitch_forecast = state[..., 9] + .70 * state[..., 14]
        tilt = torch.maximum(state[..., 8:10].abs().amax(-1), pitch_forecast.abs())
        support = (torch.minimum(((low_load - .06) / .06).clamp(0., 1.),
                                 ((total_load - .40) / .15).clamp(0., 1.))
                   * ((.012 - gap) / .004).clamp(0., 1.) * free)
        low = support * ((height - .012) / .003).clamp(0., 1.)
        low_reward = torch.minimum(.002 * low * (1. - ((height - .065) / .015).clamp(0., 1.)),
                                   (.030 - low_spent).clamp_min(0.))
        carry_steps = (carry_steps + 1.) * low
        ready = ((carry_steps - 1.) / 2.).clamp(0., 1.)
        reached = ((height - .015) / .065).clamp(0., 1.) * ready
        next_height = torch.maximum(best_height, reached)
        height_reward = .120 * (next_height - best_height)
        quiet = 1. / (1. + (balance_speed / 1.5).square() + (state[..., 12] / .30).square())
        finish = ((height - .080) / .030).clamp(0., 1.) * ready * quiet
        next_finish = torch.maximum(best_finish, finish)
        finish_reward = .040 * (next_finish - best_finish)
        high = support * ((height - .075) / .005).clamp(0., 1.)
        high_steps = ((high_steps + 1.) * high).clamp_max(30.)
        next_high_best = torch.maximum(high_best, high_steps)
        hold_reward = .010 * (next_high_best - high_best) * (.75 + .25 * quiet)
        # Allow leaning at low clearance, then charge the larger of present and projected tilt.
        tilt_ramp = ((height - .065) / .030).clamp(0., 1.)
        tilt_cost = (.004 * tilt_ramp * (.10 + .90 * support)
                     * ((tilt - math.radians(8.)) / math.radians(17.)).clamp(0., 1.).square())
        drop = ((.12 - low_load) / .12).clamp(0., 1.)
        loss_cost = .0015 * tilt_ramp * drop + .0015 * tilt_ramp * (1. - free)
        brake = ((state[..., 12] - (.56 - .30 * tilt_ramp)) / .45).clamp(0., 1.)
        brake_cost = .0015 * tilt_ramp * brake.square()
        parts = torch.stack((low_reward, height_reward, finish_reward, hold_reward,
                             -tilt_cost, -loss_cost, -brake_cost), dim=-1)
        memory = torch.stack((next_height, next_finish, low_spent + low_reward,
                              carry_steps, high_steps, next_high_best), dim=-1)
        return parts, memory


NAMES = ("light_wheel_load", "loaded_height", "finish_height", "high_hold",
         "tilt", "contact_or_load_loss", "fast_ascent")


def trace_states(samples, vertical_velocity=None):
    samples = np.asarray(samples, dtype=np.float32)
    state = torch.zeros((*samples.shape[:-1], 15))
    state[..., :2] = torch.from_numpy(samples[..., 8:10].copy())
    state[..., 3] = torch.from_numpy(samples[..., 3].copy()) * .01
    state[..., 4:6] = torch.from_numpy(samples[..., 6:8].copy()) * .01
    state[..., 6:8] = torch.from_numpy(samples[..., 4:6].copy())
    state[..., 8:10] = torch.from_numpy(samples[..., 10:12].copy())
    state[..., 13:15] = torch.from_numpy(samples[..., 12:14].copy()) * .1
    if vertical_velocity is None:
        diff = np.diff(samples[..., 3], axis=-1, prepend=samples[..., :1, 3])
        vertical_velocity = diff / 10.
    state[..., 12] = torch.from_numpy(np.asarray(vertical_velocity, dtype=np.float32).copy())
    return state


def replay(samples, vertical_velocity=None):
    profile = TransferReward()
    state = trace_states(samples, vertical_velocity)
    memory = profile.initial_memory(state[:, 0])
    totals = state.new_zeros((len(state), len(NAMES)))
    maxima = state.new_zeros(len(state))
    terminal = state.new_zeros(len(state))
    seen_failure = torch.zeros(len(state), dtype=torch.bool)
    for tick, current in enumerate(state.unbind(1)):
        active = torch.as_tensor(samples[:, tick, 1] > 0)
        failed = torch.as_tensor(samples[:, tick, 2] != 0)
        counted = active & ~failed & ~seen_failure
        parts, revised = profile.whole_step(current, memory)
        memory = torch.where(counted[:, None], revised, memory)
        totals += parts * counted[:, None] * .9975 ** tick
        maxima = torch.maximum(maxima, parts[:, TransferReward.support_column] * counted)
        terminal += (active & failed & ~seen_failure) * -.04 * .9975 ** tick
        seen_failure |= failed
    return [dict(components=dict(zip(NAMES, parts.tolist(), strict=True)),
                 terminal=float(cost), total=float(parts.sum() + cost), maximum_hold_step=float(maximum))
            for parts, cost, maximum in zip(totals, terminal, maxima, strict=True)]


def canonical_examples():
    rows = np.zeros((7, 70, 15), dtype=np.float32)
    rows[..., 0] = np.arange(70) * 10
    rows[..., 1] = 1
    rows[..., 8:10] = .39
    rows[0, :, 4] = 1.
    rows[1, :, 3] = 35.
    rows[2:, :, 3] = np.r_[np.linspace(30., 105., 26), np.full(44, 105.)]
    # The two traces start alike, then one tips while still load bearing and the other loses one wheel.
    rows[3, 19:, 11] = math.radians(22.)
    rows[3, 19:, 13] = 2.
    rows[4, 22:, 9] = .0
    rows[4, 22:, 7] = 13.
    rows[4, 28:, 3] = 0.
    rows[5] = rows[4]
    rows[5, 31:] = rows[2, 31:]
    rows[6, 20:, 6:8] = 20.
    rows[6, 20:, 8:10] = 0.
    rows[6, 22:25, 3] = 165.
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sources", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    names = ("seated", "low_hold", "stable_rise", "tilted_rise", "lost_wheel", "recaptured", "airborne_spike")
    canonical = dict(zip(names, replay(canonical_examples()), strict=True))
    score = {key: row["total"] for key, row in canonical.items()}
    checks = {"rising_beats_low_hold": score["stable_rise"] > score["low_hold"],
              "excessive_tilt_costs": score["stable_rise"] > score["tilted_rise"],
              "retention_beats_airborne": score["stable_rise"] > score["airborne_spike"],
              "recapture_beats_loss": score["recaptured"] > score["lost_wheel"],
              "no_reward_for_sitting": score["seated"] == 0.,
              "step_hold_cap": all(row["maximum_hold_step"] <= .010001 for row in canonical.values())}
    histories = []
    for source in args.sources:
        for file in sorted(source.glob("seed_*/case_*.npz")):
            with np.load(file) as archive:
                trace = archive["trace"]
                vz = None
                if "motion" in archive:
                    motions = archive["motion"][..., -1]
                    vz = np.concatenate((motions[:, :1], motions), axis=1)
                scores = replay(trace, vz)
            baseline = max(row["total"] for row in scores[:2])
            candidate = min(row["total"] for row in scores[2:])
            histories.append(dict(source=file.as_posix(), paired=candidate > baseline,
                                  baseline_max=baseline, candidate_min=candidate, rows=scores))
    passed = all(checks.values()) and bool(histories) and all(row["paired"] for row in histories)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(passed=passed, checks=checks, canonical=canonical, real_warp=histories),
                                   indent=2, allow_nan=False) + "\n")
    print(score, flush=True)
    print(f"Historical comparisons: {sum(row['paired'] for row in histories)}/{len(histories)}", flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
