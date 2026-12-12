"""Matched physical-rollout rewards for the post-contact correction experiment."""

import math

import torch

from transfer_reward import TransferReward


SUPPORT_CONFIRM_TICKS = 5  # 40 ms between the first and fifth 10 ms samples.


def dual_support(state):
    return ((state[..., :2].amin(-1) >= .12) & (state[..., :2].sum(-1) >= .55)
            & (state[..., 4:6].amax(-1) <= .08) & (state[..., 6:8].amax(-1) < .5)
            & (state[..., 3] >= .15))


class WarpSupportReward:
    def __init__(self, sample, *, sustained, high_hold_steps=30):
        self.base = TransferReward()
        self.high_hold_steps = high_hold_steps
        self.memory = self.base.initial_memory(sample)
        self.sustained = sustained
        self.confirmed = sample.new_zeros((*sample.shape[:-1], SUPPORT_CONFIRM_TICKS))

    def reset(self, ids):
        self.memory[ids] = 0.
        self.confirmed[ids] = 0.

    def step(self, state, active, stopped):
        valid = active & ~stopped
        parts, next_memory = self.base.whole_step(state, self.memory)
        if self.high_hold_steps > 30:
            high = dual_support(state) & (state[..., 3] >= .80)
            high_steps = ((self.memory[..., 4]+1.) * high).clamp_max(self.high_hold_steps)
            high_best = torch.maximum(high_steps, self.memory[..., 5])
            angular = state[..., 13:15].abs().amax(-1) * 10.
            quiet = 1. / (1. + (angular / 1.5).square() + (state[..., 12] / .30).square())
            parts[..., 3] = .010 * (high_best - self.memory[..., 5]) * (.75 + .25 * quiet)
            next_memory[..., 4] = high_steps
            next_memory[..., 5] = high_best
        if self.sustained:
            height = state[..., 3] * .10
            support = valid & dual_support(state)
            fresh = torch.cat((self.confirmed[..., 1:], height[..., None]), -1)
            self.confirmed = torch.where(support[..., None], fresh, 0.)
            # The minimum across the whole confirmation window excludes transient height peaks.
            stable_height = self.confirmed.amin(-1)
            credited_height, credited_finish = self.memory[..., 0], self.memory[..., 1]
            angular = state[..., 13:15].abs().amax(-1) * 10.
            quiet = 1. / (1. + (angular / 1.5).square() + (state[..., 12] / .30).square())
            progress = ((stable_height - .015) / .065).clamp(0., 1.)
            finish = ((stable_height - .080) / .030).clamp(0., 1.) * quiet
            next_height = torch.maximum(credited_height, progress)
            next_finish = torch.maximum(credited_finish, finish)
            parts[..., 1] = .120 * (next_height - credited_height)
            parts[..., 2] = .040 * (next_finish - credited_finish)
            next_memory[..., 0] = next_height
            next_memory[..., 1] = next_finish
        self.memory = torch.where(valid[..., None], next_memory, self.memory)
        parts = parts * valid[..., None]
        terminal = -.04 * (active & stopped)
        return parts, terminal


def audit_examples():
    names = ("stable", "short_spike", "lost_wheel", "tilted", "low_only")
    n = len(names)
    inputs = torch.zeros(n, 38, 15)
    inputs[..., :2] = .40
    inputs[..., 3] = .28
    inputs[:4, 4:14, 3] = torch.linspace(.28, .96, 10)
    inputs[:4, 14:, 3] = .96
    inputs[1, 13:, 3] = .30
    inputs[2, 9:, 0] = .01
    inputs[2, 9:, 4] = .17
    inputs[3, 12:, 9] = math.radians(24.)
    results = {}
    for group, sustained in (("A", False), ("B", True)):
        scorer = WarpSupportReward(inputs[:, 0], sustained=sustained)
        parts = []
        active = torch.ones(n, dtype=torch.bool)
        ended = torch.zeros_like(active)
        for state in inputs.unbind(1):
            score, _ = scorer.step(state, active, ended)
            parts.append(score)
        values = torch.stack(parts, 1)
        results[group] = {name: dict(total=float(values[i].sum()), height=float(values[i, :, 1:3].sum()),
                                    high=float(values[i, :, 3].sum()), max_high=float(values[i, :, 3].max()),
                                    early_height=float(values[i, :4, 1:3].sum())) for i, name in enumerate(names)}
    a, b = results["A"], results["B"]
    checks = dict(height_waits_40ms=b["stable"]["early_height"] == 0. and a["stable"]["early_height"] > 0.,
                  sustained_beats_spike=b["stable"]["total"] > b["short_spike"]["total"],
                  spike_height_credit_reduced=b["short_spike"]["height"] < a["short_spike"]["height"],
                  lost_wheel_height_credit_reduced=b["lost_wheel"]["height"] < a["lost_wheel"]["height"],
                  same_high_hold=all(abs(a[name]["high"] - b[name]["high"]) < 1e-7 for name in names),
                  tilt_penalized=all(group["tilted"]["total"] < group["stable"]["total"] for group in (a, b)))
    return dict(passed=all(checks.values()), checks=checks, synthetic=results)
