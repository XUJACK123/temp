"""Explore near a measured hip-leading action while keeping policy samples intact."""
import json
from pathlib import Path

import torch

import coordination_target_control as pd


BOARD_ORDER = (3, 4, 5, 0, 1, 2)


class HipKneeExploration:
    def __init__(self, env, reference, estimates_path, onset_path):
        self.env = env
        self.reference = reference
        self.controller = env.e.coordination_target_controller
        self.indices = env.ids[(env.ids // 3) % 4 == 0]
        self.seats = env.seat[self.indices]
        estimates = json.loads(Path(estimates_path).read_text())
        self.goals = env.e.tensor([row["qpos"][7:] for row in estimates])[self.seats]
        self.effort = env.e.tensor([row["motor_nm"] for row in estimates])[self.seats]
        baseline = json.loads(Path(onset_path).read_text())[0]["time_ms"]
        onset = env.e.tensor(baseline)[..., 0].reshape(-1, 3).median(0).values / 10.
        self.start = onset[self.seats] - 16.
        self.hips = list(pd.HIPS)
        self.knees = list(pd.KNEES)
        self.wheels = list(pd.WHEELS)

    def __call__(self, sample):
        i = self.indices
        env = self.env
        e = env.e
        steps = env.elapsed[i] - self.start
        active = (steps >= 0.) & (steps < 78.) & (e.phase[i] > 0) & ~env.done[i]
        phase = (steps / 10.).clamp(0., 1.)
        phase = .4 * phase.square() * (3. - 2. * phase) * ((78. - steps) / 12.).clamp(0., 1.)
        history = env.history[i]
        c = self.controller
        lower, upper = self.reference.action_limits.unbind()
        center, radius = (lower + upper) * .5, (upper - lower) * .5
        base = self.reference(history[:, -1], history.flatten(1))
        reference = self.reference.targets(base)[:, BOARD_ORDER]
        q = e._reported_positions(e.qpos[:, 7:])[i]
        spring, _ = e.plant.spring(q, torch.zeros_like(q))
        hold = pd.motor_to_joint(self.effort, e.plant.linkage(q), e.plant.sign)
        hold[:, self.knees] += spring
        target = (self.goals - c.reference + hold / pd.LEG_KP) / c.scale
        weights = phase[:, None].expand(-1, 6).clone()
        weights[:, self.knees] *= ((steps - 8.) / 10.).clamp(0., 1.)[:, None]
        weights[:, self.wheels] = 0.
        guide = reference.lerp(target, weights).clamp(c.minimum, c.maximum)[:, BOARD_ORDER]
        guide_latent = center + radius * ((guide - center) / radius).clamp(-.999, .999).atanh()
        correction = (guide_latent - base).clamp(-2., 2.)

        # The affine map is independent of the trainable actor parameters.
        # PPO still uses the original latent Gaussian draw and its log probability.
        guided = .50 * sample[i] + .50 * base + correction
        output = sample.clone()
        output[i] = torch.where(active[:, None], guided, sample[i])
        return output
