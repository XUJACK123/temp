"""Time-ordered rollout storage and PPO for the continuous standing residual."""

import math
import os

import torch
from torch import nn

from short_ppo import Head

PERIOD_MS = 100
SIGMA = .38
AUTHORITY = .15
GAMMA = .99
LAMBDA = .95


def advantages(rewards, values, next_values, terminated, boundary, valid, gamma=GAMMA, lam=LAMBDA):
    """GAE per world. A timeout can bootstrap, but cannot link across a reset."""
    out = torch.empty_like(rewards)
    future = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_values[t] * ~terminated[t] - values[t]
        future = torch.where(valid[t], delta + gamma * lam * future * ~boundary[t], 0.)
        out[t] = future
    return out


def submitted(nominal, residual, cap):
    return (nominal + residual * cap).clamp(-cap, cap)


def gaussian_log_prob(z, mu):
    return -.5 * ((z - mu) / SIGMA).square().sum(-1)


class StepReward:
    def __init__(self, clock):
        self.streak = torch.zeros_like(clock)
        self.awarded = torch.zeros_like(clock)
        self.carried = torch.zeros_like(clock, dtype=torch.bool)
        self.belly = torch.zeros_like(self.carried)
        self.potential = torch.zeros_like(clock, dtype=torch.float32)
        self.initialized = torch.zeros_like(self.carried)

    def advance(self, active, wheels, belly, forbidden, upright, angles, rates):
        support = (wheels.amin(1) >= .12) & (wheels.sum(1) >= .55) & ~belly & ~forbidden
        recontact = active & self.carried & belly & ~self.belly
        self.carried |= active & support
        self.belly.copy_(belly)
        self.streak.copy_(torch.where(active & upright, self.streak + 1, 0))
        elapsed_samples = self.streak - 1
        reward = .01 * (.35 * support.float() + .65 * upright.float())
        potential = torch.exp(-((angles / .14).square().mean(1) + (rates / .5).square().mean(1)))
        improvement = torch.where(self.initialized, potential-self.potential, 0.)
        reward += .12 * improvement * (support | (self.carried & ~belly & ~forbidden))
        self.potential.copy_(potential)
        self.initialized |= active
        reward -= .75 * recontact
        for level, (ticks, bonus) in enumerate(((100, .35), (300, .75), (1000, 2.))):
            earned = (elapsed_samples >= ticks) & (self.awarded <= level)
            reward += bonus * earned
            self.awarded.copy_(torch.where(earned, level + 1, self.awarded))
        return torch.where(active, reward, 0.)


class StepPPO:
    def __init__(self, device, width, rng, checkpoint=None, expert=None):
        self.rng = rng
        self.device = device = torch.device(device)
        with torch.inference_mode(False):
            self.net = Head().to(device)
            self.value = nn.Sequential(nn.Linear(width, 64), nn.Tanh(), nn.Linear(64, 1)).to(device)
            self.params = list(self.net.parameters()) + list(self.value.parameters())
            self.optim = torch.optim.Adam(self.params, lr=8e-5, fused=device.type == "cuda")
            self.update = 0
            if checkpoint:
                state = torch.load(checkpoint, map_location=device, weights_only=True)
                self.net.load_state_dict(state["policy"])
                self.value.load_state_dict(state["critic"])
                self.optim.load_state_dict(state["optimizer"])
                self.update = state["update"]
            self.expert = torch.load(expert, map_location=device, weights_only=True) if expert else None
            anchor = os.environ.get("WHEELLEG_STANDING_ANCHOR")
            self.anchor = None
            if anchor:
                self.anchor = Head().to(device).eval().requires_grad_(False)
                self.anchor.load_state_dict(torch.load(anchor, map_location=device, weights_only=True))

    def fit(self, rows):
        # The physics runner uses inference mode even across its callbacks.
        with torch.inference_mode(False), torch.enable_grad():
            data = {k: torch.stack(v).clone() for k, v in rows.items()}
            mask = data["valid"]
            count = int(mask.sum())
            if count < 32:
                return None
            gae = advantages(*(data[k] for k in ("reward", "value", "next_value", "terminated", "boundary", "valid")))
            returns = (data["value"] + gae)[mask]
            adv = gae[mask]
            adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-5)
            x, c, z, old = (data[k][mask] for k in ("x", "critic", "z", "logp"))
            stat = {}
            for _ in range(3):
                for ids in torch.randperm(count, device=self.device, generator=self.rng).split(8192):
                    mu = self.net(x[ids])
                    log_ratio = gaussian_log_prob(z[ids], mu) - old[ids]
                    ratio = log_ratio.clamp(-10, 10).exp()
                    objective = torch.minimum(ratio * adv[ids], ratio.clamp(.82, 1.18) * adv[ids])
                    loss_v = .5 * (self.value(c[ids]).flatten() - returns[ids]).square().mean()
                    loss = -objective.mean() + .5 * loss_v
                    if self.anchor is not None:
                        nominal = x[ids, -6:]
                        predicted = (nominal + AUTHORITY * mu.tanh()).clamp(-1, 1)
                        reference = (nominal + AUTHORITY * self.anchor(x[ids]).tanh()).clamp(-1, 1)
                        loss += .35 * ((predicted - reference) / AUTHORITY).square().mean()
                    if self.expert is not None:
                        n = min(len(ids), 2048)
                        ei = torch.randint(len(self.expert["x"]), (n,), device=self.device, generator=self.rng)
                        xx = self.expert["x"][ei]
                        nominal = self.expert["nominal_norm"][ei]
                        pred = submitted(nominal, self.net(xx).tanh() * AUTHORITY,
                                         nominal.new_ones(6))
                        target = self.expert["request_norm"][ei]
                        # Existing successes carry zero correction labels. Corrections
                        # are compared in the same submitted command space as V2.
                        loss += .15 * ((pred - target) / AUTHORITY).square().mean()
                    self.optim.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.params, .7)
                    self.optim.step()
                    stat = dict(loss=float(loss.detach()), approx_kl=float(((ratio-1.)-log_ratio).mean().detach()),
                                value_loss=float(loss_v.detach()))
            if not all(math.isfinite(v) for v in stat.values()):
                raise FloatingPointError("Non-finite PPO update")
            self.update += 1
            return dict(samples=count, reward=float(data["reward"][mask].mean()), **stat)

    def save(self, destination):
        destination.mkdir(parents=True, exist_ok=True)
        paths = [destination / f"update_{self.update:04d}{suffix}.pt" for suffix in ("", "_actor")]
        for path, data in zip(paths, (
            dict(policy=self.net.state_dict(), critic=self.value.state_dict(),
                 optimizer=self.optim.state_dict(), update=self.update),
            self.net.state_dict(),
        )):
            temp = path.with_suffix(".pending")
            torch.save(data, temp)
            os.replace(temp, path)
        return paths
