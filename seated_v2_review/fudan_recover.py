"""Fudan first-recover observation, targets, reward and PPO on board-field."""

import math

import torch
from torch import nn

from board_field_env import FieldEnv
from coordination_target_control import LEGS, VirtualLegTargets, motor_to_joint


DT = .01
WINDOW = 48
HORIZON = 2000
WORLD_COUNT = 2048
ROLLOUT_OUTCOMES = ("finished", "lift", "low50", "low100", "high1000", "hip_stop")
# Board-field coordinates are right first. This permutation is its own inverse.
SIDE_ORDER = (3, 4, 5, 0, 1, 2)
WEIGHTS = {
    "tracking_lin_vel": 1., "tracking_lin_vel_enhance": 1.,
    "tracking_ang_vel": 1., "base_height": 1., "base_height_enhance": 1.,
    "orientation": -20., "nominal_state": -1., "lin_vel_z": -.1,
    "ang_vel_xy": -.05, "dof_vel": -5e-5, "dof_acc": -2.5e-7,
    "torques": -1e-4, "action_rate": -.1, "action_smooth": -.1,
    "collision": -1., "dof_pos_limits": -1.,
}


class RecoverTargets(VirtualLegTargets):
    def __init__(self, env, limits):
        scale = env.rest.new_tensor([.5, .5, 10., .5, .5, 10.])
        super().__init__(env, env.rest, scale)
        lower = env.rest.new_tensor([0., 0., -75., 0., 0., -75.])
        upper = env.rest.new_tensor([0., 0., 75., 0., 0., 75.])
        lower[list(LEGS)], upper[list(LEGS)] = limits[:, 0], limits[:, 1]
        self.minimum = (lower - self.reference) / self.scale
        self.maximum = (upper - self.reference) / self.scale
        self.target = torch.zeros_like(self.action)
        self.requested = torch.zeros_like(self.action)
        self.motor = torch.zeros_like(self.action)
        self.virtual_effort = torch.zeros_like(self.action)
        self.mask.fill_(True)

    def request(self, q, qd, direct):
        self.target.copy_(self.reference + self.action * self.scale)
        motor = super().request(q, qd, direct)
        self.requested.copy_(motor)
        return motor

    def record_executed(self, q, motor):
        self.motor.copy_(motor)
        self.virtual_effort.copy_(motor_to_joint(motor, self.plant.linkage(q), self.plant.sign))


def leg_vectors(env):
    plant = env.e.wheel_plant
    hips = [plant.joints[0], plant.joints[3]]
    delta = plant.geom_pos[:, plant.wheels] - plant.anchors[:, hips]
    return torch.bmm(delta, plant.xmat[:, plant.base])


def reward_terms(v, omega, gravity, h, goal, qd, acceleration, effort, a, prev, prev2,
                 leg_delta, limit_excess):
    speed_error = v[:, 0].square()
    height_error = (h - goal).square()
    return torch.stack((
        1.3 * (-speed_error / .25).exp(),
        1.3 * ((-speed_error / 2.5).exp() - 1.),
        (-omega[:, 2].square() / .25).exp(),
        1.5 * (-1000. * height_error).exp(),
        (-height_error / .01).exp() - 1.,
        gravity[:, :2].square().sum(1),
        leg_delta.square(),
        v[:, 2].square(),
        omega[:, :2].square().sum(1),
        qd[:, LEGS].square().sum(1),
        acceleration.square().sum(1),
        effort.square().sum(1),
        (a - prev).square().sum(1),
        (a - 2. * prev + prev2)[:, LEGS].square().sum(1),
        torch.zeros_like(h),
        limit_excess.sum(1),
    ), dim=1)


class RecoverEnv(FieldEnv):
    frame_features = 25
    use_field_rewards = False

    def __init__(self, factory, n, seed, *, kinds=None, short=False, perturb="nominal", stagger=False):
        self.short = short
        self.stagger = stagger
        self.perturb = perturb
        super().__init__(factory, n, seed, "A", None, kind=kinds,
                         course=(0, 0, 0, 0, 100), stress="nominal")
        self.stagger = False
        self.e.coordination_target_controller = RecoverTargets(self.e, self.limits)
        self.coordination_action_interface = "fudan_recover"
        self.scales = self.e.tensor(list(WEIGHTS.values())) * DT
        self.masked_reward = self.e.tensor([0.]).expand(n, len(WEIGHTS))
        self.nominal_weight = self.e.weight

    def policy_command(self, action):
        ctrl = self.e.coordination_target_controller
        return action[:, SIDE_ORDER].clamp(ctrl.minimum, ctrl.maximum)

    def reset(self, ids):
        if not hasattr(self, "prior"):
            e = self.e
            self.prior = self.zero.clone()
            self.prior2 = self.zero.clone()
            self.latest = self.zero.clone()
            self.acceleration = self.zero.clone()
            self.actions_taken = self.ids.new_zeros(3)
            self.early_actions = self.ids.new_zeros(3)
            self.horizon = torch.full_like(self.ids, HORIZON)
            self.perturb_kind = torch.zeros_like(self.ids)
            self.target_height = round(float(self.static_pose[1, 2] - e.floor_z), 3)
            if not math.isfinite(self.target_height) or self.target_height <= 0.:
                raise ValueError("Standing pose must define a positive root height")
            self.limits = torch.stack((self.hip_range[:, 0], self.knee_guard[0],
                                       self.hip_range[:, 1], self.knee_guard[1]))
            center = self.limits.mean(1, keepdim=True)
            self.soft_limits = center + .97 * (self.limits - center)
        for tensor in (self.prior, self.prior2, self.latest, self.acceleration):
            tensor[ids] = 0.
        self.horizon[ids] = HORIZON
        if self.stagger:
            self.horizon[ids] = torch.randint(300, HORIZON + 1, (len(ids),),
                                              generator=self.rng, device=self.device)
        if self.short:
            short_ids = ids[(ids // 3) % 4 != 3]
            self.horizon[short_ids] = torch.randint(200, 401, (len(short_ids),),
                                                    generator=self.rng, device=self.device)
        super().reset(ids)
        ctrl = self.e.coordination_target_controller
        if ctrl is not None:
            for value in (ctrl.target, ctrl.requested, ctrl.motor, ctrl.virtual_effort):
                value[ids] = 0.

    def randomize(self, ids):
        super().randomize(ids)
        e, p = self.e, self.p
        if self.perturb == "nominal":
            self.perturb_kind[ids] = 0
            return
        u = torch.rand((len(ids), 7), generator=self.rng, device=self.device)
        pair = (u[:, 1] * 3).long()
        if self.perturb == "mixture":
            # Each row marks the three independent physical perturbations.
            key = (1 << pair)
            key = torch.where(u[:, 0] < .6, 0, torch.where(u[:, 0] < .9, key, 7 ^ key))
        else:
            key = torch.full_like(pair, {"drive": 1, "grip": 2, "delay": 4}[self.perturb])
        self.perturb_kind[ids] = key
        e.motor_effectiveness[ids[:, None], [2, 5]] *= 1. + .10 * (2.*u[:, 2:4] - 1.) * (
            (key & 1) != 0)[:, None]
        self.tyre_scale[ids] = 1. + .15 * (2.*u[:, 4] - 1.) * ((key & 2) != 0)
        side_delay = ((u[:, 5:7] > .5) & (((key & 4) != 0)[:, None])).long()
        p.delays[ids] += side_delay.repeat_interleave(3, dim=1)
        p.apply(ids)

    def frame(self):
        e = self.e
        gravity = -self.rotation(e.robot.data.root_quat_w)[:, 2]
        q = e._reported_positions(e.qpos[:, 7:])
        shift = q - e.rest
        shift[:, [0, 3]] = self.wrap(shift[:, [0, 3]])
        command = torch.zeros_like(gravity)
        command[:, 2] = self.target_height * 5.
        velocity = (e.observer.qd if self.actor_encoder_velocity_age_ms is None
                    else e.wheel_plant.actor_encoder_velocity)
        return torch.cat((e.rollout_omega*.25, gravity, command, shift[:, [3, 4, 0, 1]],
                          velocity[:, SIDE_ORDER]*.05, self.latest), 1).clamp(-100., 100.)

    def learning_observation(self):
        e = self.e
        obs = self.history[:, -1]
        height_probe = ((e.robot.data.root_pos_w[:, 2:3] - e.terrain_z[:, None] - .5)
                        .clamp(-1., 1.) * 5.).expand(-1, 77)
        zeros = torch.zeros_like(self.latest)
        friction = (self.p.floor_scale * self.p.nominal_floor[0])[:, None]
        restitution = zeros[:, :1]
        privileged = torch.cat((e.robot.data.root_lin_vel_b * 3., obs, self.prior, self.prior2,
                                self.acceleration[:, SIDE_ORDER] * .0025, height_probe,
                                e.coordination_target_controller.virtual_effort[:, SIDE_ORDER] * .05, zeros[:, :1],
                                zeros[:, :3], zeros, friction, restitution), 1)
        return obs, self.history.flatten(1), privileged

    def step(self, action, horizon=None):
        e = self.e
        enabled = (e.phase != 0) & ~self.done
        new_attempt = enabled & (self.elapsed == 0) & (self.kind == 4)
        early = enabled & (self.elapsed < 120) & (self.kind == 4)
        self.actions_taken.add_((new_attempt[:, None] & (self.seat[:, None] == self.ids[:3])).sum(0))
        self.early_actions.add_((early[:, None] & (self.seat[:, None] == self.ids[:3])).sum(0))
        self.prior2.copy_(self.prior)
        self.prior.copy_(self.latest)
        self.latest.copy_(action.clamp(-100., 100.) * enabled[:, None])
        before_velocity = e.qvel[:, 6:].clone()
        _, ended, timeout = super().step(self.latest, self.horizon if horizon is None else horizon)
        self.acceleration.copy_((e.qvel[:, 6:] - before_velocity) / DT)
        gravity = -self.rotation(e.robot.data.root_quat_w)[:, 2]
        vectors = leg_vectors(self)
        angle = torch.atan2(vectors[:, :, 0], -vectors[:, :, 2])
        leg_delta = self.wrap(angle[:, 0] - angle[:, 1])
        legs = e.qpos[:, [7, 8, 10, 11]]
        excess = (self.soft_limits[:, 0] - legs).clamp_min(0.) + (
            legs - self.soft_limits[:, 1]).clamp_min(0.)
        raw = reward_terms(e.robot.data.root_lin_vel_b, e.qvel[:, 3:6], gravity,
                           e.robot.data.root_pos_w[:, 2] - e.terrain_z, self.target_height,
                           e.qvel[:, 6:], self.acceleration, e.coordination_target_controller.virtual_effort, self.latest,
                           self.prior, self.prior2, leg_delta, excess)
        weighted = raw * self.scales
        reward = weighted.clamp(-DT, DT)
        self.masked_reward = torch.where(enabled[:, None], reward, 0.)
        self.raw_totals = torch.where(enabled[:, None], raw, 0.).sum(0)
        self.clip_totals = ((weighted.abs() > DT) & enabled[:, None]).sum(0)
        return self.masked_reward.sum(1), ended, timeout

    def tensors(self):
        ctrl = self.e.coordination_target_controller
        return dict(super().tensors(), prior=self.prior, prior2=self.prior2, latest=self.latest,
                    acceleration=self.acceleration, horizon=self.horizon, perturb_kind=self.perturb_kind,
                    target=ctrl.target, requested=ctrl.requested, executed=ctrl.motor,
                    virtual_effort=ctrl.virtual_effort)


def mlp(*layers):
    modules = []
    for index, (width, next_width) in enumerate(zip(layers, layers[1:])):
        modules.append(nn.Linear(width, next_width))
        if index < len(layers) - 2:
            modules.append(nn.ELU())
    return nn.Sequential(*modules)


class RecoverPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = mlp(125, 128, 64, 3)
        self.actor = mlp(28, 128, 64, 32, 6)
        self.critic = mlp(144, 256, 128, 64, 1)
        self.std = nn.Parameter(torch.ones(6))
        self.register_buffer("action_limits", None)

    def load_recover_state(self, state):
        limit = state.get("action_limits")
        self.action_limits = None if limit is None else limit.to(self.std.device)
        self.load_state_dict(state)

    def set_action_range(self, controller):
        self.action_limits = torch.stack((controller.minimum[list(SIDE_ORDER)],
                                          controller.maximum[list(SIDE_ORDER)]))

    def forward(self, obs, history):
        mean = self.actor(torch.cat((obs, self.encoder(history).detach()), dim=1))
        if self.action_limits is not None:
            lower, upper = self.action_limits.unbind()
            center, radius = (lower + upper) * .5, (upper - lower) * .5
            mean = center + 1.4 * radius * ((mean - center) / (1.4 * radius)).tanh()
        return mean

    def targets(self, sample):
        if self.action_limits is None:
            return sample
        lower, upper = self.action_limits.unbind()
        center, radius = (lower + upper) * .5, (upper - lower) * .5
        # One monotone map is used by both the behavior and updated policy.
        # Its Jacobian cancels in the PPO likelihood ratio.
        return center + radius * ((sample - center) / radius).tanh()

    def value(self, history, privileged):
        return self.critic(torch.cat((privileged, self.encoder(history).detach()), dim=1)).squeeze(1)

    def optimizers(self):
        return (torch.optim.Adam([*self.actor.parameters(), *self.critic.parameters(), self.std], lr=.001),
                torch.optim.Adam(self.encoder.parameters(), lr=.001))


class RecoverInference(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, obs, history):
        return self.policy.targets(self.policy(obs, history))


def log_probability(sample, mean, std):
    return (-.5 * ((sample - mean) / std).square() - std.log() - .5 * math.log(2. * math.pi)).sum(-1)


@torch.no_grad()
def collect(env, policy, steps=WINDOW, *, exploration_transform=None):
    device = env.device
    obs, history, privileged = env.learning_observation()
    obs_log = torch.empty((steps, *obs.shape), device=device)
    hist_log = torch.empty((steps, *history.shape), device=device)
    priv_log = torch.empty((steps, *privileged.shape), device=device)
    actions = torch.empty((steps, env.n, 6), device=device)
    means = torch.empty_like(actions)
    values, next_values, logs, rewards = torch.empty((4, steps, env.n), device=device)
    enabled, terminated, boundary = torch.empty((3, steps, env.n), device=device, dtype=torch.bool)
    std = policy.std.clamp_min(1e-4).clone()
    totals = torch.zeros((3, len(WEIGHTS)), device=device)
    outcomes = torch.zeros(len(ROLLOUT_OUTCOMES), device=device, dtype=torch.long)
    for tick in range(steps):
        obs_log[tick], hist_log[tick], priv_log[tick] = obs, history, privileged
        mean = policy(obs, history)
        sample = mean + std * torch.randn_like(mean)
        actions[tick], means[tick], logs[tick] = sample, mean, log_probability(sample, mean, std)
        values[tick] = policy.value(history, privileged)
        enabled[tick] = (env.e.phase > 0) & ~env.done
        # An exogenous translation of the sampled action is part of the training
        # environment. The stored Gaussian sample and its likelihood stay paired.
        executed_sample = sample if exploration_transform is None else exploration_transform(sample)
        reward, ended, timeout = env.step(policy.targets(executed_sample))
        terminated[tick], boundary[tick], rewards[tick] = ended, ended | timeout, reward
        totals[0] += env.raw_totals
        totals[1] += env.masked_reward.sum(0)
        totals[2] += env.clip_totals
        if tick > 0:
            next_values[tick - 1] = torch.where(boundary[tick - 1], next_values[tick - 1], values[tick])
        ids = env.done.nonzero().flatten()
        if len(ids) or tick + 1 == steps:
            next_obs = env.learning_observation()
            next_values[tick] = policy.value(next_obs[1], next_obs[2])
            if len(ids):
                durations = env.longest[ids]
                outcomes += torch.stack((env.done.sum(), env.lifted[ids].sum(),
                                         (durations[:, 0] >= 6).sum(), (durations[:, 0] >= 11).sum(),
                                         (durations[:, 1] >= 101).sum(), ((env.reason[ids] & 1) != 0).sum()))
                env.reset(ids)
        obs, history, privileged = env.learning_observation()
    advantage = torch.empty_like(rewards)
    tail = torch.zeros_like(rewards[0])
    for i in range(steps - 1, -1, -1):
        delta = rewards[i] + .99 * next_values[i] * ~terminated[i] - values[i]
        tail = delta + (.99 * .95) * tail * ~boundary[i]
        advantage[i] = tail
    valid = enabled.flatten()
    data = tuple(x.flatten(0, 1)[valid] for x in
                 (obs_log, hist_log, priv_log, actions, means, logs, values, advantage, values + advantage))
    env.last_rollout_outcomes = outcomes
    return data, std, totals


def update(policy, optimizers, data, old_std, *, std_floor=1e-4, lr_cap=1e-2):
    optimizer, encoder_optimizer = optimizers
    obs, history, privileged, action, old_mean, old_log, old_value, advantage, goal = data
    if len(obs) < 4:
        return None
    advantage = (advantage - advantage.mean()) / advantage.std().clamp_min(1e-8)
    kl = None
    for _ in range(5):
        for ids in torch.randperm(len(obs), device=obs.device).tensor_split(4):
            mean = policy(obs[ids], history[ids])
            value = policy.value(history[ids], privileged[ids])
            std = policy.std.clamp_min(1e-4)
            with torch.no_grad():
                kl = ((std / old_std).log() + (
                    old_std.square() + (old_mean[ids] - mean).square()) / (2. * std.square()) - .5
                ).sum(1).mean().item()
                rate = optimizer.param_groups[0]["lr"]
                if kl > .010:
                    optimizer.param_groups[0]["lr"] = max(1e-5, rate / 1.5)
                elif 0. < kl < .0025:
                    optimizer.param_groups[0]["lr"] = min(lr_cap, rate * 1.5)
            ratio = (log_probability(action[ids], mean, std) - old_log[ids]).exp()
            policy_loss = -torch.minimum(ratio * advantage[ids], ratio.clamp(.8, 1.2) * advantage[ids]).mean()
            clipped_value = old_value[ids] + (value - old_value[ids]).clamp(-.2, .2)
            value_loss = torch.maximum((value - goal[ids]).square(),
                                       (clipped_value - goal[ids]).square()).mean()
            loss = policy_loss + value_loss - .01 * std.log().sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], 1., error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                policy.std.clamp_min_(std_floor)
    for _ in range(5):
        for ids in torch.randperm(len(obs), device=obs.device).tensor_split(4):
            error = (policy.encoder(history[ids]) - privileged[ids, :3]).square().mean()
            encoder_optimizer.zero_grad(set_to_none=True)
            error.backward()
            nn.utils.clip_grad_norm_(policy.encoder.parameters(), .1, error_if_nonfinite=True)
            encoder_optimizer.step()
    return dict(kl=kl, loss=float(loss.detach()), encoder_loss=float(error.detach()),
                lr=optimizer.param_groups[0]["lr"], std=policy.std.detach().cpu().tolist())
