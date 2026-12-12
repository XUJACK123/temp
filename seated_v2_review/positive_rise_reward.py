"""Positive-only task rewards for the board-field complete-seated PPO run."""

import math

import torch

from train_recover_ppo import DT, HORIZON, RecoverEnv


MILESTONES = (
    (0, 11, .03), (0, 21, .05), (0, 31, .08),
    (1, 31, .24), (1, 101, .50), (2, 301, .90), (2, 1001, 1.50),
)
COUNTERS = ("initial_belly", "best_transfer", "paid_milestones", "attempts", "reward_sum")
SOFT_LIMIT_COUNTERS = ("soft_limit_stats",)
POSE_COUNTERS = ("best_supported_pose",)
LEG_SYNC_COUNTERS = ("initial_leg_reach", "initial_knee_flex", "best_leg_sync")
LEG_ANGLE_COUNTERS = ("initial_sync_angles", "best_sync_angles")
RIGHT_FLEX_COUNTERS = ("initial_focus_flex", "best_focus_flex")


def transfer_increment(initial, belly, wheel_quality, prior, valid):
    unloading = ((initial - belly) / initial.clamp_min(.10)).clamp(0., 1.)
    measured = torch.minimum(unloading, wheel_quality)
    record = torch.where(valid, torch.maximum(prior, measured), prior)
    return .08 * (record - prior), record


def supported_rewards(height, target, low, high, angle, rate):
    height_fraction = ((height - .015) / (target - .015).clamp_min(.065)).clamp(0., 1.)
    alignment = (-angle.square().sum(1) / math.radians(15.)**2).exp()
    steady_rate = 1. / (1. + rate.square().sum(1) / .5**2)
    return torch.stack((.28 * DT * low, .85 * DT * height_fraction * low,
                        1.1 * DT * height_fraction * alignment * steady_rate * high))


def high_support_reward(high, previous_height, height, rate, *, low=None):
    descent = ((previous_height - height) / DT).clamp_min(0.)
    instability = (rate / 1.5).square().sum(1) + (descent / .20).square()
    steady = .65 / (1. + instability)
    reward = .55 * DT * high * (.35 + steady)
    if low is not None:
        approach = ((height - .040) / .040).clamp(0., 1.)
        reward += .55 * DT * (low & ~high) * approach * steady
    return reward


def supported_pose_progress(low, height, target, pitch, pitch_rate, prior):
    rise = ((height - .040) / (target - .040).clamp_min(.040)).clamp(0., 1.)
    alignment = 1. / (1. + (pitch / math.radians(15.)).square())
    controlled = 1. / (1. + (pitch_rate / 1.5).square())
    score = torch.nan_to_num(rise * alignment * controlled)
    record = torch.where(low, torch.maximum(prior, score), prior)
    return .15 * (record - prior), record


def leg_segments(plant):
    hip = plant.anchors[:, plant.joints[0::3]]
    knee = plant.anchors[:, plant.joints[1::3]]
    wheel = plant.geom_pos[:, plant.wheels]
    return knee - hip, wheel - knee


def knee_flexion(upper, lower):
    cosine = (upper * lower).sum(2) / (upper.norm(dim=2) * lower.norm(dim=2)).clamp_min(1.e-8)
    return cosine.clamp(-1., 1.).acos()


def leg_kinematics(env):
    e = env.e
    upper, lower = leg_segments(e.wheel_plant)
    reach = torch.bmm(upper + lower, env.rotation(e.qpos[:, 3:7]))[:, :, [0, 2]]
    return reach, knee_flexion(upper, lower)


def leg_angles(env):
    e = env.e
    upper, lower = leg_segments(e.wheel_plant)
    local = torch.bmm(upper, env.rotation(e.qpos[:, 3:7]))
    hip_angle = torch.atan2(local[:, :, 2], local[:, :, 0])
    return torch.stack((hip_angle, knee_flexion(upper, lower)), 2)


def symmetric_angle_progress(angles, initial, valid, prior):
    change = angles - initial
    change = torch.atan2(change.sin(), change.cos())
    absolute_gap = angles[:, 0] - angles[:, 1]
    absolute_gap = torch.atan2(absolute_gap.sin(), absolute_gap.cos())
    travel_gap = change[:, 0] - change[:, 1]
    same_direction = change[:, 0] * change[:, 1] > 0.
    common_motion = (change.abs().amin(1) / math.radians(25.)).clamp(0., 1.)
    agreement = 1. / (1. + (absolute_gap / math.radians(25.)).square()
                      + (travel_gap / math.radians(18.)).square())
    score = torch.nan_to_num(common_motion * agreement * same_direction, nan=0.)
    record = torch.where(valid[:, None], torch.maximum(prior, score), prior)
    return .5 * (record - prior).sum(1), record


def right_flex_progress(flex, valid, prior):
    right, left = flex.clamp_min(0.).unbind(1)
    right_progress = (right / math.radians(12.)).clamp(0., 1.)
    both_progress = (torch.minimum(right, left) / math.radians(12.)).clamp(0., 1.)
    match = 1. / (1. + ((right - left) / math.radians(18.)).square())
    measured = torch.stack((right_progress, both_progress * match), 1)
    record = torch.where(valid[:, None], torch.maximum(prior, measured), prior)
    right_delta, paired_delta = (record - prior).unbind(1)
    return .95 * right_delta + .35 * paired_delta, record


def synchronized_leg_rewards(reach, change, flexion, wheels, height, approach, low, prior, *, symmetric_only=False):
    travel = (reach.norm(dim=2).amin(1) / .18).clamp(0., 1.)
    bilateral_forward = (reach[:, :, 0].amin(1) / .10).clamp(0., 1.)
    position_gap = (reach[:, 0] - reach[:, 1]).norm(dim=1) / .12
    velocity_gap = (change[:, 0] - change[:, 1]).norm(dim=1) / (.8 * DT)
    flex_gap = (flexion[:, 0] - flexion[:, 1]) / math.radians(28.)
    match = 1. / (1. + position_gap.square() + .25 * velocity_gap.square() + .5 * flex_gap.square())
    both_flex = (flexion.amin(1) / math.radians(25.)).clamp(0., 1.)
    right_flex = (flexion[:, 0] / math.radians(20.)).clamp(0., 1.)
    coordinated = (.45 * travel + .25 * bilateral_forward + .30 * both_flex) * match
    if symmetric_only:
        right_flex = torch.zeros_like(right_flex)
    measured = torch.stack((coordinated, right_flex), 1)
    record = torch.where(approach[:, None], torch.maximum(prior, measured), prior)
    leg_delta, right_delta = (record - prior).unbind(1)
    wheel_reserve = torch.minimum(wheels.amin(1) / .22, wheels.sum(1) / .70).clamp(0., 1.)
    useful_height = ((height - .015) / .065).clamp(0., 1.)
    sustain = 1.0 * DT * low * useful_height * wheel_reserve * (.45 + .55 * match)
    return .38 * leg_delta + .24 * right_delta + sustain, record


def position_cost(position, lower, upper):
    excess = (lower - position).clamp_min(0.) + (position - upper).clamp_min(0.)
    return (-DT * excess.sum(1)).clamp_min(-DT), excess


class PositiveRiseEnv(RecoverEnv):
    """Supported-elevation reward with optional Fudan-style joint angle costs."""

    task_weight = 1.

    def __init__(self, factory, n, seed, *, soft_joint_limits=False, high_support=False,
                 early_support=False, leg_sync=False, leg_sync_scale=1., symmetric_sync=False,
                 leg_angle_only=False, right_flex=False, **kwargs):
        self.soft_joint_limits = soft_joint_limits
        self.high_support = high_support
        self.early_support = early_support
        self.leg_sync = leg_sync
        self.leg_sync_scale = leg_sync_scale
        self.symmetric_sync = symmetric_sync
        self.leg_angle_only = leg_angle_only
        self.right_flex = right_flex
        super().__init__(factory, n, seed, **kwargs)
        if soft_joint_limits:
            lower = torch.cat((self.hip_range[0], self.knee_guard[:, 0]))
            upper = torch.cat((self.hip_range[1], self.knee_guard[:, 1]))
            margin = .015 * (upper - lower)
            self.soft_lower, self.soft_upper = lower + margin, upper - margin
            self.soft_limit_stats = self.zero.new_zeros(3)

    def joint_position(self):
        e = self.e
        return torch.cat((e.qpos[:, [7, 10]], e._reported_positions(e.qpos[:, 7:])[:, [1, 4]]), 1)

    def reset(self, ids):
        super().reset(ids)
        if not hasattr(self, "initial_belly"):
            self.initial_belly = self.peak.clone()
            self.best_transfer = self.peak.clone()
            self.paid_milestones = torch.zeros((self.n, len(MILESTONES)), dtype=torch.bool, device=self.device)
            self.attempts = torch.zeros_like(self.ids)
            self.reward_sum = self.zero.new_zeros(5)
        self.initial_belly[ids] = 0.
        self.best_transfer[ids] = 0.
        self.paid_milestones[ids] = False
        if self.early_support:
            if not hasattr(self, "best_supported_pose"):
                self.best_supported_pose = torch.zeros_like(self.peak)
            self.best_supported_pose[ids] = 0.
        if self.leg_sync:
            if not hasattr(self, "initial_leg_reach"):
                self.initial_leg_reach = self.peak.new_zeros(self.n, 2, 2)
                self.initial_knee_flex = self.peak.new_zeros(self.n, 2)
                self.best_leg_sync = torch.zeros_like(self.initial_knee_flex)
            self.best_leg_sync[ids] = 0.
        if self.leg_angle_only:
            if not hasattr(self, "initial_sync_angles"):
                self.initial_sync_angles = self.peak.new_zeros(self.n, 2, 2)
                self.best_sync_angles = self.peak.new_zeros(self.n, 2)
            self.best_sync_angles[ids] = 0.
        if self.right_flex:
            if not hasattr(self, "initial_focus_flex"):
                self.initial_focus_flex = self.peak.new_zeros(self.n, 2)
                self.best_focus_flex = torch.zeros_like(self.initial_focus_flex)
            self.best_focus_flex[ids] = 0.
        self.e.pre_enable_wait[ids] += torch.randint(0, 31, (len(ids),), generator=self.rng, device=self.device)

    def abdomen_load(self):
        e = self.e
        return e.contacts.data.net_forces_w[:, e.belly_contact, 2].reshape(self.n, -1).clamp_min(0.).sum(1) / e.weight

    def step(self, action, horizon):
        e = self.e
        active = (e.phase > 0) & ~self.done
        start = active & (self.elapsed == 0)
        self.attempts += start
        if self.leg_angle_only:
            self.initial_sync_angles.copy_(torch.where(start[:, None, None], leg_angles(self),
                                                       self.initial_sync_angles))
            _, ended, timeout = super().step(action, horizon)
            reward, record = symmetric_angle_progress(leg_angles(self), self.initial_sync_angles,
                                                       active & ~ended, self.best_sync_angles)
            self.best_sync_angles.copy_(record)
            self.reward_sum[2] += reward.sum()
            return reward, ended, timeout
        if self.high_support:
            previous_height = e._clearance()
        self.initial_belly.copy_(torch.where(start, self.abdomen_load(), self.initial_belly))
        if self.right_flex:
            initial = knee_flexion(*leg_segments(e.wheel_plant))
            self.initial_focus_flex.copy_(torch.where(start[:, None], initial, self.initial_focus_flex))
            focus_window = (self.first[:, 2] < 0) & (self.elapsed < 75)
        if self.leg_sync:
            prior_reach, flex = leg_kinematics(self)
            self.initial_leg_reach.copy_(torch.where(start[:, None, None], prior_reach, self.initial_leg_reach))
            self.initial_knee_flex.copy_(torch.where(start[:, None], flex, self.initial_knee_flex))
            pre_catch = self.first[:, 2] < 0
        _, ended, timeout = super().step(action, horizon)
        wheels, _, forbidden = e._contact_values()
        valid = active & ~ended & ~forbidden
        quality = torch.minimum(wheels.amin(1) / .12, wheels.sum(1) / .55).clamp(0., 1.)
        transfer, record = transfer_increment(self.initial_belly, self.abdomen_load(), quality,
                                               self.best_transfer, valid)
        self.best_transfer.copy_(record)
        height = e._clearance()
        low = self.duration[:, 0] > 0
        high = self.duration[:, 1] > 0
        rate = e.qvel[:, 3:5]
        angle = self.angles(e.qpos[:, 3:7])[:, :2]
        target = self.initial_belly.new_tensor(e.height)
        motion = supported_rewards(height, target, low, high, angle, rate)
        if self.high_support:
            motion[2] += high_support_reward(high, previous_height, height, rate,
                                             low=low if self.early_support else None)
        if self.early_support:
            progress, record = supported_pose_progress(low, height, target, angle[:, 1], rate[:, 1],
                                                       self.best_supported_pose)
            self.best_supported_pose.copy_(record)
            motion[2] += progress
        if self.right_flex:
            flex = knee_flexion(*leg_segments(e.wheel_plant)) - self.initial_focus_flex
            progress, record = right_flex_progress(flex, valid & focus_window, self.best_focus_flex)
            self.best_focus_flex.copy_(record)
            motion[2] += progress
        if self.leg_sync:
            reach, flex = leg_kinematics(self)
            sync_reward, record = synchronized_leg_rewards(
                reach - self.initial_leg_reach, reach - prior_reach, flex - self.initial_knee_flex,
                wheels, height, valid & pre_catch, low & valid if self.symmetric_sync else low, self.best_leg_sync,
                symmetric_only=self.symmetric_sync)
            self.best_leg_sync.copy_(record)
            motion[2] += self.leg_sync_scale * sync_reward
        bonuses = torch.zeros_like(transfer)
        for k, (signal, steps, bonus) in enumerate(MILESTONES):
            reached = self.duration[:, signal] >= steps
            bonuses += bonus * (reached & ~self.paid_milestones[:, k])
            self.paid_milestones[:, k] |= reached
        terms = torch.cat((transfer[None], motion, bonuses[None]))
        terms = torch.nan_to_num(terms, nan=0., posinf=0., neginf=0.)
        if self.task_weight != 1.:
            terms = terms * self.task_weight
        self.reward_sum += terms.sum(1)
        reward = terms.sum(0)
        if self.soft_joint_limits:
            cost, excess = position_cost(self.joint_position(), self.soft_lower, self.soft_upper)
            pay = active & ~ended
            applied = torch.where(pay & torch.isfinite(cost), cost, 0.)
            self.soft_limit_stats += torch.stack(((pay & excess[:, :2].gt(0.).any(1)).sum(),
                                                 (pay & excess[:, 2:].gt(0.).any(1)).sum(), applied.sum()))
            reward += applied
        return reward, ended, timeout


@torch.no_grad()
def preflight(factory, model, seed, *, high_support=False, early_support=False, leg_sync=False,
              leg_sync_scale=1., symmetric_sync=False, leg_angle_only=False, right_flex=False,
              env_type=PositiveRiseEnv, env_options=None):
    height = torch.tensor([.004, .150, .050, .140], device="cuda")
    zeros = torch.zeros_like(height)
    low = torch.tensor([False, False, True, True], device="cuda")
    high = torch.tensor([False, False, False, True], device="cuda")
    scores = supported_rewards(height, height.new_tensor(.15), low, high,
                               height.new_zeros(4, 2), height.new_zeros(4, 2)).sum(0)
    transfer, peak = transfer_increment(zeros + .5, zeros, zeros + .8, zeros, low)
    repeated, _ = transfer_increment(zeros + .5, zeros, zeros + .8, peak, low)
    if not (scores[0] == 0 and scores[1] == 0 and 0 < scores[2] < scores[3]
            and (transfer[2:] > 0).all() and not repeated.any()):
        raise RuntimeError("Positive reward ordering failed")
    if high_support:
        rate = height.new_zeros(4, 2)
        rate[2, 0] = 2.
        check = high_support_reward(torch.tensor([False, True, True, True], device=height.device),
                                    height + height.new_tensor([0., .006, 0., 0.]), height, rate)
        if not (check[0] == 0 and (check[1:3] > 0).all() and (check[1:3] < check[3]).all()):
            raise RuntimeError("High support must reward loaded height retention and low angular speed")
    if early_support:
        approach = height.new_tensor([.080, .060, .060, .090])
        low = torch.tensor([False, True, True, True], device=height.device)
        high = low & (approach >= .080)
        rate = height.new_zeros(4, 2)
        rate[2, 1] = 3.
        earlier = high_support_reward(high, approach, approach, rate, low=low)
        original = high_support_reward(high, approach, approach, rate)
        if not (earlier[0] == 0 and 0 < earlier[2] < earlier[1] and earlier[3] == original[3]):
            raise RuntimeError("Early support must reward controlled loaded approach without changing high support")
        held = height.new_tensor([.130, .130, .130, .100])
        pitch = height.new_tensor([0., .25, 0., .25])
        progress, pose = supported_pose_progress(low, held, height.new_tensor(.155), pitch, zeros, zeros)
        repeat, _ = supported_pose_progress(low, held, height.new_tensor(.155), pitch, zeros, pose)
        if not (progress[0] == 0 and 0 < progress[3] < progress[1] < progress[2] and not repeat.any()):
            raise RuntimeError("Supported pose progress must require load, favor upright rise, and be paid once")
    if leg_sync:
        reach = height.new_zeros(4, 2, 2)
        reach[1, 1, 0] = .14
        reach[2:, :, 0] = .14
        flex = height.new_tensor([[0., 0.], [0., .35], [.35, .35], [.35, .35]])
        wheel = height.new_tensor([[.4, .4], [.4, .4], [.4, .4], [.0, .8]])
        support = wheel.amin(1) >= .12
        progress, record = synchronized_leg_rewards(reach, reach * 0., flex, wheel, zeros + .080,
                                                    torch.ones_like(support), support,
                                                    torch.zeros_like(flex))
        steady, _ = synchronized_leg_rewards(reach, reach * 0., flex, wheel, zeros + .080,
                                             torch.ones_like(support), support, record)
        if not (progress[2] > progress[1] and steady[2] > steady[3] and steady[3] == 0.):
            raise RuntimeError("Leg sync must favor common leg movement and physical dual load")
        if symmetric_sync:
            before = torch.zeros_like(flex)
            useful, _ = synchronized_leg_rewards(reach, reach * 0., flex, wheel, zeros + .080,
                                                   torch.ones_like(support), support, before, symmetric_only=True)
            swapped, _ = synchronized_leg_rewards(reach.flip(1), reach * 0., flex.flip(1), wheel.flip(1),
                                                    zeros + .080, torch.ones_like(support), support, before,
                                                    symmetric_only=True)
            if not torch.allclose(useful, swapped) or not useful[2] > useful[1]:
                raise RuntimeError("Light leg sync must treat the left and right sides identically")
    if leg_angle_only:
        angles = height.new_tensor([[[0., 0.], [0., 0.]], [[.30, .30], [.30, .30]],
                                    [[.30, .30], [.14, .14]], [[.30, .30], [-.30, -.30]]])
        valid = torch.ones(4, device=height.device, dtype=torch.bool)
        initial = torch.zeros_like(angles)
        sync, record = symmetric_angle_progress(angles, initial, valid, initial[:, 0])
        repeat, _ = symmetric_angle_progress(angles, initial, valid, record)
        if not (sync[1] > sync[2] > 0. and sync[0] == sync[3] == 0. and not repeat.any()):
            raise RuntimeError("Angle-only reward must favor matched motion and ignore held or opposite poses")
    if right_flex:
        flex = height.new_tensor([[0., .30], [.10, 0.], [.10, .10], [.20, .20]])
        enabled = torch.ones(4, dtype=torch.bool, device=height.device)
        score, record = right_flex_progress(flex, enabled, torch.zeros_like(flex))
        repeated, _ = right_flex_progress(flex, enabled, record)
        if not (score[0] == 0. and 0. < score[1] < score[2] < score[3] and not repeated.any()):
            raise RuntimeError("Focused flexion must require right-knee motion and reward matching it")
    env = env_type(factory, 36, seed, stress="light", high_support=high_support,
                          early_support=early_support, leg_sync=leg_sync, leg_sync_scale=leg_sync_scale,
                          symmetric_sync=symmetric_sync, leg_angle_only=leg_angle_only,
                          right_flex=right_flex, **(env_options or {}))
    try:
        approach_seen = torch.zeros_like(env.done)
        approach_frames = torch.zeros((), device=env.device, dtype=torch.long)
        for tick in range(330):
            observation = env.history.flatten(1).half().float()
            reward, _, _ = env.step(model.actor(observation)[0].tanh(), HORIZON)
            if not bool(torch.isfinite(reward).all() and (reward >= 0.).all()):
                raise RuntimeError("Negative or non-finite reward in the physical rollout")
            if early_support:
                pre_high = (env.duration[:, 0] > 0) & (env.duration[:, 1] == 0) & (env.e._clearance() > .040)
                approach_seen |= pre_high
                approach_frames += pre_high.sum()
            if tick % 8 == 7 and bool(env.done.all()):
                break
        if early_support and not bool(approach_seen.any()):
            raise RuntimeError("The new reward was never available on the baseline trajectories")
        if leg_angle_only and bool(env.reward_sum[[0, 1, 3, 4]].any()):
            raise RuntimeError("An unrelated reward was active in the leg-angle-only trial")
        report = dict(synthetic=scores.tolist(), live_reward_terms=env.reward_sum.tolist(),
                    lifted=int(env.lifted.sum()), n=env.n,
                    low200=int((env.longest[:, 0] >= 21).sum()),
                    early_eligible_cases=int(approach_seen.sum()), early_eligible_frames=int(approach_frames))
        if leg_sync:
            report["leg_sync_active_cases"] = int(env.best_leg_sync[:, 0].gt(0.).sum())
            report["right_flex_active_cases"] = int(env.best_leg_sync[:, 1].gt(0.).sum())
        if right_flex:
            report["right_flex_preflight_median_deg"] = float(env.best_focus_flex[:, 0].median()) * 12.
        if hasattr(env, "alignment_peak"):
            report["alignment_light_cases"] = int(env.alignment_light.sum())
            report["alignment_flex_cases"] = int(env.alignment_peak.gt(0.).sum())
        if hasattr(env, "catch_flex_record"):
            report["bilateral_flex_cases"] = int(env.catch_flex_record[:, 0].gt(0.).sum())
            report["bilateral_load_cases"] = int(env.catch_load_paid.sum())
        if hasattr(env, "pair_early_paid"):
            report["right_hold_transfer_cases"] = int(env.pair_hold_paid.sum())
        if hasattr(env, "phase_credit"):
            from right_leg_phase import matched_motion
            movement = height.new_tensor([[[.02,-.02],[.02,-.02]], [[-.02,.02],[.02,-.02]],
                                          [[.04,-.04],[0.,0.]], [[.04,-.04],[.04,-.04]]])
            ref = height.new_tensor([[.02,-.02]]).expand(4,-1)
            witness = matched_motion(movement, ref)
            if not (torch.allclose(witness[0], ref[0].abs()) and torch.equal(witness[0], witness[3])
                    and not witness[1:3].any() and bool((env.phase_credit > 0.).any(2).any(0).all())):
                raise RuntimeError('Right-leg reward failed the direction, stationary-left or live credit test')
            report['phase_joint_active'] = (env.phase_credit > 0.).any(2).sum(0).tolist()
            report['phase_term_sums'] = env.phase_totals.tolist()
        return report
    finally:
        env.e.close()

@torch.no_grad()
def soft_joint_probe(factory, model, seed):
    cases = 36
    check = torch.tensor([[.0, .20], [.50, -.50], [2., 2.]])
    cost, _ = position_cost(check, check[0].new_full((2,), -.30), check[0].new_full((2,), .30))
    if not torch.allclose(cost, torch.tensor([0., -.004, -.01])):
        raise RuntimeError("Fudan-style joint-limit scaling or clipping failed")
    results, raw = {}, {}
    for soft in (False, True):
        torch.manual_seed(seed)
        env = PositiveRiseEnv(factory, cases, seed, stress="light", soft_joint_limits=soft)
        crossed = torch.zeros(cases, device="cuda", dtype=torch.bool)
        past = torch.zeros(cases, device="cuda", dtype=torch.long)
        try:
            for tick in range(450):
                active = (env.e.phase > 0) & ~env.done
                obs = env.history.flatten(1).half().float()
                reward, ended, _ = env.step(model.actor(obs)[0].tanh(), 315)
                if not bool(torch.isfinite(reward).all()):
                    raise RuntimeError("Non-finite reward during soft-joint rollout")
                past += crossed & active & ~ended
                q = env.joint_position()
                lower = torch.cat((env.hip_range[0], env.knee_guard[:, 0]))
                upper = torch.cat((env.hip_range[1], env.knee_guard[:, 1]))
                crossed |= active & ((q < lower) | (q > upper)).any(1)
                if tick % 8 == 7 and bool(env.done.all()):
                    break
            key = "soft" if soft else "hard"
            raw[key] = (env.reason.clone(), past)
            results[key] = dict(n=cases, crossed=int(crossed.sum()),
                                hip_stops=int((env.reason & 1 != 0).sum()),
                                low200=int((env.longest[:, 0] >= 21).sum()),
                                high300=int((env.longest[:, 1] >= 31).sum()),
                                max_high_ms=int((env.longest[:, 1].max()-1).clamp_min(0) * 10),
                                continued=int(past.gt(0).sum()))
        finally:
            env.e.close()
    if results["soft"]["hip_stops"]:
        raise RuntimeError("Hip angle still terminated the soft-joint branch")
    hard_reason, _ = raw["hard"]
    _, soft_past = raw["soft"]
    results["hip_stops_continued"] = int(((hard_reason == 1) & (soft_past > 0)).sum())
    return results
