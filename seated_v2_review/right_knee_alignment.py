"""Teach a short right-knee flexion followed by bilateral load transfer."""

import math

import torch

from positive_rise_reward import PositiveRiseEnv
from train_board_field import closed_loop
from train_recover_ppo import DT, HORIZON, RecoverEnv


RIGHT_TARGET_RAD = math.radians(5.)
SYNC_SCALE = .50
COUNTERS = ("alignment_start", "alignment_light", "alignment_peak", "alignment_catch")
FOLLOW_WINDOW_STEPS = 10
LEFT_TARGET_DEADLINE = 38
FOLLOW_END_STEP = 45
FOLLOW_COUNTERS = ("follow_left_start", "follow_left_crossing", "follow_right_peak")
CATCH_COUNTERS = ("catch_knee_start", "catch_flex_record", "catch_load_paid")
CATCH_FLEX_LIMIT = math.radians(40.)
CATCH_FLEX_MATCH = math.radians(10.)
RHYTHM_COUNTERS = ("rhythm_start", "rhythm_peak")
RHYTHM_BEGIN, RHYTHM_END = 26, 55
RIGHT_KNEE_ACTION = slice(1, 2)
RIGHT_HIP_KNEE_ACTION = slice(0, 2)
PAIR_COUNTERS = ("pair_early_paid", "pair_hold", "pair_hold_paid", "pair_start_load")


def following_bonus(elapsed, left_crossing, right_peak, right_flex, eligible):
    """Pay for new right travel during the left leg's early flexion, once per increment."""
    next_peak = torch.where(eligible, torch.maximum(right_peak, right_flex), right_peak)
    same_phase = (left_crossing > 0) & (left_crossing <= LEFT_TARGET_DEADLINE) & (elapsed <= FOLLOW_END_STEP)
    bonus = .20 * ((next_peak - right_peak) / RIGHT_TARGET_RAD) * same_phase
    return bonus, next_peak


class RightAlignmentEnv(PositiveRiseEnv):
    def reset(self, ids):
        super().reset(ids)
        if not hasattr(self, "alignment_start"):
            self.alignment_start = self.peak.clone()
            self.alignment_light = self.done.clone()
            self.alignment_peak = self.peak.clone()
            self.alignment_catch = self.done.clone()
        for name in COUNTERS:
            getattr(self, name)[ids] = 0

    def step(self, action, horizon):
        e = self.e
        active = (e.phase > 0) & ~self.done
        starting = active & (self.elapsed == 0)
        self.alignment_start.copy_(torch.where(starting, -e.qpos[:, 8], self.alignment_start))
        reward, ended, timeout = super().step(action, horizon)
        valid = active & ~ended
        wheel, _, forbidden = e._contact_values()
        window = valid & ~forbidden & (self.elapsed >= 25) & (self.elapsed <= 65)
        self.alignment_light.logical_or_(window & (wheel[:, 0] < .12))
        flex = ((-e.qpos[:, 8] - self.alignment_start) / RIGHT_TARGET_RAD).clamp(0., 1.)
        peak = torch.where(window & self.alignment_light,
                           torch.maximum(self.alignment_peak, flex), self.alignment_peak)
        took_load = valid & (self.duration[:, 0] >= 21) & (peak >= 1.)
        bonus = .12 * (peak - self.alignment_peak) + .16 * (took_load & ~self.alignment_catch)
        self.alignment_peak.copy_(peak)
        self.alignment_catch.logical_or_(took_load)
        self.reward_sum[3] += bonus.sum()
        return reward + bonus, ended, timeout


class RightFollowingEnv(RightAlignmentEnv):
    def reset(self, ids):
        super().reset(ids)
        if not hasattr(self, "follow_left_start"):
            self.follow_left_start = self.peak.clone()
            self.follow_left_crossing = self.elapsed.clone()
            self.follow_right_peak = self.peak.clone()
        for name in FOLLOW_COUNTERS:
            getattr(self, name)[ids] = 0

    def step(self, action, horizon):
        e = self.e
        active = (e.phase > 0) & ~self.done
        starting = active & (self.elapsed == 0)
        self.follow_left_start.copy_(torch.where(starting, e.qpos[:, 11], self.follow_left_start))
        reward, ended, timeout = super().step(action, horizon)
        _, _, forbidden = e._contact_values()
        valid = active & ~ended & ~forbidden
        left_flex = (e.qpos[:, 11] - self.follow_left_start).clamp_min(0.)
        crossed = valid & (left_flex >= RIGHT_TARGET_RAD) & (self.follow_left_crossing == 0)
        crossed &= self.elapsed <= LEFT_TARGET_DEADLINE
        self.follow_left_crossing.copy_(torch.where(crossed, self.elapsed, self.follow_left_crossing))
        right_flex = (-e.qpos[:, 8] - self.alignment_start).clamp(0., RIGHT_TARGET_RAD)
        eligible = valid & (self.elapsed >= 25) & (self.elapsed <= FOLLOW_END_STEP)
        bonus, peak = following_bonus(self.elapsed, self.follow_left_crossing, self.follow_right_peak,
                                     right_flex, eligible & self.alignment_light)
        self.follow_right_peak.copy_(peak)
        self.reward_sum[3] += bonus.sum()
        return reward + bonus, ended, timeout


def bilateral_catch_bonus(travel, supported, low_steps, wheel, prior, paid, *, right_peak_weight=.35):
    """Reward matched inward travel followed by load on both wheels."""
    right, left = travel.unbind(1)
    shared = torch.minimum(right, left).clamp(0., CATCH_FLEX_LIMIT)
    agreement = 1. / (1. + ((right - left) / CATCH_FLEX_MATCH).square())
    shared = shared / CATCH_FLEX_LIMIT
    # The right knee can earn progress while closing a large gap, even before it earns the full sync bonus.
    right_follow = shared * (right <= left + CATCH_FLEX_MATCH)
    score = torch.stack((shared * agreement, right_follow), dim=1)
    record = torch.where(supported[:, None], torch.maximum(prior, score), prior)
    sync_delta, right_delta = (record - prior).unbind(1)
    sync = record[:, 0]
    balance = (wheel.amin(1) / wheel.amax(1).clamp_min(.12)).clamp(0., 1.)
    carried = (low_steps > 0) & (sync > 0.)
    sustain = DT * 1.4 * carried * balance * (sync * 2.).clamp(max=1.)
    caught = carried & (low_steps >= 11) & (sync >= .20)
    return sync_delta + right_peak_weight * right_delta + sustain + .20 * (caught & ~paid), record, paid | caught


class BilateralCatchEnv(RightFollowingEnv):
    """Coordinate both knees over the seated start and keep bilateral contact afterward."""

    right_peak_weight = .35

    def reset(self, ids):
        super().reset(ids)
        if not hasattr(self, "catch_knee_start"):
            self.catch_knee_start = self.peak.new_zeros(self.n, 2)
            self.catch_flex_record = torch.zeros_like(self.catch_knee_start)
            self.catch_load_paid = self.done.clone()
        for name in CATCH_COUNTERS:
            getattr(self, name)[ids] = 0

    def knee_angles(self):
        e = self.e
        return e.qpos[:, [8, 11]] * -e.plant.sign

    def step(self, action, horizon):
        e = self.e
        active = (e.phase > 0) & ~self.done
        starting = active & (self.elapsed == 0)
        self.catch_knee_start.copy_(torch.where(starting[:, None], self.knee_angles(), self.catch_knee_start))
        reward, ended, timeout = super().step(action, horizon)
        wheel, belly, forbidden = e._contact_values()
        valid = active & ~ended & ~forbidden
        supported = valid & (self.elapsed <= 60) & (belly | (wheel.amin(1) >= .06))
        low_steps = torch.where(valid, self.duration[:, 0], 0)
        bonus, record, paid = bilateral_catch_bonus(
            self.knee_angles() - self.catch_knee_start, supported, low_steps, wheel, self.catch_flex_record,
            self.catch_load_paid, right_peak_weight=self.right_peak_weight)
        self.catch_flex_record.copy_(record)
        self.catch_load_paid.copy_(paid)
        self.reward_sum[3] += bonus.sum()
        return reward + bonus, ended, timeout


def inward_travel(travel, previous, peak, active):
    """Use new inward travel to rule out repeated rewards for motion in place."""
    record = torch.where(active[:, None], torch.maximum(peak, travel), peak)
    left_motion = (travel[:, 1] - previous[:, 1]).clamp_min(0.)
    left_progress = torch.where(active, torch.minimum(left_motion, record[:, 1] - peak[:, 1]), 0.)
    right_motion = (travel[:, 0] - previous[:, 0]).clamp_min(0.)
    matched = torch.where(active, torch.minimum(right_motion, left_progress), 0.)
    return record, left_progress, matched


class RightRhythmEnv(BilateralCatchEnv):
    """Give the right knee credit for moving during actual left-knee flexion."""

    def reset(self, ids):
        super().reset(ids)
        if not hasattr(self, "rhythm_start"):
            self.rhythm_start = self.peak.new_zeros(self.n, 2)
            self.rhythm_peak = torch.zeros_like(self.rhythm_start)
        for name in RHYTHM_COUNTERS:
            getattr(self, name)[ids] = 0

    def step(self, action, horizon):
        e = self.e
        active = (e.phase > 0) & ~self.done
        start = active & (self.elapsed == 0)
        before = e.qpos[:, [8, 11]] * -e.plant.sign
        self.rhythm_start.copy_(torch.where(start[:, None], before, self.rhythm_start))
        reward, ended, timeout = super().step(action, horizon)
        travel = e.qpos[:, [8, 11]] * -e.plant.sign - self.rhythm_start
        _, _, forbidden = e._contact_values()
        window = active & ~ended & ~forbidden & (self.elapsed >= RHYTHM_BEGIN) & (self.elapsed <= RHYTHM_END)
        record, _, matched = inward_travel(travel, before - self.rhythm_start, self.rhythm_peak, window)
        following = (record[:, 1] >= math.radians(2.)) & window
        limit = math.radians(25.)
        deeper = (record[:, 0].clamp(max=limit) - self.rhythm_peak[:, 0].clamp(max=limit)) / limit
        bonus = 1.8 * matched / math.radians(30.) + .45 * deeper * following
        self.rhythm_peak.copy_(record)
        self.reward_sum[3] += bonus.sum()
        return reward + bonus, ended, timeout


class RightHipKneeEnv(BilateralCatchEnv):
    """Reward timely right flexion against the frozen left reference, then loaded retention."""

    right_peak_weight = .08

    def __init__(self, *args, left_reference_ms, **kwargs):
        super().__init__(*args, **kwargs)
        self.pair_left_reference = self.peak.new_tensor(left_reference_ms)[self.seat] / 10.

    def reset(self, ids):
        super().reset(ids)
        if not hasattr(self, "pair_early_paid"):
            self.pair_early_paid = self.done.clone()
            self.pair_hold_paid = self.done.clone()
            self.pair_hold = self.elapsed.clone()
            self.pair_start_load = self.peak.clone()
        for name in PAIR_COUNTERS:
            getattr(self, name)[ids] = 0

    def step(self, action, horizon):
        e = self.e
        active = (e.phase > 0) & ~self.done
        starting = active & (self.elapsed == 0)
        previous = self.knee_angles()[:, 0]
        initial = e._contact_values()[0].amin(1)
        self.pair_start_load.copy_(torch.where(starting, initial, self.pair_start_load))
        reward, ended, timeout = super().step(action, horizon)
        wheels, _, forbidden = e._contact_values()
        valid = active & ~ended & ~forbidden
        flex = self.knee_angles()[:, 0] - self.catch_knee_start[:, 0]
        delay = self.elapsed - self.pair_left_reference
        threshold = math.radians(5.)
        crossed = (previous - self.catch_knee_start[:, 0] < threshold) & (flex >= threshold)
        early = valid & crossed & (delay >= -1) & (delay <= 4) & ~self.pair_early_paid
        self.pair_early_paid.logical_or_(valid & crossed)
        holding = valid & (delay >= -1) & (delay <= 35) & (flex >= math.radians(10.))
        self.pair_hold.copy_(torch.where(holding, self.pair_hold + 1, 0))
        unload = ((self.initial_belly - self.abdomen_load()) / self.initial_belly.clamp_min(.1)).clamp(0., 1.)
        weak_wheel = ((wheels.amin(1) - self.pair_start_load) / .12).clamp(0., 1.)
        transfer = torch.minimum(unload, weak_wheel)
        kept = holding & (self.pair_hold >= 5) & (transfer >= .20) & ~self.pair_hold_paid
        self.pair_hold_paid.logical_or_(kept)
        bonus = .42 * early + .30 * kept + DT * .65 * transfer * (holding & (self.pair_hold >= 5))
        self.reward_sum[3] += bonus.sum()
        return reward + bonus, ended, timeout


class AlignmentTrace:
    """Track joint travel in a common direction and mismatch at the first stable catch."""

    def __init__(self, env):
        self.env = env
        self.sign = -env.e.plant.sign
        self.start = torch.zeros_like(env.history[:, 0, :2])
        self.peak = self.start.clone()
        self.matched_peak = env.peak.new_zeros(env.n)
        self.catch_gap = env.peak.new_full((env.n,), -1.)
        self.crossing = torch.zeros_like(self.start, dtype=torch.long)
        self.previous = self.start.clone()
        self.rhythm_peak = self.start.clone()
        self.rhythm_sum = self.start.clone()

    def bend(self):
        return self.env.e.qpos[:, [8, 11]] * self.sign

    def before(self):
        env = self.env
        active = (env.e.phase > 0) & ~env.done
        bend = self.bend()
        self.start.copy_(torch.where((active & (env.elapsed == 0))[:, None], bend, self.start))
        self.previous.copy_(bend - self.start)
        return active

    def after(self, active):
        env = self.env
        travel = torch.rad2deg(self.bend() - self.start)
        physical = active & ~env.done
        early = physical & (env.elapsed <= 60)
        rhythm = physical & (env.elapsed >= RHYTHM_BEGIN) & (env.elapsed <= RHYTHM_END)
        record, left, matched_travel = inward_travel(torch.deg2rad(travel), self.previous, self.rhythm_peak, rhythm)
        self.rhythm_peak.copy_(record)
        self.rhythm_sum.add_(torch.stack((matched_travel, left), dim=1))
        self.peak.copy_(torch.where(early[:, None], torch.maximum(self.peak, travel), self.peak))
        matched = early & ((travel[:, 0] - travel[:, 1]).abs() <= math.degrees(CATCH_FLEX_MATCH))
        self.matched_peak.copy_(torch.where(matched, torch.maximum(self.matched_peak, travel.amin(1)),
                                            self.matched_peak))
        crossed = early[:, None] & (travel >= 5.) & (self.crossing == 0)
        self.crossing.copy_(torch.where(crossed, env.elapsed[:, None], self.crossing))
        catch = physical & (env.duration[:, 0] >= 21) & (self.catch_gap < 0.)
        self.catch_gap.copy_(torch.where(catch, (travel[:, 0] - travel[:, 1]).abs(), self.catch_gap))

    def result(self):
        right, left = self.crossing.unbind(1)
        same_phase = (left > 0) & (left <= LEFT_TARGET_DEADLINE) & (right > 0) & (right <= FOLLOW_END_STEP)
        same_phase &= (right - left).abs() <= FOLLOW_WINDOW_STEPS
        return dict(knee_flex_600_deg=self.peak.cpu().tolist(),
                    knee_rhythm_travel_deg=torch.rad2deg(self.rhythm_sum).cpu().tolist(),
                    knee_matched_flex_600_deg=self.matched_peak.cpu().tolist(),
                    knee_gap_first_low200_deg=self.catch_gap.cpu().tolist(),
                    knee_5deg_first_ms=(self.crossing * 10).cpu().tolist(),
                    knee_follow5_same_phase=same_phase.cpu().tolist())


@torch.no_grad()
def aligned_demonstrations(factory, model, seed):
    """Keep only deterministic action sequences that produce flexion and retain load."""
    torch.manual_seed(seed)
    env = RecoverEnv(factory, 96, seed, stress="light")
    trace = AlignmentTrace(env)
    policy = closed_loop(model)
    # Screen the observed 410 ms motion and two neighboring timings, with all three poses.
    start_tick = env.ids.new_tensor([38, 41, 44])[(env.ids // 3) % 3] - 1
    frames = []
    try:
        for tick in range(245):
            history = env.history.flatten(1).half()
            active = trace.before()
            time = env.elapsed
            teach = active & (time >= start_tick) & (time < start_tick + 12)
            action = policy(history, env)
            # Preserve the sum of hip and knee requests, subject to the original caps.
            hip = (action[:, 0] + action[:, 1] + 1.).clamp(-1., 1.)
            action[:, 0] = torch.where(teach, hip, action[:, 0])
            action[:, 1] = torch.where(teach, -1., action[:, 1])
            if tick >= 125:
                window = active & (time >= start_tick - 5) & (time < start_tick + 29)
                frames.append((history, action, window))
            env.step(action, HORIZON)
            trace.after(active)
            if tick % 8 == 7 and bool(env.done.all()):
                break
        keep = (trace.peak[:, 0] >= 5.) & (env.longest[:, 0] >= 21) & env.lifted
        filtered = [(history[mask & keep], action[mask & keep]) for history, action, mask in frames]
        result = dict(cases=env.n, accepted=int(keep.sum()),
                      poses=torch.bincount(env.seat[keep], minlength=3).tolist())
        if not result["accepted"]:
            return None, result | {"frames": 0}
        data = tuple(torch.cat(stream) for stream in zip(*filtered, strict=True))
        return data, result | {"frames": len(data[0])}
    finally:
        env.e.close()
