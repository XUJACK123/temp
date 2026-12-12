"""Right hip and knee timing in the chassis sagittal plane, from complete seated starts."""

import math

import torch

from positive_rise_reward import PositiveRiseEnv, leg_segments


BEGIN, END = 20, 90
PHASE_COUNTERS = ("phase_start", "phase_credit", "phase_depth", "phase_early", "phase_totals")


def wrap(angle):
    return torch.atan2(angle.sin(), angle.cos())


def axes(env):
    e = env.e
    upper, _ = leg_segments(e.wheel_plant)
    upper_body = torch.bmm(upper, env.rotation(e.qpos[:, 3:7]))
    hip = torch.atan2(upper_body[:, :, 2], upper_body[:, :, 0])
    knee = -e.plant.sign * e.qpos[:, [8, 11]]
    return torch.stack((hip, knee), dim=2)  # world, side (R/L), joint (hip/knee)


def matched_motion(change, ref_step):
    """Per-joint excursion shared by both legs in the reference's signed direction."""
    projection = change * ref_step.sign()[:, None, :]
    shared = torch.minimum(projection.amin(1).clamp_min(0.), ref_step.abs())
    return torch.where(ref_step.abs() >= math.radians(.12), shared, 0.)


class PhaseFollowingEnv(PositiveRiseEnv):
    task_weight = .05

    def __init__(self, *args, phase_reference, phase_end, **kwargs):
        super().__init__(*args, **kwargs)
        ref = self.peak.new_tensor(phase_reference)
        if ref.shape != (3, END + 1, 2) or not torch.isfinite(ref).all():
            raise ValueError("Expected finite seated left-hip and left-knee references for three templates")
        self.phase_reference = ref
        self.phase_end = torch.as_tensor(phase_end, device=self.device)
        # Give each direction its own budget, measured from the frozen left side.
        steps = ref[:, BEGIN:]-ref[:, BEGIN-1:-1]
        self.phase_scale = torch.stack((steps.clamp_min(0.).sum(1), (-steps).clamp_min(0.).sum(1)), dim=2).clamp_min(math.radians(12.))

    def reset(self, ids):
        super().reset(ids)
        if not hasattr(self, "phase_start"):
            self.phase_start = self.peak.new_zeros(self.n, 2, 2)
            self.phase_credit = self.peak.new_zeros(self.n, 2, 2)
            self.phase_depth = self.peak.clone()
            self.phase_early = self.peak.clone()
            self.phase_totals = self.peak.new_zeros(4)
        for name in ("phase_start", "phase_credit", "phase_depth", "phase_early"):
            getattr(self, name)[ids] = 0

    def step(self, action, horizon):
        active = (self.e.phase > 0) & ~self.done
        start = active & (self.elapsed == 0)
        before = axes(self)
        self.phase_start.copy_(torch.where(start[:, None, None], before, self.phase_start))
        reward, ended, timeout = super().step(action, horizon)
        after = axes(self)
        _, _, forbidden = self.e._contact_values()
        valid = active & ~ended & ~forbidden
        tick = self.elapsed.clamp(0, END)
        window = valid & (self.elapsed >= BEGIN) & (self.elapsed <= self.phase_end[self.seat])
        ref = self.phase_reference[self.seat, tick]
        ref_step = ref - self.phase_reference[self.seat, (tick - 1).clamp_min(0)]
        preview = self.phase_reference[self.seat, (tick + 2).clamp_max(END), 1]
        travel = wrap(after - self.phase_start)
        # Match the original left rhythm and the actual left movement in this episode.
        left_grade = 1. / (1. + (wrap(travel[:, 1] - ref) / math.radians(10.)).square())
        shared = matched_motion(wrap(after - before), ref_step) * left_grade
        shared = torch.where(window[:, None], shared, 0.)
        # Bound credit per episode even if the robot rocks back and forth.
        per_dir = torch.stack((shared * (ref_step > 0.), shared * (ref_step < 0.)), 2)
        next_credit = (self.phase_credit + per_dir / self.phase_scale[self.seat]).clamp(max=1.)
        improvement = next_credit - self.phase_credit
        self.phase_credit.copy_(next_credit)
        forward = (ref_step[:, 1] > math.radians(.12)) & (shared[:, 1] > 0.)
        depth = (torch.minimum(travel[:, 0, 1], travel[:, 1, 1]).clamp_min(0.) / math.radians(35.)).clamp(max=1.)
        best = torch.where(window & forward, torch.maximum(self.phase_depth, depth), self.phase_depth)
        depth_gain = .65 * (best - self.phase_depth)
        self.phase_depth.copy_(best)
        # Credit reaching the first five degrees while the original left side starts bending.
        # A 20 ms preview also provides a signal for an early preparatory action.
        onset = window & (preview > ref[:,1]) & (preview >= math.radians(2.)) & (ref[:,1] < math.radians(18.))
        early_level = (travel[:,0,1] / math.radians(5.)).clamp(0., 1.) * left_grade[:,1]
        early = torch.where(onset, torch.maximum(self.phase_early, early_level), self.phase_early)
        early_gain = .55 * (early - self.phase_early)
        self.phase_early.copy_(early)
        parts = torch.stack((.65 * improvement[:,0].sum(1), .9 * improvement[:,1].sum(1), depth_gain, early_gain))
        self.phase_totals += parts.sum(1)
        bonus = parts.sum(0)
        self.reward_sum[3] += bonus.sum()
        return reward + bonus, ended, timeout


class PhaseTrace:
    """How much of the moving left joint's forward and backward travel was matched?"""

    def __init__(self, env):
        self.env = env
        self.total = env.peak.new_zeros(env.n, 3, 2, 2)  # hip, knee, or wheel x; direction; shared/left

    def state(self):
        env = self.env
        upper, lower = leg_segments(env.e.wheel_plant)
        reach = torch.bmm(upper + lower, env.rotation(env.e.qpos[:, 3:7]))[:, :, 0]
        return axes(env), reach

    def before(self):
        self.previous, self.previous_reach = self.state()

    def after(self, active):
        env = self.env
        angles, reach = self.state()
        change = torch.cat((wrap(angles - self.previous), (reach-self.previous_reach)[:, :, None]), 2)
        right, left = change.unbind(1)
        window = active & ~env.done & (env.elapsed >= BEGIN) & (env.elapsed <= END)
        thresholds = left.new_tensor([math.radians(.12), math.radians(.12), .0002])
        left = torch.where(window[:, None] & (left.abs() >= thresholds), left, 0.)
        shared = torch.minimum((right * left.sign()).clamp_min(0.), left.abs())
        amounts = torch.stack((shared, left.abs()), dim=-1)
        self.total[:, :, 0] += amounts * (left > 0.)[:, :, None]
        self.total[:, :, 1] += amounts * (left < 0.)[:, :, None]

    def result(self):
        return dict(leg_phase_travel_deg=torch.rad2deg(self.total[:, :2]).cpu().tolist(),
                    wheel_swing_travel_mm=(1000. * self.total[:, 2]).cpu().tolist())
