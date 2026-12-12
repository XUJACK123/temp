"""Direct motor-request environment and shared recovery objective for #56."""

from dataclasses import dataclass

import torch

from board_field_env import FieldEnv
from standing_metrics import upright


PARENT = "ae203ad0426777763ad81b750c5efb17b13a828f1af96d2fe84560bf83d3c58b"
GAMMA = 0.9975
METRICS = ("share45", "transfer50", "loaded3", "loaded15", "loaded80", "upright")
REWARDS = ("transfer_progress", "carry_duration", "carry_milestones", "loaded_height",
           "upright", "hip_margin")
HIP = [7, 10]
HIP_SPEED = [6, 9]
BATCH_STATE = ("episode_id", "reward_memory", "episode_rewards", "achievement", "best_achievement",
               "achieved_prefix", "first_transfer", "first_stop", "first_loss", "loss_side",
               "rear_origin", "arch_streak", "arched", "elapsed", "done", "reason")
MODEL_LAYOUT = (
    ("wheel_load", 2), ("belly_load", 1), ("clearance_m_over_point1", 1),
    ("wheel_gap_m_over_point1", 2), ("belly_and_other_contact", 2),
    ("roll_pitch", 2), ("body_angular_velocity_over_10", 3),
    ("hip_position", 2), ("hip_velocity_over_10", 2),
)
BELLY_CONTACT, OTHER_CONTACT = 6, 7


def wheel_conditions(state):
    w = state[:, :2]
    belly = state[:, 2].clamp(0., 2.)
    h = state[:, 3] * .1
    gap = state[:, 4:6].amax(1) * .1
    return w, belly, h, gap


def rear_height_from_pose(height, quaternion):
    w, x, y, z = quaternion.unbind(-1)
    return height - .1 * (1. - 2. * (x.square() + y.square())) - .58 * (x*z - w*y)


def highest_progress(current, previous):
    improved = torch.maximum(current, previous)
    return improved, improved - previous


def hip_margin_cost(state, hip_range, contact, effective, paid):
    hip = state[:, 13:15]
    dq = state[:, 15:17] * 10.
    margin = torch.where(dq >= 0., hip_range[1] - hip, hip - hip_range[0])
    projected = margin - .08 * dq.abs()
    risk = ((.12 - projected) / .12).clamp(0., 1.) * (dq.abs() / 2.).clamp(0., 1.)
    return (.002 * risk.amax(1) * contact * ((effective - .39) / .06).clamp(0., 1.)).minimum(
        (.04 - paid).clamp_min(0.))


def weak_side_reward(state, memory, hip_range, profile):
    w, belly, height, gap = wheel_conditions(state)
    carry_record, carry, lift_record, load_record, risk_paid, sync_record = memory[:, :6].unbind(1)
    free = 1. - state[:, OTHER_CONTACT].clamp(0., 1.)
    weak = w.amin(1)
    total = w.sum(1)
    effective = torch.minimum(total, 1. - belly)
    near = ((.008 - gap) / .005).clamp(0., 1.)
    weaker_progress = ((weak - .06) / .06).clamp(0., 1.)
    unloading_progress = ((effective - .25) / .30).clamp(0., 1.)
    transfer = free * near * torch.minimum(weaker_progress, unloading_progress)
    load_record, load_gain = highest_progress(transfer, load_record)

    supported = ((weak >= .12) & (total >= .55) & (gap <= .003) & (height >= .003)
                 & (state[:, BELLY_CONTACT] < .5) & (state[:, OTHER_CONTACT] < .5))
    carried = torch.where(supported, (carry + .1).clamp_max(2.1), 0.)
    hold = (carried - .1).clamp(0., 2.)
    carry_record, carry_gain = highest_progress(hold, carry_record)

    if profile.loaded_closing and profile.alignment_90:
        age = memory[:, 6]
        seen = memory[:, 7] > 0.
        quality = ((.36 - profile.wheel_separation(state)) / .16).clamp(0., 1.)
        closing = supported * quality * (age < 8) * (profile.closing_weight / 8.)
        aligned = supported * quality * (age >= 4) * (age < 8) * (profile.aligned_hold_weight / 4.)
        contact = (supported & ~seen) * profile.contact_weight
        zero = torch.zeros_like(closing)
        risk = hip_margin_cost(state, hip_range, free * near * weaker_progress, effective, risk_paid)
        parts = torch.column_stack((contact, closing, aligned, zero, zero, -risk))
        started = seen | supported
        next_age = torch.where(started, (age + 1).clamp_max(8.), age)
        return parts, torch.column_stack((carry_record, carried, lift_record, load_record, risk_paid + risk,
                                          sync_record, next_age, started, memory[:, 8], weak))

    gap_deg = profile.leg_difference(state).rad2deg()
    agreement = ((50. - gap_deg) / 30.).clamp(0., 1.)
    height_progress = ((height - .003) / .017).clamp(0., 1.) * ((hold - .3) / .2).clamp(0., 1.)
    lift_record, lift_gain = highest_progress(height_progress, lift_record)
    risk = hip_margin_cost(state, hip_range, free * near * weaker_progress, effective, risk_paid)
    if profile.loaded_closing:
        entry_distance, entry_seen = memory[:, 6:8].unbind(1)
        distance = profile.wheel_separation(state)
        entered = supported & (hold >= .19)
        entry_distance = torch.where(entered & (entry_seen < .5), distance, entry_distance)
        entry_seen = torch.maximum(entry_seen, entered.to(state.dtype))
        relative = ((entry_distance - distance - .005) / .035).clamp(0., 1.)
        absolute = ((.36 - distance) / .16).clamp(0., 1.)
        quality = .65 * absolute + .35 * relative
        sync_record, close_gain = highest_progress(quality * (hold / .8).clamp(0., 1.) * entered, memory[:, 5])
        aligned_gain = carry_gain * absolute / 2.
        # Require ongoing bilateral support at the higher height, with the wheels still close.
        height_progress = ((height - .003) / .077).clamp(0., 1.) * absolute * ((hold - .3) / .2).clamp(0., 1.)
        lift_record, lift_gain = highest_progress(height_progress, memory[:, 2])
        parts = torch.column_stack((.10 * load_gain, profile.closing_weight * close_gain,
                                    profile.aligned_hold_weight * aligned_gain, .05 * carry_gain,
                                    profile.lift_weight * lift_gain, -risk))
        counters = torch.column_stack((carry_record, carried, lift_record, load_record, risk_paid + risk,
                                       sync_record, entry_distance, entry_seen, memory[:, 8], weak))
    elif profile.wheel_coherence:
        entry_distance, entry_seen, hold_record, last_weak = memory[:, 6:].unbind(1)
        distance = profile.wheel_separation(state)
        ground_load = (gap <= .008) & (weak >= .06) & (effective >= .25) & (state[:, OTHER_CONTACT] < .5)
        entry_distance = torch.where(ground_load & (entry_seen < .5), distance.clamp_max(.30), entry_distance)
        entry_seen = torch.maximum(entry_seen, ground_load.to(state.dtype))
        closed = ((entry_distance - distance - .005) / .035).clamp(0., 1.)
        retaining_load = ground_load & (weak >= last_weak - .01)
        sync_record, close_gain = highest_progress(closed * transfer * retaining_load, memory[:, 5])
        # Give shorter supported offsets a gradient across the range seen in
        # #191, including cases that have not yet narrowed from their entry pose.
        already_close = ((.35 - distance) / .13).clamp(0., 1.)
        alignment = torch.maximum(closed, already_close) * (.25 + .75 * agreement)
        hold_record, aligned_gain = highest_progress(alignment * hold / 2., hold_record)
        parts = torch.column_stack((.10 * load_gain, profile.closing_weight * close_gain,
                                    profile.aligned_hold_weight * aligned_gain,
                                    .05 * carry_gain, .02 * lift_gain, -risk))
        counters = torch.column_stack((carry_record, carried, lift_record, load_record, risk_paid + risk,
                                       sync_record, entry_distance, entry_seen, hold_record, weak))
    else:
        motion = ((profile.common_leg_travel(state) - .002) / .010).clamp(0., 1.)
        coordination = agreement * torch.maximum(load_gain * motion, carry_gain / 2.)
        sync_gain = coordination.minimum((1. - sync_record).clamp_min(0.))
        sync_record = sync_record + sync_gain
        parts = torch.column_stack((.12 * load_gain, .04 * sync_gain, .07 * carry_gain, .03 * lift_gain, -risk))
        counters = torch.column_stack((carry_record, carried, lift_record, load_record, risk_paid + risk, sync_record))
    return parts, counters


def reward_update(state, memory, hip_range, standing_height, reward_profile=None, *,
                  transition=None):
    """Run identical continuous reward algebra on logged and predicted state."""
    transition_step = getattr(reward_profile, "transition_step", None)
    if transition_step is not None:
        return transition_step(state, memory, *transition)
    whole_step = getattr(reward_profile, "whole_step", None)
    if whole_step is not None:
        return whole_step(state, memory)
    if reward_profile is not None and reward_profile.weak_side_first:
        return weak_side_reward(state, memory, hip_range, reward_profile)
    w, belly, height, gap = wheel_conditions(state)
    free = 1. - state[:, OTHER_CONTACT].clamp(0., 1.)
    belly_free = 1. - state[:, BELLY_CONTACT].clamp(0., 1.)
    near = ((.006 - gap) / .004).clamp(0., 1.)
    weak = ((w.amin(1) - .09) / .04).clamp(0., 1.)
    effective = torch.minimum(w.sum(1), 1. - belly)
    contact = free * near * weak
    support = contact * belly_free * ((w.sum(1) - .49) / .06).clamp(0., 1.)
    loaded = support * ((height - .001) / .002).clamp(0., 1.)
    carry_record, carry, lift_record, load_record, risk_paid = memory[:, :5].unbind(1)
    precatch = reward_profile is not None and reward_profile.precatch
    split_coordination = precatch and reward_profile.split_coordination
    transfer_coupled = split_coordination and reward_profile.transfer_coupled

    load_record, load_gain = highest_progress(contact * ((effective - .44) / .11).clamp(0., 1.), load_record)
    # 0.1 units represent one 10 ms decision. On first contact elapsed hold is zero.
    carried = (carry + .1) * loaded
    hold = (carried - .1).clamp(0., 2.)
    carry_record, carry_gain = highest_progress(hold, carry_record)
    new_milestone = (
        .04 * ((carry_record - .9).clamp(0., .1) - (carry_record - carry_gain - .9).clamp(0., .1))
        + .08 * ((carry_record - 1.9).clamp(0., .1) - (carry_record - carry_gain - 1.9).clamp(0., .1))
    ) * 10.
    carry_pay = .12 * carry_gain
    new_height = support * ((height - .003) / .012).clamp(0., 1.) * hold.clamp(0., 1.)
    if precatch:
        angle_gap = reward_profile.leg_difference(state)
        mismatch = (angle_gap - reward_profile.free_angle).clamp_min(0.)
        alignment = torch.exp(-(mismatch / reward_profile.angle_width).square())
        if transfer_coupled:
            coordination_memory, coordination_pay = reward_profile.coordination_credit(
                state, memory[:, 5:7], angle_gap.rad2deg(), hold)
            sync_record, supported_record = coordination_memory.unbind(1)
            early_pay, supported_pay = coordination_pay.unbind(1)
        else:
            sync_record, sync_gain = highest_progress(
                reward_profile.prep_progress(state, gap, effective, support, angle_gap), memory[:, 5])
            early_pay = (.06 if split_coordination else .18) * sync_gain
        carry_scale = .65 + .35 * alignment
        carry_pay = .06 * carry_gain * carry_scale
        new_milestone = .50 * new_milestone * carry_scale
        new_height = support * ((height - .003) / .017).clamp(0., 1.) * (5. * hold).clamp(0., 1.)
        new_height = new_height * (.25 + .75 * alignment)
    elif reward_profile is not None:
        agreement, height_pay, coordination_cost = reward_profile(state, height, gap, effective, support)
        carry_pay = carry_pay * agreement
        new_milestone = new_milestone * agreement
        new_height = new_height * agreement
    lift_record, lift_gain = highest_progress(new_height, lift_record)
    attitude = state[:, 8:10]
    rate = state[:, 10:12] * 10.
    settled = torch.exp(-(attitude / .14).square().sum(1) - (rate / .5).square().sum(1))
    upright_pay = (
        .002 * loaded * ((hold - 1.9) * 10.).clamp(0., 1.) * settled
        + .008 * support * (1. - (height - standing_height).abs() / .03).clamp(0., 1.) * settled
    )
    risk = hip_margin_cost(state, hip_range, contact, effective, risk_paid)
    if precatch:
        parts = torch.column_stack((.06 * load_gain, carry_pay, new_milestone,
                                    .06 * lift_gain, .1 * upright_pay, -risk, early_pay))
        if split_coordination:
            if not transfer_coupled:
                # Pay once for new supported progress, even after contact breaks.
                synced = loaded * alignment * (hold / .5).clamp(0., 1.)
                supported_record, supported_gain = highest_progress(synced, memory[:, 6])
                supported_pay = .12 * supported_gain
            parts = torch.column_stack((parts, supported_pay))
    else:
        parts = torch.column_stack((.04 * load_gain, carry_pay, new_milestone,
                                    .12 * lift_gain, upright_pay, -risk))
        if reward_profile is not None:
            parts = torch.column_stack((parts, height_pay, coordination_cost))
    new_memory = torch.column_stack((carry_record, carried.clamp_max(2.1), lift_record, load_record, risk_paid + risk))
    if precatch:
        new_memory = torch.column_stack((new_memory, sync_record))
    if split_coordination:
        new_memory = torch.column_stack((new_memory, supported_record))
    return parts, new_memory


@dataclass
class Decision:
    state: torch.Tensor
    history: torch.Tensor
    memory: torch.Tensor
    action: torch.Tensor
    next_state: torch.Tensor
    next_frame: torch.Tensor
    submitted: torch.Tensor
    executed: torch.Tensor
    state_context: torch.Tensor
    episode: torch.Tensor
    live: torch.Tensor
    ended: torch.Tensor
    timeout: torch.Tensor
    protected_prefix: torch.Tensor
    reward: torch.Tensor


class SeatedEnv(FieldEnv):
    use_field_rewards = False
    vary_on_reset = False

    def __init__(self, factory, count, seed, reward_profile=None):
        super().__init__(factory, count, seed, "A", None, course=(0, 0, 0, 0, 100), stress="nominal")
        self.reward_profile = reward_profile
        self.contact_impulse = None
        if getattr(reward_profile, "integrated_contact", False):
            from supermimic_contact_impulse import ContactImpulse
            self.contact_impulse = ContactImpulse(self.e)
            self.contact_impulse.average.copy_(self.contact_impulse.read())
            self.e.observe_contact_step = self.contact_impulse
        self.reward_names = REWARDS
        if reward_profile is not None:
            self.reward_names = getattr(reward_profile, "whole_reward_names", (*REWARDS, *reward_profile.reward_names))
        self.episode_id = self.ids.new_zeros(count)
        memory_dim = reward_profile.memory_dim if reward_profile is not None else 5
        self.reward_memory = self.peak.new_zeros((count, memory_dim))
        self.total_rewards = self.peak.new_zeros(len(self.reward_names))
        self.episode_rewards = torch.zeros((count, len(self.reward_names)), device=self.device)
        self.achievement = torch.zeros((count, len(METRICS)), dtype=torch.long, device=self.device)
        self.best_achievement = torch.zeros_like(self.achievement)
        self.achieved_prefix = torch.zeros_like(self.done)
        self.first_transfer = torch.full_like(self.elapsed, -1)
        self.first_stop = torch.full_like(self.elapsed, -1)
        self.first_loss = torch.full_like(self.elapsed, -1)
        self.loss_side = torch.full_like(self.elapsed, -1)
        self.rear_origin = self.peak.clone()
        self.arch_streak = torch.zeros_like(self.elapsed)
        self.arched = torch.zeros_like(self.done)

    def reset(self, ids):
        super().reset(ids)
        if hasattr(self, "episode_id"):
            self.episode_id[ids] += 1
            for x in (self.reward_memory, self.episode_rewards, self.achievement,
                      self.best_achievement, self.achieved_prefix, self.rear_origin, self.arch_streak, self.arched):
                x[ids] = 0
            for x in (self.first_transfer, self.first_stop, self.first_loss, self.loss_side):
                x[ids] = -1
            if self.contact_impulse is not None:
                self.contact_impulse.average[ids] = self.contact_impulse.read()[ids]
            if self.vary_on_reset and len(ids):
                self.vary_selected(ids)

    def physical_state(self):
        e = self.e
        w, belly, forbidden = e._contact_values()
        belly_force = (e.contacts.data.net_forces_w[:, e.belly_contact, 2] / e.weight).clamp_min(0.)
        if self.contact_impulse is not None and not getattr(self.reward_profile, "endpoint_load", False):
            w = self.contact_impulse.average[:, :2].clamp_min(0.)
            belly_force = self.contact_impulse.average[:, 2].clamp_min(0.)
        response = e.motor_response
        queue = (torch.roll(response.buffer, -response.cursor, dims=0) / e.cap).transpose(0, 1).flatten(1)
        qpos = e.qpos[:, 2:]
        qvel = e.qvel / 10.
        drive_age = (self.elapsed.float() / 20.).clamp(0., 1.)
        return torch.column_stack((w, belly_force, 10. * e._clearance(),
                                   10. * self.wheel_ground_gap(), belly, forbidden,
                                   self.angles(e.qpos[:, 3:7])[:, :2], e.qvel[:, 3:6] / 10.,
                                   e.qpos[:, HIP], e.qvel[:, HIP_SPEED] / 10., qpos, qvel,
                                   e.drive / e.cap, response.value / e.cap, queue, drive_age))

    def world_context(self):
        e = self.e
        return torch.column_stack((e.spring_force_scale[:, 0], self.p.floor_scale, self.knee_gain,
                                   self.tyre_scale, self.delay_delta, self.p.knee_scale, e.cap.expand(self.n, -1)))

    def _progress(self, state, live, ended):
        w, belly, h, gap = wheel_conditions(state)
        valid = live & ~ended & (state[:, OTHER_CONTACT] < .5)
        support = valid & (w.amin(1) >= .12) & (w.sum(1) >= .55) & (state[:, BELLY_CONTACT] < .5) & (gap <= .003)
        contact = valid & (w.amin(1) >= .12) & (gap <= .003)
        rear = self.rear_height() - self.rear_origin
        self.arch_streak.copy_(torch.where(contact & (rear >= .020), self.arch_streak + 1, 0))
        self.arched.logical_or_(self.arch_streak >= 6)
        effective = torch.minimum(w.sum(1), 1. - belly)
        stand = upright(w, state[:, BELLY_CONTACT] > .5, state[:, OTHER_CONTACT] > .5,
                        h, self.e.height, state[:, 8:10], state[:, 10:13] * 10.)
        flags = torch.column_stack((contact & (effective >= .45),
                    contact & self.arched & (effective >= .50), support & (h >= .003),
                    support & (h >= .015), support & (h >= .080), valid & stand))
        self.first_stop.copy_(torch.where(ended & (self.first_stop < 0), self.elapsed * 10, self.first_stop))
        loss = valid & (self.first_transfer >= 0) & ~contact & (self.first_loss < 0)
        self.first_loss.copy_(torch.where(loss, self.elapsed * 10, self.first_loss))
        self.loss_side.copy_(torch.where(loss, w.argmin(1), self.loss_side))
        self.achievement.copy_(torch.where(flags, self.achievement + 1, 0))
        self.best_achievement.copy_(torch.maximum(self.best_achievement, self.achievement))
        self.achieved_prefix.logical_or_(self.achievement[:, 0] >= 3)
        self.first_transfer.copy_(torch.where((self.first_transfer < 0) & (self.achievement[:, 1] >= 6),
                                             self.elapsed * 10, self.first_transfer))

    def rear_height(self):
        qpos = self.e.qpos
        return rear_height_from_pose(qpos[:, 2], qpos[:, 3:7])

    def step(self, action, horizon):
        live = (self.e.phase > 0) & ~self.done
        transition = None
        if hasattr(self.reward_profile, "transition_step"):
            before = self.physical_state()
        self.rear_origin.copy_(torch.where(live & (self.elapsed == 0), self.rear_height(), self.rear_origin))
        _, ended, timeout = super().step(action, horizon)
        state = self.physical_state()
        if hasattr(self.reward_profile, "transition_step"):
            transition = before, self.policy_command(action), self.e.motor_response.value
        parts, memory = reward_update(state, self.reward_memory, self.hip_range, self.e.height,
                                      self.reward_profile, transition=transition)
        valid = live & ~ended
        parts = parts * valid[:, None]
        if "protection_cost" in self.reward_names:
            terminal = self.reward_profile.termination_cost(memory)
            parts[:, self.reward_names.index("protection_cost")] = torch.where(live & ended, -terminal, 0.)
        self.reward_memory.copy_(torch.where(valid[:, None], memory, self.reward_memory))
        self.total_rewards.add_(parts.sum(0))
        self.episode_rewards.add_(parts)
        progress_state = state
        if self.contact_impulse is not None:
            progress_state = state.clone()
            progress_state[:, :2] = self.e._contact_values()[0]
            progress_state[:, 2] = self.contact_impulse.read()[:, 2]
        self._progress(progress_state, live, ended)
        self.final_state = state
        return parts.sum(1), ended, timeout

    def transition(self, action, horizon):
        live = ((self.e.phase > 0) & ~self.done).clone()
        before = self.physical_state()
        history = self.history.flatten(1).clone()
        positive_time = self.reward_memory.clone()
        prefix = (~self.achieved_prefix).clone()
        episode = self.episode_id.clone()
        context = self.world_context()
        action = self.policy_command(action)
        reward, ended, timeout = self.step(action, horizon)
        return Decision(before, history, positive_time, action, self.final_state,
                        self.history[:, -1].clone(), self.e.drive.clone(), self.e.motor_response.value.clone(),
                        context, episode, live, ended, timeout, prefix, reward)

    def snapshot(self, ids):
        snapshot = dict(self.capture(ids), **{"counter." + k: getattr(self, k)[ids].clone() for k in BATCH_STATE})
        if self.contact_impulse is not None:
            snapshot["support_interval"] = self.contact_impulse.average[ids].clone()
        return snapshot

    def seed_from(self, snapshot, picks):
        self.restore(self.ids, snapshot, picks)
        for name in BATCH_STATE:
            getattr(self, name).copy_(snapshot["counter." + name][picks])
        if self.contact_impulse is not None:
            self.contact_impulse.average.copy_(snapshot["support_interval"][picks])

    def vary_selected(self, ids):
        """Keep every reset in the measured seated family with ±0.15° leg variation."""
        e = self.e
        dofs = torch.tensor([7, 8, 10, 11], device=self.device)
        jitter = torch.rand((len(ids), len(dofs)), generator=self.rng, device=self.device)
        e.qpos[ids[:, None], dofs] += ((jitter * 2. - 1.) * .15).deg2rad()
        q = e.qpos[ids, 3:7]
        e.qpos[ids, 2] = e.terrain_z[ids] - e._belly_floor_offset(self.rotation(q)[:, 2])
        e.observer.last_q[ids] = e.wheel_plant.board_view(e.qpos[:, 7:])[ids]
        self.forward()
        self.history[ids] = self.frame()[ids, None]
