"""Episode-split replay, multi-step dynamics fitting, and analytic policy gradients."""

from dataclasses import fields

import torch
from torch import nn
from torch.nn import functional as F

from supermimic_seated_env import BELLY_CONTACT, OTHER_CONTACT, GAMMA, Decision, reward_update


class Replay:
    def __init__(self, worlds, decisions=512_000):
        self.worlds = worlds
        self.capacity = (decisions + worlds - 1) // worlds
        self.tick = 0
        self.arrays = {}

    def append(self, decision):
        for field in fields(Decision):
            name = field.name
            x = getattr(decision, name)
            dtype = torch.float16 if x.is_floating_point() else x.dtype
            if name == "episode":
                dtype = torch.int32
            if name not in self.arrays:
                self.arrays[name] = torch.empty((self.capacity, *x.shape), device=x.device, dtype=dtype)
            self.arrays[name][self.tick % self.capacity].copy_(x)
        self.tick += 1

    def snapshot(self):
        size = min(self.tick, self.capacity)
        return dict(tick=self.tick, capacity=self.capacity, worlds=self.worlds,
                    arrays={k: v[:size].cpu() for k, v in self.arrays.items()})

    def restore(self, snapshot, device):
        if (snapshot["capacity"], snapshot["worlds"]) != (self.capacity, self.worlds):
            raise ValueError("Replay capacity or environment count changed")
        self.tick = snapshot["tick"]
        self.arrays = {}
        for name, rows in snapshot["arrays"].items():
            storage = torch.empty((self.capacity, *rows.shape[1:]), device=device, dtype=rows.dtype)
            storage[:len(rows)].copy_(rows)
            self.arrays[name] = storage

    def sample(self, length, size, *, validation=False, prefix=None, near_transfer=False,
               early_load_loss=False, right_first_loss=False, age_ticks=None):
        if not self.arrays or min(self.tick, self.capacity) < length:
            raise RuntimeError("Replay does not contain a full window")
        a = self.arrays
        device = a["live"].device
        times, lanes = [], []
        start = max(0, self.tick - self.capacity)
        for _ in range(24):
            t = torch.randint(start, self.tick - length + 1, (size * 5,), device=device)
            i = torch.randint(self.worlds, t.shape, device=device)
            row = t % self.capacity
            last = (t + length - 1) % self.capacity
            held = (a["episode"][row, i] * 17 + i * 13) % 10 == 0
            allowed = (held == validation) & a["live"][row, i] & a["live"][last, i]
            allowed &= a["episode"][row, i] == a["episode"][last, i]
            if age_ticks is not None:
                age = a["memory"][row, i, 0]
                allowed &= (age >= age_ticks[0]) & (age <= age_ticks[1])
            if prefix is not None:
                allowed &= a["protected_prefix"][row, i] == prefix
            if near_transfer or early_load_loss:
                episode = a["episode"][row, i]
                protected = a["protected_prefix"][row, i]
                before = (t - 20).clamp_min(start) % self.capacity
                after = (t + 20).clamp_max(self.tick - 1) % self.capacity
                approaching = protected & (a["episode"][after, i] == episode) & ~a["protected_prefix"][after, i]
                leaving = ~protected & (a["episode"][before, i] == episode) & a["protected_prefix"][before, i]
                allowed &= approaching | leaving
            if early_load_loss:
                future = (t[:, None] + torch.arange(1, 6, device=device)).clamp_max(self.tick - 1) % self.capacity
                future_lanes = i[:, None]
                contacts = a["next_state"][future, future_lanes, :3]
                if right_first_loss:
                    loss = (contacts[..., 0] < .12) & (contacts[..., 1] >= .12)
                else:
                    loss = (contacts[..., 2] > .52) | (contacts[..., :2].amin(-1) < .12)
                loss &= a["live"][future, future_lanes] & (a["episode"][future, future_lanes] == episode[:, None])
                allowed &= leaving & loss.any(1)
            times.append(t[allowed])
            lanes.append(i[allowed])
            if sum(len(part) for part in times) >= size:
                break
        t, i = torch.cat(times)[:size], torch.cat(lanes)[:size]
        if not len(t):
            raise RuntimeError("No eligible data for this replay split")
        rows = (t[:, None] + torch.arange(length, device=device)) % self.capacity
        block = {key: value[rows, i[:, None]] for key, value in a.items()}
        return {k: v.float() if v.is_floating_point() else v for k, v in block.items()}


class Dynamics(nn.Module):
    def __init__(self, state_dim, context_dim):
        super().__init__()
        self.state_dim = state_dim
        self.model = nn.Sequential(
            nn.Linear(state_dim + 32 + 6 + context_dim, 256), nn.SiLU(),
            nn.Linear(256, 256), nn.SiLU(),
            nn.Linear(256, 256), nn.SiLU(),
            nn.Linear(256, state_dim + 32 + 12 + 1),
        )
        with torch.no_grad():
            self.model[-1].weight.mul_(.05)
            self.model[-1].bias.zero_()
        self.register_buffer("state_scale", torch.ones(state_dim))
        self.register_buffer("frame_scale", torch.ones(32))

    @torch.no_grad()
    def fit_scale(self, batch):
        state = batch["state"].flatten(0, 1)
        frame = batch["history"][:, :, -32:].flatten(0, 1)
        self.state_scale.copy_(state.std(0, unbiased=False).clamp(.15, 10.))
        self.frame_scale.copy_(frame.std(0, unbiased=False).clamp(.15, 10.))

    def forward(self, state, frame, action, context):
        x = torch.cat(((state / self.state_scale).clamp(-25., 25.),
                       (frame / self.frame_scale).clamp(-25., 25.), action, context), dim=1)
        raw = self.model(x)
        delta, observation, motors, failure = raw.split((self.state_dim, 32, 12, 1), dim=1)
        updated = state + delta * self.state_scale
        contact = (delta[:, BELLY_CONTACT:OTHER_CONTACT + 1] * 4.
                   + (state[:, BELLY_CONTACT:OTHER_CONTACT + 1] - .5) * 5.)
        prediction = torch.cat((updated[:, :BELLY_CONTACT], contact.sigmoid(), updated[:, OTHER_CONTACT + 1:]), dim=1)
        return prediction, frame + observation * self.frame_scale, motors, failure[:, 0], contact

    def loss(self, batch):
        state = batch["state"][:, 0]
        frame = batch["history"][:, 0, -32:]
        loss = state.new_zeros(())
        for t in range(batch["state"].shape[1]):
            state, frame, motors, failure, contact = self(state, frame, batch["action"][:, t],
                                                           batch["state_context"][:, t])
            true = batch["next_state"][:, t]
            still_valid = ~batch["ended"][:, t]
            x = (state[:, :self.state_dim] - true) / self.state_scale
            frame_error = (frame - batch["next_frame"][:, t]) / self.frame_scale
            belly_and_gap_error = F.smooth_l1_loss(state[:, :6], true[:, :6], beta=.08)
            p = torch.column_stack((batch["submitted"][:, t], batch["executed"][:, t]))
            caps = batch["state_context"][:, t, -6:].repeat(1, 2)
            motor_loss = F.smooth_l1_loss(motors, p / caps.clamp_min(.01), beta=.2)
            observation_loss = (F.smooth_l1_loss(frame_error, torch.zeros_like(frame_error),
                                 beta=.2, reduction="none").mean(1) * still_valid).mean()
            state_loss = F.smooth_l1_loss(x, torch.zeros_like(x), beta=.2)
            contact_loss = F.binary_cross_entropy_with_logits(contact, true[:, BELLY_CONTACT:OTHER_CONTACT + 1])
            failure_loss = F.binary_cross_entropy_with_logits(failure, batch["ended"][:, t].float(),
                                                             pos_weight=failure.new_tensor(4.))
            loss = loss + state_loss + observation_loss + 8. * belly_and_gap_error + .2 * motor_loss + .25 * contact_loss + .15 * failure_loss
        return loss / batch["state"].shape[1]


class Value(nn.Module):
    def __init__(self, state_dim, context_dim, memory_dim=5):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(state_dim + context_dim + memory_dim, 128), nn.SiLU(),
                                     nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 1))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, state, memory, context):
        return self.network(torch.cat((state, memory, context), dim=1)).squeeze(1)


@torch.no_grad()
def action_of(actor, history):
    return actor.actor(history.half().float())[0].tanh()


def anchor_error(actor, reference, anchors):
    protected = anchors["history"][:, 0]
    action = actor.actor(protected)[0].tanh()
    if "targets" not in anchors:
        return F.mse_loss(action, action_of(reference, protected))
    delta = action - anchors["targets"]
    weights = anchors["weights"]
    error = (delta.square() * weights).sum() / weights.sum().clamp_min(1.)
    priority = weights > 1.
    excess = (delta.abs() - .08).clamp_min(0.).square()
    return error + 4. * (excess * priority).sum() / priority.sum().clamp_min(1.)


def warp_action_error(actor, corrections):
    delta = actor.actor(corrections["history"])[0].tanh() - corrections["targets"]
    weights = corrections.get("weights")
    if weights is None:
        return delta.square().mean()
    return (delta.square() * weights).sum() / weights.sum().clamp_min(1.)


def update_actor_from_warp(actor, reference, optimizer, anchors, corrections, correction_weight, *, anchor_weight=2.):
    anchor_loss = anchor_error(actor, reference, anchors)
    correction_loss = warp_action_error(actor, corrections)
    optimizer.zero_grad(set_to_none=True)
    (correction_weight * correction_loss + anchor_weight * anchor_loss).backward()
    nn.utils.clip_grad_norm_(actor.parameters(), .5, error_if_nonfinite=True)
    optimizer.step()
    return {"anchor_loss": float(anchor_loss.detach()), "warp_correction_loss": float(correction_loss.detach())}


def update_actor(actor, reference, model, critic, actor_opt, value_opt, initial, anchors,
                 horizon, hip_range, standing_height, reward_profile=None, corrections=None,
                 correction_weight=.75, *, anchor_weight=2., fit_value=True):
    state = initial["state"][:, 0]
    context = initial["state_context"][:, 0]
    history = initial["history"][:, 0]
    memory = initial["memory"][:, 0]
    horizon = int(horizon)
    survived = torch.ones_like(state[:, 0])
    ret = torch.zeros_like(survived)
    paths = []
    termination_cost = getattr(reward_profile, "termination_cost", None)
    # Retain state/action Jacobians while excluding model and value parameters from the actor gradient.
    model.requires_grad_(False)
    critic.requires_grad_(False)
    for tick in range(horizon):
        paths.append((state[:, :model.state_dim].detach(), memory.detach(), survived.detach()))
        action = actor.actor(history)[0].tanh()
        before = state
        state, frame, motors, failure, _ = model(state, history[:, -32:], action, context)
        history = torch.cat((history[:, 32:], frame), dim=1)
        parts, memory = reward_update(state, memory, hip_range, standing_height, reward_profile,
                                      transition=(before, action, motors[:, 6:] * context[:, -6:]))
        # Warp clears the reward on the transition that triggers protection.
        alive = 1. - failure.sigmoid()
        reward = parts.sum(1) * alive
        if termination_cost is not None:
            reward = reward - (1. - alive) * termination_cost(memory)
        ret = ret + GAMMA ** tick * survived * reward
        paths[-1] = (*paths[-1], reward.detach(), alive.detach())
        survived = survived * alive
    terminal = (critic(state[:, :model.state_dim], memory, context) if getattr(reward_profile, "bootstrap_imagination", True)
                else torch.zeros_like(ret))
    ret = ret + GAMMA ** horizon * survived * terminal
    anchor_loss = ret.new_zeros(()) if anchors is None else anchor_error(actor, reference, anchors)
    loss = -ret.mean() + anchor_weight * anchor_loss
    correction_loss = warp_action_error(actor, corrections) if corrections is not None else None
    if correction_loss is not None:
        loss = loss + correction_weight * correction_loss
    actor_opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(actor.parameters(), .5, error_if_nonfinite=True)
    actor_opt.step()

    model.requires_grad_(True)
    critic.requires_grad_(True)
    value_loss = ret.new_zeros(())
    if fit_value:
        targets = []
        desired = terminal.detach()
        following = desired
        with torch.no_grad():
            for logged_state, logged_memory, _, logged_reward, alive in reversed(paths):
                desired = logged_reward + GAMMA * alive * (.05 * following + .95 * desired)
                targets.append(desired)
                following = critic(logged_state, logged_memory, context)
        values = torch.stack([critic(s, m, context) for s, m, *_ in paths])
        weights = torch.stack([valid for _, _, valid, *_ in paths])
        value_loss = ((values - torch.stack(targets[::-1])).square() * weights).sum() / weights.sum().clamp_min(1.)
        value_opt.zero_grad(set_to_none=True)
        value_loss.backward()
        nn.utils.clip_grad_norm_(critic.parameters(), 1., error_if_nonfinite=True)
        value_opt.step()
    stats = {"imagined_return": float(ret.detach().mean()), "imagined_survival": float(survived.detach().mean()),
             "anchor_loss": float(anchor_loss.detach()), "value_loss": float(value_loss.detach())}
    if correction_loss is not None:
        stats["warp_correction_loss"] = float(correction_loss.detach())
    return stats
