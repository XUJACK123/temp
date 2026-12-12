"""One observable-input controller with a learned return-phase action correction."""

import torch
from torch import nn


def commands(parameters, tick, history=None):
    lead = tick >= parameters[:, 0]
    transfer = tick >= parameters[:, 1]
    first = torch.where(transfer[:, None], parameters[:, 9:15], parameters[:, 3:9])
    if parameters.shape[1] == 15:
        decay = ((parameters[:, 2] - tick) / 5.).clamp(0., 1.)
        return first * lead[:, None] * decay[:, None]
    blend = ((tick - parameters[:, 2] + 3.) / 6.).clamp(0., 1.)
    decay = ((parameters[:, 15] - tick) / 5.).clamp(0., 1.)
    early = torch.lerp(first, parameters[:, 16:22], blend[:, None]) * lead[:, None] * decay[:, None]
    if parameters.shape[1] == 22:
        return early
    ramp_in = ((tick - parameters[:, 22]) / 3.).clamp(0., 1.)
    ramp_out = ((parameters[:, 23] - tick) / 5.).clamp(0., 1.)
    correction = early + parameters[:, 24:30] * (ramp_in * ramp_out)[:, None]
    if parameters.shape[1] == 30:
        return correction
    pulse_in = ((tick - parameters[:, 30]) / 3.).clamp(0., 1.)
    pulse_out = ((parameters[:, 31] - tick) / 5.).clamp(0., 1.)
    correction = correction + parameters[:, 32:38] * (pulse_in * pulse_out)[:, None]
    if parameters.shape[1] == 38:
        return correction
    brake_in = ((tick - parameters[:, 38]) / 3.).clamp(0., 1.)
    brake_out = ((parameters[:, 39] - tick) / 5.).clamp(0., 1.)
    correction = correction + parameters[:, 40:46] * (brake_in * brake_out)[:, None]
    feedback = parameters.shape[1] in (70, 78, 86, 94, 102)
    for i in range(46, 62 if feedback else parameters.shape[1], 8):
        settle_in = ((tick - parameters[:, i]) / 3.).clamp(0., 1.)
        settle_out = ((parameters[:, i+1] - tick) / 5.).clamp(0., 1.)
        correction = correction + parameters[:, i+2:i+8] * (settle_in * settle_out)[:, None]
    if feedback:
        if history is None:
            raise ValueError("Balance feedback needs the board observation, including IMU rates")
        settle_in = ((tick - parameters[:, 62]) / 3.).clamp(0., 1.)
        settle_out = ((parameters[:, 63] - tick) / 9.).clamp(0., 1.)
        desired_rate = (-2.8 * (history[:, -29] - .12)).clamp(-1.4, 1.4)
        pitch_rate_error = (history[:, -31] * 4. - desired_rate).clamp(-4., 4.) * .25
        correction = correction + parameters[:, 64:70] * (settle_in * settle_out * pitch_rate_error)[:, None]
        for i in range(70, parameters.shape[1], 8):
            follow_in = ((tick - parameters[:, i]) / 2.).clamp(0., 1.)
            follow_out = ((parameters[:, i+1] - tick) / 3.).clamp(0., 1.)
            correction = correction + parameters[:, i+2:i+8] * (follow_in * follow_out)[:, None]
    return correction


class CoordinatedPhasePolicy(nn.Module):
    policy_type = "coordinated_return_phase_v1"

    def __init__(self, base, program):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.register_buffer("timing", program.clone())
        indices = [*range(3, 15), *range(16, 22), *range(24, 30)]
        if len(program) >= 38:
            indices.extend(range(32, 38))
        if len(program) >= 46:
            indices.extend(range(40, 46))
        for i in range(46, len(program), 8):
            indices.extend(range(i+2, i+8))
        self.register_buffer("amplitude_indices", torch.tensor(indices, device=program.device))
        self.offset = nn.Parameter(program[self.amplitude_indices].clone())
        limits = [.62] * 12 + [.38] * 6 + [.45] * (min(len(indices), 30) - 18)
        limits.extend([.60] * (6 if len(program) >= 46 else 0))
        limits.extend([.65] * (6 * max(0, (len(program)-46)//8)))
        if len(program) == 78:
            limits[-6:] = [.24] * 6
        if len(program) == 86:
            limits[-12:] = [.24] * 6 + [.32] * 6
        if len(program) == 94:
            limits[-18:] = [.24] * 6 + [.32] * 6 + [.24] * 6
        if len(program) == 102:
            limits[-24:] = [.24] * 6 + [.32] * 6 + [.24] * 6 + [.24] * 6
        self.register_buffer("limits", program.new_tensor(limits))

    def program(self):
        return self.timing.index_copy(0, self.amplitude_indices, self.offset.clamp(-self.limits, self.limits))

    def actor(self, history, state=None):
        logits, velocity = self.base.actor(history, state)
        # The final board-visible history feature is elapsed control ticks / 300.
        ticks = torch.round(history[:, -1] * 300.) - 40.
        adjustment = commands(self.program().expand(len(history), -1), ticks, history)
        request = (logits.tanh() + adjustment).clamp(-.999999, .999999)
        return torch.where(adjustment != 0., request.atanh(), logits), velocity


class AdaptiveBalancePolicy(CoordinatedPhasePolicy):
    """A state-dependent balance correction on the existing six-request actor."""

    policy_type = "adaptive_balance_supermimic_v1"
    correction_ramp = (50., 55.)

    def __init__(self, base, program):
        super().__init__(base, program)
        self.residual = nn.Sequential(nn.Linear(160, 64), nn.ELU(), nn.Linear(64, 64), nn.ELU(),
                                      nn.Linear(64, 6)).to(program.device)
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        self.register_buffer("balance_authority", program.new_tensor([.28, .24, .20, .28, .24, .20]))

    def balance_delta(self, history):
        age = history[:, -1] * 300.
        start, end = self.correction_ramp
        phase = ((age - start) / (end - start)).clamp(0., 1.)
        return self.residual(history).tanh() * self.balance_authority * phase[:, None]

    def actor(self, history, state=None):
        logits, velocity = super().actor(history, state)
        command = logits.tanh()
        anchor = command.clamp(-.999999, .999999).atanh()
        shifted = (command + self.balance_delta(history)).clamp(-.999999, .999999).atanh()
        # Zero gain reproduces the exact original logits and still has a learning gradient.
        return logits + (shifted - anchor), velocity


class LogitBalancePolicy(AdaptiveBalancePolicy):
    """Bound how far a PPO update can move the action distribution near saturation."""

    policy_type = "logit_balance_ppo_v1"

    def adjust_logits(self, logits, history):
        return logits + self.balance_delta(history)

    def actor(self, history, state=None):
        logits, velocity = CoordinatedPhasePolicy.actor(self, history, state)
        return self.adjust_logits(logits, history), velocity


class KneeAssistBalancePolicy(LogitBalancePolicy):
    """Initialize the torque policy with the paired Warp knee correction."""

    policy_type = "knee_assist_balance_ppo_v1"

    def __init__(self, base, program):
        super().__init__(base, program)
        self.register_buffer("knee_pulse", program.new_tensor([58., 72., .24]))
        self.register_buffer("knee_direction", program.new_tensor([0., 1., 0., 0., 1., 0.]))

    def adjust_logits(self, logits, history):
        tick = torch.round(history[:, -1] * 300.)
        start, end, amplitude = self.knee_pulse
        weight = ((tick - start) / 2.).clamp(0., 1.) * ((end - tick) / 3.).clamp(0., 1.)
        delta = (amplitude * weight[:, None]) * self.knee_direction
        shifted = (logits.tanh() + delta).clamp(-.999999, .999999).atanh()
        logits = torch.where(delta != 0., shifted, logits)
        return super().adjust_logits(logits, history)


class LateKneeBalancePolicy(KneeAssistBalancePolicy):
    """Keep proven contact entry fixed and explore balance after contact."""

    policy_type = "late_knee_balance_ppo_v1"
    correction_ramp = (64., 70.)
