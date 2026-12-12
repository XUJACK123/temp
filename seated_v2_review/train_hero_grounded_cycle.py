"""Train the frozen Hero controller to unload, rise on both wheels and balance."""

import argparse
import json
import math
from pathlib import Path
import time

import torch

import hero_dual_wheel_reward as dual_wheel_reward
from train_board_field import collect
from hero_observation_guidance import BoardCorrectionRegion, BoardSupportEstimator, ObservationGuidance, StandingSupportEstimator
from hero_recatch_guidance import RecatchGuidance
from train_fudan_recover import apply_seated_offsets
from train_hero_fold_1207 import FoldEnv, arm, digest, new_policy, ref_data, setup, wheel_centers_in_frame
from train_pure_rl import Policy, save_json, update
from board_field_env import STATE_FEATURES


WEIGHTS = (.30, .35, .35)
TERMINAL = .09
AIR_EVENT = .035
AIR_STEP = .003
AIR_CAP = .065
BRAKE_CAP = .004
GUIDE_PER_STEP = .004
FLOOR_GUIDE_PER_STEP = .002
LOW_HOLD_PER_STEP = .004
PITCH_ARRIVAL_PER_STEP = .005
TRANSITION_RESET_FRACTION = .20
BALANCE_RESET_FRACTION = .20
REVIEW_SEEDS = (494201, 494209)


def early_transfer_window(age_ms, start_ms, end_ms=950.):
    rise = ((age_ms - start_ms) / 30.).clamp(0., 1.)
    fall = ((end_ms - age_ms) / 30.).clamp(0., 1.)
    band = rise * fall
    return band.square() * (3. - 2. * band)


class BalanceResidualPolicy(Policy):
    """Keep the seated launch and learn a limited correction after load transfer."""

    def __init__(self, start_ms, startup_knee=None, residual_bound=.22, ramp_ms=90., hip_envelope=None):
        super().__init__(False, features=160, state_features=STATE_FEATURES)
        self.start_ms = start_ms
        self.startup_knee = startup_knee
        self.residual_bound = residual_bound
        self.ramp_ms = ramp_ms
        self.hip_envelope = hip_envelope
        self.balance_head = torch.nn.Sequential(torch.nn.Linear(160,64),torch.nn.ELU(),
                                                torch.nn.Linear(64,6))
        torch.nn.init.zeros_(self.balance_head[-1].weight)
        torch.nn.init.zeros_(self.balance_head[-1].bias)
        for module in (self.encoder,self.speed_head,self.action_head):
            module.requires_grad_(False)
        self.log_std.requires_grad_(False)

    def gate(self, history):
        return self.legacy_gate(history)

    def legacy_gate(self, history):
        return ((3000.*history[:,-1]-self.start_ms)/self.ramp_ms).clamp(0.,1.)

    def guarded_hips(self, mean, history, gate):
        envelope=self.hip_envelope
        qd=20.*history[:,(-19,-16)]
        center=mean.new_tensor(envelope["center"])
        scale=mean.new_tensor(envelope["scale"])
        lower=mean.new_tensor(envelope["lower"])+envelope["margin"]-envelope["lead"]*qd.clamp(-5.,0.)
        upper=mean.new_tensor(envelope["upper"])-envelope["margin"]-envelope["lead"]*qd.clamp(0.,5.)
        previous=mean[:,(0,3)]
        q=previous.tanh()*scale+center
        clipped=q.maximum(lower).minimum(upper)
        changed=(gate>0.)&(clipped!=q)
        target=((clipped-center)/scale).clamp(-.999999,.999999).atanh()
        hips=torch.where(changed,target,previous)
        return torch.cat((hips[:,:1],mean[:,1:3],hips[:,1:],mean[:,4:]),dim=1)

    def actor(self, history, state=None):
        mean,velocity=super().actor(history,state)
        if self.startup_knee is not None:
            center,scale=self.startup_knee
            # Knee position relative to rest in the latest 32-feature board frame.
            right_knee=history[:, -22]
            hold=((right_knee-center)/scale).clamp(-1.,1.)
            factor=.5*((160.-3000.*history[:,-1])/50.).clamp(0.,1.)
            revised=mean[:,1].tanh().lerp(hold,factor).clamp(-.999999,.999999).atanh()
            first_knee=torch.where(factor>0,revised,mean[:,1])
            mean=torch.cat((mean[:,:1],first_knee[:,None],mean[:,2:]),dim=1)
        gate=self.legacy_gate(history)[:,None]
        correction=self.residual_bound*self.balance_head(history).tanh()*gate
        limit=.998 if self.residual_bound==.22 else .999999
        limited=mean.tanh().clamp(-limit,limit)
        revised=(limited+correction).clamp(-limit,limit)
        mean=mean+(revised.atanh()-limited.atanh())
        if self.hip_envelope is not None:
            mean=self.guarded_hips(mean,history,gate)
        return mean,velocity


class ObservationBalancePolicy(BalanceResidualPolicy):
    """Keep the learned takeoff, then use board history to apply a limited correction."""

    def __init__(self, start_ms, startup_knee, residual_bound, ramp_ms, hip_envelope,
                 *, earliest_ms, observation_gain=1.):
        super().__init__(start_ms, startup_knee, residual_bound, ramp_ms, hip_envelope)
        self.earliest_ms = earliest_ms
        self.observation_gain = observation_gain
        self.support_estimator = None
        self.support_cutoff = None
        self.standing_estimator = None
        self.standing_cutoff = None
        self.standing_start_ms = 1100
        self.pitch_rate_feedback = None
        self.early_transfer = None
        self.correction_region = None
        self.standing_hold = None
        self.recatch_smooth_limit = None
        self.recatch_approach = None
        self.recatch_command_room = False
        self.balance_head.requires_grad_(False)
        self.load_gate = torch.nn.Sequential(torch.nn.Linear(160,32),torch.nn.ELU(),
                                            torch.nn.Linear(32,1))
        self.load_correction = torch.nn.Sequential(torch.nn.Linear(160,64),torch.nn.ELU(),
                                                  torch.nn.Linear(64,6))
        torch.nn.init.constant_(self.load_gate[-1].bias,-2.)
        torch.nn.init.zeros_(self.load_correction[-1].weight)
        torch.nn.init.zeros_(self.load_correction[-1].bias)

    def set_early_transfer(self, start_ms, *, action_room=False):
        if not 0 <= start_ms <= 890:
            raise ValueError("Early authority needs two 30 ms ramps before 950 ms")
        self.early_start_ms = start_ms
        self.early_action_room = action_room
        self.early_transfer = torch.nn.Sequential(torch.nn.Linear(160, 32), torch.nn.ELU(),
                                                   torch.nn.Linear(32, 6)).to(self.load_gate[-1].weight.device)
        torch.nn.init.zeros_(self.early_transfer[-1].weight)
        torch.nn.init.zeros_(self.early_transfer[-1].bias)

    def early_gate(self, history):
        return early_transfer_window(3000. * history[:, -1], self.early_start_ms)

    def set_correction_region(self, centers, scale, radius):
        if self.early_transfer is None:
            raise ValueError("A correction region needs the early action branch")
        self.correction_region = BoardCorrectionRegion(centers, scale, radius).to(self.load_gate[-1].weight.device)

    def set_standing_hold(self):
        if self.standing_estimator is None:
            raise ValueError("Standing continuation requires the board-based standing estimate")
        self.standing_hold = torch.nn.Sequential(torch.nn.Linear(160, 32), torch.nn.ELU(),
                                                 torch.nn.Linear(32, 6)).to(self.load_gate[-1].weight.device)
        torch.nn.init.zeros_(self.standing_hold[-1].weight)
        torch.nn.init.zeros_(self.standing_hold[-1].bias)

    def set_recatch_smooth_limit(self, shoulder, ceiling):
        if not 0. < shoulder < ceiling < 1.:
            raise ValueError("Re-catch smoothing requires 0 < onset < limit < 1")
        self.recatch_smooth_limit = (shoulder, ceiling)

    def set_recatch_approach(self, floor, start_ms, end_ms, *, command_room=False):
        if not 0. < floor <= 1. or not 0. <= start_ms <= end_ms - 60. or end_ms > 3000.:
            raise ValueError("Re-catch approach needs a bounded allowance and two 30 ms ramps within the observable clock")
        self.recatch_approach_window = (floor, start_ms, end_ms)
        self.recatch_command_room = command_room
        self.recatch_approach = torch.nn.Sequential(torch.nn.Linear(160, 64), torch.nn.ELU(),
                                                   torch.nn.Linear(64, 6)).to(self.load_gate[-1].weight.device)
        torch.nn.init.zeros_(self.recatch_approach[-1].weight)
        torch.nn.init.zeros_(self.recatch_approach[-1].bias)

    def recatch_approach_allowance(self, history):
        floor, start, end = self.recatch_approach_window
        return floor * early_transfer_window(3000. * history[:, -1], start, end)

    def recatch_approach_exploration_gate(self, history):
        return torch.maximum(self.gate(history), self.recatch_approach_allowance(history))

    def hold_gate(self, history):
        age = 3000. * history[:, -1]
        ramp = ((age - 950.) / 100.).clamp(0., 1.)
        return self.gate(history) * ramp

    def set_support_estimator(self, cutoff, state=None):
        if not 0. < cutoff < 1.:
            raise ValueError('The board support estimate requires a validated cutoff')
        self.support_cutoff = cutoff
        self.support_estimator = BoardSupportEstimator().to(self.load_gate[-1].weight.device)
        if state is not None:
            self.support_estimator.load_state_dict(state)
        self.support_estimator.eval().requires_grad_(False)

    def set_standing_estimator(self, cutoff, start_ms=1100, state=None):
        if not 0 < cutoff < 1:
            raise ValueError('The standing support estimate requires a validated cutoff')
        self.standing_cutoff = cutoff
        self.standing_start_ms = start_ms
        self.standing_estimator = StandingSupportEstimator().to(self.load_gate[-1].weight.device)
        if state is not None:
            self.standing_estimator.load_state_dict(state)
        self.standing_estimator.eval().requires_grad_(False)

    def gate(self, history):
        age = 3000.*history[:,-1]
        time = ((age-self.earliest_ms)/30.).clamp(0.,1.)
        gate = time*self.load_gate(history).squeeze(1).sigmoid()
        if self.support_estimator is not None:
            cutoff = self.support_cutoff
            probability = self.support_estimator(history)[:,0].sigmoid()
            support = ((probability-cutoff)/min(.05,1.-cutoff)).clamp(0.,1.)
            if self.standing_estimator is not None:
                late = self.standing_estimator(history).sigmoid()
                cutoff = self.standing_cutoff
                stand = ((late-cutoff)/min(.08,1.-cutoff)).clamp(0.,1.)
                stand *= ((age-self.standing_start_ms)/150.).clamp(0.,1.)
                support = torch.maximum(support,stand)
            gate = gate*support
        return gate

    def set_pitch_rate_feedback(self, gain, limit, early):
        if self.standing_estimator is None or not (0. < abs(gain) <= .60 and 0. < limit <= .25):
            raise ValueError('Pitch-rate feedback needs a standing estimate and bounded gains')
        self.pitch_rate_feedback = (gain, limit, early)

    def pitch_rate_adjustment(self, history):
        gain, limit, early = self.pitch_rate_feedback
        age = history[:, -1] * 3000.
        standing = self.standing_estimator(history).sigmoid()
        active = ((standing - self.standing_cutoff) / min(.08, 1. - self.standing_cutoff)).clamp(0., 1.)
        active *= ((age - self.standing_start_ms) / 100.).clamp(0., 1.)
        if early:
            predicted = self.support_estimator(history)
            load = ((predicted[:, 0].sigmoid() - self.support_cutoff) /
                    min(.05, 1. - self.support_cutoff)).clamp(0., 1.)
            height = ((predicted[:, 1] - .65) / .20).clamp(0., 1.)
            active = torch.maximum(active, load * height * ((age - 750.) / 80.).clamp(0., 1.))
        # Use the latest scaled board gyro and add the same correction to both wheel targets.
        adjustment = active * (gain * 4. * history[:, -31]).clamp(-limit, limit)
        return adjustment[:, None] * history.new_tensor([0., 0., 1., 0., 0., 1.])

    def actor(self, history, state=None):
        mean,velocity = super().actor(history,state)
        action = mean.tanh().clamp(-.999999,.999999)
        gate = self.gate(history)[:, None]
        offset = self.observation_gain * self.load_correction(history).tanh() * gate
        if self.recatch_approach is not None and not self.recatch_command_room:
            requested = self.recatch_approach_allowance(history)
            extra = (requested[:, None] - self.observation_gain * gate).clamp_min(0.)
            offset = offset + extra * self.recatch_approach(history).tanh()
        if self.pitch_rate_feedback is not None:
            offset = offset + self.pitch_rate_adjustment(history)
        corrected = (action+offset).clamp(-.999999,.999999)
        corrected_logit = corrected.atanh()
        mean = mean+(corrected_logit-action.atanh())
        if self.early_transfer is not None:
            unmodified = mean
            envelope = action.new_tensor([.15, .15, .20, .15, .15, .20])
            early = self.early_gate(history)[:, None]
            old_limit = self.observation_gain * self.gate(history)[:, None]
            raw = self.early_transfer(history)
            if self.early_action_room:
                original = mean.tanh()
                limit = old_limit + early * envelope
                lower_cmd = original + early * (action - limit - original).clamp_max(0.)
                upper_cmd = original + early * (action + limit - original).clamp_min(0.)
                lower = (lower_cmd.clamp(-.9999999, .9999999).atanh() - mean).clamp_max(0.)
                upper = (upper_cmd.clamp(-.9999999, .9999999).atanh() - mean).clamp_min(0.)
                # Train the mean's logit directly but enforce the same command
                # bounds as the paired intervention at full early authority.
                shift = early * raw
            else:
                positive_room = early * ((old_limit - offset).clamp_min(0.) + envelope)
                negative_room = early * ((old_limit + offset).clamp_min(0.) + envelope)
                upper = (corrected + positive_room).clamp_max(.999999).atanh() - corrected_logit
                lower = (corrected - negative_room).clamp_min(-.999999).atanh() - corrected_logit
                shift = .75 * early * raw.tanh()
            mean = mean + shift.clamp(lower, upper)
            if self.correction_region is not None:
                base = unmodified.tanh().clamp(-.9999999, .9999999)
                target = base.lerp(mean.tanh(), self.correction_region(history)).clamp(-.9999999, .9999999)
                mean = unmodified + (target.atanh() - base.atanh())
        if self.standing_hold is not None:
            action = mean.tanh().clamp(-.9999999, .9999999)
            room = action.new_tensor([.14, .14, .18, .14, .14, .18])
            adjustment = room * self.hold_gate(history)[:, None] * self.standing_hold(history).tanh()
            target = (action + adjustment).clamp(-.9999999, .9999999)
            mean = mean + (target.atanh() - action.atanh())
        if self.recatch_approach is not None and self.recatch_command_room:
            action = mean.tanh().clamp(-.9999999, .9999999)
            fraction = self.recatch_approach_allowance(history)[:, None] * self.recatch_approach(history).tanh()
            room = torch.where(fraction >= 0., 1. - action, 1. + action)
            target = (action + fraction * room).clamp(-.9999999, .9999999)
            mean = mean + (target.atanh() - action.atanh())
        if self.recatch_smooth_limit is not None:
            shoulder, ceiling = self.recatch_smooth_limit
            command = mean.tanh()
            distance = (command.abs() - shoulder).clamp_min(0.)
            width = ceiling - shoulder
            bounded = command.sign() * (command.abs().clamp_max(shoulder) + width * (distance / width).tanh())
            ramp = ((3000. * history[:, -1] - self.earliest_ms) / 30.).clamp(0.,1.)[:, None]
            mapped = command.lerp(bounded, ramp).clamp(-.9999999,.9999999).atanh()
            mean = torch.where((distance > 0.) & (ramp > 0.), mapped, mean)
        return mean,velocity


def load_grounded_policy(config, start_ms=None, *, initialize_observation_balance=None):
    saved_start=config.get('balance_residual_start_ms')
    if saved_start is not None and start_ms is not None and saved_start!=start_ms:
        raise ValueError('Resuming a balance residual requires the saved switch time')
    if saved_start is None and start_ms is None:
        actor=new_policy()
    else:
        settings=(saved_start if saved_start is not None else start_ms,
                  config.get('balance_startup_knee'),config.get('balance_residual_bound',.22),
                  config.get('balance_residual_ramp_ms',90.),config.get('balance_hip_envelope'))
        earliest=config.get('observation_balance_ms',initialize_observation_balance)
        actor=(BalanceResidualPolicy(*settings) if earliest is None else
               ObservationBalancePolicy(*settings,earliest_ms=earliest,
                                        observation_gain=config.get('observation_balance_gain',1.))).cuda()
        if config.get('board_support_cutoff') is not None:
            if not isinstance(actor,ObservationBalancePolicy):
                raise ValueError('Board support requires an observation-conditioned policy')
            actor.set_support_estimator(config['board_support_cutoff'])
        if config.get('standing_support_cutoff') is not None:
            if not isinstance(actor,ObservationBalancePolicy) or actor.support_estimator is None:
                raise ValueError('Late standing support requires an existing observation support gate')
            actor.set_standing_estimator(config['standing_support_cutoff'],
                                         config.get('standing_support_start_ms',1100))
        if config.get('board_pitch_rate_feedback') is not None:
            if not isinstance(actor, ObservationBalancePolicy):
                raise ValueError('Pitch-rate feedback needs the board observation policy')
            actor.set_pitch_rate_feedback(**config['board_pitch_rate_feedback'])
        if config.get('early_transfer_start_ms') is not None:
            if not isinstance(actor, ObservationBalancePolicy):
                raise ValueError("Early transfer requires the board observation policy")
            actor.set_early_transfer(config['early_transfer_start_ms'],
                                     action_room=config.get('early_transfer_action_room', False))
        if config.get('early_correction_region') is not None:
            if not isinstance(actor, ObservationBalancePolicy):
                raise ValueError('A correction region requires the board observation policy')
            actor.set_correction_region(**config['early_correction_region'])
        if config.get('standing_hold_enabled'):
            if not isinstance(actor, ObservationBalancePolicy):
                raise ValueError('Standing continuation requires the board observation policy')
            actor.set_standing_hold()
        if config.get('recatch_smooth_limit') is not None:
            if not isinstance(actor, ObservationBalancePolicy):
                raise ValueError('Re-catch smoothing requires the board-observation policy')
            actor.set_recatch_smooth_limit(*config['recatch_smooth_limit'])
        if config.get('recatch_approach_window') is not None:
            if not isinstance(actor,ObservationBalancePolicy):
                raise ValueError('Re-catch approach requires the board-observation policy')
            actor.set_recatch_approach(*config['recatch_approach_window'],
                                       command_room=config.get('recatch_command_room', False))
    if start_ms is not None and saved_start is None:
        result=actor.load_state_dict(config['model'],strict=False)
        if any(not name.startswith('balance_head.') for name in result.missing_keys) or result.unexpected_keys:
            raise ValueError('The source policy does not match the balance residual architecture')
    elif initialize_observation_balance is not None:
        result=actor.load_state_dict(config['model'],strict=False)
        expected={name for name in actor.state_dict() if name.startswith(('load_gate.','load_correction.'))}
        if set(result.missing_keys)!=expected or result.unexpected_keys:
            raise ValueError('The source checkpoint must contain the frozen seated policy')
    else:
        actor.load_state_dict(config['model'])
    return actor


def task_terms(load, gap, belly, other, height, tilt, rate, vz, hold):
    near = ((.008-gap.amax(1))/.006).clamp(0.,1.)
    support = torch.minimum(load.amin(1)/.12, load.sum(1)/.55).clamp(0.,1.)*near
    support *= ~(belly | other)
    height_fraction = ((height-.003)/.112).clamp(0.,1.)
    maturity = .55+.45*(hold/10.).clamp(0.,1.)
    # Allow the initial roll-up. Tighten the pose target as the axle takes the body weight.
    high = ((height-.025)/.060).clamp(0.,1.)
    roll, pitch = tilt.unbind(1)
    posture = torch.exp(-(roll/.20).square()-(pitch/(.39-.17*high)).square())
    quiet = torch.exp(-rate.square().sum(1)/(2.3-1.1*high).square())
    downward = torch.exp(-((-vz-.08).clamp_min(0.)/.42).square())
    lift = .033*WEIGHTS[1]*support*height_fraction*maturity*downward
    balance = .033*WEIGHTS[2]*support*((height-.012)/.068).clamp(0.,1.)
    balance *= posture*quiet*torch.exp(-(vz/.55).square())*maturity
    brake = BRAKE_CAP*support*((height-.045)/.035).clamp(0.,1.)*((vz-.42)/.55).clamp(0.,1.).square()
    return lift, balance, brake, support*height_fraction


def guide_similarity(frame, expected_frame):
    gravity_error=(frame[...,3:6]-expected_frame[...,3:6]).square().mean(-1)
    leg_error=(frame[...,9:13]-expected_frame[...,9:13]).square().mean(-1)
    rate_error=(frame[...,:3]-expected_frame[...,:3]).square().mean(-1)
    return torch.exp(-gravity_error/.12**2-leg_error/.14**2-rate_error/.3**2)


def confirmed_action_reward(frame, expected_frame, action, expected_action):
    same_state=guide_similarity(frame,expected_frame)
    action_error=(action-expected_action).square().mean(1)
    return GUIDE_PER_STEP*same_state*torch.exp(-action_error/.045)


def low_hold_reward(load, gap, belly, other, height, pitch_rate, vz):
    clearance = ((height - .008) / .022).clamp(0., 1.)
    clearance *= ((.070 - height) / .025).clamp(0., 1.)
    load_share = torch.minimum(load.amin(1) / .12, load.sum(1) / .55).clamp(0., 1.)
    ground = ((.008 - gap.amax(1)) / .006).clamp(0., 1.)
    descending = ((-vz - .04).clamp_min(0.) / .20).square()
    rotation = (pitch_rate / 1.6).square()
    return LOW_HOLD_PER_STEP * clearance * load_share * ground * torch.exp(-descending - rotation) * ~(belly | other)


def pitch_arrival_reward(load, gap, belly, other, height, tilt, pitch_rate, vz):
    near=((.008-gap.amax(1))/.006).clamp(0.,1.)
    supported=torch.minimum(load.amin(1)/.12,load.sum(1)/.55).clamp(0.,1.)*near
    clearance=((height-.025)/.030).clamp(0.,1.)
    roll,pitch=tilt.unbind(1)
    projected=pitch+.10*pitch_rate
    quiet=torch.exp(-(projected/.19).square()-(pitch/.34).square()-(roll/.18).square()
                    -(((-vz-.08).clamp_min(0.))/.24).square())
    return PITCH_ARRIVAL_PER_STEP*supported*clearance*quiet*~(belly|other)


def audit(path):
    names = ('static', 'early_grounded', 'controlled_rise', 'fast_supported', 'airborne', 'standing')
    load = torch.tensor([[.25,.27],[.13,.45],[.45,.48],[.55,.61],[0.,0.],[.46,.49]])
    gap = torch.zeros_like(load)
    gap[4] = .060
    height = torch.tensor([.001,.025,.090,.090,.140,.140])
    zero = torch.zeros_like(height)
    angle = torch.stack((zero,torch.tensor([0.,.24,.06,.06,.06,.02])),dim=1)
    rate = torch.stack((zero,torch.tensor([0.,.80,.40,1.10,.80,.04])),dim=1)
    belly = torch.tensor([True,False,False,False,False,False])
    velocity = torch.tensor([0.,.26,.28,.92,.55,.01])
    lift,balance,brake,_ = task_terms(load,gap,belly,torch.zeros_like(belly),height,angle,rate,
                                      velocity,torch.tensor([0.,4.,12.,12.,0.,50.]))
    score = lift+balance-brake
    assert score[5] > score[2] > score[3] > 0. and score[2] > score[1] > 0.
    assert score[0] == score[4] == 0. and balance[1] > 0. and brake[2] == 0.
    rows=json.loads(path.read_text(encoding='utf-8'))['rows']
    def column(key):
        return torch.tensor([r[key] for r in rows])
    time_ms, h, pitch, vz = (column(key) for key in ('time_ms','height','pitch','root_vz'))
    both = torch.stack((column('right_load'),column('left_load')),1)
    separation = torch.stack((column('right_gap'),column('left_gap')),1)
    zeros = torch.zeros_like(h)
    pitch_rate = torch.gradient(pitch, spacing=.01)[0]
    lift,balance,brake,_ = task_terms(both,separation,h<=.003,zeros.bool(),h,
        torch.stack((zeros,pitch),1),torch.stack((zeros,pitch_rate),1),vz,torch.full_like(h,10.))
    on_ground=(time_ms>=800)&(time_ms<=930)
    in_air=(time_ms>=960)&(time_ms<=1050)
    assert lift[on_ground].sum()>0. and brake[on_ground].sum()>0.
    assert not (lift[in_air].any() or balance[in_air].any())
    frame=torch.zeros(3,32)
    actions=torch.zeros(3,6)
    goal_frames=frame.clone()
    goal_frames[2,9:13]=.30
    goals=actions.clone()
    goals[1]=.5
    action_examples=confirmed_action_reward(frame,goal_frames,actions,goals)
    assert action_examples[0]>action_examples[2]>0 and action_examples[0]>action_examples[1]>0
    hold_load = torch.tensor([[.40, .39], [.40, .39], [.40, 0.], [.40, .39]])
    hold_gap = torch.zeros_like(hold_load)
    hold_gap[2, 1] = .012
    hold_release = torch.tensor([False, False, False, True])
    low_hold = low_hold_reward(hold_load, hold_gap, hold_release, torch.zeros_like(hold_release),
                               torch.full((4,), .025), torch.tensor([.45, 2.78, .45, .45]),
                               torch.tensor([.02, -.45, .02, .02]))
    assert 0. < low_hold[1] < low_hold[0] and low_hold[2:].count_nonzero() == 0
    neutral=torch.zeros((4,2))
    arrival=pitch_arrival_reward(hold_load,hold_gap,hold_release,torch.zeros_like(hold_release),
                                torch.full((4,),.080),neutral,torch.tensor([.25,-3.6,.25,.25]),
                                torch.tensor([.05,.05,.05,.05]))
    assert arrival[0]>10.*arrival[1] and arrival[2:].count_nonzero()==0
    return dict(weights=WEIGHTS, air_event=AIR_EVENT, air_step=AIR_STEP, air_cap=AIR_CAP,
                prelaunch_brake_cap=BRAKE_CAP, terminal=TERMINAL,
                guide_examples=dict(matching=float(action_examples[0]),wrong_action=float(action_examples[1]),
                                    wrong_pose=float(action_examples[2])),
                low_hold_examples=dict(zip(('supported_steady', 'supported_falling', 'one_wheel_off', 'belly_touch'),
                                           low_hold.tolist(), strict=True)),
                pitch_arrival_examples=dict(zip(('gentle_crossing','fast_crossing','one_wheel_off','belly_touch'),
                                               arrival.tolist(),strict=True)),
                examples={name:float(value) for name,value in zip(names,score,strict=True)},
                warp_replay=dict(grounded_800_930_lift=float(lift[on_ground].sum()),
                                 grounded_800_930_brake=float(brake[on_ground].sum()),
                                 airborne_960_1050_lift=float(lift[in_air].sum())),
                replay_scope='Uses saved wheel forces, gaps, pitch and vertical speed. Roll and belly force are unavailable in this replay audit.')


class GroundedRise(FoldEnv):
    def __init__(self, factory, count, seed, reference, preload=None, guides=None, guide_floor=False,
                 reward_low_hold=False, balance_preload=None, reward_pitch_arrival=False,
                 match_rollout=False, reward_dual_wheel=False, dual_wheel_soft_entry=False,
                 dual_wheel_alignment=None, dual_wheel_settling=None,
                 balance_reset_fraction=BALANCE_RESET_FRACTION,
                 transition_reset_fraction=TRANSITION_RESET_FRACTION):
        self.initial_belly = None
        self.preload = preload
        self.balance_preload = balance_preload
        self.balance_reset_fraction = balance_reset_fraction
        self.transition_reset_fraction = transition_reset_fraction
        self.guides = guides
        self.guide_floor = guide_floor
        self.reward_low_hold = reward_low_hold
        self.reward_pitch_arrival = reward_pitch_arrival
        self.reward_dual_wheel = reward_dual_wheel
        self.dual_wheel_soft_entry = dual_wheel_soft_entry
        self.dual_wheel_alignment = dual_wheel_alignment
        self.dual_wheel_settling = dual_wheel_settling
        self.match_rollout = match_rollout
        super().__init__(factory,count,seed,reference)
        z = self.e.drive.new_zeros(self.n)
        self.initial_belly = z.clone()
        self.initial_weak = z.clone()
        self.filtered_belly = z.clone()
        self.filtered_weak = z.clone()
        self.transfer_peak = z.clone()
        self.lift_peak = z.clone()
        self.air_spent = z.clone()
        self.initialized = z.bool()
        self.was_air = z.bool()
        self.started_rise = z.bool()
        self.rose_above_floor = z.bool()
        self.grounded_ticks = self.elapsed.new_zeros((self.n,3))
        self.grounded_longest = self.grounded_ticks.clone()
        self.grounded_supported_peak = z.clone()
        self.air_ticks = self.elapsed.new_zeros(self.n)
        self.air_longest = self.air_ticks.clone()
        self.one_off_ticks = self.air_ticks.clone()
        self.one_off_longest = self.air_ticks.clone()
        self.precarry_air_ticks = self.air_ticks.clone()
        self.episode_target = self.elapsed.new_full((self.n,),1200)
        extra = int(dual_wheel_alignment is not None or dual_wheel_settling is not None)
        extra += int(dual_wheel_settling is not None)
        self.totals = z.new_zeros(15+extra if reward_dual_wheel else 12)
        self.preload_resets = self.elapsed.new_zeros(())
        self.floor_resets = self.elapsed.new_zeros(())
        self.balance_resets = self.elapsed.new_zeros(())
        self.from_preload = z.bool()
        self.from_balance = z.bool()
        self.preload_index = torch.zeros_like(self.elapsed)
        self.source_reward = z.new_zeros((3,3))
        self.reset(self.ids)

    def reset(self, ids):
        super().reset(ids)
        if self.initial_belly is None:
            return
        for value in (self.transfer_peak,self.lift_peak,self.air_spent,self.initialized,self.was_air,
                      self.started_rise,self.rose_above_floor,self.grounded_ticks,self.grounded_longest,
                      self.grounded_supported_peak,
                      self.air_ticks,self.air_longest,self.one_off_ticks,self.one_off_longest,self.precarry_air_ticks):
            value[ids] = 0
        pick = torch.randint(220,321,(len(ids),),generator=self.rng,device=self.device)
        self.episode_target[ids] = torch.where(ids%4==0,1200,pick)
        self.from_preload[ids]=False
        self.from_balance[ids]=False
        if self.match_rollout:
            # Snapshot resets replace this nominal start and its observation history.
            offset=(2.*torch.rand((len(ids),6),device=self.device,generator=self.rng)-1.)*math.radians(.15)
            apply_seated_offsets(self,ids,offset)
            self.forward()
            self.past_belly[ids]=self.e._contact_values()[1][ids]
        if self.preload is None and self.balance_preload is None:
            self.floor_resets += len(ids)
            return
        draw=torch.rand(len(ids),device=self.device,generator=self.rng)
        transition=0
        if self.preload is not None:
            bank,ticks=self.preload
            transition=self.transition_reset_fraction
            dest=ids[draw<transition]
            self.from_preload[dest]=True
            self.preload_resets+=len(dest)
            if len(dest):
                pick=torch.randint(len(ticks),(len(dest),),device=self.device,generator=self.rng)
                self.preload_index[dest]=pick
                self.restore(dest,bank,pick)
                self.elapsed[dest]=ticks[pick]
                if "recatch_seat" in bank:
                    self.seat[dest]=bank["recatch_seat"][pick]
        if self.balance_preload is not None:
            bank,ticks,pool=self.balance_preload
            dest=ids[(draw>=transition)&(draw<transition+self.balance_reset_fraction)]
            self.from_balance[dest]=True
            self.balance_resets+=len(dest)
            if len(dest):
                pick=pool[torch.randint(len(pool),(len(dest),),device=self.device,generator=self.rng)]
                self.restore(dest,bank,pick)
                self.elapsed[dest]=ticks[pick]
                self.episode_target[dest]=ticks[pick]+400
                if "balance_seat" in bank:
                    seat=bank["balance_seat"][pick]
                    self.seat[dest]=torch.where(seat>=0,seat,self.seat[dest])
                    self.started_rise[dest]=True
                    self.rose_above_floor[dest]=True
        restored=ids[self.from_preload[ids]|self.from_balance[ids]]
        if len(restored):
            self.past_belly[restored]=self.e._contact_values()[1][restored]
        self.floor_resets+=len(ids)-len(restored)

    def step(self, action, horizon):
        e = self.e
        if self.dual_wheel_alignment is not None or self.dual_wheel_settling is not None:
            old_skew = wheel_centers_in_frame(self)[...,0].diff(dim=1).squeeze(1)
        old_height = e._clearance() if self.dual_wheel_settling in dual_wheel_reward.USES_PREVIOUS_CLEARANCE else None
        active = (e.phase>0)&~self.done
        fresh = active&~self.initialized
        old_load = e._contact_values()[0]
        belly0 = self.belly_share()
        self.initial_belly[fresh] = belly0[fresh]
        self.initial_weak[fresh] = old_load.amin(1)[fresh]
        self.filtered_belly[fresh] = belly0[fresh]
        self.filtered_weak[fresh] = old_load.amin(1)[fresh]
        self.initialized |= active
        guide_credit=torch.zeros_like(belly0)
        if self.guides is not None:
            _,starts=self.preload
            frames,commands,seats=self.guides
            offset=self.elapsed-starts[self.preload_index]
            tick=offset.clamp(0,frames.shape[1]-1)
            enabled=self.from_preload&active&(offset>=0)&(offset<frames.shape[1])
            guide_credit=confirmed_action_reward(self.history[:,-1],frames[self.preload_index,tick],
                                                 action,commands[self.preload_index,tick])*enabled
            if self.guide_floor:
                offset=self.elapsed[:,None]-starts
                t=offset.clamp(0,frames.shape[1]-1)
                candidates=torch.arange(len(starts),device=self.device)[None,:]
                eligible=(~(self.from_preload|self.from_balance)&active)[:,None]&(self.seat[:,None]==seats)
                eligible&=(offset>=0)&(offset<frames.shape[1])
                similarity=guide_similarity(self.history[:,-1,None,:],frames[candidates,t])
                fit,match_id=torch.where(eligible,similarity,0.).max(1)
                command=commands[match_id,t[self.ids,match_id]]
                close=(fit>.55)*fit
                guide_credit+=FLOOR_GUIDE_PER_STEP*close*torch.exp(-(action-command).square().mean(1)/.045)
        _,ended,timeout = super().step(action,horizon)
        load,belly,other = e._contact_values()
        gap, height = self.wheel_ground_gap(), e._clearance()
        live = active&~ended
        self.filtered_belly.lerp_(self.belly_share(),.30)
        self.filtered_weak.lerp_(load.amin(1),.30)
        release = ((self.initial_belly-self.filtered_belly)/.35).clamp(0.,1.)
        weak_gain = ((self.filtered_weak-self.initial_weak)/.14).clamp(0.,1.)
        transferable = live&~other&(gap.amax(1)<.008)&(self.elapsed>=18)
        transfer = torch.where(transferable,torch.minimum(release,weak_gain),0.)
        transfer_top = torch.maximum(self.transfer_peak,transfer)
        shift = .16*WEIGHTS[0]*(transfer_top-self.transfer_peak)
        self.transfer_peak.copy_(transfer_top)

        wheel_hold = (load.amin(1)>=.12)&(load.sum(1)>=.55)&~belly&~other&live
        wheel_hold &= gap.amax(1)<=.008
        self.grounded_supported_peak.copy_(torch.maximum(
            self.grounded_supported_peak, torch.where(wheel_hold,height,0.)))
        low = wheel_hold&(height>=.015)
        high = wheel_hold&(height>=.080)
        stood = wheel_hold&(self.duration[:,2]>0)
        self.grounded_ticks.copy_(torch.where(torch.stack((low,high,stood),1),self.grounded_ticks+1,0))
        self.grounded_longest.copy_(torch.maximum(self.grounded_longest,self.grounded_ticks))
        self.started_rise |= low
        self.rose_above_floor |= live&(height>=.015)&~belly
        flying = self.rose_above_floor&live&(gap.amin(1)>.008)&(load.sum(1)<.12)
        one_off = self.rose_above_floor&live&~flying&((gap>.008)&(load<.06)).any(1)
        self.one_off_ticks.copy_(torch.where(one_off,self.one_off_ticks+1,0))
        self.one_off_longest.copy_(torch.maximum(self.one_off_longest,self.one_off_ticks))
        self.precarry_air_ticks += flying&~self.started_rise
        self.air_ticks.copy_(torch.where(flying,self.air_ticks+1,0))
        self.air_longest.copy_(torch.maximum(self.air_longest,self.air_ticks))
        airborne = flying
        air_event, air_step, air_cap = AIR_EVENT, AIR_STEP, AIR_CAP
        if self.reward_dual_wheel:
            airborne = flying | one_off
            air_event, air_step, air_cap = dual_wheel_reward.AIR_EVENT, dual_wheel_reward.AIR_STEP, dual_wheel_reward.AIR_CAP
        takeoff = airborne&~self.was_air
        self.was_air.copy_(airborne)
        air = (air_event*takeoff + air_step*airborne).minimum((air_cap-self.air_spent).clamp_min(0.))
        self.air_spent += air

        tilt = self.angles(e.qpos[:,3:7])[:,:2]
        lift, balance, brake, level = task_terms(load,gap,belly,other,height,tilt,e.qvel[:,3:5],
                                                e.qvel[:,2],self.grounded_ticks[:,0])
        if self.dual_wheel_settling is not None:
            level = level.clamp_max((.080-.003)/.112)
        level_top=torch.maximum(self.lift_peak,torch.where(live,level,0.))
        level_gain = level_top-self.lift_peak
        if self.reward_dual_wheel:
            transfer_gain = shift * (dual_wheel_reward.WEIGHTS[0] / WEIGHTS[0])
            shift = (transfer_gain + .018*level_gain).clamp_max(
                dual_wheel_reward.STEP_BUDGET * dual_wheel_reward.WEIGHTS[0])
            skew = wheel_centers_in_frame(self)[...,0].diff(dim=1).squeeze(1)
            if self.dual_wheel_settling is not None:
                carry,balance,lift,sync,imbalance,aligned,lost = dual_wheel_reward.settling_terms(
                    load,old_load,gap,belly,other,height,tilt,e.qvel[:,3:5],skew,old_skew,
                    self.grounded_ticks[:,1],self.started_rise,self.dual_wheel_settling,old_height=old_height)
            elif self.dual_wheel_alignment is None:
                carry,balance,lift,sync,imbalance = dual_wheel_reward.wheel_terms(
                    load,gap,belly,other,height,tilt,e.qvel[:,3:5],skew,soft_entry=self.dual_wheel_soft_entry)
            else:
                carry,balance,lift,sync,imbalance,aligned = dual_wheel_reward.aligned_terms(
                    load,gap,belly,other,height,tilt,e.qvel[:,3:5],skew,old_skew,
                    self.grounded_ticks[:,1],self.dual_wheel_alignment)
        else:
            lift += .12*WEIGHTS[1]*level_gain
        self.lift_peak.copy_(level_top)
        guide_credit *= live&~flying&~other
        hold_reward = torch.zeros_like(height)
        if self.reward_low_hold:
            hold_reward = low_hold_reward(load, gap, belly, other, height, e.qvel[:,4], e.qvel[:,2]) * live
        pitch_reward=torch.zeros_like(height)
        if self.reward_pitch_arrival:
            pitch_reward=pitch_arrival_reward(load,gap,belly,other,height,tilt,e.qvel[:,4],e.qvel[:,2])*live
        reward = shift+lift+balance-air-brake+guide_credit+hold_reward+pitch_reward
        terminal = TERMINAL
        extra_totals = ()
        if self.reward_dual_wheel:
            reward += carry-sync-imbalance
            terminal = dual_wheel_reward.TERMINAL
            extra_totals = tuple((value*live).sum() for value in (carry,sync,imbalance))
        if self.dual_wheel_alignment is not None or self.dual_wheel_settling is not None:
            reward += aligned
            extra_totals += ((aligned*live).sum(),)
        if self.dual_wheel_settling is not None:
            reward -= lost
            extra_totals += ((lost*live).sum(),)
        self.totals += torch.stack((shift.sum(),torch.where(live,lift,0.).sum(),
                                   torch.where(live,balance,0.).sum(),takeoff.sum(),
                                   ((reward>0)&live).sum(),active.sum(),ended.sum(),air.sum(),
                                   torch.where(live,brake,0.).sum(),guide_credit.sum(),hold_reward.sum(),
                                   pitch_reward.sum(),*extra_totals))
        if self.preload is not None or self.balance_preload is not None:
            parts=torch.stack((shift,lift,balance),1)
            floor=~(self.from_preload|self.from_balance)
            for i,origin in enumerate((floor,self.from_preload,self.from_balance)):
                self.source_reward[i]+=torch.where((live&origin)[:,None],parts,0.).sum(0)
        return torch.where(active,torch.where(ended,-terminal,reward),0.),ended,timeout

    def belly_share(self):
        e=self.e
        return (e.contacts.data.net_forces_w[:,e.belly_contact,2]/e.weight).clamp(0.,1.)


def grounded_review_row(env, seed, iteration, ids=slice(None)):
    low,high,stand=(env.grounded_longest[ids].T-1).clamp_min(0)*10
    airborne=env.air_longest[ids]>=3
    grounded=(env.air_longest[ids]==0)&(env.one_off_longest[ids]==0)
    rise=env.rose_above_floor[ids]
    peak=env.peak[ids]
    return dict(seed=seed,n=len(rise),update=iteration,fold=int(env.folded[ids].sum()),
                low100=int((low>=100).sum()),low200=int((low>=200).sum()),peak_mm=float(peak.max()*1000),
                grounded100_clean=int(((low>=100)&~airborne).sum()),
                grounded80_high_clean=int(((high>=80)&~airborne).sum()),
                grounded_peak_mm=float(torch.where(~airborne,peak,0.).max()*1000),
                max_low_ms=int(low.max()),high1000=int((high>=1000).sum()),
                stand3=int(((stand>=3000)&~airborne).sum()),stand10=int(((stand>=10000)&~airborne).sum()),
                airborne=int(airborne.sum()),attempted=int(env.started_rise[ids].sum()),
                stops=int((env.reason[ids]!=0).sum()),reached_15mm=int(rise.sum()),rise_by_case=rise.tolist(),
                loaded_high_ms_by_case=high.tolist(),
                pre_support_airborne=int((env.precarry_air_ticks[ids]>=3).sum()),
                one_wheel_off_30ms=int((env.one_off_longest[ids]>=3).sum()),
                grounded100_without_any_liftoff=int(((low>=100)&grounded).sum()),
                grounded200_without_any_liftoff=int(((low>=200)&grounded).sum()),
                grounded80_high_without_any_liftoff=int(((high>=80)&grounded).sum()),
                peak_without_any_liftoff_mm=float(torch.where(
                    grounded,env.grounded_supported_peak[ids],0.).max()*1000),
                max_high_without_any_liftoff_ms=int(torch.where(grounded,high,0).max()),
                max_stand_without_any_liftoff_ms=int(torch.where(grounded,stand,0).max()),
                stand3_without_any_liftoff=int(((stand>=3000)&grounded).sum()),
                stand10_without_any_liftoff=int(((stand>=10000)&grounded).sum()))


@torch.no_grad()
def review(factory, ref, actor, config, ticks, iteration, seeds=REVIEW_SEEDS, trace=None, track_alignment=False):
    result=[]
    for seed in seeds:
        torch.manual_seed(seed)
        env=GroundedRise(factory,36,seed,ref)
        try:
            env.parameter[:]=config['control_parameters']
            env.apply_control()
            env.e.ramp_s=config['startup_ramp_ms']*.001
            if trace is None:
                arm(env,seed)
            else:
                trace.begin(env)
                arm(env, seed, on_step=lambda: trace.sample(env, env.e.phase > 0))
            def record():
                return grounded_review_row(env,seed,iteration)
            short=None
            geometry_frames=[]
            for step in range(1,ticks+1):
                active = (env.e.phase > 0) & ~env.done if trace is not None else None
                env.step(actor.actor(env.history.flatten(1))[0].tanh(),ticks)
                if trace is not None:
                    trace.sample(env, active)
                if track_alignment and step<=111:
                    load,belly,other=env.e._contact_values()
                    age=env.elapsed*10
                    valid=(age>=800)&(age<=1100)&~env.done&~belly&~other
                    valid&=(env.e._clearance()>=.060)&(load.sum(1)>=.30)
                    skew=wheel_centers_in_frame(env)[...,0].diff(dim=1).squeeze(1).abs()*1000
                    geometry_frames.append(torch.column_stack((
                        age*valid,skew,100.*load.diff(dim=1).squeeze(1).abs(),100.*load.amin(1),
                        env.e.qvel[:,4].abs())))
                if step==240 and ticks>240:
                    short=record()
                if step%30==0 and bool(env.done.all()):
                    if ticks>240 and short is None:
                        short=record()
                    break
            result.append(record())
            if short is not None:
                result[-1]['matched_240_steps']=short
            if trace is not None:
                result[-1]['from_enable'] = trace.finish(seed)
            if track_alignment:
                samples=torch.stack(geometry_frames,dim=1).cpu().tolist()
                result[-1]['wheel_window']=[
                    {int(ms):[round(skew,3),round(difference,3),round(weak,3),round(pitch_rate,3)]
                     for ms,skew,difference,weak,pitch_rate in lane if ms>0} for lane in samples]
        finally:
            env.e.close()
    return result


def quality(rows):
    keys = ['stand10_without_any_liftoff', 'stand3_without_any_liftoff',
            'grounded80_high_without_any_liftoff', 'grounded200_without_any_liftoff',
            'grounded100_without_any_liftoff']
    return tuple(sum(row.get(key, 0) for row in rows) for key in keys)


def matched_rows(rows):
    return [row.get('matched_240_steps', row) for row in rows]


def finish_review(out, state, actor, config, factory, ref, ticks, reuse_pilot):
    try:
        latest = review(factory, ref, actor, config, ticks, state['update'],
                        track_alignment=state.get('track_alignment',False))
        baseline = state['baseline']
        comparable = matched_rows(latest) if reuse_pilot else latest
        state.update(phase='finished', latest=latest, improved_grounded=quality(comparable)>quality(baseline),
                     finished_unix=time.time(), error=None)
        save_json(out/'progress.json', state)
        print('Paired final:', latest, flush=True)
    except Exception as error:
        state.update(phase='review_failed', error=str(error))
        save_json(out/'progress.json', state)
        raise


def resume_review(root, out):
    state = json.loads((out/'progress.json').read_text(encoding='utf-8'))
    if state['phase'] not in ('evaluating', 'review_failed') or state.get('checkpoint') != 'last.pt':
        raise ValueError('The run has no pending final review')
    checkpoint = torch.load(out/'last.pt', map_location='cuda', weights_only=True)
    inputs = root/'motor_envelope_1208'/'candidate_frozen'
    if checkpoint['physics'] != digest(inputs/'wheel_plant.json') or checkpoint['updates'] != state['update']:
        raise ValueError('The saved checkpoint does not match the pending review')
    factory = setup(inputs, out)
    ref = ref_data(root/'calibration', 'held')
    actor = load_grounded_policy(checkpoint)
    ticks = 240 if state['training_target_s'] <= 300 else 1500
    state.update(phase='evaluating', error=None)
    save_json(out/'progress.json', state)
    finish_review(out, state, actor, checkpoint, factory, ref, ticks, state.get('reuse_pilot', False))


def verified_preload(path, physical):
    file=torch.load(path,map_location='cuda',weights_only=True)
    if file['physics']!=physical:
        raise ValueError('The pre-load samples use different frozen physics')
    # An initial state is eligible only if its correction worked from the floor.
    verified={(row['metrics']['seed'],row['metrics']['case']):row for row in file['labels']
              if row['metrics']['air_ms']==0 and row['metrics']['single_off_ms']==0 and row['metrics']['low_ms']>=120}
    indices=[i for i,row in enumerate(file['specs']) if (row['seed'],row['case']) in verified]
    if not indices:
        raise ValueError('No full-floor confirmations in the pre-load samples')
    poses=[file['specs'][i] for i in indices]
    relevant={key:value[indices] for key,value in file['bank'].items()}
    ticks=torch.tensor([row['tick'] for row in poses],device='cuda',dtype=torch.long)
    traces=[verified[(row['seed'],row['case'])] for row in poses]
    guides=(torch.stack([row['history'][:,-32:].float() for row in traces]),
            torch.stack([row['action'].float() for row in traces]),
            torch.tensor([row['seat'] for row in poses],device='cuda',dtype=torch.long))
    return (relevant,ticks),poses,guides


def verified_balance_bank(path, physical):
    archive=torch.load(path,map_location='cuda',weights_only=True)
    if archive['physics']!=physical:
        raise ValueError('The balance states use different frozen physics')
    band=archive['height_band']
    groups=[(band==index).nonzero().flatten() for index in band.unique()]
    if len(groups)<2:
        raise ValueError('The balance states need at least two verified height bands')
    shared=torch.arange(max(map(len,groups)),device=band.device)
    pool=torch.cat([group[shared.remainder(len(group))] for group in groups])
    bank=archive['bank']
    if 'seat' in archive:
        bank['balance_seat']=archive['seat']
    if 'supervised' in archive:
        bank['balance_supervised']=archive['supervised']
    return (bank,archive['tick'],pool),archive['action']


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--checkpoint',type=Path)
    cli.add_argument('--reset-optimizer',action='store_true',help='Start PPO from the loaded policy weights with new moments')
    cli.add_argument('--minutes',type=float)
    cli.add_argument('--max-updates',type=int,help='Stop a training pilot after this many PPO updates')
    cli.add_argument('--finish-review',action='store_true',help='Continue only the final review of a saved run')
    cli.add_argument('--worlds',type=int,default=384)
    cli.add_argument('--reuse-pilot',action='store_true',help='Compare the first 240 steps to the finished pilot')
    cli.add_argument('--preload',type=Path,help='Use verified before-load states for 20 percent of training resets')
    cli.add_argument('--balance-bank',type=Path,help='Use verified supported ascent for a fraction of resets')
    cli.add_argument('--balance-reset-fraction',type=float,default=BALANCE_RESET_FRACTION)
    cli.add_argument('--balance-supervision',type=float,default=.50,
                     help='Weight of action supervision for the balance reset states')
    cli.add_argument('--guide',action='store_true',help='Use verified corrections as a short reward term on preload rollouts')
    cli.add_argument('--guide-floor',action='store_true',help='Also reward matches within the full-floor pose corridor')
    cli.add_argument('--low-hold',action='store_true',help='Reward steady low support before the lift stalls')
    cli.add_argument('--pitch-arrival',action='store_true',help='Reward settled pitch as both wheels take the load')
    cli.add_argument('--dual-wheel-reward',action='store_true',
                     help='Use bilateral load, posture and alignment rewards for the rise')
    cli.add_argument('--dual-wheel-soft-entry',action='store_true',
                     help='Ease alignment and load-difference costs in through the upward transfer')
    cli.add_argument('--dual-wheel-alignment',choices=dual_wheel_reward.ALIGNED_IMBALANCE,
                     help='Add reward for holding an aligned, loaded axle and penalize opening skew')
    cli.add_argument('--dual-wheel-settling',choices=dual_wheel_reward.SETTLING_WEIGHTS,
                     help='Reward settling before high lift and discourage collapse of total wheel load')
    cli.add_argument('--exploration-sigma',type=float,nargs=2,metavar=('INITIAL','FINAL'),
                     help='Schedule pre-tanh Gaussian exploration, keeping early actions deterministic')
    cli.add_argument('--min-exploration-scale',type=float,default=0.)
    cli.add_argument('--anchor-approach-ms',type=int,default=570,help='Preserve the starting actor through the approach')
    cli.add_argument('--snapshot-minutes',type=int,default=10,help='Interval for intermediate policy checkpoints')
    cli.add_argument('--snapshot-review',action='store_true',help='Run a short frozen review after each checkpoint')
    cli.add_argument('--learning-rate',type=float,default=6e-6,help='Maximum PPO learning rate')
    cli.add_argument('--minimum-learning-rate',type=float,
                     help='Lower bound when PPO reduces the learning rate in response to KL')
    cli.add_argument('--gae-lambda',type=float,default=.95,
                     help='Adjust how far later rewards contribute to earlier PPO decisions')
    cli.add_argument('--match-rollout',action='store_true',
                     help='Use the same seated variation and observation precision as frozen evaluation')
    cli.add_argument('--balance-residual-start-ms',type=int,
                     help='Freeze the source actor and learn a bounded correction after this enable time')
    cli.add_argument('--observation-guide',type=Path,action='append',
                     help='Use verified full-seat handoffs to learn a correction from board history')
    cli.add_argument('--recatch-replay', type=Path, action='append', default=[],
                     help='Fit actions from verified independent re-catch comparisons before PPO')
    cli.add_argument('--recatch-feedback', type=Path,
                     help='Add verified feedback on student-visited states and re-catch curriculum starts')
    cli.add_argument('--recatch-warmup-steps', type=int, default=320,
                     help='Set to zero to compare PPO from an identical saved fit')
    cli.add_argument('--recatch-seated-replay', type=Path, action='append', default=[],
                     help='Add representable recovery actions from verified full seated replays')
    cli.add_argument('--recatch-smooth-limit', type=float, nargs=2, metavar=('ONSET', 'LIMIT'),
                     help='Smooth the actor output close to its normalized command boundary')
    cli.add_argument('--recatch-approach-window', type=float, nargs=3, metavar=('ALLOWANCE', 'START_MS', 'END_MS'),
                     help='Learn a correction before the support estimator authorizes the regular residual')
    cli.add_argument('--recatch-approach-exploration', action='store_true',
                     help='Sample PPO decisions during the learned pre-contact correction window')
    cli.add_argument('--normalized-command-noise', action='store_true',
                     help='Sample PPO exploration around normalized motor commands, before clipping them')
    cli.add_argument('--refit-observation-guide',action='store_true',
                     help='Warm-start a saved correction on new verified actions while retaining its gate')
    cli.add_argument('--board-support',type=Path,
                     help='Apply a frozen, held-out-validated support gate to the new correction')
    cli.add_argument('--observation-warmup-steps',type=int,default=225,
                     help='Number of board-action fits before training with Warp rewards')
    cli.add_argument('--recovery-warmup-weight',type=float,default=0.,
                     help='Fit verified supported recovery actions during the observation refit')
    cli.add_argument('--observation-lead-ms',type=int,default=90,
                     help='Maximum time the correction can lead its first verified action')
    args=cli.parse_args()
    if args.finish_review:
        resume_review(args.root, args.out)
        return
    if args.minutes is None or args.minutes<=0 or args.checkpoint is None:
        cli.error('Training requires a checkpoint and a positive number of minutes')
    if not 0 <= args.anchor_approach_ms <= 3000:
        cli.error('Approach duration must fit the observed enable clock')
    if args.snapshot_minutes <= 0:
        cli.error('Snapshot interval must be positive')
    if args.recatch_warmup_steps < 0:
        cli.error('Re-catch warm-up steps cannot be negative')
    if not 0. <= args.gae_lambda <= 1.:
        cli.error('GAE lambda must be in [0, 1]')
    if args.max_updates is not None and args.max_updates <= 0:
        cli.error('Update limit must be positive')
    if (args.dual_wheel_soft_entry or args.dual_wheel_alignment or args.dual_wheel_settling) and not args.dual_wheel_reward:
        cli.error('Alignment controls apply to the dual-wheel reward')
    if sum(map(bool,(args.dual_wheel_soft_entry,args.dual_wheel_alignment,args.dual_wheel_settling)))>1:
        cli.error('Choose one alignment profile')
    if args.exploration_sigma and not .05<=args.exploration_sigma[1]<=args.exploration_sigma[0]<=.35:
        cli.error('Exploration needs 0.05 <= final sigma <= initial sigma <= 0.35')
    if not 0.<=args.min_exploration_scale<=1.:
        cli.error('Exploration gate scale must be between zero and one')
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        cli.error('The learning rate must be positive')
    if args.minimum_learning_rate is not None and not 0.<args.minimum_learning_rate<=args.learning_rate:
        cli.error('The minimum learning rate must be positive and no higher than the maximum')
    if args.observation_warmup_steps <= 0:
        cli.error('Observation warmup steps must be positive')
    if not 0 <= args.observation_lead_ms <= 200:
        cli.error('Observation correction lead must be between zero and 200 ms')
    if args.balance_residual_start_ms is not None and not 0<=args.balance_residual_start_ms<=2910:
        cli.error('Residual activation time must fit the observed enable clock')
    if args.guide and not args.preload:
        cli.error('Action guidance needs its verified before-load states')
    if args.guide_floor and not args.guide:
        cli.error('Floor action guidance requires the verified guidance archive')
    if args.refit_observation_guide and not args.observation_guide:
        cli.error('A correction refit requires a verified observation guidance archive')
    if args.recatch_replay and (args.observation_guide or not args.reset_optimizer):
        cli.error('Re-catch fitting requires a fresh PPO optimizer and its own supervision sources')
    if args.recatch_feedback and (not args.recatch_replay or args.preload):
        cli.error('Student-state feedback requires the corresponding comparison sources and uses its own curriculum')
    if args.recatch_seated_replay and not args.recatch_feedback:
        cli.error('Full seated recovery replays extend the student-state feedback curriculum')
    if args.recatch_smooth_limit and not args.recatch_feedback:
        cli.error('Changing the command boundary requires the student-state feedback curriculum')
    if args.recatch_approach_window and not args.recatch_feedback:
        cli.error('Training a new pre-contact correction requires verified recovery feedback')
    if args.normalized_command_noise and (not args.recatch_feedback or not args.match_rollout):
        cli.error('Normalized command exploration requires guarded student-state training and full-precision rollout')
    if (not math.isfinite(args.recovery_warmup_weight) or args.recovery_warmup_weight<0.
        or (args.recovery_warmup_weight and not (args.balance_bank and args.refit_observation_guide))):
        cli.error('Recovery warm-start requires a balance archive, observation refit and finite nonnegative weight')
    if not 0.<=args.balance_reset_fraction<=1.-(TRANSITION_RESET_FRACTION if args.preload or args.recatch_feedback else 0.):
        cli.error('The balance and transition reset fractions must sum to at most one')
    if not math.isfinite(args.balance_supervision) or args.balance_supervision<0.:
        cli.error('Balance supervision must be finite and nonnegative')
    args.out.mkdir(parents=True,exist_ok=False)
    root=args.root
    config=torch.load(args.checkpoint,map_location='cuda',weights_only=True)
    original_path=root/'standing_campaign_1208'/'long'/'start.pt'
    original=torch.load(original_path,map_location='cuda',weights_only=True)
    inputs=root/'motor_envelope_1208'/'candidate_frozen'
    physical=digest(inputs/'wheel_plant.json')
    if config['physics']!=physical or original['physics']!=physical:
        raise ValueError('Candidate checkpoint does not match the frozen plant')
    preload,preload_poses,guides=verified_preload(args.preload,physical) if args.preload else (None,[],None)
    balance_preload,balance_actions = (
        verified_balance_bank(args.balance_bank,physical) if args.balance_bank else (None,None))
    if balance_preload is not None:
        bank,_,pool=balance_preload
        supervised=bank.get('balance_supervised')
        balance_supervision_pool=pool if supervised is None else pool[supervised[pool]]
        if (args.balance_supervision or args.recovery_warmup_weight) and not len(balance_supervision_pool):
            cli.error('The balance archive has no targets marked for supervision')
    profile = 'dual_wheel_support' if args.dual_wheel_reward else 'grounded_cycle'
    if args.dual_wheel_soft_entry:
        profile += '_soft_entry'
    report=(dual_wheel_reward.audit(soft_entry=args.dual_wheel_soft_entry) if args.dual_wheel_reward else
            audit(root/'standing_campaign_1208'/'diagnosis'/'height_decomposition'/'replay.json'))
    if args.dual_wheel_alignment:
        profile += '_' + args.dual_wheel_alignment
        report=dual_wheel_reward.audit_alignment(args.dual_wheel_alignment)
    if args.dual_wheel_settling:
        profile += '_' + args.dual_wheel_settling
        report=dual_wheel_reward.audit_settling(args.dual_wheel_settling)
    save_json(args.out/'reward_audit.json',report)
    print('Reward audit:',report,flush=True)
    factory=setup(inputs,args.out)
    ref=ref_data(root/'calibration','held')
    if args.observation_guide and 'balance_residual_start_ms' not in config:
        raise ValueError('Observation guidance requires a grounded actor with a verified launch')
    anchor=load_grounded_policy(config).eval().requires_grad_(False) if args.observation_guide else None
    guidance=ObservationGuidance(args.observation_guide,physical,anchor,lead_ms=args.observation_lead_ms) if args.observation_guide else None
    fresh_gate=guidance is not None and 'observation_balance_ms' not in config
    if args.refit_observation_guide and fresh_gate:
        cli.error('A correction refit requires a saved observation correction')
    actor=load_grounded_policy(config,args.balance_residual_start_ms,
                               initialize_observation_balance=guidance.earliest_ms if fresh_gate else None)
    if args.recatch_approach_window:
        if not isinstance(actor,ObservationBalancePolicy) or actor.recatch_approach is not None:
            cli.error('Initialize the pre-contact correction only once on the board-observation policy')
        actor.set_recatch_approach(*args.recatch_approach_window)
        config['recatch_approach_window'] = tuple(args.recatch_approach_window)
    if args.recatch_approach_exploration and (not isinstance(actor, ObservationBalancePolicy)
                                              or actor.recatch_approach is None):
        cli.error('Pre-contact exploration requires a policy with the pre-contact correction')
    exploration_gate = actor.recatch_approach_exploration_gate if args.recatch_approach_exploration else None
    recatch = None
    if args.recatch_replay:
        if not isinstance(actor, ObservationBalancePolicy):
            cli.error('Re-catch fitting requires existing board-observation corrections')
        recatch = RecatchGuidance(args.recatch_replay, physical, args.recatch_feedback,
                                  seated_directories=args.recatch_seated_replay, actor=actor)
        if args.recatch_feedback:
            preload, preload_poses = recatch.preload, recatch.sources
            from train_hero_handoff_policy import guarded_update
            if args.recatch_smooth_limit:
                actor.set_recatch_smooth_limit(*args.recatch_smooth_limit)
                config['recatch_smooth_limit'] = tuple(args.recatch_smooth_limit)
    if fresh_gate:
        config['observation_balance_ms']=guidance.earliest_ms
    if args.board_support:
        if not fresh_gate:
            raise ValueError('Attach the board support estimator when creating the observation correction')
        support=torch.load(args.board_support,map_location='cpu',weights_only=True)
        if support['physics']!=physical or support.get('ready_cutoff') is None:
            raise ValueError('Support calibration must pass held-out verification on the frozen plant')
        actor.set_support_estimator(support['ready_cutoff'],support['model'])
        config['board_support_cutoff']=support['ready_cutoff']
    residual=isinstance(actor,BalanceResidualPolicy)
    if args.exploration_sigma and not residual:
        cli.error('The exploration schedule needs a fixed-prefix actor')
    if not residual:
        anchor=new_policy()
        anchor.load_state_dict((config if args.low_hold else original)['model'])
        anchor.eval().requires_grad_(False)
    state=dict(phase='evaluating', update=int(config.get('updates',0)),worlds=args.worlds,physics=physical[:12],
               training_elapsed_s=0.,training_target_s=args.minutes*60,selected_profile=profile,
               reward_weights=report['weights'],reward_audit=report,source=str(args.checkpoint),latest=[],
               track_alignment=args.dual_wheel_alignment is not None or args.dual_wheel_settling is not None,
               exploration_sigma_schedule=args.exploration_sigma,min_exploration_scale=args.min_exploration_scale,
               gae_lambda=args.gae_lambda,
               preload_fraction=TRANSITION_RESET_FRACTION if preload else 0.,preload_poses=preload_poses,
               recatch_guarded_ppo=bool(args.recatch_feedback),recatch_smooth_limit=config.get('recatch_smooth_limit'),
               recatch_approach_window=config.get('recatch_approach_window'),
               recatch_approach_exploration=args.recatch_approach_exploration,
               normalized_command_noise=args.normalized_command_noise,
               balance_reset_fraction=args.balance_reset_fraction if balance_preload else 0.,
               balance_supervision=args.balance_supervision if balance_preload else 0.,
               guide_per_step=GUIDE_PER_STEP if args.guide else 0.,
               floor_guide_per_step=FLOOR_GUIDE_PER_STEP if args.guide_floor else 0.,
               low_hold_per_step=LOW_HOLD_PER_STEP if args.low_hold else 0.,reuse_pilot=args.reuse_pilot,
               pitch_arrival_per_step=PITCH_ARRIVAL_PER_STEP if args.pitch_arrival else 0.,
               anchor_approach_ms=args.anchor_approach_ms,snapshot_minutes=args.snapshot_minutes,
               max_learning_rate=args.learning_rate,minimum_learning_rate=args.minimum_learning_rate,
               match_rollout=args.match_rollout,reset_optimizer=args.reset_optimizer,
               balance_residual_start_ms=actor.start_ms if residual else None)
    if isinstance(actor, ObservationBalancePolicy):
        state.update(observation_balance_ms=actor.earliest_ms, board_support_cutoff=actor.support_cutoff,
                     standing_support_cutoff=actor.standing_cutoff)
    if guidance is not None:
        state.update(guidance_cases=guidance.cases, guidance_first_corrections_ms=guidance.first_corrections)
    def status(**values):
        state.update(values)
        save_json(args.out/'progress.json',state)
    status()
    ticks=240 if args.minutes<=5 else 1500
    if args.reuse_pilot:
        pilot=json.loads((args.checkpoint.parent/'progress.json').read_text(encoding='utf-8'))
        if (pilot['phase']!='finished' or pilot['update']!=state['update'] or pilot['physics']!=physical[:12]
                or [r['seed'] for r in pilot['latest']]!=list(REVIEW_SEEDS)):
            raise ValueError('No matching pilot review for this checkpoint')
        baseline=matched_rows(pilot['latest'])
    else:
        baseline=review(factory,ref,actor,config,ticks,state['update'],track_alignment=state['track_alignment'])
    print('Paired baseline:',baseline,flush=True)
    torch.manual_seed(499001)
    env=GroundedRise(factory,args.worlds,499001,ref,preload=preload,guides=guides if args.guide else None,
                     guide_floor=args.guide_floor,reward_low_hold=args.low_hold,balance_preload=balance_preload,
                     reward_pitch_arrival=args.pitch_arrival,match_rollout=args.match_rollout,
                     reward_dual_wheel=args.dual_wheel_reward,dual_wheel_soft_entry=args.dual_wheel_soft_entry,
                     dual_wheel_alignment=args.dual_wheel_alignment,dual_wheel_settling=args.dual_wheel_settling,
                     balance_reset_fraction=args.balance_reset_fraction)
    env.parameter[:]=config['control_parameters']
    env.apply_control()
    env.e.ramp_s=config['startup_ramp_ms']*.001
    trained=0.
    if fresh_gate or args.refit_observation_guide:
        sample=guidance.corrections[0][0][:32]
        with torch.no_grad():
            if not torch.equal(anchor.actor(sample)[0],actor.actor(sample)[0]):
                raise ValueError('The new balance correction must preserve the source before training')
        status(phase='fitting_observation_guidance',baseline=baseline)
        began=time.monotonic()
        recovery=None
        if args.recovery_warmup_weight:
            ids=balance_supervision_pool
            recovery=(balance_preload[0]['history'][ids].flatten(1).float(),
                      balance_actions[ids],args.recovery_warmup_weight)
        warmup=guidance.warm_start(actor,anchor,steps=args.observation_warmup_steps,
                                   keep_gate=args.refit_observation_guide,recovery=recovery)
        torch.cuda.synchronize()
        trained=time.monotonic()-began
        with torch.no_grad():
            prefix=sample.clone()
            prefix[:,-1]=(actor.earliest_ms-1)/3000.
            if not torch.equal(anchor.actor(prefix)[0],actor.actor(prefix)[0]):
                raise ValueError('Observation guidance modified launch actions before its entry window')
        status(warmup=warmup,training_elapsed_s=trained)
        print('Observation correction fit:',warmup,flush=True)
    if recatch is not None and args.recatch_warmup_steps:
        status(phase='fitting_recatch', baseline=baseline)
        began = time.monotonic()
        fit = recatch.warm_start(actor, steps=args.recatch_warmup_steps)
        torch.cuda.synchronize()
        trained = time.monotonic() - began
        status(recatch_fit=fit, training_elapsed_s=trained)
        print('Verified re-catch action fit:', fit, flush=True)
    if isinstance(actor,ObservationBalancePolicy):
        # PPO stores the behavior standard deviation for each decision. Keep
        # its observation-dependent scale fixed for the entire PPO stage.
        actor.load_gate.requires_grad_(False)
    optimizer=torch.optim.Adam((p for p in actor.parameters() if p.requires_grad),lr=args.learning_rate)
    if (config.get('grounded_optimizer') and not args.reset_optimizer and not fresh_gate and not args.refit_observation_guide
            and not args.recatch_approach_window
            and (not residual or config.get('balance_residual_start_ms') is not None)):
        optimizer.load_state_dict(config['optimizer'])
        for group in optimizer.param_groups:
            group['lr']=min(group['lr'],args.learning_rate)
    iteration=state['update']
    def save(name,model):
        torch.save(dict(config,model=model,updates=iteration,training_seconds=trained,
                        optimizer=optimizer.state_dict(),grounded_optimizer=True,
                        balance_residual_start_ms=actor.start_ms if residual else None,
                        reward_profile=profile),args.out/name)
    save('start.pt',actor.state_dict())
    status(phase='training',baseline=baseline,estimated_end_unix=time.time()+max(0.,args.minutes*60-trained))
    snapshot_seconds = args.snapshot_minutes * 60
    snapshot_times = iter(range(snapshot_seconds, int(args.minutes * 60), snapshot_seconds))
    next_snapshot = next(snapshot_times, None)
    names=('transfer','lift','balance','takeoffs','positive_steps','active_steps','stops','air_cost','vertical_brake',
           'verified_action','low_hold','pitch_arrival')
    if args.dual_wheel_reward:
        names+=('dual_wheel_carry','alignment_cost','imbalance_cost')
    if args.dual_wheel_alignment or args.dual_wheel_settling:
        names+=('loaded_alignment',)
    if args.dual_wheel_settling:
        names+=('support_loss_cost',)
    requested_updates = None if args.max_updates is None else iteration+args.max_updates
    if requested_updates is not None:
        status(requested_updates=requested_updates)
    try:
        while trained<args.minutes*60 and (requested_updates is None or iteration<requested_updates):
            started=time.monotonic()
            env.totals.zero_()
            env.source_reward.zero_()
            if args.exploration_sigma:
                initial,final=args.exploration_sigma
                progress=min(1., trained/(.8*args.minutes*60))
                with torch.no_grad():
                    actor.log_std.fill_(math.log(initial+(final-initial)*progress))
            data=collect(env,actor,64,env.episode_target,gamma=.9975,full_precision_history=args.match_rollout,
                         gate_exploration=residual,min_gate_scale=args.min_exploration_scale,
                         exploration_gate=exploration_gate,
                         gae_lambda=args.gae_lambda,
                         normalized_command_noise=args.normalized_command_noise)
            if args.exploration_sigma:
                explored=data[7]
                spread=data[10][explored]
                if args.normalized_command_noise:
                    delta=data[3][explored].clamp(-1.,1.)-data[9][explored]
                else:
                    delta=data[3][explored].tanh()-data[9][explored].tanh()
                state['exploration']=dict(base_sigma=actor.std().tolist(),eligible_frames=int(explored.sum()),
                    effective_sigma=spread.mean(0).tolist() if len(spread) else [],
                    action_rms=delta.square().mean(0).sqrt().tolist() if len(delta) else [])
                if isinstance(actor, ObservationBalancePolicy) and actor.recatch_approach is not None:
                    _, start_ms, end_ms = actor.recatch_approach_window
                    age_ms = 3000. * data[0][:, -1].float()
                    before_contact = (age_ms >= start_ms) & (age_ms < end_ms)
                    state['exploration']['approach_frames'] = int(before_contact.sum())
                    state['exploration']['approach_eligible_frames'] = int((before_contact & explored).sum())
            # The last observation is the enable age in 10 ms ticks, scaled by 300.
            early=data[0][data[0][:,-1]<args.anchor_approach_ms/3000.]
            def supervision(net):
                loss=net.log_std.sum()*0.
                if anchor is not None and guidance is None and len(early):
                    history=early[torch.randint(len(early),(512,),device=early.device)].float()
                    with torch.no_grad():
                        target=anchor.actor(history)[0].tanh()
                    loss=loss+2.5*(net.actor(history)[0].tanh()-target).square().mean()
                if balance_preload is not None and args.balance_supervision:
                    bank=balance_preload[0]
                    pool=balance_supervision_pool
                    draws=pool[torch.randint(len(pool),(256,),device=pool.device)]
                    history=bank['history'][draws].flatten(1).float()
                    predicted=net.actor(history)[0].tanh()
                    loss=loss+args.balance_supervision*(predicted-balance_actions[draws]).square().mean()
                if guidance is not None:
                    action_loss,_=guidance.loss(net,anchor)
                    loss=loss+.60*action_loss
                if recatch is not None:
                    loss = loss + .6 * recatch.loss(net, draws=48)
                return loss
            if args.recatch_feedback:
                objective = guarded_update(actor, optimizer, data, supervision, args.worlds,
                                           normalized_command_noise=args.normalized_command_noise,
                                           max_lr=args.learning_rate,
                                           min_lr=args.minimum_learning_rate or min(3.5e-7, args.learning_rate))
            else:
                objective=update(actor,optimizer,data,4096,args.learning_rate,epochs=2,auxiliary_coef=0.,
                                 entropy_coef=.002,std_max=max(.145,(args.exploration_sigma or (0.,0.))[0]),
                                 supervision=supervision,fixed_behavior_std=residual,
                                 minimum_lr=args.minimum_learning_rate)
            trained+=time.monotonic()-started
            iteration+=int(objective.get('accepted', True))
            if next_snapshot is not None and trained>=next_snapshot:
                snapshot = f'minute_{next_snapshot//60}.pt'
                save(snapshot,actor.state_dict())
                state['intermediate_checkpoint'] = snapshot
                next_snapshot = next(snapshot_times, None)
                if args.snapshot_review:
                    status(phase='checkpoint_review',update=iteration,training_elapsed_s=trained)
                    with torch.random.fork_rng(devices=[0]):
                        rows=review(factory,ref,actor,config,240,iteration,track_alignment=state['track_alignment'])
                    save_json(args.out/snapshot.replace('.pt','_review.json'),dict(update=iteration,rows=rows))
                    state['latest_intermediate_review'] = rows
                    state['phase']='training'
            status(update=iteration,training_elapsed_s=trained,objective=objective,
                   reward_rollout=dict(zip(names,env.totals.tolist(),strict=True)),
                   preload_resets=int(env.preload_resets),floor_resets=int(env.floor_resets),
                   balance_resets=int(env.balance_resets),
                   by_start=dict(zip(('floor','preload','balance'),env.source_reward.tolist(),strict=True))
                   if (preload or balance_preload) else None,
                   estimated_end_unix=time.time()+max(0.,args.minutes*60-trained))
    except Exception as error:
        status(phase='failed',error=str(error))
        raise
    finally:
        env.e.close()
    save('last.pt',actor.state_dict())
    status(phase='evaluating',checkpoint='last.pt')
    finish_review(args.out,state,actor,config,factory,ref,ticks,args.reuse_pilot)


if __name__=='__main__':
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
