"""Practice the weight shift using states just before measured dual wheel support."""
from collections import deque
import torch

from handoff_curriculum import HandoffCurriculum, capture
from portable_wheelleg import angles

def make_transfer_bank(task, actor, args, checkpoint_sha, late=False, field=False):
    env = task.env
    ids = torch.arange(task.num_envs, device=task.device)
    history = deque(maxlen=6)
    seen = torch.zeros(task.num_envs, dtype=torch.bool, device=task.device)
    chunks = []
    with torch.inference_mode():
        for tick in range(1,350):
            task.step(actor(task.observation))
            if tick < 103:
                continue
            history.append(capture(task, ids))
            if len(history) < history.maxlen:
                continue
            early = history[0]
            candidates = ((env.support_ticks >= 3) & ~task.cohort_done & ~seen & (env.phase == 1)
                          & (early["env.phase"] == 1) & (early["env.support_ticks"] == 0)
                          & (env.age - early["env.age"] == history.maxlen - 1))
            if field:
                candidates &= task.live_support >= 3
            selected = candidates.nonzero(as_tuple=True)[0]
            if selected.numel():
                seen[selected] = True
                chunks.append({k: v.index_select(0, selected) for k,v in early.items()})
            if task.cohort_done.all():
                break
    if not chunks:
        raise RuntimeError("No recorded trajectories crossed from belly support to both wheels")
    values = {k: torch.cat([x[k] for x in chunks]).cpu() for k in chunks[0]}
    count = int(seen.sum().item())
    assert count == len(values["env.phase"])
    torch.save(dict(checkpoint_sha256=checkpoint_sha, seed=args.seed, sample_count=count, values=values),
               args.out / "contact_bank.pt")
    return dict(bank_cases=count, source_worlds=task.num_envs, lookback_ms=50, physics_ticks=tick)

class TransferCurriculum(HandoffCurriculum):
    def __init__(self, task, bank_path, checkpoint_path, seed, stability=False):
        super().__init__(task, bank_path, checkpoint_path, seed, stability=False)
        self.reset_probability = .20

    def step(self, action):
        env = self.env
        start = env.phase.clone()
        old_support = env.support_ticks.clone()
        obs, reward, done, truncated, extras = self.original_step(action)
        reset = done | truncated
        active = (start == 1) & ~reset
        wheels, _, _ = env._contact_values()
        belly = env.contacts.data.net_forces_w[:, env.belly_contact, 2].clamp_min(0)
        released = (1. - belly / (env.weight*.5)).clamp(0.,1.)
        weight_shift = (wheels.amin(-1) / .25).clamp(0.,1.) * released
        opening = (env._clearance()/.040).clamp(0.,1.)
        rate = env.rollout_omega[:,1]
        forward = env.observer.velocity[:,0]
        wheel_rate_sq = env.qvel[:, [8, 11]].square().mean(-1)
        controlled = torch.exp(-(rate/.85).square()-.5*(forward/.30).square()-.5*wheel_rate_sq/36.)
        acquired = (env.support_ticks == 5) & (old_support < 5)
        held = (env.support_ticks == 30) & (old_support < 30)
        reward = reward + active * (opening * (.008 * released + weight_shift * (.035 + .022 * controlled))
                                    + .15 * acquired + .25 * held)
        sampled = torch.rand(len(reset),device=self.task.device,generator=self.rng)<self.reset_probability
        self.restore((reset & sampled).nonzero(as_tuple=True)[0])
        return obs, reward, done, truncated, extras


class FieldTransferCurriculum(TransferCurriculum):
    """Score consecutive support at 15% on each wheel and count seated and bank starts separately."""
    def __init__(self, task, bank_path, checkpoint_path, seed, stability=False):
        super().__init__(task, bank_path, checkpoint_path, seed)
        env = task.env
        self.live = torch.zeros_like(env.age)
        self.peak = torch.zeros_like(env.age)
        self.from_bank = torch.zeros_like(task.fresh)
        self.outcomes = torch.zeros(2, 5, dtype=torch.long, device=env.device)
        original = env._get_dones

        def get_dones():
            done, timeout = original()
            fractions, belly, other = env._contact_values()
            self.clearance = env._clearance()
            self.load = fractions.amin(-1)
            qualified = ((env.phase > 0) & ~belly & ~other & ~env.pressure_limited
                         & (self.clearance >= .02) & (self.load >= .15))
            self.live.copy_(torch.where(qualified, self.live+1, 0))
            self.peak.copy_(torch.maximum(self.peak, self.live))
            end = done | timeout
            events = torch.stack((end, end & (self.peak>=5), end & (self.peak>=30),
                                  end & (self.peak>=100), end & env.last_success),dim=1)
            self.outcomes[0] += (events & ~self.from_bank[:,None]).sum(0)
            self.outcomes[1] += (events & self.from_bank[:,None]).sum(0)
            return done,timeout
        env._get_dones = get_dones

    def restore(self, ids):
        super().restore(ids)
        self.from_bank[ids] = True

    def step(self, action):
        env = self.env
        active = env.phase == 1
        before = self.live.clone()
        obs, reward, done, truncated, extras = self.original_step(action)
        reset = done | truncated
        opening = (self.clearance / .04).clamp(0.,1.)
        load = (self.load / .25).clamp(0.,1.)
        dwell = (self.live.float()/30).clamp(0.,1.)
        steady = torch.exp(-.5*(env.rollout_omega[:,1]/1.2).square()
                           -.5*(env.observer.velocity[:,0]/.4).square())
        earned = .02*opening*load + (self.live>0)*(.04+.06*steady)*(.5+.5*dwell)
        earned += .2*(self.live==5) + .6*(self.live==30) + .8*(self.live==100)
        lost = (before>=5) & (self.live==0) & (env.phase<2)
        reward = reward + active*((~reset)*earned-.2*lost)
        reward = reward + self.handoff_reward(active, reset)
        self.live[reset] = 0
        self.peak[reset] = 0
        self.from_bank[reset] = False
        draw = torch.rand(len(reset),device=env.device,generator=self.rng)
        self.restore((reset & (draw<self.reset_probability)).nonzero(as_tuple=True)[0])
        return obs,reward,done,truncated,extras

    def handoff_reward(self, active, reset):
        return 0.

    def counts(self):
        keys = ("finished","held50","held300","held1000","balanced10s")
        return {source:dict(zip(keys,row)) for source,row in zip(("seated","bank"),self.outcomes.tolist())}


class BoardHandoffCurriculum(FieldTransferCurriculum):
    """Keep weight transfer shaping and reward consecutive board-gate readiness."""
    GATES = ("tilt", "left_right_height_spread", "height_error", "angular_rate",
             "forward_speed", "leg_posture", "observer_confidence", "observer_valid")

    def __init__(self, task, bank_path, checkpoint_path, seed, priority, stability=False):
        super().__init__(task, bank_path, checkpoint_path, seed)
        env = self.env
        self.priority = self.GATES.index("angular_rate" if priority == "yaw_rate" else priority)
        self.damp_yaw = priority == "yaw_rate"
        self.dwell_peak = torch.zeros_like(env.age)
        self.overlap = torch.zeros_like(env.age)
        self.handed_off = torch.zeros_like(task.fresh)
        self.counts_board = torch.zeros(2, 4, dtype=torch.long, device=env.device)
        previous_get_dones = env._get_dones

        def get_dones():
            done, timeout = previous_get_dones()
            self.overlap.copy_(torch.where(task.board_latched & (env.phase>=2), self.overlap+1, 0))
            self.passed = env.last_success & (self.overlap >= 1000)
            ended = done | timeout
            events = torch.stack((ended & (self.live>0), ended & (self.dwell_peak>=10),
                                  ended & task.board_latched, ended & self.passed), dim=1)
            self.counts_board[0] += (events & ~self.from_bank[:,None]).sum(0)
            self.counts_board[1] += (events & self.from_bank[:,None]).sum(0)
            return done, timeout

        env._get_dones = get_dones

    def handoff_reward(self, active, reset):
        env, task = self.env, self.task
        data = env.robot.data
        q = env._reported_positions(data.joint_pos[:,env.ids])
        z, spread = task._estimate_clearance()
        ratios = (
            angles(data.root_quat_w)[:,:2].abs().amax(1)/.13962634,
            spread/.030, (z-env.height).abs()/.020,
            env.rollout_omega.abs().amax(1)/.5, env.observer.velocity[:,0].abs()/.08,
            env._leg_offsets(q).abs().amax(1)/.15, .5/env.observer.confidence.clamp_min(1.e-6),
            (~env.observer.valid).float()*2,
        )
        overshoot = (torch.stack(ratios, dim=1)-1).clamp_min(0.)
        approach = torch.exp(-overshoot.mean(1)-overshoot[:,self.priority])
        if self.damp_yaw:
            approach = approach * torch.exp(-.5*(env.rollout_omega[:,2]/.5).square())
        loaded = active & (self.live>0) & ~self.handed_off & ~reset
        dwell = task.board_stable.clamp_max(100)
        first_handoff = task.board_latched & ~self.handed_off & ~reset
        progress = (dwell - self.dwell_peak).clamp_min(0)
        reward = loaded*(.045*approach + .06*(dwell.float()/100).sqrt() + .02*progress)
        reward = reward + .9*first_handoff + .4*(self.overlap==50) + .5*(self.overlap==150) + 2.*self.passed
        self.dwell_peak.copy_(torch.where(reset, 0, torch.maximum(dwell,self.dwell_peak)))
        self.handed_off.copy_((self.handed_off | task.board_latched) & ~reset)
        self.overlap[reset] = 0
        return reward

    def counts(self):
        result = super().counts()
        keys = ("loaded_at_end", "ready100ms", "board_handoffs", "qualified_stand10")
        for source,row in zip(("seated","bank"),self.counts_board.tolist()):
            result[source].update(zip(keys,row))
        return result


class ApproachCurriculum(HandoffCurriculum):
    """Reward settling against the native 1 s readiness dwell after both wheels load."""
    def __init__(self, task, bank_path, checkpoint_path, seed, stability=False):
        super().__init__(task, bank_path, checkpoint_path, seed, stability=False)
        self.reset_probability = .25

    def step(self, action):
        env = self.env
        phase = env.phase.clone()
        dwell = torch.minimum(env.stable, self.task.board_stable)
        before_hold = env.handoff_ticks + env.balance_ticks
        obs, reward, done, truncated, extras = self.original_step(action)
        reset = done | truncated
        loaded = (phase == 1) & (env.support_ticks >= 5) & ~reset
        body = env.robot.data
        board_height, _ = self.task._estimate_clearance()
        h = torch.maximum((env._clearance()-env.height).abs(), (board_height-env.height).abs())
        w = torch.maximum(env.rollout_omega.abs().amax(-1), body.root_ang_vel_b.abs().amax(-1))
        v = env.observer.velocity[:,0].abs()
        tilt = angles(body.root_quat_w)[:,:2].abs().amax(-1)
        q = body.joint_pos[:,env.ids]
        posture = torch.maximum(env._leg_offsets(q).abs().amax(-1),
                                env._leg_offsets(env._reported_positions(q)).abs().amax(-1))
        settle = (.032*torch.exp(-(v/.20).square()) + .021*torch.exp(-(h/.033).square())
                  + .012*torch.exp(-(w/.85).square()) + .010*torch.exp(-(tilt/.23).square())
                  + .017*torch.exp(-(posture/.23).square()))
        current = torch.minimum(env.stable, self.task.board_stable)
        # Use actual consecutive readiness, alongside dense error shaping.
        crossed = lambda steps: (current >= steps) & (dwell < steps)
        hold = env.handoff_ticks + env.balance_ticks
        held = (hold >= 75) & (before_hold < 75) & ~reset
        reward = reward + loaded*(settle + .12*crossed(15) + .20*crossed(50))
        reward = reward + .45*((phase==1)&(env.phase>=2)&~reset) + .35*held
        draw = torch.rand(len(reset),device=self.task.device,generator=self.rng)
        self.restore((reset & (draw<self.reset_probability)).nonzero(as_tuple=True)[0])
        return obs, reward, done, truncated, extras
