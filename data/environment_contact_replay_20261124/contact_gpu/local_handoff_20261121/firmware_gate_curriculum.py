"""Train seated transitions with the exported firmware gate at the 2 ms control rate."""
import torch

from firmware_readiness import FirmwareReadiness, GATE_LIMITS
from transfer_curriculum import FieldTransferCurriculum


class FirmwareClock:
    def __init__(self, template):
        self.enabled, self.start, self.handoff, self.balance = [torch.full_like(template,-1) for _ in range(4)]
        self.failed, self.finished = [torch.zeros_like(template,dtype=torch.bool) for _ in range(2)]

    def reset(self, ids):
        for stamp in (self.enabled,self.start,self.handoff,self.balance):
            stamp[ids]=-1
        self.failed[ids]=False
        self.finished[ids]=False

    def update(self, t, active, ready):
        live=active & ~self.failed & ~self.finished
        first=live & (self.enabled<0)
        self.enabled.copy_(torch.where(first,t,self.enabled))
        self.balance.copy_(torch.where(first & ready,t,self.balance))
        rising=live & (self.handoff<0) & (self.balance<0)
        timeout=rising & (t-self.enabled>12000)
        self.start.masked_fill_(rising & ~ready,-1)
        self.start.copy_(torch.where(rising & ready & (self.start<0),t,self.start))
        switch=rising & ready & ~timeout & (t-self.start>=1000)
        self.handoff.copy_(torch.where(switch,t,self.handoff))
        engaged=(self.handoff>=0)|(self.balance>=0)
        self.failed.logical_or_(timeout | (live & engaged & ~ready))
        settled=live & ready & (self.handoff>=0) & (t-self.handoff>=300) & (self.balance<0)
        self.balance.copy_(torch.where(settled,t,self.balance))
        self.finished.logical_or_(live & ready & (self.balance>=0) & (t-self.balance>=10000))


class FirmwareGateCurriculum(FieldTransferCurriculum):

    def __init__(self,task,bank_path,checkpoint_path,seed,header,priority,stability=False):
        super().__init__(task,bank_path,checkpoint_path,seed)
        env=self.env
        guard=FirmwareReadiness(header,env.device)
        clock=self.clock=FirmwareClock(env.age)
        self.priority=priority
        self.dwell=torch.zeros_like(env.age)
        self.episode_peak=torch.zeros_like(env.age)
        self.overlap=torch.zeros_like(env.age)
        self.had_switch=torch.zeros_like(task.fresh)
        self.outcome_counts=torch.zeros(2,4,dtype=torch.long,device=env.device)
        self.reserve=torch.zeros_like(env.age,dtype=torch.float32)
        apply=env._apply_action
        def control():
            apply()
            sub=env._sim_step_counter-1
            if sub%4: return
            d=env.robot.data
            live=env.phase>0
            inputs=torch.cat((d.root_quat_w,env._reported_positions(d.joint_pos[:,env.ids]),env.rollout_omega,
                       env.observer.velocity[:,:1],env.observer.confidence[:,None],env.observer.valid[:,None],
                       live[:,None],live[:,None]),1)
            ready,margin=guard(inputs,priority=priority)
            t=env.age*10+sub//2
            clock.update(t,live,ready)
            self.dwell.copy_(torch.where(ready & (clock.start>=0),(t-clock.start).clamp(0,1000),0))
            self.episode_peak.copy_(torch.maximum(self.episode_peak,self.dwell))
            self.reserve.copy_(margin/GATE_LIMITS[priority])
        env._apply_action=control
        def select():
            task.board_latched.copy_(((clock.handoff>=0)|(clock.balance>=0)) & ~clock.failed)
            task.board_stable.copy_(self.dwell//10)
            return task.board_latched
        task._board_standing=select
        physical=task.hooks_dones
        def end():
            done,timeout=physical()
            self.physical_stop=(done|timeout) & ~env.last_success
            return done | clock.failed | clock.finished, timeout
        task.hooks_dones=end
        old_done=env._get_dones
        def outcomes():
            done,timeout=old_done()
            engaged=(clock.handoff>=0)|(clock.balance>=0)
            self.overlap.copy_(torch.where(task.board_latched & ~clock.failed & (env.phase>=2),self.overlap+1,0))
            self.switch=engaged & ~self.had_switch
            self.had_switch.logical_or_(engaged)
            self.strict=clock.finished & (self.overlap>=1000) & ~clock.failed & ~self.physical_stop
            ended=done|timeout
            events=torch.stack((self.episode_peak>=100,engaged,clock.finished,self.strict),1) & ended[:,None]
            self.outcome_counts[0]+=(events & ~self.from_bank[:,None]).sum(0)
            self.outcome_counts[1]+=(events & self.from_bank[:,None]).sum(0)
            return done,timeout
        env._get_dones=outcomes
        reset=env._reset_idx
        def fresh(ids):
            reset(ids)
            self.clear_gate(ids)
        env._reset_idx=fresh

    def clear_gate(self,ids):
        self.clock.reset(ids)
        for value in (self.dwell,self.episode_peak,self.overlap,self.had_switch,self.reserve):
            value[ids]=0

    def restore(self,ids):
        super().restore(ids)
        self.clear_gate(ids)
        self.clock.enabled[ids]=self.env.pre_enable_wait[ids]*10
        self.task.board_stable[ids]=0
        self.task.board_latched[ids]=False

    def handoff_reward(self,active,reset):
        # Keep dense shaping restricted to wheel-borne approach states.
        loaded=(self.live>0) & ~self.had_switch & ~reset
        reserve=(self.reserve/.30).clamp(-3,1).tanh()
        if self.priority == "forward_velocity":
            # Let the initial push occur before rewarding braking and leg retention.
            loaded = (self.live >= 5) & active & ~self.had_switch & ~reset
            speed_ratio = (1.0 - self.reserve).clamp_min(0.0)
            speed_credit = 1.0 / (1.0 + (speed_ratio / 2.5).square())
            rates = self.env.rollout_omega[:, 1]
            pitch_credit = 1.0 / (1.0 + (rates / 0.85).square())
            q = self.env.robot.data.joint_pos[:, self.env.ids]
            reported = self.env._reported_positions(q)
            leg_error = self.env._leg_offsets(reported).abs().amax(dim=1)
            leg_credit = 1.0 / (1.0 + (leg_error / 0.30).square())
            reserve = speed_credit * (0.4 + 0.3 * pitch_credit + 0.3 * leg_credit)
        approach=.04*reserve + .08*(self.dwell.float()/1000)
        return loaded*approach + .9*self.switch + 2*self.strict

    def counts(self):
        result=super().counts()
        for group,row in zip(("seated","bank"),self.outcome_counts.tolist()):
            result[group].update(zip(("ready100ms","board_handoffs","firmware_10s","qualified_stand10"),row))
        return result
