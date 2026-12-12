"""Train and freeze-review the tail-first seated recovery on board-field."""
import argparse
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
from pathlib import Path
import time

import torch
import warp as wp

from board_field_env import setup
from fudan_hip_guide import HipKneeExploration
from fudan_recover_explore import RecoverEnv, collect, HORIZON, log_probability, update
from train_board_field import save_checkpoint
from train_fudan_recover import counters, load_policy, vary_seated_starts
from train_pure_rl import save_json

PHYSICS = "b9047928835fa5a90c629601dc31fdb1eb2f6e7e40cbd720dc38bc5424a618bd"
STARTS = "72339472b6eb75740bc8ddacb5743fb2b7c81902fd059b0d35e9a76165b9ff37"
PARENT = "dd6fce4982ecc7c2d658e14a2c2b119730a268d4ac39e6f502d2b5e86543ced4"
DEV = (654211, 654237)
TERMS = ("tail_advance","load_transfer","front_rise","milestones","loaded_stability","weak_wheel","axle_approach",
         "front_recovery_with_load","sustained_transfer_progress")


@dataclass(frozen=True)
class Reward:
    tail: float = .07
    transfer: float = .22
    front: float = .35
    weak: float = .04
    lr: float = .00010
    geometry: float = 0.
    weak_rate: float = .00035
    recovery: float = 0.
    leg_std: float = 1.10
    wheel_std: float = 1.10
    std_floor: float = 1.
    short_min: int = 320
    short_max: int = 420
    exploration_hold_steps: int = 0
    exploration_bias_std: float = 0.
    sustained_transfer_budget: float = 0.


CONFIG = {"ordered": Reward(), "hold_wheels": Reward(.055,.25,.35,.18,.00007),
          "unload_first": Reward(.04,.38,.32,.10,.00010), "front_after_load": Reward(.045,.19,.60,.08,.00010),
          "axle_approach": Reward(.04,.32,.42,.08,.00010,.22,.00055),
          "axle_approach_keep_tail": Reward(.06,.30,.42,.10,.00008,.34,.00075),
          "front_recovery": Reward(.045,.30,.45,.065,.00009,.10,.00045,.28),
          "front_recovery_more": Reward(.035,.37,.45,.060,.00012,.07,.00045,.42),
          "explore_transfer": Reward(.045,.40,.48,.07,.00010,.07,.00040,.19,
                  leg_std=1.28,wheel_std=1.17,std_floor=1.10,short_min=500,short_max=750),
          "explore_held": Reward(.045,.40,.48,.07,.00010,.07,.00040,.19,
                  leg_std=1.12,wheel_std=1.12,std_floor=1.10,short_min=500,short_max=750,
                  exploration_hold_steps=12,exploration_bias_std=.65),
          "sustain_real_transfer": Reward(.045,.40,.48,.045,.00010,.07,.00030,.19,
                  leg_std=1.20,wheel_std=1.17,std_floor=1.10,short_min=500,short_max=750,
                  sustained_transfer_budget=.12)}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def status(out, stage, **row):
    item = dict(stage=stage, unix=time.time(), **row)
    save_json(out/"status.json",item)
    print(json.dumps(item,ensure_ascii=False),flush=True)


def height_points(e):
    w,x,y,z=e.qpos[:,3:7].unbind(1)
    delta=.58*(x*z-w*y)
    center=e.qpos[:,2]-.1*(1.-2.*(x.square()+y.square()))
    return torch.stack((center-delta,center+delta),1)


class Sequence:
    def __init__(self, sample, config):
        n=len(sample)
        self.config=config
        self.origin=sample.new_zeros((n,2))
        self.best=sample.new_zeros((n,4))
        self.streak=sample.new_zeros((n,5),dtype=torch.long)
        self.times=torch.full_like(self.streak,-1)
        self.dual_max=torch.zeros_like(self.streak[:,0])
        self.filtered=sample.new_zeros((n,3))
        self.share_best=sample.new_zeros(n)
        self.height_best=sample.new_zeros(n)
        self.weak_paid=sample.new_zeros(n)
        self.axle_anchor=sample.new_zeros(n)
        self.axle_recent=sample.new_zeros(n)
        self.axle_best=sample.new_zeros(n)
        self.axle_primed=sample.new_zeros(n,dtype=torch.bool)
        self.front_anchor=sample.new_zeros(n)
        self.front_marked=sample.new_zeros(n,dtype=torch.bool)
        self.front_best=sample.new_zeros(n)
        self.transfer_ticks=sample.new_zeros(n)
        self.transfer_paid=sample.new_zeros(n)

    def data(self):
        return {name:value for name,value in vars(self).items() if isinstance(value,torch.Tensor)}

    def reset(self, ids):
        for name,value in self.data().items():
            value[ids]=-1 if name=="times" else 0

    def anchor(self, ids, points, wheels, belly):
        self.origin[ids]=points[ids]
        self.filtered[ids]=torch.column_stack((wheels,belly))[ids]

    def track(self, valid, points, wheels, contact, belly, clearance, gap, rate, ms, axle_distance=None):
        rear,front=(points-self.origin).unbind(1)
        weak=wheels.amin(1)
        total=wheels.sum(1)
        both=valid&(weak>=.12)&(gap<=.003)
        self.filtered.copy_(torch.where(valid[:,None],
                            self.filtered.lerp(torch.column_stack((wheels,belly)),.25),self.filtered))
        share=torch.minimum(self.filtered[:,:2].sum(1),1.-self.filtered[:,2])
        tail=both&(rear>=.020)
        shifted=both&(self.times[:,0]>=0)&(total>=.50)&(belly<=.50)
        supported=both&(self.times[:,1]>=0)&(total>=.55)&~contact
        lift=supported&(clearance>=.003)&(front>=0.)
        active=torch.column_stack((tail,shifted,lift,both,supported&(clearance>=.005)&(front>=0.)))
        self.streak.copy_(torch.where(active,self.streak+1,0))
        earned=(self.streak>=6)&(self.times<0)
        self.times.copy_(torch.where(earned,ms[:,None],self.times))
        self.dual_max.copy_(self.dual_max.maximum(self.streak[:,3]))
        self.share_best.copy_(self.share_best.maximum(torch.where(
            both&(self.times[:,0]>=0),share,0.)))
        self.height_best.copy_(self.height_best.maximum(torch.where(valid,clearance,0.)))
        near=(1.-gap.clamp_min(0.)/.020).clamp(0.,1.)
        weak_quality=(weak/.12).clamp(0.,1.)
        # Credit the upward rear movement only while the lighter tyre is carrying.
        tail_value=(rear/.020).clamp(0.,1.)*near*((weak-.020)/.10).clamp(0.,1.)*valid
        transfer=((share-.40)/.15).clamp(0.,1.)*both*(self.times[:,0]>=0)
        # Credit the front only after transfer and actual clearance. A nose dip
        # during the earlier pivot cannot itself collect front-rise reward.
        lift_q=((clearance-.001)/.009).clamp(0.,1.)
        front_q=((front+.002)/.012).clamp(0.,1.)
        rising=torch.minimum(lift_q,front_q)*both*(self.times[:,1]>=0)
        progress=torch.stack((tail_value,transfer,rising,weak_quality*near*(rear>=.010)*valid),1)
        delta=(progress-self.best).clamp_min(0.)
        self.best.add_(delta)
        extra_weak=(self.config.weak_rate*weak_quality*near*(rear>=.015)*both).minimum(
                    (self.config.weak-self.weak_paid).clamp_min(0))
        self.weak_paid.add_(extra_weak)
        geometry_credit=torch.zeros_like(weak)
        if axle_distance is not None:
            stage=both&(self.times[:,0]>=0)&(rear>=.017)
            first=stage&~self.axle_primed
            self.axle_anchor.copy_(torch.where(first,axle_distance,self.axle_anchor))
            self.axle_recent.copy_(torch.where(first,axle_distance,self.axle_recent))
            self.axle_primed |= first
            self.axle_recent.copy_(torch.where(stage,self.axle_recent.lerp(axle_distance,.25),self.axle_recent))
            advance=((self.axle_anchor-self.axle_recent-.004)/.070).clamp(0.,1.)*stage
            geometry_credit=(advance-self.axle_best).clamp_min(0.)
            self.axle_best.add_(geometry_credit)
        committed=both&(self.times[:,0]>=0)&(rear>=.015)
        first_front=committed&~self.front_marked
        self.front_anchor.copy_(torch.where(first_front,front,self.front_anchor))
        self.front_marked |= first_front
        # A small front recovery can be learned before the formal 50% milestone.
        # Keep both wheels loaded and the tail up, and require some true load transfer.
        recovering=((front-self.front_anchor-.0015)/.016).clamp(0.,1.)
        load_quality=((share-.40)/.10).clamp(0.,1.)
        frontier=recovering*load_quality*committed
        frontier_credit=(frontier-self.front_best).clamp_min(0.)
        self.front_best.add_(frontier_credit)
        transfer_credit = torch.zeros_like(weak)
        if self.config.sustained_transfer_budget:
            held = committed & (share >= .445)
            self.transfer_ticks.copy_(torch.where(held, self.transfer_ticks + 1, 0.))
            credit_per_step = .0018 * ((share - .44) / .06).clamp(0., 1.)
            remaining = (self.config.sustained_transfer_budget - self.transfer_paid).clamp_min(0.)
            continuity = (self.transfer_ticks / 5.).clamp(0., 1.)
            transfer_credit = (credit_per_step * continuity).minimum(remaining)
            self.transfer_paid.add_(transfer_credit)
        milestone=(earned[:,0]*.025+earned[:,1]*.085+earned[:,2]*.18+earned[:,4]*.16)
        return torch.stack((self.config.tail*delta[:,0],self.config.transfer*delta[:,1],
               self.config.front*delta[:,2],milestone,.0011*lift*(-rate.square().sum(1)).exp(),
               .25*self.config.weak*delta[:,3]+extra_weak,self.config.geometry*geometry_credit,
               self.config.recovery*frontier_credit,transfer_credit),1),earned


class TailEnv(RecoverEnv):
    def __init__(self, factory, n, seed, config, training):
        self.training=training
        self.config=config
        super().__init__(factory,n,seed)
        self.sequence=Sequence(self.peak,config)
        self.axle_com=wp.to_torch(self.e.data.subtree_com)[:,self.e.wheel_plant.base,:2]
        self.reward_totals=self.peak.new_zeros(len(TERMS))
        self.event_totals=self.ids.new_zeros(5)
        self.reset(self.ids)

    def reset(self, ids):
        super().reset(ids)
        if self.training:
            short=ids[(ids//3)%4!=3]
            self.horizon[short]=torch.randint(self.config.short_min,self.config.short_max+1,
                                               (len(short),),device=self.device,generator=self.rng)
            self.horizon[ids[(ids//3)%4==3]]=1500
        if hasattr(self,"sequence"):
            self.sequence.reset(ids)

    def step(self, actions, horizon=None):
        e=self.e
        before=(e.phase>0)&~self.done
        fresh=(before&(self.elapsed==0)).nonzero().flatten()
        if fresh.numel():
            wheel,_,_=e._contact_values()
            self.sequence.anchor(fresh,height_points(e),wheel,self.belly_force())
        _,ended,timeout=super().step(actions,horizon)
        wheel,contact,other=e._contact_values()
        clearance=e._clearance()
        distance=None
        if self.sequence.config.geometry or not self.training:
            p=e.wheel_plant
            heading=p.xmat[:,p.base,:2,0]
            heading=heading/heading.norm(dim=1,keepdim=True).clamp_min(1e-6)
            axle=p.geom_pos[:,p.wheels,:2].mean(1)
            distance=((self.axle_com-axle)*heading).sum(1).abs()
        terms,earned=self.sequence.track(before&~ended&~other,height_points(e),wheel,contact,self.belly_force(),
                   clearance,self.wheel_ground_gap().amax(1),e.qvel[:,3:5],self.elapsed*10,distance)
        self.last_terms=terms
        self.reward_totals.add_(terms.sum(0))
        self.event_totals.add_(earned.sum(0))
        # Gradually recover the established standing reward after loaded lift.
        restore_weight=((clearance-.015)/.065).clamp(0.,1.)*(self.sequence.times[:,2]>=0)*(
                    before&~ended&~contact&~other&(wheel.amin(1)>=.12)&(wheel.sum(1)>=.55))
        self.masked_reward.mul_(restore_weight[:,None])
        return terms.sum(1)+self.masked_reward.sum(1),ended,timeout

    def belly_force(self):
        e=self.e
        return (e.contacts.data.net_forces_w[:,e.belly_contact,2]/e.weight).clamp_min(0.)


def action(policy, env):
    return policy.targets(policy(env.history[:,-1],env.history.flatten(1)))


class SustainedExploration:
    """Hold a sampled target offset through several lower-level PD updates."""

    def __init__(self, env, seed):
        self.env = env
        self.steps = env.config.exploration_hold_steps
        self.sigma = env.config.exploration_bias_std
        self.block = torch.full_like(env.elapsed, -1)
        self.offset = torch.zeros_like(env.latest)
        self.rng = torch.Generator(device=env.device).manual_seed(seed)

    def __call__(self, sample):
        elapsed = self.env.elapsed
        active = (elapsed >= 84) & (elapsed < 320) & (self.env.e.phase > 0) & ~self.env.done
        block = torch.where(active, (elapsed - 84) // self.steps, -1)
        refresh = active & (block != self.block)
        draw = torch.randn(self.offset.shape, device=self.offset.device,
                           dtype=self.offset.dtype, generator=self.rng)
        self.offset.copy_(torch.where(refresh[:, None], self.sigma * draw, self.offset))
        self.block.copy_(block)
        return sample + self.offset * active[:, None]


@torch.no_grad()
def prefix_bank(factory, policy, config):
    env=TailEnv(factory,144,654071,config,False)
    vary_seated_starts(env,654071,None)
    env.forward()
    wait=int(env.e.pre_enable_wait.max())
    snapshots=[]
    for tick in range(wait+145):
        env.step(action(policy,env),HORIZON)
        if tick>=wait-22 and tick%13==0:
            row=dict(env.capture(env.ids))
            row.update({"counter."+k:v.clone() for k,v in counters(env).items() if v.ndim and len(v)==env.n})
            row.update({"seq."+k:v.clone() for k,v in env.sequence.data().items()})
            snapshots.append(row)
    env.e.close()
    return {k:torch.cat([row[k] for row in snapshots]) for k in snapshots[0]}


@torch.no_grad()
def restore_prefix(env, bank):
    saved=env.horizon.clone()
    picks=env.seat+3*torch.randint(len(bank["history"])//3,(env.n,),device=env.device,generator=env.rng)
    if env.sequence.config.recovery:
        for seat in range(3):
            eligible=(bank["seq.times"][:,0]>=0)&(bank["seq.times"][:,1]<0)&(
                        torch.arange(len(bank["history"]),device=env.device)%3==seat)
            pool=eligible.nonzero().flatten()
            selected=env.ids[(env.seat==seat)&((env.ids//3)%4<2)]
            if len(pool):
                picks[selected]=pool[torch.randint(len(pool),(len(selected),),device=env.device,generator=env.rng)]
    env.restore(env.ids,bank,picks)
    for k,v in counters(env).items():
        if "counter."+k in bank:
            v.copy_(bank["counter."+k][picks])
    for k,v in env.sequence.data().items():
        v.copy_(bank["seq."+k][picks])
    env.horizon.copy_(saved)


def self_check(out, conf):
    model=Sequence(torch.zeros(5),conf)
    begin=torch.zeros((5,2))
    w0=torch.full((5,2),.03)
    model.anchor(torch.arange(5),begin,w0,torch.full((5,),.94))
    totals=torch.zeros(5)
    for k in range(100):
        tail=torch.tensor([0.,.065,.030,.030,.030])
        front=torch.tensor([0.,-.030,-.008,-.006,.010 if k>45 else -.006])
        w=torch.tensor([[.03,.03],[.30,0.],[.21,.22],[.27,.27],[.31,.30]]) if k>20 else torch.tensor(
                       [[.03,.03],[.30,0.],[.21,.22],[.21,.22],[.21,.22]])
        belly=1.-w.sum(1)
        if k>45:
            belly[-1]=0.
        height=torch.tensor([.001,.001,.001,.001,.006 if k>45 else .001])
        r,_=model.track(torch.ones(5,dtype=torch.bool),torch.column_stack((tail,front)),w,belly>.03,belly,
                   height,torch.zeros(5),torch.zeros(5,2),torch.full((5,),k*10))
        totals+=r.sum(1)
    if not ((totals[:2]==0).all() and (totals[2:].diff()>0).all() and model.times[4,2]>=0):
        raise RuntimeError(f"Tail-first reward preflight failed: {totals.tolist()} {model.times.tolist()}")
    save_json(out/"reward_preflight.json",dict(scores=dict(zip(
        ("still","tall_tail_one_wheel","tail_two_wheels","load_transfer","front_and_belly_lift"),totals.tolist(),strict=True)),
        event_ms=model.times.tolist()))


@torch.no_grad()
def audit_reward(factory, out, profile, parent, entry, failure):
    """Score deterministic physics traces before allocating PPO worlds."""
    config=CONFIG[profile]
    self_check(out, config)
    policies=(None,load_policy(parent),load_policy(entry),load_policy(failure) if failure else load_policy(parent))
    labels=("zero_output_seated","initial_tail_policy","round_entry","right_wheel_loss_policy")
    n=36
    source=TailEnv(factory,n,654173,config,False)
    vary_seated_starts(source,654173,None)
    source.forward()
    root=source.capture(source.ids)
    steps=int(source.e.pre_enable_wait.max())+200
    source.e.close()
    env=TailEnv(factory,n*len(labels),654173,config,False)
    env.restore(env.ids,root,env.ids%n)
    e=env.e
    e.coordination_target_controller.mask[:n]=False
    totals=e.drive.new_zeros((env.n,len(TERMS)))
    whole=e.drive.new_zeros(env.n)
    forbidden_credit=e.drive.new_zeros(len(TERMS))
    no_load_ticks=e.drive.new_zeros(env.n,dtype=torch.long)
    tail_peak=e.drive.new_zeros(env.n)
    for _ in range(steps):
        was_active=(e.phase>0)&~env.done
        targets=[]
        for i,policy in enumerate(policies):
            h=env.history[i*n:(i+1)*n]
            targets.append(torch.zeros_like(e.drive[:n]) if policy is None else policy.targets(policy(h[:,-1],h.flatten(1))))
        reward,ended,_=env.step(torch.cat(targets),HORIZON)
        wheel,_,_=e._contact_values()
        change=height_points(e)-env.sequence.origin
        valid=was_active&~ended
        tail_peak.copy_(tail_peak.maximum(torch.where(valid,change[:,0],0.)))
        no_load=valid&(wheel.amin(1)<=.020)
        no_load_ticks.add_(no_load.long())
        forbidden_credit+=env.last_terms[no_load].sum(0)
        totals+=env.last_terms
        whole+=reward
    signals=whole.reshape(len(labels),n).cpu()
    terms=totals.reshape(len(labels),n,len(TERMS)).cpu()
    event=env.sequence.times.reshape(len(labels),n,5).cpu()
    min_clearance=env.sequence.height_best.reshape(len(labels),n).cpu()
    no_load_cpu=no_load_ticks.reshape(len(labels),n).cpu()
    tail_peak=tail_peak.reshape(len(labels),n).cpu()
    env.e.close()
    grouped={}
    failures=[]
    for i,name in enumerate(labels):
        grouped[name]=dict(mean=float(signals[i].mean()),by_seat_p50=[float(signals[i,j::3].median()) for j in range(3)],
              terms=dict(zip(TERMS,terms[i].mean(0).tolist(),strict=True)),
              events=(event[i]>=0).sum(0).tolist(),max_tail_mm=float(tail_peak[i].max())*1000,
              max_belly_mm=float(min_clearance[i].max())*1000,no_load_frames=int(no_load_cpu[i].sum()))
    for seat in range(3):
        idle=signals[0,seat::3]
        moving=signals[1,seat::3]
        if idle.max()>.022 or float(moving.median()) <= float(idle.median())+.012:
            failures.append(f"pose {seat+1} stationary score competes with verified tail motion")
    if forbidden_credit.abs().max() > 1e-6:
        failures.append("progress reward was credited during near-zero single wheel load")
    save_json(out/"reward_replay.json",dict(passed=not failures,profile=profile,seed=654173,n_per_arm=n,
              groups=grouped,invalid_advance=forbidden_credit.tolist(),reasons=failures,
              lifted_trace_available=any(g["events"][2]>0 for g in grouped.values())))
    return not failures


@torch.no_grad()
def review(factory, models, seeds, count, *, decisions_after_enable=200):
    rows=[]
    for seed in seeds:
        src=TailEnv(factory,count,seed,CONFIG["ordered"],False)
        vary_seated_starts(src,seed,None)
        src.forward()
        initial=src.capture(src.ids)
        wait=int(src.e.pre_enable_wait.max())
        src.e.close()
        env=TailEnv(factory,count*len(models),seed,CONFIG["ordered"],False)
        env.restore(env.ids,initial,env.ids%count)
        for _ in range(wait+decisions_after_enable):
            decisions=[]
            for i,policy in enumerate(models):
                h=env.history[i*count:(i+1)*count]
                decisions.append(policy.targets(policy(h[:,-1],h.flatten(1))))
            env.step(torch.cat(decisions),HORIZON)
        batch=[]
        for i in range(len(models)):
            s=slice(i*count,(i+1)*count)
            times=env.sequence.times[s].cpu()
            supports=(env.sequence.dual_max[s]-1).clamp_min(0).cpu()*10
            stops=(env.reason[s].cpu() & 1)!=0
            batch.append(dict(n=count,tail=int((times[:,0]>=0).sum()),transfer=int((times[:,1]>=0).sum()),
               lift=int((times[:,2]>=0).sum()),lift5=int((times[:,4]>=0).sum()),
               dual_p50_ms=float(supports.float().quantile(.5)),share_mean=float(env.sequence.share_best[s].mean())*100,
               axle_approach_mean_mm=float(env.sequence.axle_best[s].mean())*70,
               recovery_mean=float(env.sequence.front_best[s].mean()),
               max_clearance_mm=float(env.sequence.height_best[s].max())*1000, hip=int(stops.sum()),
               time_ms=times.tolist(),tail_cases=(times[:,0]>=0).tolist(),transfer_cases=(times[:,1]>=0).tolist(),
               lift_cases=(times[:,2]>=0).tolist(),seat=[dict(tail=int((times[j::3,0]>=0).sum()),
               transfer=int((times[j::3,1]>=0).sum()),lift=int((times[j::3,2]>=0).sum())) for j in range(3)]))
        env.e.close()
        rows.append(dict(seed=seed,review_horizon_ms=10*decisions_after_enable,rows=batch))
    return rows


def keeps(batch):
    a,b=batch["rows"]
    old=torch.tensor(a["tail_cases"])
    new=torch.tensor(b["tail_cases"])
    return int((old&new).sum())>=.90*int(old.sum()) and b["hip"]<=a["hip"]


def direction(check, hits, profile):
    if not all(keeps(b) for b in check):
        return "tail_regression"
    delta=sum(b["rows"][1]["share_mean"]-b["rows"][0]["share_mean"] for b in check)/len(check)
    land=sum(b["rows"][1]["lift"]-b["rows"][0]["lift"] for b in check)
    transfer=sum(b["rows"][1]["transfer"]-b["rows"][0]["transfer"] for b in check)
    if land>0 or transfer>0 or delta>=.60 or (hits[1]>=6 and delta>=-.20):
        return "ordered_progress"
    axle=sum(b["rows"][1]["axle_approach_mean_mm"]-b["rows"][0]["axle_approach_mean_mm"]
             for b in check)/len(check)
    if CONFIG[profile].geometry and axle>=4 and delta>=-.40:
        return "axle_progress"
    recovery=sum(b["rows"][1]["recovery_mean"]-b["rows"][0]["recovery_mean"]
                 for b in check)/len(check)
    if CONFIG[profile].recovery and recovery>=.035 and delta>=-.30:
        return "front_progress"
    return "need_more_transfer"


def save(out, name, actor, optimizer, update_no, net):
    path=out/name
    save_checkpoint(path,dict(model=actor.state_dict(),optimizers=[o.state_dict() for o in optimizer],
                    update=update_no, net_seconds=net,physical=PHYSICS,parent=PARENT))
    return path


def train_round(out,factory,parent,source,failure,name,worlds,number,sustain_probe,hip_guide,hip_reference,net_limit,resume_optimizer,probe_decisions,held_decisions):
    target=out/f"round_{number:02d}"
    target.mkdir(exist_ok=True)
    cfg=CONFIG[name]
    status(out,"reward_replay",round=number,profile=name,worlds=worlds)
    if not audit_reward(factory,target,name,parent,source,failure):
        return dict(stage="reward_rejected",reason="physical_replay_score_order",profile=name)
    status(out,"warm_prefix",round=number,profile=name,worlds=worlds)
    start_actor=load_policy(source)
    bank=prefix_bank(factory,start_actor,cfg)
    env=TailEnv(factory,worlds,654101+number,cfg,True)
    restore_prefix(env,bank)
    del bank
    exploration = SustainedExploration(env, 655101 + number) if cfg.exploration_hold_steps else None
    if hip_guide is not None:
        exploration = HipKneeExploration(env, load_policy(hip_reference or source), hip_guide / "target_estimates.json",
                                         hip_guide / "pose_arms.json")
    opt=start_actor.optimizers()
    for o in opt:
        for g in o.param_groups:
            g["lr"]=cfg.lr
    if resume_optimizer:
        saved=torch.load(source,map_location="cpu",weights_only=True)
        for optimizer,previous in zip(opt,saved["optimizers"],strict=True):
            optimizer.load_state_dict(previous)
        del saved
    else:
        with torch.no_grad():
            start_actor.std.copy_(start_actor.std.new_tensor([
                cfg.leg_std,cfg.leg_std,cfg.wheel_std,cfg.leg_std,cfg.leg_std,cfg.wheel_std]))
    reference=load_policy(parent)
    net=0.
    updates=0
    update_speed=1.51
    checked=False
    milestone=300
    abort_reason=None
    began=time.monotonic()
    while net<net_limit:
        next_point=120. if not checked else net_limit
        window=max(6,min(32 if not checked else 48,round((next_point-net)/update_speed)))
        torch.cuda.synchronize()
        begin=time.monotonic()
        data,std,_=collect(env,start_actor,window,exploration_transform=exploration)
        if len(data[0])<4:
            raise RuntimeError("No active decisions after seated prefix restore")
        if updates==0:
            with torch.no_grad():
                obs,hist,_,sample,_,old=(a[:256] for a in data[:6])
                if (log_probability(sample,start_actor(obs,hist),std)-old).abs().max()>2.e-4:
                    raise RuntimeError("First PPO probability did not match")
        result=update(start_actor,opt,data,std,lr_cap=cfg.lr,std_floor=cfg.std_floor)
        torch.cuda.synchronize()
        used=time.monotonic()-begin
        net+=used
        updates+=1
        update_speed=.6*update_speed+.4*used/window
        frames=len(data[0])
        del data,std
        events=env.event_totals.tolist()
        status(out,"training",round=number,profile=name,windows=window,worlds=worlds,
               net_seconds=net,update=updates,frames=frames,frames_per_s=frames/used,events=events,
               phase_by_seat=env.actions_taken.tolist(),rewards=dict(zip(TERMS,env.reward_totals.tolist(),strict=True)),
               lr=result["lr"],std=result["std"],eta=time.time()+max(0,net_limit-net))
        wall=time.monotonic()-began
        if not checked and wall>=118.:
            checked=True
            save(target,"probe_02.pt",start_actor,opt,updates,net)
            status(out,"probe_review",round=number,worlds=worlds,net_seconds=net,profile=name)
            seen=review(factory,[reference,start_actor],DEV,36,decisions_after_enable=probe_decisions)
            verdict=direction(seen,events,name)
            decision="retain_and_explore" if sustain_probe and verdict=="need_more_transfer" else verdict
            save_json(target/"probe.json",dict(net_seconds=net,wall_seconds=wall,verdict=verdict,batches=seen,
                      decision=decision,events=events,profile=name,threshold_seconds=120))
            if decision not in ("ordered_progress","axle_progress","front_progress","retain_and_explore"):
                abort_reason=verdict
                break
        if net>=milestone:
            save(target,f"minute_{milestone//60:02}.pt",start_actor,opt,updates,net)
            milestone+=300
    env.e.close()
    del env
    gc.collect()
    torch.cuda.empty_cache()
    if abort_reason:
        return dict(stage="shortened",reason=abort_reason,net_seconds=net,profile=name)
    checkpoint=save(target,"final.pt",start_actor,opt,updates,net)
    seeds=(654300+10*number+1,654300+10*number+3)
    status(out,"held_review",round=number,worlds=worlds,net_seconds=net,profile=name,seeds=seeds)
    frozen=review(factory,[reference,start_actor],seeds,72,decisions_after_enable=held_decisions)
    qualified=all(keeps(b) and b["rows"][1]["transfer"]>=6 and b["rows"][1]["lift"]>=2 for b in frozen)
    gate=dict(qualified=qualified, net_seconds=net, profile=name,order=("tail","transfer","lift"))
    save_json(target/"held.json",dict(batches=frozen,**gate))
    return dict(stage="qualified" if qualified else "frozen_unmet",checkpoint=str(checkpoint),
                batches=frozen,**gate)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for item in ("inputs","checkpoint","out"):
        parser.add_argument("--"+item,type=Path,required=True)
    parser.add_argument("--worlds",type=int,default=98304)
    parser.add_argument("--rounds",type=int,default=4)
    parser.add_argument("--first-profile",choices=CONFIG,default="ordered")
    parser.add_argument("--seed-policy",type=Path)
    parser.add_argument("--failure-policy",type=Path)
    parser.add_argument("--round-offset",type=int,default=0)
    parser.add_argument("--sustain-probe",action="store_true")
    parser.add_argument("--hip-guide",type=Path)
    parser.add_argument("--hip-reference",type=Path)
    parser.add_argument("--net-seconds",type=float,default=900.)
    parser.add_argument("--resume-optimizer",action="store_true")
    parser.add_argument("--probe-decisions",type=int,default=200)
    parser.add_argument("--held-decisions",type=int,default=1500)
    args=parser.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    if tuple(map(digest,(args.checkpoint,args.inputs/"wheel_plant.json",args.inputs/"starts.json"))) != (
            PARENT,PHYSICS,STARTS):
        raise RuntimeError("Frozen parent, physics or seated starts differ")
    torch.set_num_threads(1)
    torch.manual_seed(654071)
    self_check(out, CONFIG[args.first_profile])
    save_json(out/"manifest.json",dict(physics=PHYSICS,starts=STARTS,initial=PARENT,worlds=args.worlds,
              seconds=args.net_seconds,probe_seconds=120,review_horizon_ms=args.probe_decisions*10,held_horizon_ms=args.held_decisions*10,sustain_probe=args.sustain_probe,hip_guide=str(args.hip_guide) if args.hip_guide else None,
              config={k:asdict(v) for k,v in CONFIG.items()}))
    with torch.cuda.stream(torch.cuda.Stream()):
        factory=setup(args.inputs,out)
        name=args.first_profile
        source=args.seed_policy or args.checkpoint
        results=[]
        for number in range(args.round_offset+1,args.round_offset+args.rounds+1):
            result=train_round(out,factory,args.checkpoint,source,args.failure_policy,name,args.worlds,number,args.sustain_probe,args.hip_guide,args.hip_reference,args.net_seconds,args.resume_optimizer,args.probe_decisions,args.held_decisions)
            results.append(dict(round=number,**result))
            save_json(out/"campaign.json",results)
            if result["stage"]=="qualified":
                status(out,"qualified_for_long",round=number,worlds=args.worlds,
                       checkpoint=result["checkpoint"])
                return
            if result["stage"]=="reward_rejected":
                status(out,"reward_requires_revision",round=number,worlds=args.worlds,profile=name)
                return
            if result["stage"]=="shortened":
                next_profile={
                    "ordered":"hold_wheels","hold_wheels":"unload_first",
                    "unload_first":"front_after_load","front_after_load":"hold_wheels",
                    "axle_approach":"axle_approach_keep_tail","axle_approach_keep_tail":"unload_first",
                    "front_recovery":"front_recovery_more","front_recovery_more":"hold_wheels",
                    "explore_transfer":"front_recovery",
                    "explore_held":"front_recovery",
                    "sustain_real_transfer":"front_recovery",
                }
                name=next_profile[name] if CONFIG[name].geometry else (
                    "hold_wheels" if result["reason"]=="tail_regression" and name!="hold_wheels" else next_profile[name])
            else:
                if all(keeps(b) for b in result["batches"]) and sum(
                        b["rows"][1]["transfer"]-b["rows"][0]["transfer"] for b in result["batches"])>0:
                    source=Path(result["checkpoint"])
                    name="front_after_load"
                else:
                    name="unload_first" if name!="unload_first" else "hold_wheels"
                if not all(keeps(b) for b in result["batches"]):
                    name="hold_wheels"
        status(out,"round_budget_ended",rounds=args.rounds,qualified=False,worlds=args.worlds)


if __name__=="__main__":
    main()
