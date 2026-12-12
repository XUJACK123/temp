"""Train the missing lift segment with measured support states and full-seated rollouts."""
import argparse
import gc
import json
from pathlib import Path
import time

import torch

from fudan_recover_explore import HORIZON, SIDE_ORDER, collect, log_probability, update
from search_fudan_support_bridge import reached_starts, starts
from train_fudan_tail_first_v9 import (
    CONFIG, DEV, PARENT, PHYSICS, STARTS, TailEnv, action, audit_reward, digest, keeps, load_policy,
    prefix_bank, restore_prefix, review, save, save_json, setup, status,
)
from fit_fudan_lift_demonstrations import loaded_review


PROFILE = "sustain_real_transfer"


class SupportCurriculum(TailEnv):
    def __init__(self, factory, worlds, seed, cfg, banks, approach_only=False):
        self.curriculum_bank = None
        super().__init__(factory, worlds, seed, cfg, True)
        self.curriculum_bank = {k:torch.cat([b[k] for b in banks]).to(self.device) for k in banks[0]}
        self.curriculum_worlds = (self.ids // 3) % 4 == 3
        self.curriculum_lift_ticks = self.ids.new_zeros(())
        self.approach_only=approach_only
        self.approach_max=torch.zeros_like(self.peak)
        self.approach_paid=self.peak.new_zeros(())

    def prime_approach_reward(self,ids,known_share):
        wheels,_,_=self.e._contact_values()
        restored=torch.minimum(wheels.sum(1),1.-self.belly_force())[ids]
        baseline=torch.maximum(restored,known_share)+.018
        self.approach_max[ids]=((baseline-.52)/.15).clamp(0.,1.)
        self.sequence.best[ids,1]=((baseline-.40)/.15).clamp(0.,1.)

    def install_curriculum(self, ids):
        active = ids[self.curriculum_worlds[ids]]
        if len(active):
            choices = torch.randint(len(self.curriculum_bank["history"]) // 3,
                                    (len(active),), device=self.device, generator=self.rng)
            picks = choices*3+self.seat[active]
            self.restore(active,self.curriculum_bank,picks)
            self.sequence.times[active,:2] = 0
            self.horizon[active] = 300
            if self.approach_only:
                level=torch.where(choices<2,.5,.75)
                self.prime_approach_reward(active,level)

    def reset(self, ids):
        super().reset(ids)
        if self.curriculum_bank is not None:
            self.approach_max[ids]=0.
            self.install_curriculum(ids)

    def step(self, actions, horizon=None):
        reward, ended, timeout = super().step(actions,horizon)
        e = self.e
        wheel,belly,other = e._contact_values()
        loaded = (~self.done)&(e.phase>0)&~belly&~other&(wheel.amin(1)>=.12)&(wheel.sum(1)>=.55)
        lifted = loaded&(e._clearance()>=.003)&(self.sequence.times[:,1]>=0)
        self.curriculum_lift_ticks.add_((lifted & self.curriculum_worlds).sum())
        if not self.approach_only:
            return reward+.004*lifted,ended,timeout
        both=(~self.done)&(e.phase>0)&~other&(wheel.amin(1)>=.12)&(self.sequence.times[:,0]>=0)
        share=torch.minimum(wheel.sum(1),1.-self.belly_force())
        improvement=((share-.52)/.15).clamp(0.,1.)*both
        credit=(improvement-self.approach_max).clamp_min(0.)
        self.approach_max.add_(credit)
        self.approach_paid.add_(credit.sum())
        return reward+.24*credit+.004*lifted,ended,timeout


class FineSupportExploration:
    def __init__(self, env, guide):
        self.env=env
        self.guide=guide
        self.ids=(env.curriculum_worlds & ((env.ids//12)%2==0)).nonzero().flatten()

    def __call__(self, sample):
        obs=self.env.history[self.ids]
        fixed=self.guide(obs[:,-1],obs.flatten(1))
        result=sample.clone()
        result[self.ids]=.45*sample[self.ids]+.55*fixed
        return result


def choose_fit(path):
    payload=json.loads(path.read_text())
    rows=[r for r in payload["rounds"] if all(keeps(b) for b in r["seated"])]
    if not rows:
        return None
    def score(r):
        stable=[x for x in r["loaded"] if not x["stop_reason"]]
        return sum(x["lift_ms"]>=50 for x in stable),sum(x["lift_ms"] for x in stable)
    return Path(max(rows,key=score)["checkpoint"])


def replay_reward_proof(path, out):
    cases=json.loads(path.read_text())
    by_seat={}
    for batch in cases:
        for arm in batch:
            for seat,row in enumerate(arm,1):
                if not row["stop_reason"] and row["loaded_lift_ms"]>=50:
                    by_seat[seat]=max(by_seat.get(seat,0.),row["loaded_lift_ms"])
    save_json(out/"measured_stage_reward.json",dict(belly_contact_support_reward=0.,
              observed_lift_ms=by_seat,minimum_added_lift_rewards={s:.004*d/10. for s,d in by_seat.items()}))
    return len(by_seat)==3


@torch.no_grad()
def approach_review(factory, actor, banks):
    values=[]
    for index,snapshot in enumerate(banks):
        env=TailEnv(factory,3,656861+index,CONFIG[PROFILE],False)
        env.restore(env.ids,{k:v.to(env.device) for k,v in snapshot.items()},env.ids)
        avg=torch.zeros_like(env.peak)
        peak=avg.clone()
        for _ in range(125):
            env.step(action(actor,env),HORIZON)
            wheels,_,other=env.e._contact_values()
            known=(wheels.amin(1)>=.12)&~env.done&~other
            share = torch.minimum(wheels.sum(1),1.-env.belly_force()).clamp(0,1)
            avg.lerp_(torch.where(known,share,0.),.25)
            peak.copy_(peak.maximum(avg))
        values.extend(dict(share_pct=100*float(p),stop_reason=int(s)) for p,s in zip(peak,env.reason,strict=True))
        env.e.close()
    return values


@torch.no_grad()
def verify_static_reward(factory,cfg,banks,out):
    levels=[]
    for index,state in enumerate(banks):
        env=SupportCurriculum(factory,3,656941+index,cfg,banks,approach_only=True)
        env.restore(env.ids,{k:v.to(env.device) for k,v in state.items()},env.ids)
        env.sequence.times[:,:2]=0
        support=.50 if index < 2 else .75
        env.prime_approach_reward(env.ids,env.peak.new_full((3,),support))
        command=env.e.coordination_target_controller.action[:,SIDE_ORDER].clone()
        score=torch.zeros_like(env.peak)
        for _ in range(36):
            gained,_,_=env.step(command,HORIZON)
            score+=gained
        levels.append(dict(support=support,whole_reward=score.cpu().tolist(),
                           extra_approach_reward=.24*float(env.approach_paid),
                           lift_events=int(env.event_totals[2])))
        env.e.close()
    save_json(out/"static_snapshot_reward.json",levels)
    return all(max(x["whole_reward"])<=.05 and x["extra_approach_reward"]<=.018 and
               x["lift_events"]==0 for x in levels)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ("inputs","checkpoint","seated-guide","failure","support-probe","frontier","stitched","fit-review","out"):
        parser.add_argument("--"+n,type=Path,required=True)
    parser.add_argument("--worlds",type=int,default=98304)
    parser.add_argument("--seconds",type=float,default=900.)
    parser.add_argument("--approach-only",action="store_true")
    parser.add_argument("--approach-proof",type=Path)
    args=parser.parse_args()
    out=args.out/("round_15" if args.approach_only else "round_14")
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(656701)
    profile=CONFIG[PROFILE]
    if tuple(map(digest,(args.checkpoint,args.inputs/"wheel_plant.json",args.inputs/"starts.json"))) != (
            PARENT,PHYSICS,STARTS):
        raise RuntimeError("The frozen parent or nominal plant differs")
    source=args.seated_guide if args.approach_only else choose_fit(args.fit_review) or args.seated_guide
    if not replay_reward_proof(args.stitched,out):
        status(args.out,"support_reward_unverified")
        return
    if args.approach_only:
        measured=json.loads(args.approach_proof.read_text())
        best=[max(case["peak_support_percent"] for arm in batch for case in arm["cases"]) for batch in measured]
        if not all(p>52. for p in best):
            raise RuntimeError("Paired physics replay did not reach the proposed approach reward floor")
        save_json(out/"measured_approach_reward.json",dict(verified_snapshot_peaks=best,reward_start=52.,
                  initial_support_percent=50.))
        initial=starts(args.support_probe,.50)
        frontier=starts(args.support_probe,.75)
    else:
        initial=starts(args.support_probe)
        frontier=reached_starts(args.frontier,initial,out)
    with torch.cuda.stream(torch.cuda.Stream()):
        factory=setup(args.inputs,out)
        status(args.out,"reward_replay",worlds=args.worlds)
        if not audit_reward(factory,out,PROFILE,args.checkpoint,source,args.failure):
            status(args.out,"reward_requires_revision")
            return
        if args.approach_only and not verify_static_reward(factory,profile,initial+frontier,out):
            status(args.out,"support_snapshot_reward_rejected")
            return
        actor=load_policy(source)
        initial_actor=load_policy(source)
        parent=load_policy(args.checkpoint)
        baseline=approach_review(factory,initial_actor,initial) if args.approach_only else loaded_review(
                 factory,initial_actor,initial+frontier)
        save_json(out/"curriculum_start.json",dict(checkpoint=str(source),support=baseline,
                  nominal_fraction=.75,verified_support_fraction=.25,physical=PHYSICS))
        status(args.out,"warm_prefix",worlds=args.worlds)
        bank=prefix_bank(factory,actor,profile)
        env=SupportCurriculum(factory,args.worlds,656701,profile,initial+frontier,args.approach_only)
        restore_prefix(env,bank)
        env.install_curriculum(env.ids)
        del bank
        optimizer=actor.optimizers()
        for opt in optimizer:
            for group in opt.param_groups:
                group["lr"]=profile.lr
        exploration=FineSupportExploration(env,initial_actor)
        with torch.no_grad():
            actor.std.copy_(actor.std.new_tensor([1.20,1.20,1.17,1.20,1.20,1.17]))
        net=0.
        no=0
        speed=1.
        checked=False
        began=time.monotonic()
        while net<args.seconds:
            next_time=120. if not checked else args.seconds
            steps=max(6,min(40,round((next_time-net)/speed)))
            torch.cuda.synchronize()
            first=time.monotonic()
            data,sigma,_=collect(env,actor,steps,exploration_transform=exploration)
            if no==0:
                with torch.no_grad():
                    obs,hist,_,sample,_,previous=(x[:256] for x in data[:6])
                    drift=(log_probability(sample,actor(obs,hist),sigma)-previous).abs().max()
                    if drift>2.e-4:
                        raise RuntimeError("Exploration changed the stored PPO probability")
            frames=len(data[0])
            update(actor,optimizer,data,sigma,lr_cap=profile.lr,std_floor=1.10)
            del data,sigma
            torch.cuda.synchronize()
            used=time.monotonic()-first
            net+=used
            no+=1
            speed=.6*speed+.4*used/steps
            status(args.out,"training",net_seconds=net,update=no,worlds=args.worlds,frames_per_s=frames/used,
                   supported_lift_ticks=int(env.curriculum_lift_ticks),approach_rewards=float(env.approach_paid),
                   events=env.event_totals.tolist())
            if not checked and time.monotonic()-began>=118.:
                checked=True
                save(out,"probe_02.pt",actor,optimizer,no,net)
                status(args.out,"probe_review",net_seconds=net,worlds=args.worlds)
                nominal=review(factory,[parent,actor],DEV,36)
                early_pass=all(keeps(b) for b in nominal)
                if args.approach_only:
                    physical=approach_review(factory,actor,initial)
                    more=sum(p["share_pct"] >= b["share_pct"]+.8 and p["share_pct"]>=52. and
                             not p["stop_reason"] for p,b in zip(physical,baseline,strict=True)) >= 2
                else:
                    physical=loaded_review(factory,actor,initial+frontier)
                    more=sum(r["lift_ms"]>=50 and not r["stop_reason"] for r in physical) > sum(
                        r["lift_ms"]>=50 and not r["stop_reason"] for r in baseline)
                direct=any(b["rows"][1]["transfer"]>0 for b in nominal)
                decision=early_pass and (more or direct)
                save_json(out/"probe.json",dict(net_seconds=net,continue_training=decision,nominal=nominal,
                          supported=physical,baseline=baseline,early_pass=early_pass,full_transfer=direct))
                if not decision:
                    env.e.close()
                    status(args.out,"shortened",net_seconds=net,worlds=args.worlds,reason="verification_did_not_improve")
                    return
        env.e.close()
        del env
        gc.collect()
        torch.cuda.empty_cache()
        save(out,"final.pt",actor,optimizer,no,net)
        status(args.out,"held_review",net_seconds=net,worlds=args.worlds)
        batches=review(factory,[parent,actor],(656721,656723),72,decisions_after_enable=1500)
        qualified=all(keeps(b) and b["rows"][1]["transfer"]>=6 and b["rows"][1]["lift"]>=2 for b in batches)
        save_json(out/"held.json",dict(qualified=qualified,profile=PROFILE,net_seconds=net,batches=batches,
                                      late_lift_bonus=.004))
    status(args.out,"qualified_for_long" if qualified else "frozen_unmet",net_seconds=net,qualified=qualified)


if __name__=="__main__":
    main()
