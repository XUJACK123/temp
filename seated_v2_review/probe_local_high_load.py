"""Event-aligned contact-state replay and rewards for the 45% and 50% load plateaus."""
import argparse
from collections import deque
from dataclasses import replace
import itertools
from pathlib import Path

import torch

from fudan_recover import SIDE_ORDER
from probe_local_support_loss import initial
from train_local_support_duration import DurationEnv, CONFIG, read, tail

PARENT = "bb3357528aa0bfe27bbbca4bcf33acb5cd368d3e3d5ab06591d164dcb1db5942"
STUDY = (661309,661327)
TRAIN_SEED = 664031
TICKS = 6  # six observations span 50 ms


class LoadBandEnv(DurationEnv):
    reward_config = replace(CONFIG, transfer=.055, weak=.020, lr=.000035)

    def __init__(self,*args):
        super().__init__(*args)
        self.band_ticks = self.ids.new_zeros((self.n,2))
        self.band_best = torch.zeros_like(self.band_ticks)
        self.band_pay_totals = self.peak.new_zeros(3)

    def reset(self, ids):
        super().reset(ids)
        # The parent reset restores curriculum worlds, including the band histories.
        if hasattr(self,"band_ticks"):
            fresh = ids if self.bank is None else ids[(ids//3)%4 != 0]
            self.band_ticks[fresh] = self.band_best[fresh] = 0

    def state_fields(self):
        return {**super().state_fields(),"pay.band_ticks":self.band_ticks,"pay.band_best":self.band_best}

    def support_credit(self, wheels, both):
        eligible = both & (self.sequence.times[:,0]>=0)
        share = torch.minimum(wheels.sum(1), 1.-self.belly_force())
        # Low-load contact earns only new progress and cannot be farmed by waiting.
        approach = ((share-.40)/.05).clamp(0.,1.)*eligible
        gain = (approach-self.best_integral).clamp_min(0.)
        self.best_integral.add_(gain)
        meets = eligible[:,None] & (share[:,None] >= share.new_tensor([.45,.50]))
        self.band_ticks.copy_(torch.where(meets,(self.band_ticks+1).clamp_max(TICKS),0))
        high = ((self.band_ticks-1).clamp_min(0)-self.band_best).clamp_min(0)
        self.band_best.add_(high)
        paid = torch.column_stack((.015*gain,.15*high[:,0]/5,.24*high[:,1]/5))
        self.band_pay_totals.add_(paid.sum(0))
        return paid.sum(1)


def match(env):
    w,_,other = env.e._contact_values()
    valid = (env.e.phase>0) & ~env.done & ~other & (env.sequence.times[:,0]>=0)
    valid &= (w.amin(1)>=.12) & (env.wheel_ground_gap().amax(1)<=.003)
    return valid,torch.minimum(w.sum(1),1-env.belly_force())


def snap(env):
    row=env.capture(env.ids)
    row.update({k:v.clone() for k,v in env.state_fields().items()})
    row["seat_id"]=env.seat.clone()
    return row


def pack(pieces):
    return {k:torch.cat([r[k] for r in pieces]) for k in pieces[0]}


@torch.no_grad()
def capture(factory, actor, old, out):
    seeds=(*STUDY,TRAIN_SEED)
    n=72
    states, waits=zip(*(initial(factory,seed,n) for seed in seeds))
    state=pack(states)
    env=LoadBandEnv(factory,n*len(seeds),TRAIN_SEED,CONFIG,False)
    try:
        env.restore(env.ids,state,env.ids)
        eligible=env.ids>=2*n
        for j,b in enumerate(read(old)["batches"]):
            assert b["seed"]==seeds[j]
            times=b["rows"][0]["per_case"]["threshold_ms"]
            eligible[j*n:(j+1)*n]=torch.tensor([v[0]>=20 for v in times],device=env.device)
        captured=torch.zeros_like(env.done)
        streak=torch.zeros_like(env.ids)
        history=deque(maxlen=11)
        pieces=[]
        for t in range(max(waits)+400):
            env.step(tail.action(actor,env),tail.HORIZON)
            if t+12<min(waits):
                continue
            history.append(snap(env))
            valid,share=match(env)
            streak=torch.where(valid & (share>=.45),streak+1,0)
            ids=(eligible & ~captured & (streak==3)).nonzero().flatten()
            if len(ids) and len(history)==11:
                row={k:v[ids].clone() for k,v in history[0].items()}
                row.update(source=ids//n, case=ids%n,first45_ms=(env.elapsed[ids]-2)*10)
                pieces.append(row)
                captured[ids]=True
        if not pieces:
            raise RuntimeError("No eligible 45% events in the replay")
        bank=pack(pieces)
        summaries=[dict(seed=seed,requested=int(eligible[j*n:(j+1)*n].sum()),
                        recaptured=int(captured[j*n:(j+1)*n].sum()),
                        cases=bank["case"][bank["source"]==j].tolist()) for j,seed in enumerate(seeds)]
        torch.save({k:v.cpu() for k,v in bank.items()},out/"event_bank.pt")
        tail.save_json(out/"event_capture.json",dict(seeds=summaries,lead_ms=80,window_ms=4000))
        return bank
    finally:
        env.e.close()


def restore(env,bank,picks):
    env.restore(env.ids,bank,picks)
    for k,v in env.state_fields().items():
        v.copy_(bank[k][picks])


@torch.no_grad()
def branches(factory, actor, bank, out):
    # magnitude is a fraction towards the admissible joint target, wheel is a short rate offset
    arms=[(0.,0.,0.),(0.,0.,0.)]+list(itertools.product((-.22,.22),(-.30,.30),(0.,-12.,12.)))
    arms.extend(itertools.product((-.55,.55),(-.60,.60),(0.,-20.,20.)))
    n=len(bank["case"])
    env=LoadBandEnv(factory,n*len(arms),664057,CONFIG,False)
    try:
        restore(env,bank,env.ids%n)
        ctrl=env.e.coordination_target_controller
        plant=env.e.wheel_plant
        params=env.e.tensor(arms).repeat_interleave(n,0)
        hips,knees,wheels=[0,3],[1,4],[2,5]
        wheel_joints=[plant.joints[i] for i in wheels]
        # Project hinge rotation onto physical forward sweep or downward wheel movement.
        def response_sign(indices, dim):
            ids=[plant.joints[i] for i in indices]
            lever=plant.geom_pos[:,plant.wheels]-plant.anchors[:,ids]
            jac=torch.linalg.cross(plant.axes[:,ids],lever)
            if dim=="forward":
                return (jac*plant.xmat[:,plant.base,:,0][:,None,:]).sum(2).sign()
            return -jac[:,:,2].sign()
        hip_sign=response_sign(hips,"forward")
        knee_sign=response_sign(knees,"down")
        ws=(plant.axes[:,wheel_joints]*plant.xmat[:,plant.base,:,1][:,None,:]).sum(2).sign()
        current=env.ids.new_zeros((env.n,2))
        longest=torch.zeros_like(current)
        for t in range(58):
            command=tail.action(actor,env)[:,SIDE_ORDER].clone()
            for group,p,sign,delay in ((hips,params[:,0],hip_sign,0),(knees,params[:,1],knee_sign,4)):
                move=p[:,None]*sign
                end=torch.where(move>0,ctrl.maximum[group],ctrl.minimum[group])
                pulse=max(0.,min(1.,(t-delay+1)/4,(24-t)/5))
                command[:,group]=command[:,group].lerp(end,pulse*move.abs())
            pulse=max(0.,min(1.,(t-2)/3,(20-t)/4))
            command[:,wheels]+=pulse*params[:,2,None]*ws/ctrl.scale[wheels]
            env.step(command.clamp(ctrl.minimum,ctrl.maximum)[:,SIDE_ORDER],tail.HORIZON)
            valid,share=match(env)
            passes=valid[:,None] & (share[:,None]>=env.e.tensor([.45,.50]))
            current=torch.where(passes,current+1,0)
            longest=torch.maximum(current,longest)
        result=[]
        for j,arm in enumerate(arms):
            s=slice(j*n,(j+1)*n)
            result.append(dict(hip=arm[0],knee=arm[1],wheel=arm[2],ms=((longest[s]-1).clamp_min(0)*10).tolist(),
                               stop=env.reason[s].tolist(),lift=(env.sequence.times[s,2]>=0).tolist()))
        # Rank only on historical development sources. The independent seed confirms the selected motion.
        def wins(row,idx):
            return [i for i in idx if row["ms"][i][0]>=50 and not row["stop"][i] and
                    max(result[0]["ms"][i][0],result[1]["ms"][i][0])<50]
        source, seat=bank["source"].tolist(),bank["seat_id"].tolist()
        dev=[i for i,x in enumerate(source) if x<2]
        test=[i for i,x in enumerate(source) if x==2]
        def rank(j):
            win=wins(result[j], dev)
            return len({seat[i] for i in win}),len(win),sum(result[j]["ms"][i][0] for i in dev)
        top=max(range(2,len(arms)),key=rank)
        seats=lambda ids:[sum(seat[i]==s for i in ids) for s in range(3)]
        dev_seats=seats(wins(result[top],dev))
        val_seats=seats(wins(result[top],test))
        passed=sum(a>=2 and b>=2 for a,b in zip(dev_seats,val_seats))>=2
        tail.save_json(out/"motion_pairs.json",dict(arms=result,selected=top,development=dev_seats,
                  confirmation=val_seats,passed=passed,source=source,seat=seat,case=bank["case"].tolist()))
        return passed
    finally:
        env.e.close()


def prepare(args,out):
    if tail.digest(args.checkpoint)!=PARENT or tail.digest(args.inputs/"wheel_plant.json")!=tail.PHYSICS or tail.digest(args.inputs/"starts.json")!=tail.STARTS:
        raise RuntimeError("Parent policy or physical inputs differ")
    factory=tail.setup(args.inputs,out)
    actor=tail.load_policy(args.checkpoint).eval()
    tail.status(out,"capturing_45_percent")
    bank=capture(factory,actor,out.parent/"comparison/results.json",out)
    tail.status(out,"paired_actions",states=len(bank["case"]))
    ok=branches(factory,actor,bank,out)
    tail.status(out,"paired_complete",student_action_confirmed=ok)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("checkpoint","inputs","out"):
        p.add_argument("--"+k,type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        prepare(args,args.out)
