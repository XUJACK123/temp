"""Fit verified late lift actions while retaining the learned seated approach."""
import argparse
from pathlib import Path
import time

import torch

from fudan_recover import HORIZON
from search_fudan_loaded_lift import starts
from train_fudan_tail_first_v9 import (
    CONFIG, TailEnv, action, load_policy, review, save, save_json, setup, status, vary_seated_starts,
)


@torch.no_grad()
def early_examples(factory, actor):
    history=[]
    target=[]
    for seed in (656351,656353):
        env=TailEnv(factory,48,seed,CONFIG["ordered"],False)
        vary_seated_starts(env,seed,None)
        env.forward()
        for _ in range(int(env.e.pre_enable_wait.max())+129):
            controls=action(actor,env)
            eligible=(env.e.phase>0)&(env.elapsed<120)&~env.done
            if eligible.any():
                history.append(env.history[eligible].clone())
                target.append(controls[eligible].clone())
            env.step(controls,HORIZON)
        env.e.close()
    return torch.cat(history),torch.cat(target)


@torch.no_grad()
def loaded_review(factory, actor, bank):
    results=[]
    for i,state in enumerate(bank):
        worlds=len(state["history"])
        env=TailEnv(factory,worlds,656369+i,CONFIG["ordered"],False)
        env.restore(env.ids,{k:v.to(env.device) for k,v in state.items()},env.ids)
        maximum=torch.zeros_like(env.elapsed)
        run=torch.zeros_like(maximum)
        height_max=torch.zeros_like(env.peak)
        for _ in range(170):
            env.step(action(actor,env),HORIZON)
            wheel,belly,unsafe=env.e._contact_values()
            height=env.e._clearance()
            supported=(wheel.amin(1)>=.12)&(wheel.sum(1)>=.55)&~belly&~unsafe&~env.done
            run.copy_(torch.where(supported&(height>=.003),run+1,0))
            maximum.copy_(maximum.maximum(run))
            height_max.copy_(height_max.maximum(torch.where(supported,1000.*height,0.)))
        for j in range(worlds):
            results.append(dict(start_bank=i,seat=j+1,lift_ms=10*int(maximum[j]),
                                height_mm=float(height_max[j]),stop_reason=int(env.reason[j])))
        env.e.close()
    return results


def objective(actor, history, labels, scale):
    expected=actor.targets(actor(history[:,-1],history.flatten(1)))
    return ((expected-labels)/scale).square().mean()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("inputs","checkpoint","support-probe","demonstrations","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(656371)
    demos=torch.load(args.demonstrations,map_location="cpu",weights_only=True)
    if len({t["seat"] for t in demos})!=3:
        raise ValueError("Verified lift demonstrations must cover all three templates")
    duration=0.
    with torch.cuda.stream(torch.cuda.Stream()):
        factory=setup(args.inputs,args.out)
        parent=load_policy(args.checkpoint)
        actor=load_policy(args.checkpoint)
        bank=starts(args.support_probe)
        status(args.out,"capturing_early_controls")
        eh,ey=early_examples(factory,parent)
        lateh=torch.cat([demo["history"] for demo in demos]).cuda()
        latey=torch.cat([demo["action"] for demo in demos]).cuda()
        optimizer=torch.optim.Adam(actor.actor.parameters(),lr=3.e-4)
        scale=ey.new_tensor([.75,.75,1.5,.75,.75,1.5])
        state=dict(baseline=loaded_review(factory,parent,bank),early_frames=len(ey),late_frames=len(latey),rounds=[])
        save_json(args.out/"fit_review.json",state)
        for stage,steps in enumerate((120,240,360),1):
            torch.cuda.synchronize()
            began=time.monotonic()
            for _ in range(steps):
                early=torch.randint(len(ey),(384,),device=ey.device)
                late=torch.randint(len(latey),(384,),device=latey.device)
                preserve=objective(actor,eh[early],ey[early],scale)
                imitate=objective(actor,lateh[late],latey[late],scale)
                optimizer.zero_grad(set_to_none=True)
                (3.*preserve+imitate).backward()
                torch.nn.utils.clip_grad_norm_(actor.actor.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
            torch.cuda.synchronize()
            duration+=time.monotonic()-began
            status(args.out,"checking_lift_policy",stage_no=stage,net_fit_seconds=duration)
            lifts=loaded_review(factory,actor,bank)
            full=review(factory,[parent,actor],(656379,656381),36)
            file=save(args.out,f"fit_{stage:02d}.pt",actor,actor.optimizers(),sum((120,240,360)[:stage]),duration)
            state["rounds"].append(dict(checkpoint=str(file),loaded=lifts,seated=full,net_fit_seconds=duration,
                                  preserve_loss=float(preserve.detach()),imitate_loss=float(imitate.detach())))
            save_json(args.out/"fit_review.json",state)
    status(args.out,"lift_fit_checked",net_fit_seconds=duration)


if __name__=="__main__":
    main()
