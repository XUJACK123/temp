"""Test whether existing board observations can preserve stance while retaining seated recovery."""

import argparse
import json
import math
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from replay_student_27_transfer import load_model
from train_board_field import gpu, save_checkpoint, setup
from train_desaturated_student_recovery import promising, score
from train_late_catch_residual import LateCatchPolicy
from train_pure_rl import save_json
from train_recover_ppo import qualifies
from train_student_load_transfer import DEV, HELD, anchor_labels, review, run_stage


class ContextPolicy(nn.Module):
    def __init__(self, anchor, rise):
        super().__init__()
        self.anchor = anchor.requires_grad_(False)
        self.rise = rise.requires_grad_(False)
        self.log_std = nn.Parameter(rise.log_std.detach().clone())
        self.classifier = nn.Sequential(nn.Linear(26,48),nn.ELU(),nn.Linear(48,24),nn.ELU(),nn.Linear(24,1))
        self.classifier.to(self.log_std.device)
        self.register_buffer("threshold",torch.tensor(.82,device=self.log_std.device))

    def features(self,x):
        pose=lambda frame: torch.cat((frame[:,3:6],frame[:,9:19]),dim=1)
        history=x.reshape(len(x),5,32)
        return torch.cat((pose(history[:,-1]),pose(history[:,0])),dim=1)

    def probability(self,x):
        return self.classifier(self.features(x)).sigmoid()

    def actor(self,history,state=None):
        base,speed=self.anchor.actor(history)
        move, predicted=self.rise.actor(history)
        p=self.probability(history)
        scale=((p-self.threshold)/.08).clamp(0.,1.)
        return torch.lerp(base,move,scale),torch.lerp(speed,predicted,scale)

    def value(self,history,state):
        return self.rise.value(history,state)

    def std(self):
        return self.log_std.clamp(math.log(.05),math.log(.65)).exp()


def run(args):
    args.out.mkdir(parents=True,exist_ok=True)
    stage=args.out/"supervised"
    stage.mkdir(exist_ok=True)
    state=dict(phase="supervised",worlds=args.worlds,update=0)

    def status(**fields):
        state.update(fields,updated_unix=time.time(),gpu=gpu())
        save_json(args.out/"status.json",state)

    try:
        status(state="baseline_evaluation")
        factory=setup(args.inputs,args.out)
        anchor=load_model(args.anchor)
        rise=load_model(args.coherent/"supervised/best.pt")
        improved=args.late/"supervised/best.pt"
        if improved.exists():
            late=torch.load(improved,weights_only=True,map_location="cuda")
            if late["architecture"]!="late_catch_residual":
                raise ValueError("Unexpected late correction architecture")
            rise=LateCatchPolicy(rise)
            rise.load_state_dict(late["model"])
        net=ContextPolicy(anchor,rise)
        references=json.loads((args.original/"baseline.json").read_bytes())
        negative,_=anchor_labels(factory,anchor)
        labels=torch.load(args.coherent/"supervised/coherent_labels.pt",weights_only=True,map_location="cuda")
        positive,target=labels["x"].float(),labels["y"].float()
        opt=torch.optim.AdamW(net.classifier.parameters(),lr=8e-4,fused=True)
        status(state="supervised_fit",supervised_step=0)
        for step in range(1,701):
            pos=positive[torch.randint(len(positive),(512,),device=positive.device)]
            neg=negative[torch.randint(len(negative),(512,),device=negative.device)]
            x=torch.cat((pos,neg))
            wanted=torch.cat((torch.ones(512),torch.zeros(512))).to(x.device)[:,None]
            output=net.classifier(net.features(x))
            loss=F.binary_cross_entropy_with_logits(output,wanted)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step%200==0:
                status(supervised_step=step)
        best=None
        for k,threshold in enumerate((.75,.86,.93),1):
            with torch.no_grad():
                net.threshold.fill_(threshold)
                false_positive=float((net.probability(negative)>threshold).float().mean())
                true_positive=float((net.probability(positive)>threshold).float().mean())
            status(state="evaluating",supervised_step=k,threshold=threshold)
            result=review(factory,net,DEV,full=True,original=references)
            save_json(stage/f"review_{k:04d}.json",result)
            standing=result["standing"]["stand10"]
            save_checkpoint(stage/f"candidate_{k}.pt",dict(model=net.state_dict(),review=result,
                                                             architecture="board_context_gate"))
            status(frozen_update=k,standing10=standing)
            print(threshold,true_positive,false_positive,score(result),standing,flush=True)
            rating=score(result)
            if standing>=44 and (best is None or rating>best[0]):
                best=(rating,result,k)
                save_checkpoint(stage/"best.pt",dict(model=net.state_dict(),review=result,
                                                     architecture="board_context_gate"))
            if standing>=44 and promising(result):
                break
        if best is None or not promising(best[1]):
            status(state="supervised_complete",reason="supervised_catch_gate",finished_unix=time.time())
            return
        net.load_state_dict(torch.load(stage/"best.pt",map_location="cuda",weights_only=True)["model"])
        for param in net.classifier.parameters():
            param.requires_grad_(True)
        critic=rise.base.critic if isinstance(rise,LateCatchPolicy) else rise.critic
        critic.requires_grad_(True)
        status(state="evaluating",phase="short",update=0,frozen_update=None)
        learned=run_stage(args,factory,anchor,(positive,target),status,"short",net,references,initial_review=best[1])
        status(short_finished_unix=time.time())
        if learned is None or not qualifies(learned):
            status(state="short_complete",reason="development_gate",finished_unix=time.time())
            return
        status(state="held_out")
        held=review(factory,net,HELD,full=True)
        save_json(args.out/"held_out.json",held)
        if not qualifies(held):
            status(state="short_complete",reason="held_out_gate",finished_unix=time.time())
            return
        status(state="long_starting",phase="long")
        run_stage(args,factory,anchor,(positive,target),status,"long",net,references)
        status(state="long_complete",finished_unix=time.time())
    except Exception as error:
        status(state="failed",error=str(error),finished_unix=time.time())
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("inputs","anchor","coherent","late","original","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--worlds",type=int,default=73728)
    parser.add_argument("--short-seconds",type=int,default=1800)
    parser.add_argument("--long-seconds",type=int,default=3600)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(parser.parse_args())