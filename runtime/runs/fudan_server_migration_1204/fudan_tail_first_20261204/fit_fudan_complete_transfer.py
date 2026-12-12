"""Fit simulated complete-seated transfer examples using the unchanged policy inputs."""
import argparse
from pathlib import Path
import time

import torch

from fit_fudan_lift_demonstrations import early_examples, objective
from train_fudan_tail_first_v9 import keeps, load_policy, review, save, save_json, setup, status


def split_demos(demos):
    prepare,change=[],[]
    for row in demos:
        end=row["transfer_at_ms"]
        active=row["time_ms"]>=end-350
        prepare.append((row["history"][~active],row["action"][~active]))
        change.append((row["history"][active],row["action"][active]))
    return [tuple(torch.cat(column).cuda() for column in zip(*phase,strict=True)) for phase in (prepare,change)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ("inputs","checkpoint","examples","out"):
        parser.add_argument("--"+n,type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(657171)
    data=torch.load(args.examples,map_location="cpu",weights_only=True)
    coverage=sorted({d["seat"] for d in data})
    if len(coverage)<2:
        raise RuntimeError("Complete transfer demonstrations need to cover two or more original templates")
    with torch.cuda.stream(torch.cuda.Stream()):
        factory=setup(args.inputs,args.out)
        parent=load_policy(args.checkpoint)
        actor=load_policy(args.checkpoint)
        status(args.out,"capturing_original_tail_actions")
        early=early_examples(factory,parent)
        approach,transfer=split_demos(data)
        optim=torch.optim.Adam(actor.actor.parameters(),lr=2.e-4)
        scale=early[1].new_tensor([.75,.75,1.5,.75,.75,1.5])
        results=[]
        total=0.
        for epoch,updates in enumerate((150,270,350),1):
            torch.cuda.synchronize()
            began=time.monotonic()
            for _ in range(updates):
                errors=[]
                for history,target in (early,approach,transfer):
                    batch=torch.randint(len(target),(256,),device=history.device)
                    errors.append(objective(actor,history[batch],target[batch],scale))
                optim.zero_grad(set_to_none=True)
                (.85*errors[0]+1.1*errors[1]+1.5*errors[2]).backward()
                torch.nn.utils.clip_grad_norm_(actor.actor.parameters(),1.,error_if_nonfinite=True)
                optim.step()
            torch.cuda.synchronize()
            total+=time.monotonic()-began
            status(args.out,"checking_complete_transfer_policy",stage_no=epoch,net_fit_seconds=total)
            held=review(factory,[parent,actor],(657191,657197),36,decisions_after_enable=620)
            file=save(args.out,f"candidate_{epoch:02d}.pt",actor,actor.optimizers(),epoch,total)
            results.append(dict(checkpoint=str(file),held=held,net_fit_seconds=total))
            save_json(args.out/"transfer_fit.json",dict(examples=len(data),template_coverage=coverage,rounds=results))
        safe=[r for r in results if all(keeps(b) for b in r["held"])]
        if safe:
            def rank(row):
                values=[b["rows"][1] for b in row["held"]]
                return sum(b["transfer"] for b in values),min(b["share_mean"] for b in values)
            chosen=max(safe,key=rank)
            save_json(args.out/"selected.json",chosen)
    status(args.out,"complete_transfer_fit_checked",net_fit_seconds=total)


if __name__=="__main__":
    main()
