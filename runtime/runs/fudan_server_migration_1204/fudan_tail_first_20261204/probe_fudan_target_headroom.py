"""Isolate virtual target clipping while keeping the plant and motor limits fixed."""
import argparse
import json
import math
from pathlib import Path

import torch

from search_fudan_seated_transfer import spawn
from train_fudan_tail_first_v11 import load_policy, save_json, setup, status
from verify_fudan_target_headroom_replay import replay


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("inputs","reference","paths","recipes","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    paths,plans=(json.loads(p.read_text()) for p in (args.paths,args.recipes))
    width=24
    variants=((0,0),(5,0),(10,0),(0,5),(0,10),(5,5),(10,10))
    torch.set_num_threads(1)
    reports=[]
    with torch.cuda.stream(torch.cuda.Stream()):
        factory=setup(args.inputs,args.out)
        reference=load_policy(args.reference)
        values=[(math.radians(h),math.radians(k),0.)*2 for h,k in variants]
        margins=torch.tensor(values,device="cuda",dtype=torch.float32).repeat_interleave(width,0)
        for panel,seed in enumerate((657411,657419)):
            status(args.out,"checking_virtual_target_headroom",seed=seed)
            original=spawn(factory,seed,width)
            bank={k:v.repeat((len(variants),)+(1,)*(v.ndim-1)) for k,v in original.items()}
            rows,_,_=replay(factory,reference,bank,paths,plans[panel],seed,brake=2.5,target_margin=margins)
            arms=[]
            for i,(hip,knee) in enumerate(variants):
                cases=rows[i*width:(i+1)*width]
                arms.append(dict(hip_deg=hip,knee_deg=knee,transfer=sum(r["transfer"] for r in cases),
                    lift=sum(r["lift"] for r in cases),stops=sum(r["stop_reason"]!=0 for r in cases),
                    peak_carry_mm=max(r["max_carried_mm"] for r in cases),
                    loaded_ms=max(r["carried_lift_ms"] for r in cases),
                    peak_support=max(r["peak_support_percent"] for r in cases),
                    beyond_nominal=sum(sum(r["target_extra_frames"]) for r in cases),cases=cases))
            reports.append(dict(seed=seed,arms=arms))
            save_json(args.out/"paired.json",reports)
    status(args.out,"virtual_target_headroom_reviewed")


if __name__=="__main__":
    main()
