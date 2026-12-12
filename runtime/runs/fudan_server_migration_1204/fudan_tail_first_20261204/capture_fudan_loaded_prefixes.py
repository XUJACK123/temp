"""Save states that actually sustained wheel loading in uninterrupted seated replay."""
import argparse
import json
from pathlib import Path

import torch

from search_fudan_seated_transfer import spawn
from train_fudan_tail_first_v11 import load_policy, save_json, setup, status
from verify_fudan_loaded_capture_replay import replay


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("inputs","reference","paths","recipes","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    paths,plans=(json.loads(p.read_text()) for p in (args.paths,args.recipes))
    save_json(args.out/"candidate_recipes.json",plans)
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        factory=setup(args.inputs,args.out)
        teacher=load_policy(args.reference)
        for j,seed in enumerate((657311,657313)):
            status(args.out,"capturing_sustained_loaded_prefix",seed=seed)
            initial=spawn(factory,seed,36)
            rows,_,saved=replay(factory,teacher,initial,paths,plans[j],seed,
                                capture=True,capture_loaded=True,brake=2.5)
            save_json(args.out/f"replay_{j}.json",rows)
            if set(saved)!={0,1,2}:
                status(args.out,"incomplete_sustained_loaded_prefix",seed=seed,seats=sorted(saved))
                return
            bank={k:torch.cat([saved[seat]["state"][k] for seat in range(3)]) for k in saved[0]["state"]}
            torch.save(bank,args.out/f"complete_seated_bank_{j}.pt")
            origins=[dict(seat=i+1,seed=seed,plan=j,**{k:v for k,v in row.items() if k!="state"})
                     for i,row in sorted(saved.items())]
            save_json(args.out/f"seated_origins_{j}.json",origins)
    status(args.out,"sustained_loaded_prefix_checked")


if __name__=="__main__":
    main()
