"""Validate the physical reward then place part of the first PPO window on real seated prefixes."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

import torch

from search_fudan_seated_transfer import spawn
import train_fudan_tail_first_v11 as trainer
from verify_fudan_ppo_preflight_replay import replay


PROFILE = "sustain_real_transfer"


def preflight(factory, parent, student, paths, recipes, out):
    width = 24
    masks = torch.zeros((3 * width, 3), device="cuda")
    masks[2 * width:] = 1.
    slots = torch.arange(3 * width, device="cuda") < width
    episodes, prefixes = [], []
    for panel, seed in enumerate((657379, 657383)):
        trainer.status(out, "reward_replay", seed=seed)
        original = spawn(factory, seed, width)
        states = {key: value.repeat((3,) + (1,) * (value.ndim - 1)) for key, value in original.items()}
        rows, _, _ = replay(factory, parent, states, paths, recipes[panel], seed, student=student,
                             student_fraction=masks, zero_output=slots, snapshot_sink=prefixes,
                             brake=2.5, profile=PROFILE)
        scores = {}
        for i, arm in enumerate(("zero_output", "guide", "candidate")):
            group = rows[i * width:(i + 1) * width]
            scores[arm] = dict(reward_mean=sum(r["reward"] for r in group) / width,
                               transfer=sum(r["transfer"] for r in group),
                               lift=sum(r["lift"] for r in group), cases=group)
        static, guide = scores["zero_output"], scores["guide"]
        success = [r["reward"] for r in guide["cases"] if r["transfer"] and not r["stop_reason"]]
        episodes.append(dict(seed=seed,scores=scores,passed=bool(
            len(success)>=3 and max(r["reward"] for r in static["cases"]) < .015
            and sum(success)/len(success)>static["reward_mean"]+.05
            and guide["reward_mean"]>static["reward_mean"]+.03)))
    trainer.save_json(out / "pretrain_physical_rewards.json", episodes)
    if not all(report["passed"] for report in episodes) or not prefixes:
        return None
    combined={k:torch.cat([p[k] for p in prefixes]) for k in prefixes[0]}
    if set(combined["sample.seat"].tolist()) != {0,1,2}:
        raise ValueError("Actual pre-transfer states must cover all three seated templates")
    torch.save(combined, out / "verified_pretransfer_bank.pt")
    return combined


def apply_curriculum(bank):
    default_restore = trainer.restore_prefix

    @torch.no_grad()
    def restore(env, early):
        default_restore(env, early)
        physical_bank = {k:v.to(env.device) for k,v in bank.items()}
        horizon = env.horizon.clone()
        selected, source = [], []
        for seat in range(3):
            selected.append(env.ids[(env.seat==seat)&((env.ids//3)%4==1)])
            available=(physical_bank["sample.seat"]==seat).nonzero().flatten()
            source.append(available[torch.randint(len(available),(len(selected[-1]),),generator=env.rng,device=env.device)])
        assigned,picked=torch.cat(selected),torch.cat(source)
        warm=env.e.warmstart.clone()
        warm[assigned]=physical_bank["sim.warmstart"][picked]
        env.restore(assigned,physical_bank,picked)
        env.e.warmstart.copy_(warm)
        for key,value in env.sequence.data().items():
            value[assigned]=physical_bank["seq."+key][picked]
        for key,value in trainer.counters(env).items():
            if "counter."+key in physical_bank:
                value[assigned]=physical_bank["counter."+key][picked]
        env.horizon.copy_(horizon)

    trainer.restore_prefix=restore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "parent", "reference", "selection", "failure", "paths", "recipes", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--from-audit", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    candidate=json.loads(args.selection.read_text()) if args.selection.is_file() else {}
    development=candidate.get("batches",[])
    meaningful=len(development)==2 and all(
        trainer.keeps(b) and (b["rows"][1]["transfer"]>=1
                             or b["rows"][1]["share_mean"]-b["rows"][0]["share_mean"]>=1.)
        for b in development)
    torch.set_num_threads(1)
    torch.manual_seed(657387)
    checkpoint=Path(candidate["checkpoint"]) if meaningful else args.parent
    audit=args.out / "phase_audit"
    audit.mkdir(exist_ok=True)
    trainer.CONFIG[PROFILE]=replace(trainer.CONFIG[PROFILE],lr=.00004,short_min=620,short_max=810)
    if not args.from_audit:
        trainer.status(args.out, "reward_replay", initialization=str(checkpoint))
        paths=json.loads(args.paths.read_text())
        recipes=json.loads(args.recipes.read_text())
        with torch.cuda.stream(torch.cuda.Stream()):
            factory=trainer.setup(args.inputs,audit)
            bank=preflight(factory, trainer.load_policy(args.reference), trainer.load_policy(checkpoint), paths, recipes, audit)
        if bank is None:
            trainer.status(args.out, "reward_requires_revision")
            return
        os.execv(sys.executable,[sys.executable,"-B","-u",*sys.argv,"--from-audit"])
        return
    verified=json.loads((audit/"pretrain_physical_rewards.json").read_text())
    if len(verified)!=2 or not all(panel["passed"] for panel in verified):
        raise RuntimeError("Cannot load an unverified pre-transfer bank")
    bank=torch.load(audit/"verified_pretransfer_bank.pt",map_location="cpu",weights_only=True)
    apply_curriculum(bank)
    sys.argv=[sys.argv[0],"--inputs",str(args.inputs),"--checkpoint",str(args.parent),"--seed-policy",str(checkpoint),
              "--failure-policy",str(args.failure),"--out",str(args.out),"--worlds","98304","--rounds","1",
              "--round-offset","16","--first-profile",PROFILE,"--probe-decisions","650","--held-decisions","1500"]
    trainer.main()


if __name__ == "__main__":
    main()
