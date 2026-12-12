"""Evaluate the archived and proposed controllers on identical complete seated starts."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from transfer_recovery import digest, save_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--frozen", type=Path, required=True)
    p.add_argument("--trained", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--envs", type=int, default=96)
    p.add_argument("--skip-retimed", action="store_true")
    args = p.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    rows = {}
    for name, actor, reference in (("original",args.frozen,None),("retimed",args.frozen,args.reference),
                                   ("short_ppo",args.trained,args.reference)):
        if args.skip_retimed and name == "retimed":
            continue
        dest = args.root/name
        cmd = [sys.executable,"-u","run_local_torque.py","--environment","field-rear-transfer",
               "--observation-mode","board","--anchored","--randomization-profile","mixed",
               "--exhaust-evaluation","--record-cases","--num-envs",str(args.envs),"--seed",str(args.seed),
               "--initial",str(actor),"--out",str(dest)]
        if reference:
            cmd.extend(["--rise-reference",str(reference)])
        if not dest.exists():
            with (args.root/(name+".log")).open("wb") as log:
                subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT,cwd=Path(__file__).resolve().parent)
        result = json.loads((dest/"status.json").read_bytes())
        if result["state"]!="complete" or result["checkpoint_sha256"]!=digest(actor) or result["seed"]!=args.seed:
            raise RuntimeError(f"Unexpected evaluation artifact: {dest}")
        c = json.loads((dest/"cases.json").read_bytes())["cases"]
        ticks = c["supported_ticks"]
        rows[name] = dict(trials=len(ticks), finished=sum(c["finished"]),
                          held50=sum(t>=5 for t in ticks), held300=sum(t>=30 for t in ticks),
                          held1000=sum(t>=100 for t in ticks), max_ms=max(ticks)*10,
                          simulation_handoffs=sum(c["handed_off"]), board_handoffs=sum(c["board_handoff"]),
                          stand10=sum(c["passed"]),
                          stand10_with_board=sum(p and b for p,b in zip(c["passed"],c["board_handoff"])),
                          actor=digest(actor), reference=result["rise_reference_sha256"])
        save_json(args.root/"comparison.json",dict(seed=args.seed,conditions=rows))
        print(name,rows[name],flush=True)


if __name__ == "__main__":
    main()
