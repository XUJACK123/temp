import json
import os
from pathlib import Path
import sys
import time


ROOT=Path.cwd()
POLL_SECONDS=8


def ranked(path):
    try:
        d=json.loads(path.read_text())
        batches=d["batches"]
        if not d["qualified"] or len({b["seed"] for b in batches})!=2:
            return None
        points=[]
        for batch in batches:
            a,b=batch["rows"]
            retained=sum(x and y for x,y in zip(a["tail_cases"],b["tail_cases"],strict=True))
            if b["n"]!=72 or retained<.90*a["tail"] or b["hip"]>a["hip"] or b["transfer"]<6 or b["lift"]<2:
                return None
            points.append((b["lift"],b["transfer"]))
        checkpoint=path.parent/"final.pt"
        if not checkpoint.is_file():
            return None
        return sum(x[0] for x in points),min(x[1] for x in points),path,checkpoint
    except (OSError, ValueError, KeyError, TypeError):
        return None


def main():
    while True:
        candidates=[e for p in ROOT.glob("run_*/round_*/held.json") if (e:=ranked(p)) is not None]
        if candidates:
            _,_,proof,checkpoint=max(candidates)
            out=ROOT/"long_120m"
            out.mkdir(exist_ok=True)
            if (out/"manifest.json").exists():
                raise SystemExit("A long run already has a manifest")
            command=[sys.executable,"-B","-u",str(ROOT/"train_fudan_tail_long.py"),
                     "--inputs",sys.argv[1],"--checkpoint",str(checkpoint),"--qualification",str(proof),
                     "--parent",str(ROOT/"start_tail.pt"),"--out",str(out),"--worlds","98304"]
            print("Found passing independent review",proof,flush=True)
            os.execv(sys.executable,command)
        time.sleep(POLL_SECONDS)


if __name__=="__main__":
    main()
