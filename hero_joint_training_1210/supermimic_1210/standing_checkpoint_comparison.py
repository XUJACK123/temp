"""Compare fully evaluated candidates against the frozen complete-reset baseline."""
import json
from pathlib import Path
import numpy as np


def read(folder,case,seed):
    row=next(r for r in json.loads((folder/"rows.json").read_text()) if r["lane"]==case)
    with np.load(folder/"position.npz") as position, np.load(folder/f"seed_{seed}.npz") as trace:
        xy=position["initial_qpos"][case]
        samples=trace["samples"][case]
    t,on,guard,h,belly,other,gr,gl,fr,fl,roll,pitch,wr,wp,upright=samples.T
    loaded=(on>0)&(guard==0)&(belly==0)&(other==0)&(gr<=8)&(gl<=8)&(fr>=.12)&(fl>=.12)&(fr+fl>=.55)
    high=loaded&(h>=80)
    first=np.flatnonzero(high)
    last=np.flatnonzero(guard>0)
    values=dict(first_high_ms=int(t[first[0]]) if len(first) else None,
                peak_loaded_mm=float(h[loaded].max(initial=0)),guard=int(row["guard"]),
                guard_ms=int(t[last[0]]) if len(last) else None,standing_ms=row["bounded_ms"])
    return xy,values


def summarize(out):
    result={}
    for candidate in sorted((out/"reviews").glob("*")):
        if not (candidate/"baseline.json").exists():
            continue
        entries=[]
        for i in range(1,13):
            for case in (7,24):
                ref,baseline=read(out/f"known_{i:02d}",case,515013)
                start,observed=read(candidate/f"known_{i:02d}",case,515013)
                entries.append(dict(reset=i,case=case,max_start_qpos_difference=float(np.abs(start-ref).max()),
                                    parent=baseline,candidate=observed))
        result[candidate.name]=entries
    (out/"checkpoint_comparison.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    summarize(Path(__file__).resolve().parent/"whole_seated_prefix_audit_cuda/standing_campaign")
