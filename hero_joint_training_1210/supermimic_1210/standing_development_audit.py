"""Summarize inception of failures using the frozen development traces only."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from standing_baseline import metrics
from analyze_support_round import streak


def review(path):
    directory=path/"development"
    rows=json.loads((directory/"rows.json").read_text())
    with np.load(directory/f"seed_{rows[0]['seed']}.npz") as traces, np.load(directory/"position.npz") as positions:
        for row in rows:
            i=row["lane"]
            s=traces["samples"][i]
            row.update(metrics(s,positions["xy"][i]))
            # Also inspect recovered physical standing after a prior unloading event.
            # Keep the original, historical strict criterion for promotion and tests.
            t,on,guard,h,belly,other,gr,gl,fr,fl,roll,pitch,wr,wp,upright=s.T
            supported=(on>0)&(guard==0)&(belly==0)&(other==0)&(gr<=8)&(gl<=8)&(fr>=.12)&(fl>=.12)&(fr+fl>=.55)
            instantaneous=supported&(h>=80)&(upright>0)&(np.maximum(abs(roll),abs(pitch))<=np.deg2rad(8))&(np.maximum(abs(wr),abs(wp))<=.5)
            row["post_unload_allowed_ms"]=streak(t,instantaneous)[0]
            row["continuous_loaded_high_ms"]=streak(t,supported&(h>=80))[0]
    summary=[]
    for seat in range(3):
        subset=[r for r in rows if r["seat"]==seat]
        summary.append(dict(seat=seat,n=len(subset),route=Counter(r["route"] for r in subset),
                            stages=Counter(r["stage"] for r in subset),
                            post_unload_allowed_s1=sum(r["post_unload_allowed_ms"]>=1000 for r in subset),
                            post_unload_allowed_s10=sum(r["post_unload_allowed_ms"]>=10000 for r in subset),
                            loaded_high_1s=sum(r["continuous_loaded_high_ms"]>=1000 for r in subset),
                            guards=Counter(r["guard"] for r in subset)))
    (path/"development_diagnosis.json").write_text(json.dumps(dict(summary=summary,rows=rows),indent=2))


if __name__=="__main__":
    review(Path(__file__).resolve().parent/"whole_seated_prefix_audit_cuda"/"standing_campaign")
