"""Summarize the longest pre-handoff ready interval once per seated start."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from firmware_readiness import FirmwareReadiness, GATE_LIMITS
from transfer_recovery import save_json


def analyze(folder, header):
    outcome=json.loads((folder/"firmware_closed_loop.json").read_text())
    records=outcome["records"]
    chunks=sorted(folder.glob("control_*.pt"))
    guard=FirmwareReadiness(header,"cpu")
    raw=torch.cat([torch.load(p,weights_only=True) for p in chunks])
    rows=[]
    for i in range(outcome["worlds"]):
        v=raw[:,i]
        active=v[:,19].bool()
        supported=(v[:,20]>0) & active
        times=torch.arange(len(v))*2
        pre=active.clone()
        h=records["handoff_ms"][i]
        if h>=0:
            pre &= times<h
        if supported.any():
            pre &= times>=times[supported][0]
        else:
            pre[:]=False
        row=dict(case=i,seat=records["seat"][i],support_ms=10*records["peak_wheel_support_ticks"][i],
                 handoff_ms=h,failed_ms=records["failed_ms"][i],complete_ms=records["complete_ms"][i])
        row["status"]="never_loaded" if not supported.any() else "never_ready"
        ok=(pre & v[:,18].bool()).numpy()
        edges=np.diff(np.r_[False,ok,False].astype(np.int8))
        starts,ends=np.where(edges==1)[0],np.where(edges==-1)[0]
        if len(starts):
            k=int(np.argmax(ends-starts)); a=int(starts[k]);b=int(ends[k])
            row.update(start_ms=2*a,span_ms=2*(b-a-1))
            if b==len(pre) or not pre[b]:
                row["status"]="handoff" if h>=0 and b*2==h else "end_of_observation"
            else:
                row["status"]="interrupted"
                tests=guard(v[b:b+1,:18],violations=True)
                row["first_loss"]=[k for k,val in tests.items() if val.item()]
                assert row["first_loss"] and not guard(v[b:b+1,:18]).item()
                row["break_ms"]=b*2
                row["margins"]={k:float(val[0]) for k,val in guard(v[b:b+1,:18],margins=True).items()}
        elif row["support_ms"]>=1000:
            idx=torch.where(pre & supported & v[:,15].bool())[0]
            if len(idx):
                margins=guard(v[idx,:18],margins=True)
                keys=list(margins)
                worst,axis=torch.stack([-margins[k]/GATE_LIMITS[k] for k in keys],dim=1).max(1)
                pick=int(worst.argmin())
                row.update(closest_ms=int(idx[pick])*2,largest_deficit=keys[int(axis[pick])],
                           normalized_deficit=float(worst[pick]))
        if h>=0 and row["failed_ms"]>=h:
            j=row["failed_ms"]//2
            row["post_handoff_loss"]=[k for k,val in guard(v[j:j+1,:18],violations=True).items() if val.item()]
        rows.append(row)
    def summarize(group):
        missed=[r for r in group if r["handoff_ms"]<0]
        losses=Counter(k for r in missed for k in r.get("first_loss",[]))
        exclusive=Counter(r["first_loss"][0] for r in missed if len(r.get("first_loss",[]))==1)
        return dict(n=len(group),handoffs=len(group)-len(missed), missed=len(missed),
                    no_handoff_outcomes=dict(Counter(r["status"] for r in missed)),
                    first_loss=dict(losses),sole_first_loss=dict(exclusive),
                    nearest_deficits=dict(Counter(r["largest_deficit"] for r in missed if "largest_deficit" in r)),
                    elapsed_ge_500ms=sum(r.get("span_ms",0)>=500 for r in missed),
                    after_handoff_loss=dict(Counter(k for r in group for k in r.get("post_handoff_loss",[]))))
    primary=[r for r in rows if r["support_ms"]>=1000]
    result=dict(all=summarize(rows),support_1s=summarize(primary),
                by_seat={s:summarize([r for r in primary if r["seat"]==s]) for s in sorted({r["seat"] for r in rows})},
                rows=rows,raw_columns="0:18 firmware inputs; 18 ready; 19 live; 20 completed support ticks; 21:23 wheel speeds; 23:29 motor request; 29:35 actuator estimate")
    save_json(folder/"interruptions.json",result)
    print(folder.name,result["support_1s"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("header",type=Path)
    p.add_argument("folders",type=Path,nargs="+")
    a=p.parse_args()
    torch.set_num_threads(2)
    for folder in a.folders: analyze(folder,a.header)
