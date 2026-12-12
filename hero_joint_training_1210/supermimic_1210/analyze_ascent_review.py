"""Summarize long-run review traces without re-running physics or changing policies."""
from collections import Counter
from pathlib import Path
from statistics import median
import json
import math

import numpy as np

ROOT = Path(__file__).resolve().parent / "whole_seated_prefix_audit_cuda/standing_campaign/case7_ascent_3h_1212/physical_review"


def segments(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)


def duration(t,mask):
    return max((int(t[j-1]-t[i]) for i,j in segments(mask)), default=0)


def first(t,mask):
    return int(t[mask][0]) if mask.any() else None


def inspect(row,s,xy):
    t,on,guard,h,belly,other,g0,g1,f0,f1,roll,pitch,wr,wp,upright=s.T
    active=(on>0)&(guard==0)
    lost=(on>0)&(((g0>8)&(f0<.06))|((g1>8)&(f1<.06)))
    carry=active&(belly==0)&(other==0)&(g0<=8)&(g1<=8)&(f0>=.12)&(f1>=.12)&(f0+f1>=.55)
    high=carry&(h>=80)
    strict=high&(upright>0)&(np.maximum(abs(roll),abs(pitch))<=np.deg2rad(8))&(np.maximum(abs(wr),abs(wp))<=.5)

    def bounded(mask):
        value=0
        for start,end in segments(mask):
            far=np.flatnonzero(np.linalg.norm(xy[start:end]-xy[start],axis=1)>.30)
            finish=start+far[0]-1 if len(far) else end-1
            value=max(value,int(t[finish]-t[start]))
        return value

    assert bounded(strict&~np.maximum.accumulate(lost))==row["bounded_ms"]
    return dict(**row,first_loss=first(t,lost),first_low=first(t,carry&(h>=35)),
                first_high=first(t,high),high_duration=duration(t,high),
                relaxed_ms=bounded(strict),unload_with_belly=bool(np.any(lost&(t<=860)&(belly>0))),
                early_samples=int(lost[t<=860].sum()))


def stats(rows):
    kept=[r for r in rows if r["bounded_ms"]>=10000]
    losses=[r["first_loss"] for r in rows if r["first_loss"] is not None]
    early=[r for r in rows if r["first_loss"] is not None and r["first_loss"]<=860]
    eligible=lambda r,t: all(r[k] is None or r[k]>t for k in ("first_loss","first_guard_ms"))
    med=lambda values:median(values) if values else None
    return dict(n=len(rows),applied=sum(r["applied"] for r in rows),
                reached_80=sum(r["first_high"] is not None for r in rows),
                carried_80_for_100ms=sum(r["high_duration"]>=100 for r in rows),
                entered=sum(r["first_ms"] is not None for r in rows),
                s1=sum(r["bounded_ms"]>=1000 for r in rows),s3=sum(r["bounded_ms"]>=3000 for r in rows),
                s10=len(kept),s10_without_prior_loss_veto=sum(r["relaxed_ms"]>=10000 for r in rows),
                guards=sum(r["guard"]!=0 for r in rows),first_loss_through_860=len(early),
                early_belly=sum(r["unload_with_belly"] for r in early),
                early_only_one_sample=sum(r["early_samples"]==1 for r in early),
                first_loss_870_1500=sum(860<t<=1500 for t in losses),
                first_loss_after_1500=sum(t>1500 for t in losses),
                still_eligible={t:sum(eligible(r,t) for r in rows) for t in (860,1000,1200,1500,1800,2200,2600)},
                early_loss_times=dict(Counter(r["first_loss"] for r in early)),
                success_first_low_ms=med([r["first_low"] for r in kept]),
                success_first_high_after_1500=sum(r["first_high"]>1500 for r in kept),
                success_first_high_ms=med([r["first_high"] for r in kept]),
                success_first_entry_ms=med([r["first_ms"] for r in kept]),
                stages=dict(Counter(r["stage"] for r in rows)))


def by_arm(rows):
    return {name:stats([r for r in rows if r["arm"]==name]) for name in sorted({r["arm"] for r in rows})}


def load(folder):
    rows=json.loads((folder/"rows.json").read_text())
    with np.load(folder/"trace"/f'seed_{rows[0]["seed"]}.npz') as z:
        s=z["samples"]
    with np.load(folder/"position.npz") as z:
        xy=z["xy"]
        order=z["order"]
        qpos=z["qpos"]
    data=[inspect(r,s[r["lane"]],xy[r["lane"]]) for r in rows]
    prefix=s[:,:87].reshape(*order.shape,87,-1)
    equal=np.all(prefix==prefix[:,:1],axis=(1,2,3))
    loss=np.array([r["early_samples"]>0 for r in data]).reshape(order.shape)
    checks=dict(poses=len(order),unique_starts=len(np.unique(qpos,axis=0)),
                same_trace_through_860=int(equal.sum()),different_early_loss=int((loss.any(1)&~loss.all(1)).sum()))
    return data,checks


def pairs(rows):
    arms={name:{r["pose"]:r["bounded_ms"]>=10000 for r in rows if r["arm"]==name}
          for name in {r["arm"] for r in rows}}
    result={}
    for name in sorted(arms):
        ref=arms["initial"]
        comp=arms[name]
        wins=sum(comp[k] and not ref[k] for k in ref)
        losses=sum(ref[k] and not comp[k] for k in ref)
        n=wins+losses
        p=min(1.,2*sum(math.comb(n,i) for i in range(min(wins,losses)+1))/2**n)
        result[name]=dict(gains=wins,losses=losses,exact_two_sided_unadjusted=p)
    return result


def main():
    screen,check=load(ROOT/"screen")
    result=dict(screen_check=check,screen=by_arm(screen),pooled_screen_descriptive_only=stats(screen))
    development=[]
    for seed in (564743,564761):
        rows,cmp=load(ROOT/f"validation_{seed}")
        result[str(seed)]=dict(check=cmp,target=by_arm([r for r in rows if r["seat"]==2]))
        development.extend(rows)
    result["all_seats"]=by_arm(development)
    result["by_seat"]=[by_arm([r for r in development if r["seat"]==i]) for i in range(3)]
    print("validation: arm, 1/3/10 s, 10 s by seat, guards")
    for name,v in result["all_seats"].items():
        print(name,v["s1"],v["s3"],v["s10"],[group[name]["s10"] for group in result["by_seat"]],v["guards"])
    if (ROOT/"paired.json").is_file():
        rows,cmp=load(ROOT/"paired_564787")
        result["paired"]=dict(check=cmp,counts=by_arm(rows),vs_initial=pairs(rows))
        print("paired:",cmp)
        for name,v in result["paired"]["counts"].items():
            print(name, v["s1"], v["s3"], v["s10"], v["guards"], result["paired"]["vs_initial"][name])
    (ROOT/"diagnosis.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
