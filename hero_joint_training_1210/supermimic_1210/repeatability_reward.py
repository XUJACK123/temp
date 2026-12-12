"""Score archived trajectories with physical time, using dimensionless wheel load."""
import json
from pathlib import Path
import numpy as np
import torch


def score(s, centers):
    t,on,guard,h,belly,other,gr,gl,fr,fl,roll,pitch,wr,wp,upright = s.T
    valid=(on>0)&(guard==0)
    carrying=valid&(belly==0)&(other==0)&(fr>=.12)&(fl>=.12)&(fr+fl>=.55)&(gr<=8)&(gl<=8)
    tilt=np.maximum(abs(roll),abs(pitch))
    rate=np.maximum(abs(wr),abs(wp))
    standing=carrying&(h>=80)&(upright>0)&(tilt<=np.deg2rad(8))&(rate<=.5)
    peak=np.maximum.accumulate(np.where(carrying,h,0).clip(0,180))
    skew=np.pad(abs(centers[:,0]-centers[:,1]),(0,len(s)-len(centers)),mode="edge")
    lost=valid & np.maximum.accumulate(carrying) & ~carrying
    duration=np.arange(len(s))-np.maximum.accumulate(np.where(~lost,np.arange(len(s)),-1))
    terms=dict(stand=.01*standing,progress=.0002*np.diff(peak,prepend=0),
               attitude=-.001*valid*np.minimum(tilt/.3,2),rate=-.0005*valid*np.minimum(rate/2,2),
               unload=-.003*lost*np.minimum(duration/8,1),skew=-.001*valid*np.minimum(skew/120,2))
    return {k:float(v[1:].sum()) for k,v in terms.items()}


def audit(out, directory):
    rows=[]
    observations=[]
    for i in range(1,7):
        p=directory/"confirmation"/f"floor_{i}"
        commands=torch.load(p/"commands.pt",map_location="cpu",weights_only=True)
        with np.load(p/"seed_515013.npz") as f:
            for slot,case in enumerate((24,7)):
                s=f["samples"][case]
                terms=score(s,commands["centers"][slot].numpy())
                rows.append(dict(reset=i,case=case,terms=terms,total=sum(terms.values())))
                if case==7:
                    observations.append(np.column_stack((s[:112,3],s[:112,8:10],s[:112,11],s[:112,13],
                                                          commands["actions"][slot,:112,[2,5]].numpy())))
    records=json.loads((directory/"confirmation/result.json").read_text())["independent"]
    success=np.array([r[1]["stand_ms"]>0 for r in records])
    traces=np.stack(observations)
    separated={}
    for k,name in enumerate(("height_mm","right_load","left_load","pitch","pitch_rate","wheel_2","wheel_5")):
        a,b=traces[success,:,k],traces[~success,:,k]
        disjoint=(a.min(0)>b.max(0))|(b.min(0)>a.max(0))
        ix=np.flatnonzero(np.convolve(disjoint.astype(int),np.ones(3),"valid")==3)
        separated[name]=int(ix[0]*10) if len(ix) else None
    totals=np.array([r["total"] for r in rows]).reshape(6,2)
    result=dict(traces=rows,first_three_disjoint_frames_ms=separated,
                ranking_pass=bool(totals[success,1].min()>totals[:,0].max() and totals[:,0].min()>totals[~success,1].max()))
    (out/"reward_audit.json").write_text(json.dumps(result,indent=2))

def audit_position_reward(campaign, confirmation):
    """Check the current reward on real physical moving and nonmoving replays."""
    old = json.loads((confirmation/"result.json").read_text())["independent"]
    cases = {"long": [], "short": [], "low": []}
    for i, physical in enumerate(old,1):
        folder = confirmation/f"floor_{i}"
        board = torch.load(folder/"commands.pt",map_location="cpu",weights_only=True)
        with np.load(folder/"seed_515013.npz") as data:
            for slot,lane in enumerate((24,7)):
                duration = physical[slot]["stand_ms"]
                name = "long" if duration>=9000 else "short" if duration>0 else "low"
                components = score(data["samples"][lane],board["centers"][slot].numpy())
                cases[name].append(dict(reset=i,lane=lane,stand_ms=duration,score=sum(components.values())))

    source = campaign/"reviews/fold_ppo_10/known_02"
    lane = 13
    with np.load(source/"seed_515013.npz") as physical, np.load(source/"position.npz") as position:
        s,xy = physical["samples"][lane],position["xy"][lane]
    t,on,guard,h,belly,other,gr,gl,fr,fl,roll,pitch,wr,wp,upright = s.T
    strict = (on>0)&(guard==0)&(h>=80)&(upright>0)&(belly==0)&(other==0)
    strict &= (gr<=8)&(gl<=8)&(fr>=.12)&(fl>=.12)&(fr+fl>=.55)
    strict &= (np.maximum(abs(roll),abs(pitch))<=np.deg2rad(8))&(np.maximum(abs(wr),abs(wp))<=.5)
    edges=np.flatnonzero(np.diff(np.r_[False,strict,False]))
    crossings = []
    for start,end in zip(edges[::2],edges[1::2]):
        excursion=np.linalg.norm(xy[start:end]-xy[start],axis=1)
        too_far=np.flatnonzero(excursion>.30)
        if len(too_far):
            crossings.append(dict(start_ms=int(t[start]),end_ms=int(t[end-1]),
                first_outside_ms=int(t[start+too_far[0]]),max_m=float(excursion.max())))
    if not crossings:
        raise ValueError("Rolling reward example must physically exceed 30 cm while strictly upright")
    # The moving replay lacks per-frame wheel-center skew. Zero skew gives
    # its maximum possible reward because the actual skew term is a penalty.
    upper = sum(score(s,np.zeros((len(s),2))).values())
    long_floor = min(row["score"] for row in cases["long"])
    short_ceiling = max(row["score"] for row in cases["short"])
    low_ceiling = max(row["score"] for row in cases["low"])
    short_floor = min(row["score"] for row in cases["short"])
    result = dict(archived_cases=cases,moving=dict(source=str(source.relative_to(campaign)),lane=lane,
                   strict_intervals_over_30cm=crossings,upper_bound_without_skew=upper),
                  ranking_pass=(long_floor>max(upper,short_ceiling) and short_floor>low_ceiling),
                  rolling_can_outscore_long=upper>=long_floor,
                  long_floor=long_floor,short_ceiling=short_ceiling,low_ceiling=low_ceiling)
    output=campaign/"case24_approach/position_reward_audit.json"
    temporary=output.with_suffix(".partial")
    temporary.write_text(json.dumps(result,indent=2))
    temporary.replace(output)
    return result


if __name__=="__main__":
    base=Path(__file__).resolve().parent
    audit(base/"repeatability_1211",base/"whole_seated_prefix_audit_cuda/observer_7")
