"""Test whether nominal-PD target pulses can unload a tail-raised seated robot."""
import argparse
from pathlib import Path

import numpy as np
import torch

import coordination_target_control as pd
from board_field_env import setup
from fudan_recover import HORIZON, SIDE_ORDER
from train_fudan_recover import counters, load_policy, vary_seated_starts
from train_fudan_tail_first_v3 import CONFIG, TailEnv, action, status
from train_pure_rl import save_json

HIPS,KNEES,WHEELS=[0,3],[1,4],[2,5]
SEATS=12
AUTHORITY_NM=[16.,12.,1.2,16.,12.,1.2]
TARGET_RAD=[.53,.55,1.6,.53,.55,1.6]


def state(env):
    out=dict(env.capture(env.ids))
    out.update({"counter."+k:v.clone() for k,v in counters(env).items() if v.ndim and len(v)==env.n})
    out.update({"seq."+k:v.clone() for k,v in env.sequence.data().items()})
    return out


def restore(env, saved):
    picks=env.ids%len(saved["history"])
    env.restore(env.ids,saved,picks)
    for k,v in counters(env).items():
        if "counter."+k in saved:
            v.copy_(saved["counter."+k][picks])
    for k,v in env.sequence.data().items():
        v.copy_(saved["seq."+k][picks])


@torch.no_grad()
def starts(factory,actor,n,seed):
    env=TailEnv(factory,n,seed,CONFIG["ordered"],False)
    vary_seated_starts(env,seed,None)
    env.forward()
    seated=state(env)
    tail={k:v.clone() for k,v in seated.items()}
    found=torch.zeros_like(env.done)
    for _ in range(int(env.e.pre_enable_wait.max())+165):
        env.step(action(actor,env),HORIZON)
        selected=(env.sequence.times[:,0]>=0)&~found&~env.done
        if selected.any():
            now=state(env)
            for k in tail:
                tail[k][selected]=now[k][selected]
            found|=selected
        if found.all():
            break
    env.e.close()
    if not found.all():
        raise RuntimeError(f"Only {found.sum().item()}/{n} arrivals at supported tail pose")
    ordered=tail["counter.elapsed"].reshape(n//3,3)
    return seated,tail,ordered.float().median(0).values


def nominal_offset(env,command,values,mode):
    e=env.e
    ctrl=e.coordination_target_controller
    base=command[:,SIDE_ORDER]
    vals=values.clone()
    if mode=="position":
        vals[:,HIPS+KNEES] /= ctrl.scale[HIPS+KNEES]
        return (base+vals).clamp(ctrl.minimum,ctrl.maximum)[:,SIDE_ORDER]
    q=e._reported_positions(e.qpos[:,7:])
    qd=e.observer.qd
    ratio=e.plant.linkage(q)
    side=e.plant.sign
    spring,_=e.plant.spring(q,torch.zeros_like(q))
    args=(q,qd,ctrl.reference,ratio,side,spring,ctrl.scale)
    raw=pd.targets_to_requests(base,*args)
    velocity=qd.clone()
    velocity[:,HIPS]=side*qd[:,HIPS]
    velocity[:,KNEES]=side*(qd[:,HIPS]+qd[:,KNEES]/ratio)
    lo=-e.cap*((e.free+velocity)/(e.free-e.rated)).clamp(0.,1.)
    hi=e.cap*((e.free-velocity)/(e.free-e.rated)).clamp(0.,1.)
    desired=raw.clamp(lo,hi)+vals
    clipped_knee=desired[:,KNEES].clamp(lo[:,KNEES],hi[:,KNEES])
    desired[:,HIPS]+=raw[:,KNEES].clamp(lo[:,KNEES],hi[:,KNEES])-clipped_knee
    targets=pd.requests_to_targets(desired.clamp(lo,hi),*args).clamp(ctrl.minimum,ctrl.maximum)
    inactive=vals.abs().sum(1)<1.e-7
    return torch.where(inactive[:,None],base,targets)[:,SIDE_ORDER]


@torch.no_grad()
def sample(factory, actor, seed, saved, knobs, mode, *, full_onset=None):
    n=len(saved["history"])
    arms=len(knobs)
    env=TailEnv(factory,arms*n,seed,CONFIG["front_recovery"],False)
    count=int(env.e.pre_enable_wait.max())+158 if full_onset is not None else 70
    restore(env,saved)
    what=env.e.tensor(knobs).repeat_interleave(n,0)
    select=(full_onset[env.seat] if full_onset is not None else env.elapsed.clone())
    from_tail=env.e.drive.new_zeros(env.n)
    lift=env.e.drive.new_zeros(env.n)
    for _ in range(count):
        age=env.elapsed-select-what[:,0].round()
        ix=(age[:,None]>=torch.tensor([0,10,22,38],device=env.device)).sum(1)-1
        bank=what[:,1:].reshape(-1,3,6)
        change=bank[env.ids,ix.clamp(0,2)]
        level=((age+1)/2.).clamp(0.,1.)*((38-age)/4.).clamp(0.,1.)
        change=change*level[:,None]
        env.step(nominal_offset(env,action(actor,env),change,mode),HORIZON)
        wheel,belly,other=env.e._contact_values()
        valid=(env.e.phase>0)&~env.done&~other&(wheel.amin(1)>=.12)&(env.sequence.times[:,0]>=0)
        new=torch.minimum(wheel.sum(1),1.-env.belly_force())
        from_tail.copy_(from_tail.maximum(torch.where(valid,new,0.)))
        lift.copy_(lift.maximum(torch.where(valid&~belly&(wheel.sum(1)>=.55),env.e._clearance(),0.)))
    buckets=[]
    for i in range(arms):
        s=slice(i*n,(i+1)*n)
        times=env.sequence.times[s]
        buckets.append(dict(tail=int((times[:,0]>=0).sum()),transfer=int((times[:,1]>=0).sum()),
           lift=int((times[:,2]>=0).sum()),transfer_seat=[int((times[j::3,1]>=0).sum()) for j in range(3)],
           lift_seat=[int((times[j::3,2]>=0).sum()) for j in range(3)],share=100*float(env.sequence.share_best[s].mean()),
           peak_share=100*float(from_tail[s].mean()),loaded_mm=1000*float(lift[s].mean()),
           peak_loaded_mm=1000*float(lift[s].max()),hip=int(((env.reason[s]&1)!=0).sum())))
    env.e.close()
    return buckets


def rank(row):
    return row["lift"],row["transfer"],-row["hip"],row["loaded_mm"],row["share"],row["peak_share"]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for item in ("inputs","checkpoint","out"):
        p.add_argument("--"+item,required=True,type=Path)
    args=p.parse_args()
    folder=args.out
    folder.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    rng=np.random.default_rng(654989)
    with torch.cuda.stream(torch.cuda.Stream()):
        factory=setup(args.inputs,folder)
        actor=load_policy(args.checkpoint)
        seeds=(654901,654923)
        starts_by_seed={seed:starts(factory,actor,SEATS,seed) for seed in seeds}
        curated=[]
        for mode,limit in (("position",TARGET_RAD),("motor",AUTHORITY_NM)):
            width=np.r_[7.,np.tile(limit,3)]
            pool=[]
            for generation,seed in enumerate(seeds+seeds[:1]):
                _,snap,_=starts_by_seed[seed]
                before=np.zeros((1,len(width)))
                if generation:
                    top=np.stack([p for _,p in pool[:12]])
                    window=top[rng.integers(len(top),size=144)]+rng.normal(0,.30,(144,len(width)))*width
                else:
                    window=rng.uniform(-1,1,size=(144,len(width)))*width
                    # In the seated geometry right flexion is negative and left flexion positive.
                    window[:36,2::6]*=-.65
                    window[:36,5::6]=np.abs(window[:36,5::6])
                knobs=np.vstack((before,window.clip(-width,width)))
                status(folder,"path_scan",mode=mode,generation=generation+1,worlds=SEATS*len(knobs))
                rows=sample(factory,actor,seed,snap,knobs,mode)
                pool.extend((r,v.copy()) for r,v in zip(rows[1:],knobs[1:],strict=True))
                pool.sort(key=lambda rv:rank(rv[0]),reverse=True)
                save_json(folder/f"{mode}_{generation+1}.json",dict(rows=rows,knobs=knobs.tolist()))
            curated.append((mode,[v for _,v in pool[:4]]))
        selected=[]
        for mode,recipes in curated:
            by_seed=[]
            for seed in (654951,654977):
                full,_,_=starts(factory,actor,36,seed)
                onset=torch.stack([x[2] for x in starts_by_seed.values()]).median(0).values
                pool=np.vstack((np.zeros(19),recipes))
                rows=sample(factory,actor,seed,full,pool,mode,full_onset=onset)
                by_seed.append(dict(seed=seed,rows=rows))
            selected.append(dict(mode=mode,recipes=np.asarray(recipes).tolist(),results=by_seed))
            save_json(folder/"full_seated.json",selected)
        status(folder,"scan_complete",modes=[m[0] for m in curated])


if __name__=="__main__":
    main()
