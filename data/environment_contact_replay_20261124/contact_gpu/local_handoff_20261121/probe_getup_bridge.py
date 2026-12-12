"""Evaluate a continuous curriculum from the archived rise to measured sitting poses."""
from copy import deepcopy
from argparse import ArgumentParser
from pathlib import Path
import math

import mujoco
import numpy as np
from ablate_getup_contact import BASE, OUT, launch, read, save, build_model, gaps
from probe_standing_targets import ARCHIVE, height_at_pose

def mix_quaternion(a,b,x):
    a,b=np.asarray(a),np.asarray(b)
    if a @ b<0:
        b=-b
    q=(1-x)*a+x*b
    return (q/np.linalg.norm(q)).tolist()

def bridge(x):
    archive, field = read(ARCHIVE), read(BASE)
    bundle = deepcopy(field)
    a,b,m = (v["models"]["nominal"] for v in (archive,field,bundle))
    for target, lo, hi in zip(m["bodies"],a["bodies"],b["bodies"],strict=True):
        target["quat"]=mix_quaternion(lo["quat"],hi["quat"],x)
        for g, ga, gb in zip(target["geoms"],lo["geoms"],hi["geoms"],strict=True):
            g["pos"]=((1-x)*np.asarray(ga["pos"])+x*np.asarray(gb["pos"])).tolist()
            g["quat"]=mix_quaternion(ga["quat"],gb["quat"],x)
    m["standing_clearance_m"]=height_at_pose(m,bundle["calibration"]["standing_default_rad"])
    engine=build_model(m)
    data=mujoco.MjData(engine)
    choices=archive["banks"]["nominal"]["seated"]
    assert len(choices)==1
    start=choices[0]
    for bank in bundle["banks"]["nominal"]["seated"]:
        q=((1-x)*np.asarray(start)+x*np.asarray(bank)).tolist()
        q[3:7]=mix_quaternion(start[3:7],bank[3:7],x)
        data.qpos[:]=q
        q[2]-=float(min(gaps(engine,data)))
        bank[:]=q
    for category in ("balance","recovery"):
        for bank in bundle["banks"]["nominal"][category]:
            data.qpos[:]=bank
            bank[2]-=float(min(gaps(engine,data)))
    bundle["rollout_geometry_source"]["simulated_contact_curriculum"]=dict(
        measured_fraction=x, standing_reference_m=m["standing_clearance_m"],
        basis="archive to field-rest hips, support geometry, and initial seated poses")
    return bundle

def main():
    p=ArgumentParser()
    p.add_argument("fractions",nargs="+",type=float)
    p.add_argument("--worlds",type=int,default=48)
    p.add_argument("--seed",type=int,default=97615063)
    p.add_argument("--prefix",type=int)
    p.add_argument("--folder",type=Path,default=OUT/"bridge")
    args=p.parse_args()
    args.folder.mkdir(parents=True,exist_ok=True)
    for x in args.fractions:
        assert 0<=x<=1
        tag="field_fraction_"+str(round(x*100))
        file=args.folder/(tag+".json")
        model=bridge(x)
        save(file,model)
        result=launch(args.folder,tag,file,n=args.worlds,seed=args.seed,ticks=args.prefix,
                      extras=("--handoff-signals","--record-cases"))
        print(tag, {k:result[k] for k in ("supported_50ms","handoffs","completed_stand_10s","finished")},flush=True)
if __name__=="__main__":
    main()
