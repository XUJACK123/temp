"""Isolate initial support and gas-spring travel in the Hero holdout."""
import argparse
from copy import deepcopy
from itertools import product
import json
import math
from pathlib import Path

import numpy as np
import torch

import full_env
from replay_hero_fold_1207 import (Model, TUNE, HELD, VIDEOS, actuator_profile, archived_case,
                                   compare, read, write, DT)
from wheel_brake_closed_loop import apply_wheel_geometry


def get_case(data, report, i):
    capture = (report["left_video_case"] if i == 12
               else report["train" if i < 6 else "held"][i % 6])
    return archived_case(data, i, capture["balance_ms"])


def start_fit(model, cases):
    # Fit a single mounting/stance trim from tune trials. Simultaneous wheel
    # and chassis ground contact is the qualitative video evidence.
    items = []
    for token in cases:
        axes = model.inverse(token["hub"])[0]
        starting = token["rpy"][0,:3]
        base = model.set_start(axes, starting, np.zeros(6), np.zeros(3))
        jac = []
        for i in (0,1):
            rpy = starting.copy()
            rpy[i] += np.deg2rad(.2)
            gap = model.set_start(axes, rpy, np.zeros(6), np.zeros(3))
            jac.append((gap[1:]-gap[0] - (base[1:]-base[0]))/.2)
        items.append((base[1:]-base[0],np.stack(jac,axis=1)))
    lhs=np.concatenate([j for _,j in items])
    rhs=np.concatenate([-gap for gap,_ in items])
    guess=np.linalg.lstsq(lhs,rhs,rcond=None)[0]
    center=np.clip(guess,-7,7)
    candidates={
        "zero": np.zeros(2),
        "mount_trim": center,
    }
    for r,p in product(np.arange(-1.,1.001,.5), repeat=2):
        candidates[f"r{r:+.1f}_p{p:+.1f}"]=np.clip(center+[r,p],-7.,7.)
    scored={}
    for label, degrees in candidates.items():
        gaps=[]
        for token in cases:
            start=token["rpy"][0,:3].copy()
            start[:2]+=np.deg2rad(degrees)
            axes=model.inverse(token["hub"])[0]
            gaps.append(model.set_start(axes,start,np.zeros(6),np.zeros(3))*1000)
        rms=float(np.sqrt(np.mean(np.asarray(gaps)**2)))
        scored[label]=dict(degrees=degrees.tolist(),start_gap_rms_mm=rms,gaps_mm=np.asarray(gaps).tolist())
    best=min(scored,key=lambda k: scored[k]["start_gap_rms_mm"])
    return scored, np.array(scored[best]["degrees"])


def spring_table(table, bound):
    # Exact geometry of two rigid pin offsets across one hinge:
    # squared pin distance is affine in sin(q) and cos(q).
    y=np.asarray(table["geometry"])
    q=table["q_min"]+table["q_step"]*np.arange(len(y))
    x=np.column_stack((np.ones_like(q),np.cos(q),np.sin(q)))
    a,b,c=np.linalg.lstsq(x,y[:,0]**2,rcond=None)[0]
    prediction=np.sqrt(x@np.array([a,b,c]))
    fit=float(np.abs(prediction-y[:,0]).max())
    if fit > 1.e-6:
        raise ValueError(f"CAD spring table not consistent with the rigid pin geometry: {fit}")
    valid=np.r_[q,bound]
    new_q=np.linspace(valid.min(),valid.max(),len(q))
    length=np.sqrt(a+b*np.cos(new_q)+c*np.sin(new_q))
    deriv=(-b*np.sin(new_q)+c*np.cos(new_q))/(2*length)
    at_bound=math.sqrt(a+b*math.cos(bound)+c*math.sin(bound))
    return dict(q_min=float(new_q[0]),q_step=float(new_q[1]-new_q[0]),geometry=np.column_stack((length,deriv)).tolist()), at_bound


def longer_spec(spec, calibration, reach):
    other=deepcopy(spec)
    # Assumed installation shift is evaluated against the original documented
    # uncertainty in free pin spacing. The 80 mm spring stroke is unmodified.
    preview=[]
    for j, bound, i in ((1,-reach,0),(4,reach,1)):
        other["joints"][j]["range"][i]=bound
        other["springs"][i], compress=spring_table(other["springs"][i],bound)
        preview.append(compress)
    cfg=calibration["spring"]
    required_free=min(preview)+cfg["stroke_m"]-.0004
    other["spring_overrides"]={"free_pin_distance_m": required_free}
    return other, dict(reach_rad=reach, CAD_pin_at_limit_mm=np.asarray(preview).tolist(),
        free_pin_mm=1000*required_free, free_shift_mm=1000*(required_free-cfg["free_pin_distance_m"]),
        original_stroke_mm=cfg["stroke_m"]*1000)


def paired(model, cases, trim, driver):
    rows={}
    for pair, (time, base) in cases.items():
        case=deepcopy(base)
        case["rpy"][:, :2]+=np.deg2rad(trim)
        q=model.inverse(case["hub"])
        q[:, (2,5)]=-(case["axis"][:, (5,4)]-case["axis"][0,(5,4)])
        qvel=np.gradient(q,DT,axis=0)
        qvel[0]=0.
        pred,gaps,invalid=model.forward(case,q,qvel,time,"can_hero_response",driver)
        # Reference pitch is the measured change from the calibrated start.
        rows[pair]=compare(time,case,pred,gaps,invalid)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    cfg=read(a.inputs/"wheel_plant.json")
    bundle=read(full_env.BUNDLE)
    spec=apply_wheel_geometry(deepcopy(bundle["models"]["nominal"]),cfg)
    capture=read(a.reference/"measured_prefix.json")
    samples=np.load(a.reference/"measured_prefix.npz")
    cases={str(i):get_case(samples,capture,i) for i in (*TUNE,*HELD,*VIDEOS)}
    driver=actuator_profile(bundle,capture["can_response"])
    torsion=cfg["field_mechanics"].get("chassis_torsional_friction_m")
    model=Model(spec,bundle["calibration"],torsion)
    trim_grid,trim=start_fit(model,[cases[str(i)][1] for i in TUNE])
    result=dict(trim_tune=trim.tolist(),trim_grid=trim_grid,test_cases=list(cases),arms={})
    for name,plant,vec in (("original_start",spec,[0.,0.]),("shared_trim",spec,trim)):
        result["arms"][name]=dict(rows=paired(Model(plant,bundle["calibration"],torsion),cases,vec,driver))
    # 0.01 rad beyond the most compressed reference in the fitting cases,
    # rounded to two decimal places. Replay both start hypotheses separately.
    max_train=max(np.abs(model.inverse(cases[str(i)][1]["hub"],limit=False)[:, [1,4]]).max() for i in TUNE)
    bound=float(math.ceil((max_train+.01)*100)/100)
    extended, meta=longer_spec(spec,bundle["calibration"],bound)
    result["travel"]=meta
    for name,vec in (("travel_only",[0.,0.]),("travel_and_trim",trim)):
        result["arms"][name]=dict(rows=paired(Model(extended,bundle["calibration"],torsion),cases,vec,driver))
    for key,arm in result["arms"].items():
        print(key,[round(np.mean(arm["rows"][str(i)]["axle_rmse_mm"]),1) for i in (*HELD,*VIDEOS)],
             "invalid",[arm["rows"][str(i)]["spring_invalid_steps"] for i in (*HELD,*VIDEOS)],flush=True)
    print("trim degrees",trim,"travel",meta,flush=True)
    write(a.out/"geometry_contact_comparison.json",result)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        main()

