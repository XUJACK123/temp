"""Verify coupled contact initialization and a passive gas-spring end-stop hypothesis."""
import argparse
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np
import torch

import full_env
from probe_hero_fold_start_1207 import corrected
from probe_hero_fold_support_1207 import get_case
from replay_hero_fold_1207 import DT, HELD, TUNE, VIDEOS, Model, actuator_profile, compare, read, write
from sweep_hero_fold_spring_1207 import model_for, score
from wheel_brake_closed_loop import apply_wheel_geometry


def run(mdl,cases,driver):
    rows={}
    for key,(time,condition) in cases.items():
        real=deepcopy(condition)
        q=mdl.inverse(real["hub"])
        q[:,(2,5)]=-(real["axis"][:,(5,4)]-real["axis"][0,(5,4)])
        velocity=np.gradient(q,DT,axis=0)
        velocity[0]=0.
        real["rpy"][:,:3]+=corrected(mdl,real,q,[0.,0.])
        prediction,gaps,bad=mdl.forward(real,q,velocity,time,"can_hero_response",driver,
                                        online_geometry=True)
        rows[key]=compare(time,real,prediction,gaps,bad)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for f in ("inputs","reference","out"):
        p.add_argument(f"--{f}",type=Path,required=True)
    p.add_argument("--refine",action="store_true")
    a=p.parse_args()
    cfg=read(a.inputs/"wheel_plant.json")
    stock=read(full_env.BUNDLE)
    spec=apply_wheel_geometry(deepcopy(stock["models"]["nominal"]),cfg)
    torsion=cfg["field_mechanics"].get("chassis_torsional_friction_m")
    report=read(a.reference/"measured_prefix.json")
    clip=read(a.reference/"geometry_contact_comparison.json")
    reach=clip["travel"]["reach_rad"]
    tape=np.load(a.reference/"measured_prefix.npz")
    driver=actuator_profile(stock,report["can_response"])
    inputs={str(i):get_case(tape,report,i) for i in (*TUNE,*HELD,*VIDEOS)}
    small={str(i):inputs[str(i)] for i in (0,3)}
    train={str(i):inputs[str(i)] for i in TUNE}
    held={str(i):inputs[str(i)] for i in (*HELD,*VIDEOS)}

    def make(pressure,lateral,onset):
        shape=deepcopy(spec)
        shape["bodies"][0]["com"][1]*=lateral
        model,details=model_for(("measured_range",20.,.004,1.),shape,stock["calibration"],torsion,reach)
        model.end_damping=[(3.4,.18,4.),(onset,.16,pressure)]
        return model,details

    screen=[]
    combinations = product((20.,28.,42.,55.),(0.,), (3.66,3.70,3.73)) if a.refine else product((4.,8.,12.,18.),(0.,.5,1.),(3.72,))
    for cushion,lateral,onset in combinations:
        mdl,details=make(cushion,lateral,onset)
        rows=run(mdl,small,driver)
        screen.append(dict(cushion=cushion,lateral=lateral,onset=onset,screen=score(rows)))
        print(screen[-1],flush=True)
    fit=[]
    for sample in sorted(screen,key=lambda r:r["screen"])[:4]:
        mdl,details=make(sample["cushion"],sample["lateral"],sample["onset"])
        scored=run(mdl,train,driver)
        fit.append(dict(sample=sample,parameters=details,score=score(scored),tune=scored))
    selected=min(fit,key=lambda x:x["score"])
    mdl,details=make(selected["sample"]["cushion"],selected["sample"]["lateral"],selected["sample"]["onset"])
    selected["held"]=run(mdl,held,driver)
    original=run(Model(spec,stock["calibration"],torsion),held,driver)
    print("held",[(k,round(np.mean(v["axle_rmse_mm"]),1),v["reach_time_measured_sim_ms"]["200"],
          v["spring_invalid_steps"]) for k,v in selected["held"].items()],flush=True)
    file = "coupled_end_contact_refine.json" if a.refine else "coupled_end_contact_sensitivity.json"
    write(a.out/file,dict(screen=screen,fit=fit,baseline=original))


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        main()

