"""Held-out spring damping and compression-limit sensitivity for the Hero fold."""
import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

import full_env
from probe_hero_fold_support_1207 import get_case, longer_spec, paired, spring_table
from replay_hero_fold_1207 import HELD, TUNE, VIDEOS, Model, actuator_profile, read, write
from wheel_brake_closed_loop import apply_wheel_geometry


def model_for(tag, spec, calibration, torsion, reach):
    name, viscosity, stop_time, force_scale = tag
    calibration = deepcopy(calibration)
    mechanical = deepcopy(spec)
    info = dict(mode=name, spring_damping_ns_m=viscosity, joint_stop_time_s=stop_time,
                spring_curve_force_multiplier=force_scale)
    if name in ("measured_range", "hero_vmc_range"):
        mechanical, travel = longer_spec(spec, calibration, reach)
        physical_stroke_m = calibration["spring"]["stroke_m"]
        # Tabulate the original CAD function past the ideal joint limit so
        # a brief compliant limit penetration still uses the right pin length.
        for side, sign in enumerate((-1, 1)):
            spring, _ = spring_table(spec["springs"][side], sign*(reach+.06))
            mechanical["springs"][side] = spring
        info.update(travel, spring_stroke_mm=1000*physical_stroke_m)
    spring = calibration["spring"]
    spring["viscous_damping_ns_m"] = viscosity
    curve = spring["curve"]["force_n"]
    spring["curve"]["force_n"] = [value*force_scale for value in curve]
    mdl = Model(mechanical,calibration,torsion)
    if name == "hero_vmc_range":
        mdl.hero_spring = (416.667*force_scale, viscosity)
        info["firmware_axial_prior_n_per_m"] = mdl.hero_spring[0]
    for knee in mdl.ids[:,1]:
        mdl.model.jnt_solref[knee] = (stop_time,1.)
    return mdl, info


def score(rows):
    def one(row):
        a,b=row["reach_time_measured_sim_ms"]["200"]
        delayed = 0. if a is None else (.30 if b is None else abs(a-b)/1000.)
        terminal=np.mean(np.abs(np.array(row["final_leg_sim_mm"])-row["final_leg_real_mm"]))
        return (np.mean(row["axle_rmse_mm"])+.30*terminal+.06*delayed*1000+
                .40*row["spring_invalid_steps"])
    return float(np.mean([one(r) for r in rows.values()]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("inputs","reference","out"):
        p.add_argument(f"--{k}",type=Path,required=True)
    a=p.parse_args()
    report=read(a.reference/"geometry_contact_comparison.json")
    cfg=read(a.inputs/"wheel_plant.json")
    bundle=read(full_env.BUNDLE)
    spec=apply_wheel_geometry(deepcopy(bundle["models"]["nominal"]),cfg)
    base_cal=bundle["calibration"]
    t=cfg["field_mechanics"].get("chassis_torsional_friction_m")
    capture=read(a.reference/"measured_prefix.json")
    raw=np.load(a.reference/"measured_prefix.npz")
    trim=np.array(report["trim_tune"])
    driver=actuator_profile(bundle,capture["can_response"])
    cases={str(i):get_case(raw,capture,i) for i in (*TUNE,*HELD,*VIDEOS)}
    subset={str(i):cases[str(i)] for i in (TUNE[0],TUNE[2])}
    train={str(i):cases[str(i)] for i in TUNE}
    hold={str(i):cases[str(i)] for i in (*HELD,*VIDEOS)}
    reach=report["travel"]["reach_rad"]
    tags=[("original",20.,.008,1.),("original",20.,.004,1.),
          ("original",100.,.004,1.),("measured_range",20.,.004,1.),
          ("measured_range",100.,.004,1.),("measured_range",220.,.004,1.),
          ("measured_range",420.,.004,1.),("measured_range",800.,.004,1.),
          ("measured_range",1300.,.004,1.),("measured_range",800.,.004,1.15),
          ("measured_range",420.,.004,1.15),
          ("measured_range",420.,.004,.90),
          ("hero_vmc_range",20.,.004,1.0),("hero_vmc_range",70.,.004,1.0),
          ("hero_vmc_range",150.,.004,1.0),("hero_vmc_range",350.,.004,1.0),
          ("hero_vmc_range",150.,.004,1.25),("hero_vmc_range",350.,.004,1.25)]
    sweep=[]
    for tag in tags:
        model,meta=model_for(tag,spec,base_cal,t,reach)
        rows=paired(model,subset,trim,driver)
        sweep.append(dict(tag=tag,parameters=meta,tune_sub_score=score(rows),rows=rows))
        print(tag,round(sweep[-1]["tune_sub_score"],1),flush=True)
    ordered=sorted(sweep,key=lambda r:r["tune_sub_score"])
    finalists=list(ordered[:3])
    for family in ("original","measured_range","hero_vmc_range"):
        best=next(r for r in ordered if r["tag"][0]==family)
        if not any(r is best for r in finalists):
            finalists.append(best)
    kept=[]
    for trial in finalists:
        model,meta=model_for(trial["tag"],spec,base_cal,t,reach)
        full=paired(model,train,trim,driver)
        kept.append(dict(tag=trial["tag"],parameters=meta,score=score(full),tune=full))
    kinds=set()
    # Keep the best standard and extended model regardless of variance.
    for row in sorted(kept,key=lambda r:r["score"]):
        if row["tag"][0] in kinds:
            continue
        kinds.add(row["tag"][0])
        model,_=model_for(row["tag"],spec,base_cal,t,reach)
        row["held"]=paired(model,hold,trim,driver)
        print(row["tag"],[round(np.mean(x["axle_rmse_mm"]),1) for x in row["held"].values()],
              "invalid",[x["spring_invalid_steps"] for x in row["held"].values()],flush=True)
    write(a.out/"spring_sensitivity_with_hero_prior.json",dict(sweep=sweep,finalists=kept))


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        main()


