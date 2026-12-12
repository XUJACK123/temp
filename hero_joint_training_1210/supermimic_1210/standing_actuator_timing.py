"""Test whether measured shaft response timing explains asymmetric early folding."""
import json
from pathlib import Path
import sys
from copy import deepcopy
import numpy as np
from fit_hero_motor_envelope_1208 import runs,observations,predict
from replay_hero_motor_candidate_1208 import (TUNE,HELD,VIDEOS,full_env,apply_wheel_geometry,read,Model,
                                              get_case,native_replay,actuator_rows,brief)


def fit(root,out,source):
    cfg=read(root/"motor_envelope_1208/candidate_frozen/wheel_plant.json")
    p=cfg["hero_fold_profile"]
    records=runs(source)
    submitted=[]
    report={}
    for i,name in enumerate(("LF","LB","RF","RB","LW","RW")):
        current=dict(tau_ms=1000*p["hero_time_constants_s"][i],gain=p["hero_driver_gain"][i],
                     delay_steps=p["hero_delay_steps"][i],speed_slope=p["motor_speed_slope"][i],
                     speed_onset=p["motor_speed_onset"][i])
        obs=[observations(r,i) for r in records]
        def score(parameters,ids):
            errors=[]
            for j in ids:
                r=obs[j]
                mask=r["include"]&~r["wrap_like"]&(r["rx"]<=80000)
                errors.append(np.sqrt(np.mean((predict(r,parameters)[mask]-r["observed"][mask])**2)))
            return float(np.mean(errors))
        grid=[(current["tau_ms"],current["delay_steps"])]
        if i<4:
            grid += [(tau,delay) for tau in (4,8,12,16,20,24,28) for delay in (0,1,2)]
        params=[dict(current,tau_ms=t,delay_steps=d) for t,d in grid]
        best=min(params,key=lambda c:score(c,TUNE))
        submitted.append(best)
        report[name]=dict(baseline=current,candidate=best,tune_base=score(current,TUNE),tune_new=score(best,TUNE),
                          held_base=score(current,(*HELD,*VIDEOS)),held_new=score(best,(*HELD,*VIDEOS)))
    stock=read(full_env.BUNDLE)
    spec=apply_wheel_geometry(deepcopy(stock["models"]["nominal"]),cfg)
    model=Model(spec,stock["calibration"],cfg["field_mechanics"].get("chassis_torsional_friction_m"))
    model.end_damping=p["cushion"]
    for knee in model.ids[:,1]:
        model.model.jnt_solref[knee]=(.004,1.)
    reference=root/"calibration"
    header=read(reference/"measured_prefix.json")
    with np.load(reference/"measured_prefix.npz") as raw:
        cases={str(i):get_case(raw,header,i) for i in (*TUNE,*HELD,*VIDEOS)}
    checks={}
    for name,driver in (("baseline",[v["baseline"] for v in report.values()]),("candidate",submitted)):
        all_rows=native_replay(model,cases,actuator_rows(driver))
        held={str(i):all_rows[str(i)] for i in (*HELD,*VIDEOS)}
        checks[name]=dict(summary=brief(held),per_case=held)
    (out/"timing_trial.json").write_text(json.dumps(dict(shaft=report,motion=checks),indent=2))


if __name__=="__main__":
    fit(*map(Path,sys.argv[1:]))
