"""Check torque candidates against the same frozen seated motion on both engines."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

import full_env
from check_hero_fold_warp_1207 import run as warp_replay
from fit_hero_motor_envelope_1208 import observations, runs, score as torque_score
from probe_hero_fold_start_1207 import corrected
from probe_hero_fold_support_1207 import get_case
from replay_hero_fold_1207 import DT, HELD, TUNE, VIDEOS, Model, read, write
from sweep_hero_fold_contact_cushion_1207 import run as native_replay
from wheel_brake_closed_loop import apply_wheel_geometry
from prepare_hero_fold_1207 import MOTORS


def actuator(fit, name):
    rows=[fit["channels"][motor]["models"][name]["parameters"] for motor in MOTORS]
    return actuator_rows(rows)


def actuator_rows(rows):
    tau=np.asarray([p["tau_ms"] for p in rows])*.001
    driver=dict(alpha=-np.expm1(-DT/tau.clip(1.e-8)),
                delay=np.asarray([p["delay_steps"] for p in rows]),gain=np.asarray([p["gain"] for p in rows]))
    if any(p["speed_slope"] for p in rows):
        for key in ("speed_slope","speed_onset"):
            driver[key]=np.asarray([p[key] for p in rows])
    return driver


def brief(rows):
    rmses=[float(np.mean(row["axle_rmse_mm"])) for row in rows.values()]
    valid=[row["reach_time_measured_sim_ms"]["200"] for row in rows.values()]
    offsets=[b-a for a,b in valid if a is not None and b is not None]
    return dict(mean_axle_rmse_mm=float(np.mean(rmses)),max_axle_rmse_mm=max(rmses),
                reach_200_count=len(offsets),reach_200_max_abs_ms=max(map(abs,offsets),default=None),
                spring_invalid_steps=sum(row["spring_invalid_steps"] for row in rows.values()))


def blends(fit):
    original=[fit["channels"][m]["models"]["frozen"]["parameters"] for m in MOTORS]
    fitted=[fit["channels"][m]["models"]["speed_envelope"]["parameters"] for m in MOTORS]
    for response in (0.,.08,.16,.25,.35):
        for speed in (0.,.10,.20,.35,.50):
            if response==speed==0.:
                continue
            rows=[]
            for before,after in zip(original,fitted):
                row=dict(before)
                for field in ("tau_ms","gain"):
                    row[field]+=response*(after[field]-before[field])
                row["speed_slope"]=speed*after["speed_slope"]
                row["speed_onset"]=after["speed_onset"]
                rows.append(row)
            yield response,speed,rows


def screen_mild(ctx, cases, fit, records, out):
    archive=[[observations(run,j) for run in records] for j in range(4)]
    def errors(rows, indices):
        return [torque_score([archive[j][i] for i in indices],rows[j])["rmse_nm"] for j in range(4)]
    plain=[fit["channels"][m]["models"]["frozen"]["parameters"] for m in MOTORS]
    training={str(i):cases[str(i)] for i in TUNE}
    base=brief(native_replay(ctx,training,actuator_rows(plain)))
    base_error=np.asarray(errors(plain,TUNE))
    rows=[]
    for response,speed,parameters in blends(fit):
        shape=brief(native_replay(ctx,training,actuator_rows(parameters)))
        rmse=errors(parameters,TUNE)
        eligible=(shape["mean_axle_rmse_mm"]<=base["mean_axle_rmse_mm"]+1.
                  and shape["max_axle_rmse_mm"]<=30. and shape["reach_200_count"]==len(TUNE)
                  and shape["reach_200_max_abs_ms"]<=50. and not shape["spring_invalid_steps"])
        rows.append(dict(response_fraction=response,speed_fraction=speed,parameters=parameters,
                         motion=shape,torque_train_nm=rmse,eligible=eligible,
                         relative_error=float(np.mean(np.asarray(rmse)/base_error))))
    ordered=sorted((r for r in rows if r["eligible"]),key=lambda r:r["relative_error"])
    write(out/"mild_training_screen.json",dict(base_motion=base,base_torque_train_nm=base_error.tolist(),
                                                tried=rows,selected=ordered[:3]))
    return [(f"mild_{i+1}",row,errors(row["parameters"],HELD)) for i,row in enumerate(ordered[:3])]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for f in ("inputs","reference","fit","out"):
        p.add_argument(f"--{f}",type=Path,required=True)
    p.add_argument("--mild-source",type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    cfg=read(a.inputs/"wheel_plant.json")
    profile=cfg["hero_fold_profile"]
    bundle=read(full_env.BUNDLE)
    spec=apply_wheel_geometry(deepcopy(bundle["models"]["nominal"]),cfg)
    calibration=bundle["calibration"]
    ctx=Model(spec,calibration,cfg["field_mechanics"].get("chassis_torsional_friction_m"))
    ctx.end_damping=profile["cushion"]
    for knee in ctx.ids[:,1]:
        ctx.model.jnt_solref[knee]=(0.004,1.)
    header=read(a.reference/"measured_prefix.json")
    raw=np.load(a.reference/"measured_prefix.npz")
    ids=(*TUNE,*HELD,*VIDEOS)
    cases={str(i):get_case(raw,header,i) for i in ids}
    held=tuple(map(str,(*HELD,*VIDEOS)))
    fit=read(a.fit)
    report={}
    if a.mild_source is None:
        profiles=[(name,actuator(fit,name),{}) for name in ("frozen","linear","speed_envelope")]
        filename="motion_regression.json"
    else:
        eligible=screen_mild(ctx,cases,fit,runs(a.mild_source),a.out)
        profiles=[(name,actuator_rows(row["parameters"]),dict(selection=row,held_torque_nm=held_error))
                  for name,row,held_error in eligible]
        profiles.insert(0,("frozen",actuator(fit,"frozen"),{}))
        filename="mild_motion_regression.json"
    for name,driver,metadata in profiles:
        native=native_replay(ctx,cases,driver)
        conditions=deepcopy([cases[key] for key in held])
        for _,case in conditions:
            q=ctx.inverse(case["hub"])
            case["rpy"][:,:3]+=corrected(ctx,case,q,[0.,0.])
        warp=dict(zip(held,warp_replay(ctx,calibration,conditions,driver,online=True),strict=True))
        report[name]=dict(native_train=brief({str(i):native[str(i)] for i in TUNE}),
                          native=brief({i:native[i] for i in held}),warp=brief(warp),
                          per_case_native=native,per_case_warp=warp,**metadata)
        write(a.out/filename,report)
        print(name,report[name]["native_train"],report[name]["native"],report[name]["warp"],flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        main()
