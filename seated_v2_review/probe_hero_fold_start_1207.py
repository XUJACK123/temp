"""Resolve the observed three-point initial contact before open-loop replay."""
import argparse
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch

import full_env
from probe_hero_fold_support_1207 import get_case
from replay_hero_fold_1207 import (DT, HELD, VIDEOS, TUNE, Model, actuator_profile, compare,read,write)
from wheel_brake_closed_loop import apply_wheel_geometry


def corrected(model, measured, q, global_trim):
    init=measured["rpy"][0,:3]
    base=init.copy()
    base[:2]+=np.deg2rad(global_trim)
    dz=np.zeros(3)
    stop=np.zeros(6)
    state=base.copy()
    for _ in range(5):
        raw=model.set_start(q[0],state,stop,dz)
        current=raw[1:]-raw[0]
        jac=[]
        for axis in range(2):
            pos=state.copy()
            pos[axis]+=.001
            g=model.set_start(q[0],pos,stop,dz)
            jac.append((g[1:]-g[0]-current)/.001)
        jac=np.column_stack(jac)
        correction=np.linalg.lstsq(jac,-current,rcond=None)[0]
        state[:2]=np.clip(state[:2]+correction,init[:2]-np.deg2rad(7.),init[:2]+np.deg2rad(7.))
    return state-init


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for f in ("inputs","reference","out"):
        p.add_argument(f"--{f}",type=Path,required=True)
    a=p.parse_args()
    cfg=read(a.inputs/"wheel_plant.json")
    bundle=read(full_env.BUNDLE)
    spec=apply_wheel_geometry(deepcopy(bundle["models"]["nominal"]),cfg)
    m=Model(spec,bundle["calibration"],cfg["field_mechanics"].get("chassis_torsional_friction_m"))
    capture=read(a.reference/"measured_prefix.json")
    provisional=read(a.reference/"geometry_contact_comparison.json")
    source=np.load(a.reference/"measured_prefix.npz")
    response=actuator_profile(bundle,capture["can_response"])
    trim=np.asarray(provisional["trim_tune"])
    out={}
    for i in (*TUNE,*HELD,*VIDEOS):
        time,case=get_case(source,capture,i)
        q=m.inverse(case["hub"])
        q[:,(2,5)]=-(case["axis"][:,(5,4)]-case["axis"][0,(5,4)])
        qvel=np.gradient(q,DT,axis=0)
        qvel[0]=0.
        correction=corrected(m,case,q,trim)
        row={}
        out[i]=dict(required_trim_deg=np.rad2deg(correction[:2]).tolist(),arms=row)
        for tag,angles in (("imu",np.zeros(3)),("shared",np.deg2rad(np.r_[trim,0.])),
                           ("three_support",correction)):
            actual=deepcopy(case)
            actual["rpy"][:,:3]+=angles
            trail,gap,bad=m.forward(actual,q,qvel,time,"can_hero_response",response,online_geometry=True)
            row[tag]=compare(time,actual,trail,gap,bad)
        print(i,np.rad2deg(correction[:2]).round(2),[round(np.mean(v["axle_rmse_mm"]),1) for v in row.values()],flush=True)
    write(a.out/"online_seat_comparison.json",out)


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        main()
