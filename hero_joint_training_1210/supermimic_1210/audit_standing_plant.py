"""Separate actuator tracking errors from matched-input motion residuals."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import numpy as np
from replay_hero_motor_candidate_1208 import (
    full_env, apply_wheel_geometry, Model, read, get_case, corrected,
    TUNE, HELD, VIDEOS, DT, actuator_rows,
)
from replay_hero_fold_1207 import compare


def main(root, out):
    plant=root/"motor_envelope_1208/candidate_frozen"
    calibration=root/"calibration"
    cfg=read(plant/"wheel_plant.json")
    stock=read(full_env.BUNDLE)
    spec=apply_wheel_geometry(deepcopy(stock["models"]["nominal"]),cfg)
    model=Model(spec,stock["calibration"],cfg["field_mechanics"].get("chassis_torsional_friction_m"))
    model.end_damping=cfg["hero_fold_profile"]["cushion"]
    for knee in model.ids[:,1]:
        model.model.jnt_solref[knee]=(.004,1.)
    profile=cfg["hero_fold_profile"]
    rows=[dict(tau_ms=1000*tau,delay_steps=delay,gain=gain,speed_slope=slope,speed_onset=onset)
          for tau,delay,gain,slope,onset in zip(profile["hero_time_constants_s"],profile["hero_delay_steps"],
                                                profile["hero_driver_gain"],profile["motor_speed_slope"],
                                                profile["motor_speed_onset"],strict=True)]
    driver=actuator_rows(rows)
    header=read(calibration/"measured_prefix.json")
    result=[]
    temporal=[]
    with np.load(calibration/"measured_prefix.npz") as raw:
        for i in (*TUNE,*HELD,*VIDEOS):
            time,real=get_case(raw,header,i)
            q=model.inverse(real["hub"])
            q[:,(2,5)]=-(real["axis"][:,(5,4)]-real["axis"][0,(5,4)])
            v=np.gradient(q,DT,axis=0)
            v[0]=0
            real["rpy"][:,:3]+=corrected(model,real,q,[0.,0.])
            row=dict(case=i,split="fit" if i in TUNE else "held",video=i in VIDEOS)
            row["driver_source"]="candidate_frozen/wheel_plant.json:hero_fold_profile"
            row["initial_roll_pitch_joints_rad"]=np.r_[real["rpy"][0,0],-real["rpy"][0,1],q[0,[0,1,3,4]]].tolist()
            for mode in ("can_hero_response","feedback"):
                pred,gaps,invalid=model.forward(real,q,v,time,mode,driver,online_geometry=True)
                m=compare(time,real,pred,gaps,invalid)
                sim_q=pred[:,-6:]
                m["joint_rmse_rad"]=np.sqrt(np.mean((sim_q-q)**2,axis=0)).tolist()
                m["velocity_rmse_rad_s"]=np.sqrt(np.mean((np.gradient(sim_q,DT,axis=0)[1:]-v[1:])**2,axis=0)).tolist()
                m["signed_final_reach_error_mm"]=(np.array(m["final_leg_sim_mm"])-m["final_leg_real_mm"]).tolist()
                row[mode]=m
                if mode=="can_hero_response":
                    sim_hub=pred[:,:4].reshape(-1,2,2)
                    observed_length=1000*np.linalg.norm(real["hub"],axis=2)
                    predicted_length=1000*np.linalg.norm(sim_hub,axis=2)
                    timestamps=np.arange(0,min(200,time[-1])+1,10)
                    indices=np.searchsorted(time,timestamps)
                    temporal.append(dict(case=i,split=row["split"],ms=timestamps.tolist(),
                                         measured_length_mm=observed_length[indices].tolist(),
                                         predicted_length_mm=predicted_length[indices].tolist(),
                                         real_q_rad=q[indices].tolist(),predicted_q_rad=sim_q[indices].tolist(),
                                         real_pitch_rad=(-real["rpy"][indices,1]).tolist(),
                                         predicted_pitch_rad=pred[indices,4].tolist()))
            result.append(row)
    out.mkdir(parents=True,exist_ok=True)
    for filename,data in (("matched_input_audit",result),("early_motion",temporal)):
        temporary=out/(filename+".partial")
        temporary.write_text(json.dumps(data,indent=2))
        temporary.replace(out/(filename+".json"))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
