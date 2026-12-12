"""Identify bilateral extension-stop equilibria on the unloaded fixture, then replay untouched ground trials."""
from copy import deepcopy
import hashlib
import json

import mujoco
import numpy as np
import torch

from calibrate_supported_knee import audit, load_dense, replay
from contact_replay import Plant
from fit_guide_and_spring_1128 import BENCH_DIR, older_cases
from register_support_camera_1128 import OUT
from replay_paired_bench import board_q, fixture_model, as_tensor
from screen_wheel_support_1128 import compare, until
from fit_wheel_response_1128 import video_windows


KNEES=np.array([1,4])
LEGS=np.array([0,1,3,4])
SIDE=np.array([1.,-1.])


def equilibrium(bundle,rows):
    spec=deepcopy(bundle["models"]["nominal"])
    stop=spec.pop("knee_contact")
    assert "knee_stop" not in spec
    q0=np.median([board_q(r) for r in rows],axis=0)
    gravity=np.median([r["gravity"] for r in rows],axis=0)
    model=fixture_model(spec,gravity)
    data=mujoco.MjData(model)
    data.qpos[:]=q0
    mujoco.mj_forward(model,data)
    zero=as_tensor(np.zeros(6))
    driven,_=Plant(spec,bundle["calibration"],"cpu").effort(as_tensor(q0),zero,zero)
    static=(driven.numpy()[0]+data.qfrc_passive-data.qfrc_bias)[KNEES]*SIDE
    stiff=stop["normal_stiffness_n_m"]*stop["normal_arm_m"]**2
    friction=model.dof_frictionloss[KNEES]
    assert (static>friction).all()
    threshold=SIDE*q0[KNEES]-static/stiff
    return dict(signed_q0_rad=(SIDE*q0[KNEES]).tolist(),known_net_in_extension_nm=static.tolist(),
                stiffness=stiff,threshold_rad=threshold.tolist(),nominal_rad=stop["signed_threshold_rad"],
                friction_interval_halfwidth_rad=(friction/stiff).tolist())


def fixture(bundle,rows,t0):
    spec=bundle["models"]["nominal"]
    model=fixture_model(spec,rows[0]["gravity"])
    p=Plant(spec,bundle["calibration"],"cpu")
    d=mujoco.MjData(model)
    d.qpos[:]=board_q(rows[0])
    mujoco.mj_forward(model,d)
    predicted=[];measured=[]
    motor=as_tensor(np.zeros(6))
    substeps=round(.002/model.opt.timestep)
    for i,r in enumerate(rows):
        q=as_tensor(d.qpos);qd=as_tensor(d.qvel)
        predicted.append(p.encoder_positions(q,motor)[0].numpy()[LEGS].copy())
        measured.append(board_q(r)[LEGS])
        # Actual diagnostic pulse only commanded the right pair. Initialize on the preceding zero-output interval.
        values=np.zeros(6)
        if r["mode"]==3:
            values[:2]=np.array(r["feedback"])[:2]*bundle["nominal_nm_per_feedback_amp"][:2]
        motor=as_tensor(values)
        eff,bad=p.effort(q,qd,motor)
        if bad.item() or d.ncon:
            raise ValueError("Fixture replay left the measured free configuration")
        if i+1<len(rows):
            assert rows[i+1]["tick"]==r["tick"]+2
            d.qfrc_applied[:]=eff[0].numpy()
            mujoco.mj_step(model,d,nstep=substeps)
    pred=np.degrees(np.array(predicted)-predicted[0])
    obs=np.degrees(np.array(measured)-measured[0])
    ms=np.array([r["tick"]-t0 for r in rows])
    return {key:dict(measured_deg=obs[i].tolist(),predicted_deg=pred[i].tolist(),
                     rmse_deg=np.sqrt(np.mean((obs[:i+1]-pred[:i+1])**2,axis=0)).tolist())
            for key,i in ((str(t),np.flatnonzero(ms==t).item()) for t in (0,300,600))}


def main():
    base=json.loads(audit.MODEL.read_bytes())
    data=json.loads((BENCH_DIR/"trial.json").read_bytes())["samples"]
    t0=next(r["tick"] for r in data if r["mode"]==3)
    idle=[r for r in data if t0-100<=r["tick"]<t0]
    rows=[r for r in data if t0-100<=r["tick"]<=t0+600]
    fit=equilibrium(base,idle)
    th=np.array(fit["threshold_rad"]);original=np.array(fit["nominal_rad"])
    configs={"nominal":original,"right_only":[th[0],original[1]],"both":th,
             "shared_shift":original+np.mean(th-original)}
    trials={tag:load_dense(tag) for tag in ("222642","223449")}
    old=dict(older_cases())
    cases={}
    for name,threshold in configs.items():
        b=deepcopy(base)
        b["models"]["nominal"]["knee_contact"]["signed_threshold_rad"]=list(threshold)
        ground={}
        for tag,hw in trials.items():
            sim=replay(b,hw,feedback=True,contact=True)
            common=compare(until(hw,524),{**sim,"q":sim["q"][:263],"pitch":sim["pitch"][:263]})
            ground[tag]=dict(common=common,all_table_violations=sim["spring_invalid_steps"])
            if tag=="223449":ground[tag]["video"]=video_windows(b,hw,sim)
        archive={}
        for tag,hw in old.items():
            s=replay(b,hw)
            delta=np.degrees((s["q"]-s["q"][0])-(hw["q"]-hw["q"][0]))
            err=np.column_stack((delta[:,LEGS],s["h723_pitch_deg"]-hw["pitch"],delta[:,[2,5]]))
            archive[tag]=np.sqrt((err**2).mean(0)).tolist()
        cases[name]=dict(threshold=list(threshold),bench=fixture(b,rows,t0),ground=ground,old=archive,
                         old_mean=np.mean(list(archive.values()),axis=0).tolist())
        print(name,"bench end",np.round(cases[name]["bench"]["600"]["predicted_deg"],2),
              "right-camera knees",np.round(ground["223449"]["common"]["knee"],2),flush=True)
    print("fit independent of seated records:",fit)
    out=dict(model_hash=hashlib.sha256(audit.MODEL.read_bytes()).hexdigest(),bench_fit=fit,cases=cases)
    (OUT/"bilateral_bench_generalization.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    bench_model=deepcopy(base)
    bench_model["models"]["nominal"]["knee_contact"]["signed_threshold_rad"]=fit["threshold_rad"]
    path=OUT/"seated_v2_bench_equilibrium.json"
    path.write_text(json.dumps(bench_model,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n")
    saved=json.loads(path.read_bytes())
    rebuilt=fixture(saved,rows,t0)
    np.testing.assert_allclose(rebuilt["600"]["predicted_deg"],cases["both"]["bench"]["600"]["predicted_deg"],atol=1e-6)
    saved["models"]["nominal"]["knee_contact"]["signed_threshold_rad"]=fit["nominal_rad"]
    assert saved==base


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        main()
