"""Predict short free intervals from reconstructed field states; never feed back the measured end state."""
import hashlib
import itertools
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from calibrate_supported_knee import audit, load_dense, replay
from contact_replay import Plant, build_model
from register_support_camera_1128 import OUT, body_quaternions, link_angles


STARTS = (160,220,270,320,350,380,398,430,460)
STEPS = 30  # 60 ms, measured in controller time.
AXES = [0,1,3,4,2,5]


def causal_rate(x, i, history):
    values = x[i-history+1:i+1]
    times = np.arange(1-history,1)*.002
    times -= times.mean()
    return times @ values / (times @ times)


def integrate(model, plant, qpos, qvel, currents, previous_motor, wheel_loads=None, link_poses=None,
              step_observer=None):
    d = mujoco.MjData(model)
    d.qpos[:] = qpos
    d.qvel[:] = qvel
    mujoco.mj_forward(model,d)
    tensor = lambda values: torch.as_tensor(values,dtype=torch.float32).reshape(1,6)
    motor = tensor(previous_motor)
    counts = round(.002/model.opt.timestep)
    angles, pitch = [], []
    for i in range(len(currents)+1):
        if link_poses is not None:
            link_poses.append(d.qpos.copy())
        q = tensor(d.qpos[7:])
        angles.append(plant.encoder_positions(q,motor)[0].numpy().copy())
        w,x,y,z = d.qpos[3:7]
        pitch.append(np.degrees(np.arcsin(np.clip(2*(w*y-x*z),-1,1))))
        if i == len(currents):
            break
        motor=tensor(currents[i])
        effort,outside = plant.effort(q,tensor(d.qvel[6:]),motor)
        if outside.item():
            return None
        d.qfrc_applied[6:]=effort.numpy()[0]
        if wheel_loads is None and step_observer is None:
            mujoco.mj_step(model,d,nstep=counts)
        else:
            ids=[model.geom(f"{side}_wheel_0").id for side in ("right","left")]
            wrench=np.zeros(6)
            for _ in range(counts):
                velocity = d.qvel.copy() if step_observer is not None else None
                mujoco.mj_step(model,d)
                if step_observer is not None:
                    step_observer(d, velocity)
                if wheel_loads is None:
                    continue
                loads=np.zeros(2)
                for contact in range(d.ncon):
                    c=d.contact[contact]
                    if c.efc_address<0: continue
                    for j,gid in enumerate(ids):
                        if gid not in (c.geom1,c.geom2): continue
                        mujoco.mj_contactForce(model,d,contact,wrench)
                        vertical=c.frame.reshape(3,3)[:,2]@wrench[:3]
                        loads[j]+=vertical if c.geom2==gid else -vertical
                wheel_loads.append(loads)
    return np.column_stack([np.degrees(np.array(angles)[:,AXES]),pitch])


def surfaces(model, spec, positions):
    d=mujoco.MjData(model)
    floor=model.geom("floor").id
    names={model.geom(f"{b['name']}_{i}").id:(g["name"],b["name"])
           for b in spec["bodies"] for i,g in enumerate(b["geoms"])}
    ids=list(names)
    output=[]
    for pos in positions:
        d.qpos[:]=pos
        d.qpos[2]=.25
        mujoco.mj_forward(model,d)
        gaps=np.array([mujoco.mj_geomDistance(model,d,floor,i,1.,None) for i in ids])
        lowest=int(np.argmin(gaps))
        distance=gaps-gaps[lowest]
        wheels=[min(distance[i] for i,g in enumerate(ids) if names[g][1]==label)
                for label in ("right_wheel","left_wheel")]
        output.append((float(.25-gaps[lowest]),names[ids[lowest]][0],np.array(wheels)*1000))
    return output


def field_restarts(bundle,hw,starts=STARTS):
    spec=bundle["models"]["nominal"]
    model=build_model(spec)
    plant=Plant(spec,bundle["calibration"],"cpu")
    q=link_angles(hw,bundle)
    rot=body_quaternions(hw)
    pos=np.column_stack([np.zeros((len(q),3)),rot,q])
    packets=json.loads((Path(hw["tag"])/"high_frequency/result.json").read_bytes())["samples"]
    omega=np.array([r["omega"] for r in packets if r["mode"]==3])
    current=hw["current"]*bundle["nominal_nm_per_feedback_amp"]
    floor=surfaces(model,spec,pos)
    pos[:,2]=[r[0] for r in floor]
    measured=np.column_stack([np.rad2deg(hw["q"][:,AXES]),hw["pitch"]])
    full=replay(bundle,hw,feedback=True,contact=True)
    full_observed=np.column_stack([np.rad2deg(full["q"][:,AXES]),full["pitch"]])
    rows={}
    for start in starts:
        k=start//2
        end=k+STEPS
        if end>=len(q):
            continue
        field=measured[end]-measured[k]
        control=integrate(model,plant,full["link_qpos"][k],full["link_qvel"][k],current[k:end],current[k-1])
        # Loss of solver warm-start is the only intended difference here.
        control_err=np.max(np.abs(control-full_observed[k:end+1]),axis=0)
        trials=[]
        for offset,vx,n in itertools.product((-.002,0.,.002),(-.4,0.,.4),(7,13)):
            position=pos[k].copy()
            position[2]+=offset
            vel=np.r_[vx,0.,causal_rate(pos[:,2],k,n),omega[k],causal_rate(q,k,n)]
            sim=integrate(model,plant,position,vel,current[k:end],current[k-1])
            if sim is None:
                continue
            np.testing.assert_allclose(sim[0],measured[k],atol=.00025)
            delta=sim[-1]-sim[0]
            trials.append(dict(root_z_offset_m=offset,initial_forward_m_s=vx,history_samples=n,
                               delta_deg=delta.tolist()))
        deltas=np.array([r["delta_deg"] for r in trials])
        if not len(deltas): raise ValueError("No valid local predictions")
        rows[str(start)]=dict(observed_deg=field.tolist(),min_predicted_deg=deltas.min(0).tolist(),
            max_predicted_deg=deltas.max(0).tolist(),median_predicted_deg=np.median(deltas,axis=0).tolist(),
            native_restart_max_error_deg=control_err.tolist(),free_from_start_deg=(full_observed[end]-full_observed[k]).tolist(),
            initial_lowest_geometry=floor[k][1], initial_wheel_relative_gaps_mm=floor[k][2].tolist(),
            valid=len(trials),trials=trials)
    return rows


def main():
    out=dict(columns=["RH","RK","LH","LK","RW","LW","pitch"],origin_shift_deg_per_interval=True,
             duration_ms=2*STEPS,initial_vertical_assumption="lowest collider on the plane, plus selected offset",
             measured_inputs="initial joint pose, past positions, initial body attitude/gyro, subsequent measured current",
             model_sha=hashlib.sha256(audit.MODEL.read_bytes()).hexdigest(),runs={})
    base=json.loads(audit.MODEL.read_bytes())
    for tag in ("222642","223449"):
        hw=load_dense(tag)
        rows=field_restarts(base,hw)
        out["runs"][tag]=dict(log_sha=hw["trace_sha"],windows=rows)
        for start,row in rows.items():
            ix=[1,3]
            observer=np.array(row["observed_deg"])[ix]
            lo=np.array(row["min_predicted_deg"])[ix]
            hi=np.array(row["max_predicted_deg"])[ix]
            print(tag,start,"knees field",np.round(observer,2),"replay range",np.round(lo,2),np.round(hi,2),
                  "native restart",round(max(row["native_restart_max_error_deg"]),3),flush=True)
    (OUT/"loaded_state_restarts.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.inference_mode(): main()
