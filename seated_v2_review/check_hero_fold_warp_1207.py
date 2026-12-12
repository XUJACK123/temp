"""Warp integration and native cross-check for the Hero measured-input port."""
import argparse
from copy import deepcopy
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

import full_env
from plant import Plant
from probe_hero_fold_support_1207 import get_case, longer_spec
from probe_hero_fold_start_1207 import corrected
from hero_fold_plant import motoring_envelope, source_axis_speed
from sweep_hero_fold_spring_1207 import model_for
from replay_hero_fold_1207 import (AXES, Model, HELD, VIDEOS, DT, actuator_profile,
                                   compare, force_law, read, write, HERO_LOWER, HERO_UPPER)
from wheel_brake_closed_loop import apply_wheel_geometry


def command_tape(case, time, profile, online):
    last = np.zeros(6)
    source = case["command"]
    samples = []
    for i in range(len(time)):
        prior = np.take_along_axis(source, np.maximum(0,i-profile["delay"])[None],axis=0)[0]
        last = last + profile["alpha"]*(profile["gain"]*prior-last)
        samples.append(last)
    return np.stack(samples) if online else np.stack([np.concatenate(a) for a in force_law(case["axis"],np.asarray(samples))])


def run(ctx, calibration, cases, profile, online=False):
    device = "cuda:0"
    m = ctx.model
    count = len(cases)
    starts, velocities, tapes, gaps = [], [], [], []
    steps = max(len(t) for t,_ in cases)
    adaptive = "speed_slope" in profile
    if adaptive and not online:
        raise ValueError("Speed-dependent torque limits require the simulated axis state")
    for t,case in cases:
        q = ctx.inverse(case["hub"])[0]
        gaps.append(ctx.set_start(q,case["rpy"][0,:3],np.zeros(6),case["rpy"][0,3:]))
        starts.append(ctx.data.qpos.copy())
        velocities.append(ctx.data.qvel.copy())
        tape = case["command"] if adaptive else command_tape(case,t,profile,online)
        tapes.append(np.pad(tape,((0,steps-len(tape)),(0,0)),mode="edge"))

    wp.init()
    stream=wp.stream_from_torch(torch.cuda.current_stream())
    with wp.ScopedStream(stream):
        wm=mjw.put_model(m)
        data=mjw.put_data(m,mujoco.MjData(m),nworld=count,nconmax=96,njmax=384)
    qpos,qvel,applied=map(wp.to_torch,(data.qpos,data.qvel,data.qfrc_applied))

    def tensor(v):
        return torch.as_tensor(np.asarray(v),device=device,dtype=torch.float32)

    qpos.copy_(tensor(starts))
    qvel.copy_(tensor(velocities))
    tape=tensor(np.stack(tapes,1))
    plant=Plant(ctx.spec,calibration,device)
    a,b,lower,base,hs,ks,sign=map(tensor,(ctx.u,ctx.v,ctx.bend0,ctx.ref[[1,4]],
                                           ctx.axis_h,ctx.axis_k,AXES))
    history=[]
    invalid=torch.zeros(count,dtype=torch.int32,device=device)
    if adaptive:
        filtered = torch.zeros_like(tape[0])
        recorded = torch.empty_like(tape)
        alpha,gain,slope,onset=map(tensor,(profile["alpha"],profile["gain"],
                                         profile["speed_slope"],profile["speed_onset"]))
        delay=torch.as_tensor(profile["delay"],dtype=torch.long,device=device)
        channels=torch.arange(6,device=device)
    with wp.ScopedStream(stream):
        mjw.forward(wm,data)
        for i,frame in enumerate(tape):
            history.append(qpos.clone())
            z=qpos[:,7:]
            bend=lower+(z[:,[1,4]]-base)*ks
            radius2=a.square()+b.square()+2*a*b*bend.cos()
            length = radius2.sqrt()
            dlen=-a*b*bend.sin()/length*ks
            dtheta=b*(b+a*bend.cos())/radius2*ks
            if online:
                l=length.clamp(abs(HERO_LOWER-HERO_UPPER)+.005,HERO_LOWER+HERO_UPPER-.001)
                c=((l.square()+HERO_UPPER**2-HERO_LOWER**2)/(2*HERO_UPPER*l)).clamp(-.999,.999)
                s=(1.-c.square()).sqrt()
                deriv=-HERO_UPPER*s-HERO_UPPER**2*s*c/(HERO_LOWER**2-(HERO_UPPER*s).square()).sqrt()
                if adaptive:
                    speed=source_axis_speed(qvel[:,6:],dlen,dtheta,hs,deriv)
                    recorded[i]=motoring_envelope(frame,speed,slope,onset)
                    past=recorded[(i-delay).clamp_min(0),:,channels].T
                    filtered.lerp_(past,alpha)
                    frame=filtered*gain
                front,back=frame[:,[2,0]],frame[:,[3,1]]
                axial=(back-front)/deriv
                polar=-(front+back)
                wheels=-frame[:,[5,4]]
            else:
                axial,polar,wheels=frame.split(2,dim=1)
            k = sign * plant.linkage(z)*(dlen*axial+dtheta*polar)
            h = sign * hs * polar - k
            force,bad=plant.effort(z,qvel[:,6:],torch.stack((h,k,wheels),dim=-1).flatten(1))
            if ctx.end_damping is not None:
                depth=z[:,[1,4]].abs()
                coefficient=torch.zeros_like(depth)
                for onset,width,kp in np.atleast_2d(ctx.end_damping):
                    g=((depth-onset)/width).clamp(0.,1.)
                    coefficient+=kp*g.square()*(3.-2.*g)
                force[:,[1,4]]-=coefficient*qvel[:,[7,10]]
            invalid+=bad.int()
            applied[:,6:]=force
            for _ in range(ctx.steps):
                mjw.step(wm,data)
    joints=torch.stack(history).cpu().numpy()
    if not np.isfinite(joints).all():
        raise ArithmeticError("Warp returned a non-finite measured-input trajectory")
    out=[]
    for i,((time,case),reason) in enumerate(zip(cases,invalid.cpu().tolist(),strict=True)):
        pred=[]
        for j in range(len(time)):
            ctx.data.qpos[:]=joints[j,i]
            axle,pitch,gap=ctx.trace()
            pred.append(np.r_[axle.ravel(),pitch,gap,joints[j,i,7:]])
        out.append(compare(time,case,np.asarray(pred),gaps[i],reason))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("inputs","reference","out"):
        p.add_argument(f"--{k}",type=Path,required=True)
    p.add_argument("--arm",default="original_start",choices=("original_start","shared_trim","travel_only","travel_and_trim"))
    p.add_argument("--coupled-report",type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    correction=read(a.reference/"geometry_contact_comparison.json")
    cfg=read(a.inputs/"wheel_plant.json")
    bundle=read(full_env.BUNDLE)
    spec=apply_wheel_geometry(deepcopy(bundle["models"]["nominal"]),cfg)
    if a.arm.startswith("travel"):
        spec,_=longer_spec(spec,bundle["calibration"],correction["travel"]["reach_rad"])
    trim=np.asarray(correction["trim_tune"]) if a.arm.endswith("trim") else np.zeros(2)
    capture=read(a.reference/"measured_prefix.json")
    raw=np.load(a.reference/"measured_prefix.npz")
    chosen=(*HELD,*VIDEOS)
    cases=[get_case(raw,capture,i) for i in chosen]
    profile=actuator_profile(bundle,capture["can_response"])
    calibration=bundle["calibration"]
    torsion=cfg["field_mechanics"].get("chassis_torsional_friction_m")
    tag=a.arm
    if a.coupled_report:
        row=next(x for x in read(a.coupled_report)["fit"] if "held" in x)
        sample=row["sample"]
        spec["bodies"][0]["com"][1]*=sample["lateral"]
        ctx,_=model_for(("measured_range",20.,.004,1.),spec,calibration,torsion,
                        correction["travel"]["reach_rad"])
        ctx.end_damping=[(3.4,.18,4.),(sample["onset"],.16,sample["cushion"])]
        for _,case in cases:
            q=ctx.inverse(case["hub"])
            case["rpy"][:,:3]+=corrected(ctx,case,q,[0.,0.])
        tag=a.coupled_report.stem
    else:
        ctx=Model(spec,calibration,torsion)
        for _,case in cases:
            case["rpy"][:,:2]+=np.deg2rad(trim)
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        rows=run(ctx,calibration,cases,profile,online=a.coupled_report is not None)
    results=dict(zip(map(str,chosen),rows,strict=True))
    write(a.out/f"warp_{tag}.json",results)
    print(tag,[round(np.mean(row["axle_rmse_mm"]),1) for row in rows],flush=True)


if __name__=="__main__":
    main()


