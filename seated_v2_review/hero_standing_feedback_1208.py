"""Identify balance feedback on the frozen Hero PD model and verify standing."""

import argparse
from pathlib import Path

import numpy as np
import torch

from train_hero_fold_1207 import FoldEnv, ref_data, setup
from train_pure_rl import save_json


POSITIONS = (7, 8, 10, 11)
VELOCITIES = (6, 7, 9, 10)
SCALE = [.10,.12,.35,.35,.20,.12,.12,.18,1.,1.,1.,.15,.15,.15,.15,2.,2.,2.,2.,4.,4.]


def state(env):
    e=env.e
    a=env.angles(e.qpos[:,3:7])
    return torch.column_stack((e.qpos[:,:2],e.qvel[:,:3],a,e.qvel[:,3:6],
                              e.qpos[:,POSITIONS],e.qvel[:,VELOCITIES],e.qvel[:,(8,11)]))


def initialize(env, row, params, ramp, noise, generator):
    e=env.e
    env.reset(env.ids)
    env.parameter[:]=params
    env.apply_control()
    e.ramp_s=ramp
    e.qpos[:]=e.tensor(row["qpos"])
    e.qvel.zero_()
    e.age.zero_()
    e.pre_enable_wait.zero_()
    e.phase.fill_(1)
    port=e.wheel_plant.hero_port()
    current=e.tensor(row["source_requests_nm"]).expand(env.n,6)
    port.driver.value.copy_(current)
    port.driver.buffer.copy_(current[None])
    e.motor_response.value.copy_(port.convert_out(current*port.gain,e.qpos[:,7:]))
    env.forward()
    target=state(env)[0].clone()
    delta=torch.randn((env.n,len(SCALE)),generator=generator,device=e.device).clamp(-2.4,2.4)*noise[:,None]
    e.qpos[:,:2]+=.012*delta[:,:2]
    e.qvel[:,:3]+=e.tensor([.075,.045,.035])*delta[:,2:5]
    angle=e.tensor([.020,.020,.02])*delta[:,5:8]+target[5:8]
    c,s=(angle*.5).cos().T,(angle*.5).sin().T
    cr,cp,cy=c
    sr,sp,sy=s
    e.qpos[:,3:7]=torch.stack((cr*cp*cy+sr*sp*sy,sr*cp*cy-cr*sp*sy,
                              cr*sp*cy+sr*cp*sy,cr*cp*sy-sr*sp*cy),1)
    e.qvel[:,3:6]+=.16*delta[:,8:11]
    e.qpos[:,POSITIONS]+=.015*delta[:,11:15]
    e.qvel[:,VELOCITIES]+=.25*delta[:,15:19]
    e.qvel[:,(8,11)]+=.4*delta[:,19:21]
    env.forward()
    e.qpos[:,2]-=env.wheel_ground_gap().mean(1)
    e.observer.last_q.copy_(e._reported_positions(e.qpos[:,7:]))
    env.forward()
    return target


def fit_dynamics(factory,ref,row,params,ramp,seed):
    torch.manual_seed(seed)
    env=FoldEnv(factory,336,seed,ref)
    try:
        e=env.e
        rng=torch.Generator(device=e.device).manual_seed(seed+1)
        sigma=torch.ones(env.n,device=e.device)
        sigma[0]=0.
        equilibrium=initialize(env,row,params,ramp,sigma,rng)
        norm=e.tensor(SCALE)
        initial=(state(env)-equilibrium)/norm
        u=torch.randn((env.n,6),generator=rng,device=e.device).clamp(-2.,2.)*.055
        u[0]=0.
        command=e.tensor(row["targets"])+u
        for _ in range(3):
            env.step(command,30)
        next_state=(state(env)-equilibrium)/norm
        features=torch.column_stack((initial,u,torch.ones(env.n,device=e.device)))
        good=~env.done & (env.observation()[1][:,:2].amin(1)>.05)
        held=(env.ids%5==0)
        select=good & ~held
        if int(select.sum())<60 or int((good&held).sum())<15:
            raise RuntimeError("Insufficient valid two-wheel identification steps")
        M=features[select].cpu().numpy().astype(float)
        Y=(next_state-initial)[select].cpu().numpy().astype(float)
        ridge=np.eye(M.shape[1])*.025
        ridge[-1,-1]=.001
        coefficients=np.linalg.solve(M.T@M+ridge,M.T@Y).T
        test=features[good&held].cpu().numpy()
        baseline=(next_state-initial)[good&held].cpu().numpy()
        A=np.eye(len(SCALE))+coefficients[:,:len(SCALE)]
        B=coefficients[:,len(SCALE):-1]
        return A,B,coefficients[:,-1],dict(samples=int(good.sum()),held=int((good&held).sum()),
                rmse=float(np.mean((test@coefficients.T-baseline)**2)**.5),
                baseline_rmse=float(np.mean(baseline**2)**.5))
    finally:
        env.e.close()


def stabilizer(A,B,offset,weight):
    Q=np.diag([.4,.25,.9,.3,.4,2.,15.,.45,.7,2.,.25,1.,1.,1.,1.,.18,.18,.18,.18,.09,.09])
    R=np.diag([.6,.7,.25,.6,.7,.25])*weight
    P=Q.copy()
    for _ in range(170):
        S=R+B.T@P@B
        gain=np.linalg.solve(S,B.T@P@A)
        new=Q+A.T@P@(A-B@gain)
        P=.5*(new+new.T)
    # Separate small feedforward trim from the feedback on measured state.
    trim=np.linalg.lstsq(B,-offset,rcond=.05)[0].clip(-.10,.10)
    radius=float(max(abs(np.linalg.eigvals(A-B@gain))))
    return gain,trim,radius


def replay(factory,ref,row,params,ramp,gains,ticks,seed):
    trial=[(i,strength,s) for i in range(len(gains))
           for strength in (.45,.75,1.,1.35) for s in (0.,.55,1.)]
    torch.manual_seed(seed)
    env=FoldEnv(factory,len(trial),seed,ref)
    e=env.e
    rng=torch.Generator(device=e.device).manual_seed(seed+1)
    try:
        noise=e.tensor([x[2] for x in trial])
        equilibrium=initialize(env,row,params,ramp,noise,rng)
        norm=e.tensor(SCALE)
        K=e.tensor([gains[i][0]*scale for i,scale,_ in trial])
        trim=e.tensor([gains[i][1]*scale for i,scale,_ in trial])
        prior=e.tensor(row["targets"])
        peak_angle=torch.zeros(env.n,device=e.device)
        data=[]
        for tick in range(ticks):
            delta=(state(env)-equilibrium)/norm
            correction=torch.bmm(K,delta[:,:,None]).squeeze(2)
            command=(prior+trim-correction).clamp(-1.,1.)
            env.step(command,ticks)
            peak_angle=torch.maximum(peak_angle,env.angles(e.qpos[:,3:7])[:,:2].abs().amax(1))
            if tick%100==0:
                data.append((int(env.longest[:,2].max()),int((~env.done).sum())))
            if bool(env.done.all()):
                break
        rows=[]
        for idx,(gain,scale,sigma) in enumerate(trial):
            low,high,stand=((env.longest[idx]-1).clamp_min(0)*10).tolist()
            rows.append(dict(gain_id=gain,scale=scale,perturbation=sigma,low_ms=low,high_ms=high,
                             stand_ms=stand,reason=int(env.reason[idx]),peak_tilt_deg=float(peak_angle[idx].rad2deg())))
        return rows,data
    finally:
        e.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("inputs","reference","checkpoint","poses","out"):
        p.add_argument(f"--{name}",type=Path,required=True)
    p.add_argument("--ticks",type=int,default=550)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    import json
    poses=json.loads(args.poses.read_text(encoding="utf-8"))
    row=max((r for r in poses if r["feasible"]),key=lambda x:x["height_mm"])
    factory=setup(args.inputs,args.out)
    ref=ref_data(args.reference,"held")
    c=torch.load(args.checkpoint,map_location="cuda",weights_only=True)
    params,ramp=c["control_parameters"],c["startup_ramp_ms"]*.001
    A,B,d,proof=fit_dynamics(factory,ref,row,params,ramp,378281)
    strengths=(.12,.35,1.,3.)
    gains=[stabilizer(A,B,d,r) for r in strengths]
    # Include the posture-only reference in identical perturbations.
    gains.append((np.zeros_like(gains[0][0]),np.zeros(6),float(max(abs(np.linalg.eigvals(A))))))
    meta=dict(id_fit=proof,height_mm=row["height_mm"],radii=[x[2] for x in gains])
    save_json(args.out/"identified.json",meta)
    print(meta,flush=True)
    scores,history=replay(factory,ref,row,params,ramp,gains,args.ticks,378303)
    groups=[max(min(r["stand_ms"] for r in scores if r["gain_id"]==i and r["scale"]==s)
                for s in (.45,.75,1.,1.35)) for i in range(len(gains))]
    save_json(args.out/"feedback_trials.json",dict(results=scores,rate_groups=groups,history=history))
    torch.save(dict(gains=[torch.tensor(g[0]) for g in gains],
                    trims=[torch.tensor(g[1]) for g in gains],reference_pose=row),args.out/"feedback.pt")
    print("Perturbed standing by gain",groups,"maximum",max(x["stand_ms"] for x in scores),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        main()
