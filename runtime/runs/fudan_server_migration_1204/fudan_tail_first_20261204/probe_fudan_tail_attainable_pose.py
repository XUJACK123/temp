"""Compute force and pose candidates between a supported tail lift and wheel-only support."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

import coordination_target_control as pd
from board_field_env import setup
from probe_fudan_tail_transfer_path import starts
from train_fudan_recover import load_policy
from train_fudan_tail_first_v3 import CONFIG, TailEnv, status
from train_pure_rl import save_json

LEGS=np.array([0,1,3,4])

def least_squares(fun, x, bounds, diff_step, max_nfev):
    """Small bounded numerical solve without an additional dependency."""
    lo,hi=bounds
    eye=np.eye(len(x))
    damp=.03
    value=fun(x)
    loss=float(value@value)
    for _ in range(max_nfev):
        jac=[]
        for step in eye*diff_step:
            a=np.clip(x+step,lo,hi)
            b=np.clip(x-step,lo,hi)
            jac.append((fun(a)-fun(b))/max(np.linalg.norm(a-b),1.e-8))
        J=np.stack(jac,axis=1)
        delta=np.linalg.solve(J.T@J+damp*eye,-J.T@value)
        if np.linalg.norm(delta)<1.e-6:
            break
        for fraction in (1.,.5,.2,.05):
            trial=np.clip(x+fraction*delta,lo,hi)
            r=fun(trial)
            cost=float(r@r)
            if cost<loss-1.e-6:
                x,value,loss=trial,r,cost
                damp=max(.003,damp*.65)
                break
        else:
            damp*=4.
            if damp>5.:
                break
    return SimpleNamespace(x=x,cost=.5*loss)


class Geometry:
    def __init__(self, env, *, enforce_target_limits=False):
        e=env.e
        self.m=e.mj
        self.d=mujoco.MjData(self.m)
        self.floor=self.m.geom("floor").id
        self.base=e.wheel_plant.base
        self.wheel=np.asarray(e.wheel_plant.wheels)
        self.body=np.asarray(self.m.geom_bodyid)
        self.belly=np.flatnonzero(self.body==self.base)
        self.bad=np.flatnonzero((self.body!=0)&(self.body!=self.base)&~np.isin(
                                self.body,self.body[self.wheel]))
        self.mass=float(self.m.body_mass.sum())
        self.gravity=-self.m.opt.gravity[2]*self.mass
        self.plant=e.plant
        self.dtype=e.qpos.dtype
        self.device=e.device
        self.n=env.n
        self.model_side=self.plant.sign
        self.cap=e.cap.reshape(-1,6)[0].cpu().numpy()
        self.e = e
        self.controller = e.coordination_target_controller
        self.enforce_target_limits = enforce_target_limits
        ref=e.coordination_target_controller.reference
        scale=e.coordination_target_controller.scale
        self.lo=(ref+e.coordination_target_controller.minimum*scale).cpu().numpy()
        self.hi=(ref+e.coordination_target_controller.maximum*scale).cpu().numpy()

    def features(self, q):
        w,x,y,z=q[3:7]
        roll=np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y))
        pitch=np.arcsin(np.clip(2*(w*y-z*x),-1,1))
        return np.r_[roll,pitch,q[7+LEGS]]

    def model_state(self, v, anchor, belly_share, belly_height):
        m,d=self.m,self.d
        cr,cp=np.cos(v[:2]*.5)
        sr,sp=np.sin(v[:2]*.5)
        d.qpos[:]=anchor
        d.qpos[:3]=[0,0,.30]
        d.qpos[3:7]=[cr*cp,sr*cp,cr*sp,-sr*sp]
        d.qpos[7+LEGS]=v[2:]
        mujoco.mj_forward(m,d)
        gaps=np.array([mujoco.mj_geomDistance(m,d,self.floor,int(g),1.,None) for g in self.wheel])
        d.qpos[2]-=gaps.mean()
        mujoco.mj_forward(m,d)
        height=[]
        centers=[]
        for g in self.belly:
            segment=np.zeros(6)
            height.append(mujoco.mj_geomDistance(m,d,self.floor,int(g),1.,segment))
            centers.append(segment[3:])
        height=np.asarray(height)
        hmin=height.min()
        weight=np.exp(np.clip((hmin-height)/.002,-50,0))
        belly=(weight@np.asarray(centers))/weight.sum()
        wheels=[]
        for g in self.wheel:
            segment=np.zeros(6)
            mujoco.mj_geomDistance(m,d,self.floor,int(g),1.,segment)
            wheels.append(segment[3:])
        wheels=np.asarray(wheels)
        com=d.subtree_com[self.base]
        denom=wheels[0,1]-wheels[1,1]
        nr=(com[1]-belly_share*belly[1]-(1.-belly_share)*wheels[1,1])/denom
        normal=np.array([nr,1.-belly_share-nr,belly_share])
        feet=np.vstack((wheels,belly))
        shape=np.array([gaps[0]-gaps[1], hmin-belly_height, normal@feet[:,0]-com[0]])
        wanted=d.qfrc_bias.copy()
        for point,g,load in zip(feet,[*self.body[self.wheel],self.base],normal,strict=True):
            jac=np.zeros((3,m.nv))
            mujoco.mj_jac(m,d,jac,None,point,int(g))
            wanted-=jac[2]*load*self.gravity
        q=torch.tensor(d.qpos[7:],device=self.device,dtype=self.dtype)[None].expand(self.n,6)
        zero=torch.zeros_like(q)
        passive,bad=self.plant.effort(q,zero,zero)
        effort=torch.tensor(wanted[6:],device=self.device,dtype=q.dtype)[None]-passive
        motor_tensor = pd.joint_to_motor(effort, self.plant.linkage(q), self.model_side)
        difference = np.zeros(6)
        if self.enforce_target_limits:
            observed = self.e._reported_positions(q)
            spring, _ = self.plant.spring(observed, zero)
            c = self.controller
            args = (observed, zero, c.reference, self.plant.linkage(observed), self.model_side, spring, c.scale)
            targets = pd.requests_to_targets(motor_tensor, *args).clamp(c.minimum, c.maximum)
            attainable = pd.targets_to_requests(targets, *args).clamp(-self.e.cap, self.e.cap)
            difference = (motor_tensor - attainable)[0].cpu().numpy()
        return shape,normal,motor_tensor[0].cpu().numpy(),hmin,bool(bad[0]),difference

    def search(self, anchor, belly_share, height, prior, tie):
        lo=np.r_[[-.20,-.30],self.lo[LEGS]+.025]
        hi=np.r_[[.20,.53],self.hi[LEGS]-.025]
        scale=np.array([.15,.23,.35,.38,.35,.38])

        def residual(v):
            position,loads,motor,_,_,difference=self.model_state(v,anchor,belly_share,height)
            return np.r_[position*450, np.minimum(loads[:2]-.12,0.)*10,
                    (abs(motor)/self.cap-.96).clip(0)*7, difference/self.cap*12., (v-tie)/scale*.21]

        fit=least_squares(residual,prior.clip(lo+1e-5,hi-1e-5),bounds=(lo,hi),diff_step=1e-4,
                          max_nfev=65)
        geom,loads,motor,clear,bad,difference=self.model_state(fit.x,anchor,belly_share,height)
        other=min(mujoco.mj_geomDistance(self.m,self.d,self.floor,int(g),1.,None) for g in self.bad)
        good=(abs(geom).max()<=.003 and min(loads[:2])>=.12 and np.max(abs(motor)/self.cap)<=1.
              and not bad and other>=-.001 and abs(difference).max()<=.5)
        return dict(valid=bool(good),capacity=float(np.max(abs(motor)/self.cap)),
             body_clearance_mm=clear*1000,other_gap_mm=other*1000,residual_mm=(geom*1000).tolist(),
             wheel_fractions=loads.tolist(),motor_nm=motor.tolist(),target_shortfall_nm=difference.tolist(),
             qpos=self.d.qpos.tolist(),
             points=fit.x.tolist(),loss=float(fit.cost))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("inputs","checkpoint","out"):
        parser.add_argument("--"+key,required=True,type=Path)
    parser.add_argument("--enforce-target-limits", action="store_true")
    args=parser.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        factory=setup(args.inputs,out)
        actor=load_policy(args.checkpoint)
        status(out,"capture_tail")
        _,tail,_=starts(factory,actor,9,654883)
        source=TailEnv(factory,3,654883,CONFIG["ordered"],False)
        geometry=Geometry(source, enforce_target_limits=args.enforce_target_limits)
        poses=tail["sim.qpos"].cpu().numpy()
        trials=[]
        for seat,pose in enumerate(poses[:3]):
            current=geometry.features(pose)
            stand=factory[2]["support_pose"][0]
            destination=geometry.features(np.asarray(stand))
            results=[]
            for belly,height in ((.58,0),(.50,0),(.40,0),(.25,0),(.10,0),(0,.003),(0,.005),(0,.015)):
                status(out,"inverse_support",seat=seat+1,belly_fraction=belly,target_mm=height*1000)
                tie=current+(destination-current)*.45*(1-belly/.58)
                priors = (current, tie, destination) if args.enforce_target_limits else (current, tie)
                guests=[geometry.search(pose,belly,height,prior,tie) for prior in priors]
                pick=min(guests,key=lambda row:(not row["valid"],row["loss"]))
                current=np.asarray(pick["points"])
                results.append(dict(belly_fraction=belly,target_mm=height*1000,**pick))
                save_json(out/f"seat_{seat+1}.json",results)
            trials.append(results)
        source.e.close()
        save_json(out/"inverse_support.json",trials)
        status(out,"inverse_support_complete",feasible=[[i["valid"] for i in row] for row in trials])


if __name__=="__main__":
    main()
