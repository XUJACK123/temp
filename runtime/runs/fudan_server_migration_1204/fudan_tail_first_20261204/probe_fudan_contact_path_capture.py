"""Construct and replay a slow load-transfer path using the nominal PD interface."""
import argparse
from itertools import product
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

import coordination_target_control as pd
from fudan_recover import HORIZON, SIDE_ORDER
from probe_fudan_tail_actuation import pickup
from probe_fudan_tail_attainable_pose import Geometry
from probe_fudan_tail_support_dynamics import commanded_target
from search_fudan_seated_transfer import spawn
from train_fudan_tail_first_v9 import CONFIG, TailEnv, action, load_policy, save_json, setup, status


def fit_path(geom, anchor, seed, finish):
    """Follow the configuration branch from the proved 50% support back to the seated pose."""
    current=np.asarray(finish["points"])
    path=[dict(finish,belly_fraction=.50)]
    for load in (.515,.535,.555,.575,.595,.615):
        row=min((geom.search(anchor,load,0.,prior,current) for prior in (current,(current+seed)/2,seed)),
                key=lambda trial:(not trial["valid"],trial["loss"]))
        path.append(dict(row,belly_fraction=load))
        current=np.asarray(row["points"])
    return path[::-1]


def wheel_position(geom, qpos):
    """Return wheel x with the current belly contact point held at a common x."""
    data=geom.d
    data.qpos[:]=qpos
    mujoco.mj_forward(geom.m,data)
    feet=[]
    for k in geom.belly:
        segment=np.zeros(6)
        gap=mujoco.mj_geomDistance(geom.m,data,geom.floor,int(k),1.,segment)
        feet.append((gap,segment[3]))
    nearest=min(g for g,_ in feet)
    weight=np.array([np.exp(max(-50.,(nearest-g)/.003)) for g,_ in feet])
    belly=float(weight@np.array([x for _,x in feet])/sum(weight))
    return data.geom_xpos[geom.wheel,0].copy()-belly


def layout(geom, observed, equilibria):
    result=[]
    origins=observed[100]["sim.qpos"].cpu().numpy()
    for seat,anchor in enumerate(origins):
        candidate=next(r for r in equilibria[seat] if r["valid"] and r["belly_fraction"]==.50)
        seed=geom.features(anchor)
        path=fit_path(geom,anchor,seed,candidate)
        result.append(dict(seat=seat+1,natural_pose=anchor.tolist(),
                           natural_features=seed.tolist(),
                           wheel_from_belly_m=[wheel_position(geom,r["qpos"]).tolist() for r in path],nodes=path))
    return result


class ContactPathTargets:
    def __init__(self,env,paths,recipes):
        self.env=env
        self.e=env.e
        self.controller=self.e.coordination_target_controller
        params=torch.as_tensor(recipes,device=env.device,dtype=env.peak.dtype)
        self.starts_at,self.ticks,self.amount,self.rolling,self.route=params.unbind(1)
        q=self.e.tensor([[r["qpos"] for r in row["nodes"]] for row in paths])[env.seat]
        motor=self.e.tensor([[r["motor_nm"] for r in row["nodes"]] for row in paths])[env.seat]
        self.commands=torch.stack([commanded_target(env,q[:,i],motor[:,i]) for i in range(q.shape[1])],1)
        self.x=self.e.tensor([r["wheel_from_belly_m"] for r in paths])[env.seat]
        self.plant=self.e.wheel_plant
        self.wheels=list(pd.WHEELS)
        self.hinges=[self.plant.joints[i] for i in self.wheels]
        self.last=q.shape[1]-1

    def command(self,parent_action):
        env,e,c,p=self.env,self.e,self.controller,self.plant
        age=env.elapsed-self.starts_at
        u=((age-10.) / self.ticks.clamp_min(1.)).clamp(0.,1.)*self.last
        fraction=torch.where(self.route>0,(age>=0)*self.last,u)
        i=fraction.floor().long()
        j=(i+1).clamp_max(self.last)
        f=(fraction-i)[:,None]
        target=self.commands[env.ids,i].lerp(self.commands[env.ids,j],f)
        sign=(p.axes[:,self.hinges]*p.xmat[:,p.base,:,1][:,None]).sum(2).sign()
        velocity=(self.x[env.ids,j]-self.x[env.ids,i])/(p.radii*(self.ticks.clamp_min(1.)[:,None]*.01/self.last))
        target[:,self.wheels]=sign*self.rolling[:,None]*velocity.clamp(-15.,15.)/c.scale[self.wheels]
        hold=self.amount*((age/10.).clamp(0.,1.))*(e.phase>0)*~env.done
        return parent_action.lerp(target,hold[:,None]).clamp(c.minimum,c.maximum)


@torch.no_grad()
def replay(factory, parent, starts, paths, recipes, seed, capture=False):
    count=len(starts["history"])
    env=TailEnv(factory,len(recipes)*count,seed,CONFIG["ordered"],False)
    e=env.e
    env.restore(env.ids,{k:v.to(env.device) for k,v in starts.items()},env.ids%count)
    target_path=ContactPathTargets(env,paths,e.tensor(recipes).repeat_interleave(count,0))
    ema=torch.zeros_like(env.peak)
    best=ema.clone()
    body=ema.clone()
    captured={}
    for step in range(int(e.pre_enable_wait.max())+410):
        parent_action=action(parent,env)[:,SIDE_ORDER]
        controls=target_path.command(parent_action)
        env.step(controls[:,SIDE_ORDER],HORIZON)
        wheel,belly,unsafe=e._contact_values()
        both=(e.phase>0)&~env.done&~unsafe&(wheel.amin(1)>=.12)
        share=torch.minimum(wheel.sum(1),1.-env.belly_force()).clamp(0.,1.)
        ema.lerp_(torch.where(both,share,0.),.25)
        changed=both&(env.sequence.times[:,0]>=0)&(ema>best)
        best.copy_(torch.where(changed,ema,best))
        body.copy_(body.maximum(torch.where(both&~belly,e._clearance()*1000.,0.)))
        if capture and step%5==4:
            hips=e.qpos[:,[7,10]]
            margin=torch.minimum(hips-env.hip_range[0],env.hip_range[1]-hips).amin(1)
            valid=both&(env.sequence.times[:,0]>=0)&(env.wheel_ground_gap().amax(1)<=.003)
            valid&=(ema>=.425)&(margin>=.01)&(target_path.amount>0)
            quality=ema-.003*e.qvel[:,3:6].norm(dim=1)
            for seat in range(3):
                scores=torch.where(valid&(env.seat==seat),quality,-100.)
                index=scores.argmax()
                score=float(scores[index])
                if score>-1. and (seat not in captured or score>captured[seat]["score"]):
                    state=env.capture(index.reshape(1))
                    captured[seat]=dict(score=score,share=float(ema[index]),row=int(index),step=step,
                                        enabled_ticks=int(env.elapsed[index]),state={k:v.cpu() for k,v in state.items()})
    stages=env.sequence.times
    t=env.reason
    m=torch.column_stack((stages[:,0]>=0,stages[:,1]>=0,stages[:,2]>=0,best*100.,body,t)).reshape(len(recipes),count,6).cpu()
    env.e.close()
    return m,captured


def describe(rows,data):
    names=("tail","transfer","lift","support_percent","peak_loaded_mm","stop_reason")
    return [dict(recipe=list(row),cases=[dict(zip(names,a,strict=True)) for a in b.tolist()])
            for row,b in zip(rows,data,strict=True)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ("inputs","checkpoint","equilibria","out"):
        parser.add_argument("--"+n,type=Path,required=True)
    parser.add_argument("--replay-dir",type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        factory=setup(args.inputs,args.out)
        actor=load_policy(args.checkpoint)
        if args.replay_dir is None:
            status(args.out,"fitting_contact_path")
            natural=pickup(factory,actor,657011)
            probe=TailEnv(factory,3,657011,CONFIG["ordered"],False)
            geometry=Geometry(probe,enforce_target_limits=True)
            branch=layout(geometry,natural,json.loads(args.equilibria.read_text()))
            save_json(args.out/"contact_path.json",branch)
            probe.e.close()
            nominal=(0,130,0.,0.,0)
            options=[nominal,*product((55,85,105),(50,130,230),(.55,.8,1.),(-1.,0.,1.),(0,1))]
            status(args.out,"replaying_contact_path",candidates=len(options))
            data,_=replay(factory,actor,spawn(factory,657013,6),branch,options,657013)
            tail,transfer,lift,pct,height,reason=data.unbind(2)
            score=(tail+2.*transfer+7.*lift+ .05*(pct-43).clamp_min(0.)+.01*height-.8*(reason>0)).mean(1)
            winners=[0,*(score[1:].topk(8).indices+1).tolist()]
            saved=describe([options[i] for i in winners],data[winners])
            save_json(args.out/"screened.json",saved)
            finish=[options[i] for i in winners[:7]]
        else:
            branch=json.loads((args.replay_dir/"contact_path.json").read_text())
            saved=json.loads((args.replay_dir/"screened.json").read_text())
            finish=[r["recipe"] for r in saved[:7]]
        paired=[]
        for i,seed in enumerate((657017,657019)):
            status(args.out,"paired_contact_path",seed=seed)
            held,states=replay(factory,actor,spawn(factory,seed,36),branch,finish,seed,capture=True)
            paired.append(dict(seed=seed,results=describe(finish,held)))
            if len(states)==3:
                bank={k:torch.cat([states[j]["state"][k] for j in range(3)]) for k in states[0]["state"]}
                torch.save(bank,args.out/f"complete_seated_bank_{i}.pt")
            save_json(args.out/f"seated_origins_{i}.json",[dict(seat=j+1,seed=seed,**{k:v for k,v in row.items() if k!="state"})
                                                          for j,row in sorted(states.items())])
        save_json(args.out/"contact_path_replay.json",paired)
    status(args.out,"contact_path_checked")


if __name__=="__main__":
    main()
