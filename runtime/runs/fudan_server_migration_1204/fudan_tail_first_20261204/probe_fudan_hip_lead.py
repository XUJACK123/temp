"""Screen sustained coordinated hip targets and delayed knee targets from seating."""
import argparse
from itertools import product
from pathlib import Path

import torch

import coordination_target_control as pd
from fudan_recover import HORIZON, SIDE_ORDER
from search_fudan_seated_transfer import spawn
from train_fudan_tail_first_v9 import CONFIG, TailEnv, action, height_points, load_policy, save_json, setup, status


@torch.no_grad()
def evaluate(factory, actor, start, rows, seed):
    count=len(start["history"])
    env=TailEnv(factory,len(rows)*count,seed,CONFIG["ordered"],False)
    e=env.e
    env.restore(env.ids,{k:v.to(env.device) for k,v in start.items()},env.ids%count)
    c=e.coordination_target_controller
    begin,hold,amp,direction,knee_at,wheel=e.tensor(rows).repeat_interleave(count,0).unbind(1)
    hips=list(pd.HIPS)
    knees=list(pd.KNEES)
    wheels=list(pd.WHEELS)
    plant=e.wheel_plant
    joints=[plant.joints[i] for i in wheels]
    primary=(direction[:,None]*e.tensor([-1.,1.]))>0
    hip_end=torch.where(primary,c.maximum[hips],c.minimum[hips])
    knee_end=torch.where(primary,c.maximum[knees],c.minimum[knees])
    peak_share=torch.zeros_like(env.peak)
    smooth_share=torch.zeros_like(env.peak)
    rear=torch.zeros_like(env.peak)
    for _ in range(int(e.pre_enable_wait.max())+218):
        elapsed=env.elapsed-begin
        rise=(elapsed/8.).clamp(0.,1.)
        taper=((hold-elapsed)/10.).clamp(0.,1.)
        blend=(rise*taper*amp)[:,None]
        bend=blend*((elapsed-knee_at)/10.).clamp(0.,1.)[:,None]
        command=action(actor,env)[:,SIDE_ORDER]
        command[:,hips]=command[:,hips].lerp(hip_end,blend)
        command[:,knees]=command[:,knees].lerp(knee_end,bend)
        axis_sign=(plant.axes[:,joints]*plant.xmat[:,plant.base,:,1][:,None]).sum(2).sign()
        command[:,wheels]+=blend*wheel[:,None]*axis_sign/c.scale[wheels]
        env.step(command.clamp(c.minimum,c.maximum)[:,SIDE_ORDER],HORIZON)
        tyres,_,other=e._contact_values()
        both=(e.phase>0)&~env.done&~other&(tyres.amin(1)>=.12)
        share=torch.minimum(tyres.sum(1),1.-env.belly_force()).clamp(0.,1.)
        smooth_share.lerp_(torch.where(both,share,0.),.25)
        peak_share.copy_(peak_share.maximum(torch.where(both&(env.sequence.times[:,0]>=0),smooth_share,0.)))
        rear_gain=1000.*(height_points(e)[:,0]-env.sequence.origin[:,0])
        rear.copy_(rear.maximum(torch.where(both,rear_gain,0.)))
    measures=torch.column_stack((env.sequence.times[:,0]>=0,env.sequence.times[:,1]>=0,
        env.sequence.times[:,2]>=0,100.*peak_share,rear,env.reason)).reshape(len(rows),count,6).cpu()
    env.e.close()
    return measures


def report(rows, value):
    keys=("tail","transfer","lift","rolling_support_percent","tail_mm","stop_reason")
    return [dict(control=list(arm),cases=[dict(zip(keys,one,strict=True)) for one in batch.tolist()])
            for arm,batch in zip(rows,value,strict=True)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("inputs","checkpoint","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    unchanged=(0,0,0.,1,999,0.)
    rows=[unchanged,*product((18,42,66),(28,55,83),(.55,1.),(1,-1),(12,38,999),(-12.,0.,12.))]
    with torch.cuda.stream(torch.cuda.Stream()):
        factory=setup(args.inputs,args.out)
        actor=load_policy(args.checkpoint)
        status(args.out,"screening_sustained_hip_targets",arms=len(rows))
        initial=spawn(factory,656811,6)
        data=evaluate(factory,actor,initial,rows,656811)
        tail,transfer,lift,support,height,stops=data.unbind(2)
        reward=(3.*transfer+10.*lift+tail+ .04*(support-42).clamp_min(0.)+.003*height-.8*(stops>0)).mean(1)
        best=reward[1:].topk(12).indices+1
        keep=[0,*best.tolist()]
        save_json(args.out/"screened.json",report([rows[i] for i in keep],data[keep]))
        results=[]
        for seed in (656813,656817):
            status(args.out,"paired_complete_seated",seed=seed)
            chosen=[rows[i] for i in keep[:7]]
            full=spawn(factory,seed,36)
            results.append(dict(seed=seed,rows=report(chosen,evaluate(factory,actor,full,chosen,seed))))
        save_json(args.out/"paired.json",results)
    status(args.out,"coordinated_hip_screen_complete")


if __name__=="__main__":
    main()
