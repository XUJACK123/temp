"""Measure how much each valid target can change motion before and after rear lift."""
import argparse
from pathlib import Path

import torch

from fudan_recover import HORIZON, SIDE_ORDER
from train_fudan_tail_first_v9 import CONFIG, TailEnv, action, load_policy, save_json, setup, status
from train_fudan_recover import vary_seated_starts


@torch.no_grad()
def pickup(factory, actor, seed):
    env=TailEnv(factory,3,seed,CONFIG["ordered"],False)
    vary_seated_starts(env,seed,None)
    env.forward()
    saved={key:env.capture(env.ids) for key in (45,75,100)}
    reached={key:torch.zeros(3,dtype=torch.bool,device=env.device) for key in saved}
    for _ in range(int(env.e.pre_enable_wait.max())+115):
        env.step(action(actor,env),HORIZON)
        for tick,part in saved.items():
            ids=((env.elapsed>=tick)&~env.done&~reached[tick]).nonzero().flatten()
            if len(ids):
                for k,v in env.capture(ids).items():
                    part[k][ids]=v
                reached[tick][ids]=True
    env.e.close()
    if not all(bool(mask.all()) for mask in reached.values()):
        raise RuntimeError("A reference source did not reach all actuation probe times")
    return saved


@torch.no_grad()
def probe(factory, actor, snapshot, seed):
    width=len(snapshot["history"])
    env=TailEnv(factory,13*width,seed,CONFIG["ordered"],False)
    e=env.e
    c=e.coordination_target_controller
    env.restore(env.ids,snapshot,env.ids%width)
    arm=env.ids//width
    axis=((arm-1)//2).clamp(0,5)
    high=(arm % 2)==0
    signs=(arm>0)
    row,control=env.ids[signs],axis[signs]
    origin=e.qpos[:,7:].clone()
    initial_wheel,_,_=e._contact_values()
    tau=torch.zeros_like(e.drive)
    end_state=[]
    for i in range(35):
        proposed=action(actor,env)[:,SIDE_ORDER]
        proposed[row,control]=torch.where(high[row],c.maximum[control],c.minimum[control])
        env.step(proposed[:,SIDE_ORDER],HORIZON)
        tau+=e.drive
        if (i+1) in (5,10,20,35):
            wheel,_,_=e._contact_values()
            samples=torch.column_stack((e.qpos[:,7:]-origin,tau/(i+1),wheel-initial_wheel,
                                        e.qpos[:,2],env.reason)).reshape(13,width,16)
            end_state.append(dict(ms=10*(i+1),rows=samples.cpu().tolist()))
    env.e.close()
    return end_state


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("inputs","checkpoint","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        factory=setup(args.inputs,args.out)
        actor=load_policy(args.checkpoint)
        result={}
        states=pickup(factory,actor,656781)
        for tick,state in states.items():
            status(args.out,"probing_control_authority",elapsed_ms=10*tick)
            result[tick*10]=probe(factory,actor,state,656791+tick)
        save_json(args.out/"actuation_sensitivity.json",result)
    status(args.out,"control_authority_checked")


if __name__=="__main__":
    main()
