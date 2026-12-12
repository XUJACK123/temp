"""Replay the complete seated approach and transfer actions as a single episode."""
import argparse
import json
from pathlib import Path

import torch

import coordination_target_control as pd
from fudan_recover import HORIZON, SIDE_ORDER
from probe_fudan_contact_path_capture import ContactPathTargets
from search_fudan_seated_transfer import spawn
from train_fudan_tail_first_v9 import CONFIG, TailEnv, action, load_policy, save_json, setup, status
from verify_fudan_stitched_lift import evaluate_interpolation


def active_plans(frontier,path,continued):
    first=json.loads((path/"screened.json").read_text())[:7]
    second=json.loads((continued/"paired_review.json").read_text())
    result=[]
    for i,possible in enumerate(second):
        src=json.loads((frontier/f"seated_origins_{i}.json").read_text())
        if len(src)!=3:
            raise RuntimeError("Each seated panel must contain the three templates")
        table=[]
        for j,slot in enumerate(src):
            ranked=max(possible[1:],key=lambda r:(r["cases"][j]["stop_reason"]==0,
                                                   r["cases"][j]["transfer_ms"]>=50,
                                                   r["cases"][j]["transfer_ms"],
                                                   r["cases"][j]["peak_support_percent"]))
            table.append(dict(original_row=slot["row"]%36,switch=slot["enabled_ticks"],
                              contact_recipe=first[slot["row"]//36]["recipe"],
                              transfer_recipe=ranked["recipe"],candidate=ranked["cases"][j]))
        result.append(table)
    return result


@torch.no_grad()
def replay(factory,actor,state,paths,plans,seed,expected=None,record=False):
    count=len(state["history"])
    env=TailEnv(factory,count,seed,CONFIG["ordered"],False)
    e=env.e
    c=e.coordination_target_controller
    env.restore(env.ids,{k:v.to(env.device) for k,v in state.items()},env.ids)
    if len(plans)!=3:
        raise RuntimeError("Missing a template-specific prefix or transfer motion")
    targets=ContactPathTargets(env,paths,e.tensor([p["contact_recipe"] for p in plans])[env.seat])
    continuation=e.tensor([p["transfer_recipe"] for p in plans])[env.seat]
    switch=e.tensor([p["switch"] for p in plans])[env.seat].long()
    if expected is not None:
        compare=expected.to(env.device)[env.seat]
    late=torch.zeros_like(env.done)
    at_switch=c.action.clone()
    plant=e.wheel_plant
    wheels,legs=list(pd.WHEELS),list(pd.LEGS)
    joints=[plant.joints[j] for j in wheels]
    sign=torch.zeros_like(c.action[:,wheels])
    gap=torch.zeros_like(env.peak)
    error=torch.zeros_like(env.peak)
    share_best=torch.zeros_like(env.peak)
    avg=torch.zeros_like(env.peak)
    replay_states=[]
    continued_duration=torch.zeros_like(env.elapsed)
    continued_best=torch.zeros_like(continued_duration)
    for _ in range(int(e.pre_enable_wait.max())+int(switch.max())+140):
        new=(~late)&(e.phase>0)&~env.done&(env.elapsed>=switch)
        late|=new
        at_switch.copy_(torch.where(new[:,None],c.action,at_switch))
        rotation=(plant.axes[:,joints]*plant.xmat[:,plant.base,:,1][:,None]).sum(2).sign()
        sign.copy_(torch.where(new[:,None],rotation,sign))
        if expected is not None:
            gap.copy_(torch.where(new,1000.*(e.qpos[:,2]-compare[:,2]).abs(),gap))
            error.copy_(torch.where(new,(e.qpos[:,7:][:,legs]-compare[:,7:][:,legs]).abs().amax(1),error))
        reference=targets.command(action(actor,env)[:,SIDE_ORDER])
        offsets=evaluate_interpolation(continuation,env.elapsed-switch,env.ids)
        corrected=at_switch.clone()
        corrected[:,legs]+=offsets[:,:4]/c.scale[legs]
        corrected[:,wheels]+=sign*offsets[:,4:]/c.scale[wheels]
        command=torch.where(late[:,None],corrected,reference).clamp(c.minimum,c.maximum)[:,SIDE_ORDER]
        if record:
            replay_states.append((env.history.cpu(),command.cpu(),((e.phase>0)&~env.done).cpu()))
        env.step(command,HORIZON)
        wheels_load,_,forbidden=e._contact_values()
        n=env.belly_force()
        good=late&~env.done&~forbidden&(wheels_load.amin(1)>=.12)&(env.wheel_ground_gap().amax(1)<=.003)
        loaded=torch.minimum(wheels_load.sum(1),1.-n).clamp(0.,1.)
        avg.lerp_(torch.where(good,loaded,0.),.25)
        share_best.copy_(share_best.maximum(avg))
        yes=good&(loaded>=.5)
        continued_duration.copy_(torch.where(yes,continued_duration+1,0))
        continued_best.copy_(continued_best.maximum(continued_duration))
    times=env.sequence.times.cpu().tolist()
    rows=[]
    demos=[]
    if record:
        history,commands,active=(torch.stack(k,dim=1) for k in zip(*replay_states,strict=True))
    for i,t in enumerate(times):
        successful=t[0]>=0 and t[1]>=0 and int(env.reason[i])==0
        rows.append(dict(seat=int(env.seat[i])+1,tail=t[0]>=0,transfer=t[1]>=0,lift=t[2]>=0,
                         peak_support_percent=100.*float(share_best[i]),stop_reason=int(env.reason[i]),
                         transfer_ms=10*int(continued_best[i]),switch_vertical_error_mm=float(gap[i]),
                         switch_joint_error_rad=float(error[i])))
        if record and successful:
            live=active[i]
            demos.append(dict(seat=int(env.seat[i]),history=history[i,live],action=commands[i,live],score=rows[-1]))
    env.e.close()
    return rows,demos


def main():
    args=argparse.ArgumentParser(description=__doc__)
    for k in ("inputs","checkpoint","paths","frontier","continuation","out"):
        args.add_argument("--"+k,required=True,type=Path)
    opt=args.parse_args()
    opt.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    plans=active_plans(opt.frontier,opt.paths,opt.continuation)
    paths=json.loads((opt.paths/"contact_path.json").read_text())
    save_json(opt.out/"candidate_recipes.json",plans)
    with torch.cuda.stream(torch.cuda.Stream()):
        factory=setup(opt.inputs,opt.out)
        actor=load_policy(opt.checkpoint)
        matched=[]
        independent=[]
        demonstrations=[]
        for i,seed in enumerate((657017,657019)):
            status(opt.out,"matching_seated_changeover",seed=seed)
            state=spawn(factory,seed,36)
            selected=[r["original_row"] for r in plans[i]]
            initial={k:v[selected] for k,v in state.items()}
            exact=torch.load(opt.frontier/f"complete_seated_bank_{i}.pt",map_location="cpu",weights_only=True)
            actual,demos=replay(factory,actor,initial,paths,plans[i],seed,expected=exact["sim.qpos"],record=True)
            matched.append(dict(seed=seed,rows=actual))
            demonstrations.extend(demos)
        save_json(opt.out/"matched.json",matched)
        if demonstrations:
            torch.save(demonstrations,opt.out/"seated_transfer_demos.pt")
        for seed in (657101,657103):
            status(opt.out,"independent_complete_seated",seed=seed)
            state=spawn(factory,seed,36)
            rows=[replay(factory,actor,state,paths,plan,seed)[0] for plan in plans]
            independent.append(dict(seed=seed,rows=rows))
            save_json(opt.out/"independent.json",independent)
    status(opt.out,"seated_transfer_replay_checked")


if __name__=="__main__":
    main()
