"""Replay a two-part loaded lift without restoring the state at the changeover."""
import argparse
import json
from pathlib import Path

import torch

import coordination_target_control as pd
from fudan_recover import HORIZON, SIDE_ORDER
from search_fudan_loaded_lift import KNOT_STEPS, KNOTS, starts
from train_fudan_tail_first_v9 import CONFIG, TailEnv, height_points, save_json, setup, status


def evaluate_interpolation(recipes, age, row):
    upper = torch.div(age, KNOT_STEPS, rounding_mode="floor").clamp(0, KNOTS - 1)
    low = recipes[row, (upper - 1).clamp_min(0)] * (upper > 0)[:, None]
    high = recipes[row, upper]
    fraction = ((age - upper*KNOT_STEPS) / KNOT_STEPS).clamp(0., 1.)
    return low.lerp(high, fraction[:, None])


def initial_transition(path, routes, origins, snapshot):
    first = []
    expected = []
    changeover = []
    for s,origin in enumerate(origins):
        if "tick" not in origin:
            first.append(routes[0]["recipe"])
            expected.append(snapshot["sim.qpos"][s])
            changeover.append(0)
            continue
        capture = path / Path(origin["source"]).name
        states = torch.load(capture,map_location="cpu",weights_only=True)[origin["tick"]]
        match = (states["ids"] == origin["trial"]).nonzero().flatten().item()
        first.append(routes[origin["trial"]//3]["recipe"])
        expected.append(states["states"]["sim.qpos"][match])
        changeover.append(origin["tick"]+1)
    return first, torch.stack(expected), changeover


@torch.no_grad()
def replay(factory, initial, prefix, expected, turn, candidates, seed):
    width=3
    env=TailEnv(factory,width*len(candidates),seed,CONFIG["ordered"],False)
    e=env.e
    c=e.coordination_target_controller
    env.restore(env.ids,{k:v.to(env.device) for k,v in initial.items()},env.ids % width)
    first=e.tensor(prefix).repeat(len(candidates),1,1)
    compare=expected.to(env.device).repeat(len(candidates),1)
    switch=e.tensor(turn).long().repeat(len(candidates))
    second=e.tensor([a["recipe"] for a in candidates]).repeat_interleave(width,0)
    initial_command=c.action.clone()
    bridge_command=c.action.clone()
    plant=e.wheel_plant
    wheels=list(pd.WHEELS)
    right_left=[plant.joints[i] for i in wheels]
    legs=list(pd.LEGS)

    def wheel_sign():
        return (plant.axes[:,right_left] * plant.xmat[:,plant.base,:,1][:,None]).sum(2).sign()

    initial_sign=wheel_sign()
    late_sign=initial_sign.clone()
    z_error=torch.zeros(env.n,device=env.device)
    joint_error=torch.zeros_like(z_error)
    streak=torch.zeros_like(env.elapsed)
    max_streak=torch.zeros_like(streak)
    peak_height=torch.zeros_like(z_error)
    start_front=height_points(e)[:,1]
    supported_front_change=torch.zeros_like(z_error)
    observations=[]
    commands=[]
    active_frames=[]
    for tick in range(175):
        new=switch==tick
        bridge_command.copy_(torch.where(new[:,None],c.action,bridge_command))
        late_sign.copy_(torch.where(new[:,None],wheel_sign(),late_sign))
        z_error.copy_(torch.where(new,(e.qpos[:,2]-compare[:,2]).abs()*1000.,z_error))
        jdiff=(e.qpos[:,7:]-compare[:,7:])[:,legs].abs().amax(1)
        joint_error.copy_(torch.where(new,jdiff,joint_error))
        late = tick >= switch
        now = evaluate_interpolation(first,torch.full_like(switch,tick),env.ids)
        following=evaluate_interpolation(second,tick-switch,env.ids)
        change=torch.where(late[:,None],following,now)
        command=torch.where(late[:,None],bridge_command,initial_command)
        command[:,legs]+=change[:,:4]/c.scale[legs]
        command[:,wheels]+=change[:,4:]*torch.where(late[:,None],late_sign,initial_sign)/c.scale[wheels]
        bounded=command.clamp(c.minimum,c.maximum)[:,SIDE_ORDER]
        observations.append(env.history.cpu())
        commands.append(bounded.cpu())
        active_frames.append((~env.done).cpu())
        env.step(bounded,HORIZON)
        wheel,belly,other=e._contact_values()
        valid=(wheel.amin(1)>=.12)&(wheel.sum(1)>=.55)&~belly&~other&~env.done
        height=e._clearance()
        streak.copy_(torch.where(valid&(height>=.003)&late,streak+1,0))
        max_streak.copy_(max_streak.maximum(streak))
        peak_height.copy_(peak_height.maximum(torch.where(valid&late,height*1000.,0.)))
        supported_front_change.copy_(supported_front_change.maximum(torch.where(valid&late,
                                      (height_points(e)[:,1]-start_front)*1000.,0.)))
    keys=("qpos_changeover_mm","leg_changeover_rad","loaded_lift_ms","loaded_peak_mm","stop_reason","front_gain_mm")
    metric=torch.column_stack((z_error,joint_error,10*max_streak,peak_height,env.reason,supported_front_change))
    results=[[dict(zip(keys,row,strict=True)) for row in group]
             for group in metric.reshape(len(candidates),width,-1).cpu().tolist()]
    demos=[]
    observations=torch.stack(observations,1)
    commands=torch.stack(commands,1)
    active_frames=torch.stack(active_frames,1)
    for seat in range(width):
        good=[(i,case[seat]) for i,case in enumerate(results)
              if case[seat]["loaded_lift_ms"]>=50 and not case[seat]["stop_reason"]]
        for i,score in sorted(good,key=lambda pair:pair[1]["loaded_lift_ms"],reverse=True)[:2]:
            j=width*i+seat
            mask=active_frames[j]
            demos.append(dict(seat=seat,score=score,history=observations[j,mask],action=commands[j,mask]))
    e.close()
    return results,demos


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ("inputs", "support-probe", "frontier", "continuation", "out"):
        parser.add_argument("--"+n,type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    original=starts(args.support_probe)
    phase_one=json.loads((args.frontier/"paired_review.json").read_text())
    origins=json.loads((args.continuation/"initial_state_origins.json").read_text())
    choices=json.loads((args.continuation/"paired_review.json").read_text())
    with torch.cuda.stream(torch.cuda.Stream()):
        factory=setup(args.inputs,args.out)
        report=[]
        demos=[]
        for i,snapshot in enumerate(original):
            status(args.out,"replaying_uninterrupted_lift",batch=i+1)
            a,q,turn=initial_transition(args.frontier,phase_one[i],origins[i],snapshot)
            results,found=replay(factory,snapshot,a,q,turn,choices[i],656301+i)
            report.append(results)
            demos.extend(found)
        save_json(args.out/"uninterrupted.json",report)
        if demos:
            torch.save(demos,args.out/"lift_demonstrations.pt")
    status(args.out,"uninterrupted_lift_checked")


if __name__=="__main__":
    main()
