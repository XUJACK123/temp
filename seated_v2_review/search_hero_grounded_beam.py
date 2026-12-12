"""Search contact-preserving prefixes with the frozen Warp dynamics."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import torch
import warp as wp

from hero_capture_balance_1208 import CaptureBalance
from hero_standing_feedback_1208 import state as balance_state
from probe_hero_demo_contact import center_recovery
from probe_hero_grounded_handoff import configure, ground_summary, load_balance
from screen_hero_grounded_checkpoints import SupportTrace
from train_hero_fold_1207 import FoldEnv, arm, digest, ref_data, setup
from train_hero_grounded_cycle import load_grounded_policy
from train_pure_rl import save_json


def frame_metrics(env):
    e, plant = env.e, env.e.wheel_plant
    loads, belly, forbidden = e._contact_values()
    gap = env.wheel_ground_gap()
    height = e._clearance()
    rotation = plant.xmat[:, plant.base]
    axis = rotation[:, :2, 0]
    axis = axis / axis.norm(dim=1, keepdim=True).clamp_min(1.e-6)
    com = wp.to_torch(e.data.subtree_com)[:, plant.base, :2]
    wheels = plant.geom_pos[:, plant.wheels, :2]
    line = ((wheels - com[:, None]) * axis[:, None]).sum(2)
    angles = env.angles(e.qpos[:, 3:7])[:, :2]
    rates = e.qvel[:, 3:5]
    base_rate = e.qvel[:, 2]
    off = ((loads < .06) & (gap > .008)).any(1)
    supported = (~belly & ~forbidden & (loads.amin(1) >= .12)
                 & (loads.sum(1) >= .55) & (gap.amax(1) <= .008) & ~env.done)
    belly_load = e.contacts.data.net_forces_w[:, e.belly_contact, 2].clamp_min(0.) / e.weight
    return height, loads, gap, line, angles, rates, base_rate, belly_load, off, supported


def initial_states(factory, ref, ck, actor, seed, cases, fork, horizon, exclude_lifted):
    torch.manual_seed(seed)
    env = FoldEnv(factory, 36, seed, ref)
    try:
        configure(env, ck)
        arm(env, seed)
        chosen = env.ids.new_tensor(cases)
        before_off = torch.zeros_like(env.done)
        for _ in range(fork):
            active = (env.e.phase > 0) & ~env.done
            env.step(actor.actor(env.history.flatten(1))[0].tanh(), horizon)
            before_off |= frame_metrics(env)[-2] & active
        rejected = chosen[(before_off | env.done)[chosen]].tolist()
        if rejected and not exclude_lifted:
            raise ValueError(f"Seed {seed} has lost contact or hit a guard before the search fork in cases {rejected}")
        chosen = chosen[~(before_off | env.done)[chosen]]
        if not len(chosen):
            raise ValueError(f"Seed {seed} has no eligible prefix before the search fork")
        return env.capture(chosen),chosen.tolist(),rejected
    finally:
        env.e.close()


def segment_options(env, choices, generator):
    device = env.device
    option = env.ids % choices
    family = option % 6
    strength = torch.where(family <= 2, .12, .24)
    noise = torch.randn((env.n, 6), device=device, generator=generator)
    noise *= env.e.tensor([.75, 1.0, 1.25, .75, 1.0, 1.25]) * strength[:, None]
    noise[option < 5] = 0.
    blend_center = torch.where(family < 2, 0., .54)
    blend_center[option == 2] = 1.
    stance = torch.where(family == 5, .34, 0.)
    stance[option == 3] = .55
    stance[option == 4] = .30
    center = dict(start=env.elapsed.float()-8, blend=env.e.tensor(8.), offset=.025*torch.where(family==4, -1., 1.),
                  speed=torch.where(family == 3, .12, .18), pause=env.e.tensor(0.),
                  progress_margin=env.e.tensor(.11), wheel_gain=torch.where(family==4, -5., 3.),
                  pitch_gain=torch.where(family==5, 1.7, -1.7))
    return noise, blend_center, stance, center


def features(clearance, carried, angles, rates, base_rate, loads, gap, line, belly_load):
    aligned = torch.exp(-line.abs().mean(1) / .11)
    quiet = torch.exp(-rates.square().sum(1)/5.)
    near = torch.exp(-gap.clamp_min(0.).amax(1)/.010)
    stable = torch.exp(-angles.square().sum(1)/.12)
    effective_load = torch.minimum(loads.amin(1)/.17, loads.sum(1)/.66).clamp(0., 1.)
    unloading = (1. - belly_load).clamp(0., 1.)
    load_progress = effective_load * unloading * near
    quality = aligned * stable * near
    target = (clearance / .105).clamp(0., 1.15)
    extension = target * (.25 * load_progress + .75 * carried)
    spread = (loads[:, 0] - loads[:, 1]).abs().clamp(0., 1.)
    lift = (base_rate.clamp(0., .46) / .46) * load_progress - (-base_rate/.4).clamp(0., 1.)
    terminal = 2.2*extension + .34*quality + .52*load_progress + .16*quiet*carried + .13*lift - .08*spread
    return terminal, aligned, quiet, load_progress


def rank_leaves(credit, peak, off, stopped, qualities, count, beams, choices):
    terminal, aligned, quiet, transfer = qualities
    invalid = off | stopped
    common = credit + terminal + 8.0*peak - 90.*off - 120.*stopped
    boards = (common, common + 1.9*aligned, common + 1.55*transfer, common + .70*quiet)
    active = torch.ones((count, beams*choices), dtype=torch.bool, device=credit.device)
    indices = []
    for i in range(beams):
        option = boards[i % len(boards)].nan_to_num(nan=-999.).reshape(count, beams*choices)
        index = option.masked_fill(~active,-1.e6).argmax(1,keepdim=True)
        active.scatter_(1,index,False)
        indices.append(index)
    selected = torch.cat(indices, dim=1)
    flat = torch.arange(count,device=credit.device)[:,None]*(beams*choices) + selected
    return flat.flatten(), invalid[flat]


@torch.inference_mode()
def search(factory, ref, ck, actor, seed, cases, fork, segments, stride, width, choices, poses, out, exclude_lifted):
    horizon = fork + segments*stride + 60
    start,cases,rejected = initial_states(factory, ref, ck, actor, seed, cases, fork, horizon, exclude_lifted)
    count = len(cases)
    env = FoldEnv(factory, count*width*choices, seed, ref)
    try:
        configure(env, ck)
        root = env.ids // (width*choices)
        parent = env.ids // choices
        seats = env.ids.new_tensor([case % 3 for case in cases])
        env.seat.copy_(seats[root])
        base_idx = env.ids[:count*width]//width
        snapshots = {name: values[base_idx] for name, values in start.items()}
        tapes = env.e.drive.new_empty((count*width, 0, 6))
        fell = torch.zeros(count*width,dtype=torch.bool,device=env.device)
        stopped = fell.clone()
        peak = tapes.new_zeros(count*width)
        prior = peak.clone()
        generator = torch.Generator(device=env.device).manual_seed(seed+17)
        poses = env.e.tensor([p["targets"] for p in poses])
        heights = env.e.tensor([.045, .055, .080, .105, .135, .156])
        results = []
        for segment in range(segments):
            tick = fork + segment*stride
            env.restore(env.ids,snapshots,parent)
            env.elapsed.fill_(tick)
            env.done.copy_(stopped[parent])
            env.reason.zero_()
            off = fell[parent].clone()
            height_peak = peak[parent].clone()
            credit = .78 * prior[parent]
            noise, recenter, posture, center_options = segment_options(env, choices, generator)
            actions = []
            for offset in range(stride):
                active = (env.e.phase>0) & ~env.done
                current = actor.actor(env.history.flatten(1))[0].tanh()
                centered = center_recovery(env, current, tick+offset, center_options)
                clearance = env.e._clearance()
                hi = torch.searchsorted(heights,(clearance+.045).clamp(heights[0],heights[-1])).clamp(1,len(heights)-1)
                target = (current.lerp(centered, recenter[:, None]).lerp(poses[hi], posture[:, None]) + noise).clamp(-1., 1.)
                actions.append(target)
                env.step(target, horizon)
                h, loads, gap, line, angles, rates, speed, belly, lo, carrying = frame_metrics(env)
                off |= lo & active
                height_peak = torch.maximum(height_peak, torch.where(carrying & ~off, h, 0.))
                quality = features(h,carrying,angles,rates,speed,loads,gap,line,belly)
                credit += (.030*quality[0] + .008*quality[3]) * active
            selected, failed = rank_leaves(credit,height_peak,off,env.done,quality,count,width,choices)
            tails = torch.stack(actions,dim=1)[selected]
            tapes = torch.cat((tapes[parent[selected]],tails),dim=1)
            snapshots = env.capture(selected)
            fell, stopped = off[selected].clone(), env.done[selected].clone()
            peak, prior = height_peak[selected].clone(), credit[selected].clone()
            row = dict(until_ms=(tick+stride)*10, survivors=(~failed).sum(1).tolist(),
                       strict_peak_mm=(1000.*peak.reshape(count,width).amax(1)).tolist())
            results.append(row)
            print(f"Seed {seed} through {row['until_ms']} ms", row, flush=True)
            save_json(out/f"search_{seed}.json",dict(seed=seed,cases=cases,rejected=rejected,
                                                   phase="searching",results=results))
            if bool(failed.all()):
                break
        selected = (peak - 1.0*fell - 1.0*stopped + .02*prior).reshape(count,width).argmax(1)
        first = env.ids[:count]*width
        plan = tapes[first+selected].cpu()
        save_json(out/f"search_{seed}.json",dict(seed=seed,cases=cases,rejected=rejected,
                                               phase="finished",results=results))
        return plan,cases,rejected
    finally:
        env.e.close()


@torch.inference_mode()
def replay(factory,ref,ck,actor,seed,cases,fork,plan,ticks,out):
    torch.manual_seed(seed)
    env=FoldEnv(factory,36,seed,ref)
    try:
        configure(env,ck)
        arm(env,seed)
        chosen=env.ids.new_tensor(cases)
        trace=SupportTrace(out)
        trace.begin(env)
        trace.sample(env,(env.e.phase>0)&~env.done)
        sequence=plan.to(env.device)
        histories, actions = [], []
        for tick in range(ticks):
            active=(env.e.phase>0)&~env.done
            history=env.history.flatten(1)
            target=actor.actor(history)[0].tanh()
            if 0<=tick-fork<sequence.shape[1]:
                target[chosen]=sequence[:,tick-fork]
            histories.append(history[chosen].clone())
            actions.append(target[chosen].clone())
            env.step(target,ticks+1)
            trace.sample(env,active)
        report=trace.finish(seed)
        with np.load(out/f"seed_{seed}.npz") as archive:
            samples=archive["samples"][cases]
        rows=[report["cases"][case] for case in cases]
        chosen_report=ground_summary(rows,samples,seed,"full_floor")
        torch.save(dict(physics=ck["physics"],seed=seed,cases=cases,history=torch.stack(histories,dim=1).cpu(),
                        actions=torch.stack(actions,dim=1).cpu(),results=rows),out/"trajectories.pt")
        return chosen_report
    finally:
        env.e.close()


def handoff_options(low_entry=False):
    variants = [dict(height=10000., gain=0., blend=7., speed=0., entry=0., rate=2.8)]
    heights=(15.,24.,32.,42.,54.) if low_entry else (28.,40.,52.,60.)
    for height,gain,blend,entry in product(heights,(.70,1.05,1.35),(5.,10.,16.),(-12.,2.)):
        variants.append(dict(height=height,gain=gain,blend=blend,speed=90.,entry=entry,rate=3.5))
    return variants


@torch.inference_mode()
def handoff_screen(factory,ref,ck,actor,record,poses,options,ticks,repeats,out,save_demos=False):
    seed,cases,fork=record["seed"],record["cases"],record["fork"]
    torch.manual_seed(seed)
    count=len(cases)
    src=FoldEnv(factory,36,seed,ref)
    try:
        configure(src,ck)
        arm(src,seed)
        snapshot=src.capture(src.ids.new_tensor(cases))
    finally:
        src.e.close()
    env=FoldEnv(factory,len(options)*repeats*count,seed,ref)
    try:
        configure(env,ck)
        picks=env.ids%count
        env.restore(env.ids,snapshot,picks)
        env.seat.copy_(env.ids.new_tensor([case%3 for case in cases])[picks])
        env.init_geometry()
        mode=env.ids//(count*repeats)
        heights=env.e.tensor([x["height"]*.001 for x in options])[mode]
        rates=env.e.tensor([x["rate"] for x in options])[mode]
        recipe=[[p["gain"],p["blend"],p["speed"],p["entry"]] for p in options for _ in range(count*repeats)]
        retained=torch.zeros_like(env.done)
        reached=torch.full_like(env.elapsed,-1)
        capture=CaptureBalance(env,*poses,recipe,retained)
        planned=record["actions"].to(env.device)
        trace=SupportTrace(out)
        trace.begin(env)
        trace.sample(env,(env.e.phase>0)&~env.done)
        ever_off=torch.zeros_like(env.done)
        observations,actions,masks=[],[],[]
        for tick in range(ticks):
            active=(env.e.phase>0)&~env.done
            target=actor.actor(env.history.flatten(1))[0].tanh()
            if 0<=tick-fork<planned.shape[1]:
                target=planned[picks,tick-fork]
            h, loads, gap, line, angles, speed, base_rate, belly_load, off, supported=frame_metrics(env)
            state=balance_state(env)
            ready=(~retained & active & ~ever_off & supported & (h>=heights)
                   & (angles.abs().amax(1)<.30) & (speed.abs().amax(1)<=rates)
                   & (base_rate.abs()<.75))
            capture.arm_lanes(ready,state,h)
            reached[ready]=env.elapsed[ready]
            target=capture.step(target,torch.where(retained,env.elapsed-reached,0))
            if save_demos:
                observations.append(env.history.flatten(1).half())
                actions.append(target.half())
                masks.append(active & ~ever_off)
            env.step(target,ticks+1)
            ever_off |= frame_metrics(env)[-2] & active
            trace.sample(env,active)
        report=trace.finish(seed)
        with np.load(out/f"seed_{seed}.npz") as archive:
            samples=archive["samples"]
        rows=[]
        for i,profile in enumerate(options):
            idx=slice(i*count*repeats,(i+1)*count*repeats)
            row=ground_summary(report["cases"][idx],samples[idx],seed,str(i))
            row["profile"]=profile
            row["reached_ms"]=[None if t<0 else 10*t for t in reached[idx].tolist()]
            rows.append(row)
        if save_demos:
            labels=[]
            histories=torch.stack(observations, dim=1).cpu()
            commands=torch.stack(actions, dim=1).cpu()
            eligible=torch.stack(masks, dim=1).cpu()
            for i,row in enumerate(report["cases"]):
                if row["high_ms"]<120:
                    continue
                take=eligible[i]
                labels.append(dict(seed=seed,case=cases[i%count],profile=options[i//(count*repeats)],
                                   handoff_ms=int(reached[i])*10 if reached[i]>=0 else None,
                                   history=histories[i,take],actions=commands[i,take],metrics=row))
            torch.save(dict(physics=ck["physics"],labels=labels),out/"demonstrations.pt")
        return rows
    finally:
        env.e.close()


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--checkpoint",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--seed",type=int,required=True)
    cli.add_argument("--cases",type=int,nargs="+",default=[3,4,5])
    cli.add_argument("--fork",type=int,default=36)
    cli.add_argument("--segments",type=int,default=16)
    cli.add_argument("--stride",type=int,default=7)
    cli.add_argument("--width",type=int,default=8)
    cli.add_argument("--choices",type=int,default=16)
    cli.add_argument("--ticks",type=int,default=240)
    cli.add_argument("--exclude-lifted-prefixes",action="store_true",
                     help="Report and skip diagnostic cases that already failed before the search")
    cli.add_argument("--handoff-plan",type=Path,help="Compare balance handoff recipes from complete seated replays")
    cli.add_argument("--handoff-on-policy",action="store_true",
                     help="Find handoffs in states actually reached by the unassisted actor")
    cli.add_argument("--handoff-repeats",type=int,default=2)
    cli.add_argument("--handoff-pick",type=int,action="append",
                     help="Repeat only specified indices from the handoff recipe table")
    cli.add_argument("--handoff-demos",action="store_true",
                     help="Save board observation and target pairs from the grounded handoffs")
    args=cli.parse_args()
    if args.choices<6 or min(args.width,args.stride,args.segments)<1:
        cli.error("Search needs six or more branches and positive search dimensions")
    if len(set(args.cases))!=len(args.cases) or min(args.cases)<0 or max(args.cases)>=36:
        cli.error("Cases must be distinct environment indices in 0 through 35")
    if not 1<=args.fork<args.ticks or args.ticks<args.fork+args.segments*args.stride:
        cli.error("The full-floor replay must cover the searched prefix")
    ck=torch.load(args.checkpoint,map_location="cuda",weights_only=True)
    plant=args.root/"motor_envelope_1208"/"candidate_frozen"
    if ck["physics"]!=digest(plant/"wheel_plant.json"):
        raise ValueError("The source policy requires the original frozen plant")
    args.out.mkdir(parents=True,exist_ok=False)
    actor=load_grounded_policy(ck).eval()
    factory=setup(plant,args.out)
    ref=ref_data(args.root/"calibration","held")
    poses,gains=load_balance(args.root,plant)
    if args.handoff_plan or args.handoff_on_policy:
        if args.handoff_plan and args.handoff_on_policy:
            cli.error("Choose either the saved path or the actor's own closed-loop rollouts")
        record=(torch.load(args.handoff_plan,map_location="cpu",weights_only=True) if args.handoff_plan else
                dict(physics=ck["physics"],seed=args.seed,cases=args.cases,fork=0,
                     actions=torch.empty((len(args.cases),0,6))))
        if record["physics"]!=ck["physics"] or record["seed"]!=args.seed or args.handoff_repeats<1:
            cli.error("The handoff must use the same physics, seed and a positive repeat count")
        options=handoff_options(args.handoff_on_policy)
        if args.handoff_pick:
            if not all(0<=i<len(options) for i in args.handoff_pick):
                cli.error("Handoff recipe index out of range")
            options=[options[i] for i in args.handoff_pick]
        rows=handoff_screen(factory,ref,ck,actor,record,(poses,gains),options,args.ticks,
                            args.handoff_repeats,args.out/"handoff",args.handoff_demos)
        save_json(args.out/"progress.json",dict(phase="finished",seed=args.seed,cases=record["cases"],
                  rejected=record.get("rejected",[]),source=str(args.handoff_plan or args.checkpoint),results=rows))
        best=max(rows,key=lambda r:(r["max_stand"],r["strict_high300"],r["strict_high120"],r["strict_high_max"]))
        print("Highest strictly grounded support", best, flush=True)
        return
    plan,cases,rejected=search(factory,ref,ck,actor,args.seed,args.cases,args.fork,args.segments,args.stride,
                               args.width,args.choices,poses,args.out,args.exclude_lifted_prefixes)
    metadata=dict(seed=args.seed,cases=cases,rejected=rejected)
    torch.save(dict(metadata,physics=ck["physics"],fork=args.fork,actions=plan),args.out/"plan.pt")
    save_json(args.out/"progress.json",dict(metadata,phase="full_floor_review"))
    verified=replay(factory,ref,ck,actor,args.seed,cases,args.fork,plan,args.ticks,args.out/"full_floor")
    save_json(args.out/"progress.json",dict(metadata,phase="finished",replay=verified))


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
