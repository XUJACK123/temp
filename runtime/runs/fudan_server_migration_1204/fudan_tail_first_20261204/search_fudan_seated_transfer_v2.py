"""Search the approach to real bilateral support from complete seated starts."""
import argparse
import json
from pathlib import Path

import torch

import coordination_target_control as pd
from fudan_recover import HORIZON, SIDE_ORDER
from probe_fudan_tail_support_dynamics import commanded_target
from search_fudan_loaded_lift import wheel_lead
from verify_fudan_stitched_lift import evaluate_interpolation
from train_fudan_tail_first_v9 import CONFIG, TailEnv, action, height_points, load_policy, save_json, setup, status, vary_seated_starts


@torch.no_grad()
def spawn(factory, seed, count=3):
    env=TailEnv(factory,count,seed,CONFIG["ordered"],False)
    vary_seated_starts(env,seed,None)
    env.forward()
    initial={k:v.cpu() for k,v in env.capture(env.ids).items()}
    env.e.close()
    return initial


@torch.no_grad()
def evaluate(factory, policy, state, angles, onset, seed, *, capture=False, equilibrium=None, mixture=None):
    batch=len(state["history"])
    env=TailEnv(factory,len(angles)*batch,seed,CONFIG["ordered"],False)
    e=env.e
    env.restore(env.ids,{k:v.to(env.device) for k,v in state.items()},env.ids%batch)
    c=e.coordination_target_controller
    plan=angles.to(env.device).repeat_interleave(batch,0)
    starts=onset.to(env.device).repeat_interleave(batch).long()
    wheels=list(pd.WHEELS)
    legs=list(pd.LEGS)
    p=e.wheel_plant
    hinges=[p.joints[k] for k in wheels]
    rear_best=torch.zeros_like(env.peak)
    steady_share=torch.zeros_like(env.peak)
    high_quality=torch.zeros_like(env.peak)
    approach=torch.full_like(env.peak, .42)
    retained={}
    if equilibrium is not None:
        desired_pose=e.tensor([x["qpos"] for x in equilibrium])[env.seat]
        desired_motor=e.tensor([x["motor_nm"] for x in equilibrium])[env.seat]
        waypoint=commanded_target(env,desired_pose,desired_motor)
        weight=mixture.to(env.device).repeat_interleave(batch)
    for i in range(int(e.pre_enable_wait.max())+212):
        active=(e.phase>0)&~env.done
        age=env.elapsed-starts
        blend=(1.-(age-100.)/22.).clamp(0.,1.)*(age>=0)*active
        offsets=evaluate_interpolation(plan,age,env.ids)*blend[:,None]
        command=action(policy,env)[:,SIDE_ORDER]
        if equilibrium is not None:
            trajectory=weight*((age-4.)/34.).clamp(0.,1.)*active
            command=command.lerp(waypoint,trajectory[:,None])
        command[:,legs]+=offsets[:,:4]/c.scale[legs]
        forward_sign=(p.axes[:,hinges]*p.xmat[:,p.base,:,1][:,None]).sum(2).sign()
        command[:,wheels]+=forward_sign*offsets[:,4:]/c.scale[wheels]
        env.step(command.clamp(c.minimum,c.maximum)[:,SIDE_ORDER],HORIZON)
        wheel,_,other=e._contact_values()
        physical=active&~env.done&~other
        both=physical&(wheel.amin(1)>=.12)&(env.wheel_ground_gap().amax(1)<=.003)
        supported_share=torch.minimum(wheel.sum(1),1.-env.belly_force()).clamp(0.,1.)
        steady_share.lerp_(torch.where(both,supported_share,0.),.25)
        rear=(height_points(e)[:,0]-env.sequence.origin[:,0]).clamp_min(0.)
        rear_best.copy_(rear_best.maximum(torch.where(both,rear,0.)))
        after=(env.sequence.times[:,0]>=0)&both
        high_quality.copy_(high_quality.maximum(torch.where(after,steady_share,0.)))
        valid_route=after&(steady_share >= (.40 if equilibrium is not None else .45))
        approach.copy_(torch.where(valid_route,approach.minimum(wheel_lead(env)),approach))
        if capture and i % 4 == 3:
            take=(after & (steady_share>=.54) & (env.sequence.times[:,1]>=0)).nonzero().flatten()
            if len(take):
                retained[i]=dict(ids=take.cpu(),state={k:v.cpu() for k,v in env.capture(take).items()},
                                 share=steady_share[take].cpu(),lift_times=env.sequence.times[take].cpu())
    metrics=torch.column_stack((env.sequence.times[:,0]>=0,env.sequence.times[:,1]>=0,
              env.sequence.times[:,2]>=0,100.*high_quality,1000.*approach,1000.*rear_best,
              env.reason,(env.sequence.dual_max-1).clamp_min(0)*10)).reshape(len(angles),batch,8).cpu()
    env.e.close()
    return metrics,retained


def rank(r):
    tail,transfer,lift,share,axle,rear,stop,duration=r.unbind(2)
    base=tail*1.4 + transfer*2. + lift*9. - .75*(stop>0)
    base += .045*(share-40).clamp_min(0.) + .006*(300.-axle).clamp_min(0.)
    base += .010*rear.clamp_max(30.) + .00015*duration
    return base.mean(1) + .20*base.min(1).values


def describe(angles,onset,metrics,mixtures):
    keys=("tail","transfer","lift","rolling_support_percent","axle_com_distance_mm",
          "peak_tail_mm","stop_reason","bilateral_ms")
    return [dict(recipe=u.tolist(),onset_ms=int(t)*10,equilibrium_mixture=float(mix),
                 rows=[dict(zip(keys,row,strict=True)) for row in states.tolist()])
            for u,t,states,mix in zip(angles,onset,metrics,mixtures,strict=True)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("inputs","checkpoint","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--arms",type=int,default=512)
    parser.add_argument("--rounds",type=int,default=11)
    parser.add_argument("--equilibrium",type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    rng=torch.Generator().manual_seed(656281)
    span=torch.tensor([.85,.80,.85,.80,24.])
    elite=torch.zeros((1,5,5))
    timing=torch.tensor([55])
    equilibrium=None
    mix=torch.zeros(1)
    if args.equilibrium:
        rows=json.loads(args.equilibrium.read_text())
        equilibrium=[next(x for x in seat if x["belly_fraction"]==.5 and x["valid"]) for seat in rows]
        mix=torch.tensor([.45])
    with torch.cuda.stream(torch.cuda.Stream()):
        factory=setup(args.inputs,args.out)
        actor=load_policy(args.checkpoint)
        known=[spawn(factory,seed) for seed in (656211,656213)]
        for i in range(args.rounds):
            chosen=torch.randint(len(elite),(args.arms,),generator=rng)
            increments=torch.randn((args.arms,5,5),generator=rng)
            increments=.55*increments+.45*increments[:,:1]
            scale=max(.14,.65*.84**i)
            angles=(elite[chosen]+span*scale*increments).clamp(-span,span)
            offset=(torch.randn(args.arms,generator=rng)*max(4.,20.*.84**i)).round().long()
            onset=(timing[chosen]+offset).clamp(10,84)
            weight=(mix[chosen]+torch.randn(args.arms,generator=rng)*.26).clamp(0.,1.)
            angles=torch.cat((torch.zeros_like(elite[:1]),elite,angles))
            onset=torch.cat((torch.tensor([55]),timing,onset))
            weight=torch.cat((torch.zeros(1),mix,weight))
            status(args.out,"searching_seated_transfer",iteration=i+1,arms=len(angles))
            m,_=evaluate(factory,actor,known[i%len(known)],angles,onset,656251+i,
                         equilibrium=equilibrium,mixture=weight)
            best=rank(m).topk(20).indices
            elite=angles[best]
            timing=onset[best]
            mix=weight[best]
            save_json(args.out/f"iteration_{i+1:02d}.json",describe(elite,timing,m[best],mix))
        status(args.out,"paired_seated_transfer")
        angles=torch.cat((torch.zeros_like(elite[:1]),elite[:8]))
        onset=torch.cat((torch.tensor([55]),timing[:8]))
        mix=torch.cat((torch.zeros(1),mix[:8]))
        results=[]
        for i, seed in enumerate((656291,656293)):
            initial=spawn(factory,seed,36)
            m,snapshots=evaluate(factory,actor,initial,angles,onset,seed,capture=True,
                                 equilibrium=equilibrium,mixture=mix)
            results.append(dict(seed=seed,results=describe(angles,onset,m,mix)))
            if snapshots:
                torch.save(snapshots,args.out/f"seated_support_{i}.pt")
        save_json(args.out/"seated_paired.json",results)
    status(args.out,"seated_transfer_search_done")


if __name__=="__main__":
    main()
