"""Replay planned lift continuations from the floor and test a single policy."""

import argparse
from pathlib import Path

import torch

from hero_fold_depth_probe_1208 import blend_fold, configure_fold
from train_hero_fold_1207 import FoldEnv, arm, freeze, new_policy, ref_data, setup
from train_pure_rl import save_json


def scheduled_offset(offsets, tick, start):
    interval = 7
    age = tick - start
    knots = offsets.shape[1]
    progress = age.clamp(0,(knots-1)*interval)
    left = (progress//interval).clamp_max(knots-2)
    fraction = (progress-left*interval).float()/interval
    cases = torch.arange(len(offsets),device=offsets.device)
    delta = offsets[cases,left].lerp(offsets[cases,left+1],fraction[:,None])
    return delta * ((age.float()+1.)/3.).clamp(0.,1.)[:,None]


@torch.no_grad()
def full_replay(factory, ref, model, params, ramp, chosen, start, offsets, seed, ticks,
                fold_recipe=None):
    env=FoldEnv(factory,84,seed,ref)
    h, a, active = [], [], []
    try:
        env.parameter[:] = params
        env.apply_control()
        env.e.ramp_s = ramp
        arm(env,seed)
        if fold_recipe is not None:
            configure_fold(env,fold_recipe)
        end = torch.zeros_like(chosen)
        high_end = torch.zeros_like(chosen)
        for i in range(ticks):
            history=env.history.flatten(1)
            command=model.actor(history)[0].tanh()
            if fold_recipe is not None:
                command=blend_fold(env,command,fold_recipe["start"],fold_recipe["end"])
            command[chosen]=(command[chosen]+scheduled_offset(offsets,i,start)).clamp(-1.,1.)
            if i<130:
                h.append(history.clone())
                a.append(command.clone())
                active.append((~env.done).clone())
            prior=env.longest[chosen,0].clone()
            previous_high=env.longest[chosen,1].clone()
            env.step(command,ticks)
            end=torch.where(env.longest[chosen,0]>prior,i+1,end)
            high_end=torch.where(env.longest[chosen,1]>previous_high,i+1,high_end)
        low, high, stand = env.longest[chosen].T
        series=list(zip(low.tolist(),high.tolist(),stand.tolist(),env.peak[chosen].tolist(),env.reason[chosen].tolist()))
        stats=[dict(case=int(case),seat=int(case)%3+1,low_ms=max(0,l-1)*10,high_ms=max(0,u-1)*10,
                    upright_ms=max(0,s-1)*10,peak_mm=p*1000.,reason=r,load_endpoint_ms=int(last)*10,
                    high_endpoint_ms=int(high_last)*10)
               for case,(l,u,s,p,r),last,high_last in zip(chosen,series,end,high_end,strict=True)]
        return stats, tuple(torch.stack(x,1) for x in (h,a,active))
    finally:
        env.e.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("inputs","reference","checkpoint","exploration","out"):
        p.add_argument(f"--{name}",type=Path,required=True)
    p.add_argument("--seed",type=int,default=321647)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    factory=setup(args.inputs,args.out)
    ref=ref_data(args.reference,"held")
    checkpoint=torch.load(args.checkpoint,map_location="cuda",weights_only=True)
    search=torch.load(args.exploration,map_location="cuda",weights_only=True)
    torch.manual_seed(args.seed)
    guide=new_policy()
    guide.load_state_dict(checkpoint["model"])
    guide.eval()
    selected=torch.tensor([s["case"] for s in search["desc"]],device="cuda")
    start=search["bank"]["decision_tick"]
    offsets=search["offsets"][:,0]
    params=checkpoint["control_parameters"]
    ramp=checkpoint["startup_ramp_ms"]*.001
    fold_recipe=search.get("fold_recipe")
    cpu_rng=torch.get_rng_state()
    cuda_rng=torch.cuda.get_rng_state()
    results=[]
    corrected_logs=[]
    runs=((torch.zeros_like(offsets),"original"),(offsets,"corrected"),(offsets,"corrected_repeat"))
    for commands,name in runs:
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(cuda_rng)
        rows, logs=full_replay(factory,ref,guide,params,ramp,selected,start,commands,args.seed,160,fold_recipe)
        if name=="original":
            h0,a0,valid0=logs
        else:
            corrected_logs.append(logs)
        results.append(dict(mode=name,cases=rows))
        save_json(args.out/"full_replay.json",results)
        print(name,rows,flush=True)
    base, first, second = [item["cases"] for item in results]
    clock=torch.arange(h0.shape[1],device=h0.device)
    paired_frames=[]
    retained=[]
    for (h,a,valid), replay in zip(corrected_logs,(first,second)):
        if fold_recipe is None:
            good=[i for i,(old,new) in enumerate(zip(base,replay)) if new["low_ms"]>=max(120,old["low_ms"]+20)]
        else:
            good=[i for i,(old,trial,repeat) in enumerate(zip(base,first,second,strict=True))
                  if (min(trial["low_ms"],repeat["low_ms"])>=max(120,old["low_ms"]+20)
                      or min(trial["high_ms"],repeat["high_ms"])>=max(70,old["high_ms"]+40))]
        if not good:
            continue
        cases=selected[good]
        retained.extend(int(x) for x in cases)
        end=clock.new_tensor([max(replay[i]["load_endpoint_ms"],replay[i]["high_endpoint_ms"])//10
                              for i in good])
        late=valid[cases] & (clock[None]>=start[good,None]) & (clock[None]<end[:,None])
        paired_frames.append((h[cases][late],a[cases][late]))
    if not paired_frames:
        save_json(args.out/"progress.json",dict(phase="stable_witness_needed"))
        return
    h,a=(torch.cat(frames) for frames in zip(*paired_frames))
    prefix_end=58 if fold_recipe is None else int(start.min())
    preserve=valid0 & (clock<prefix_end)
    h0,a0=h0[preserve],a0[preserve]
    student=new_policy()
    student.load_state_dict(checkpoint["model"])
    optimizer=torch.optim.AdamW(student.parameters(),lr=2e-5,weight_decay=0.)
    torch.manual_seed(321701)
    save_json(args.out/"progress.json",dict(phase="imitation",retained_cases=sorted(set(retained)),labels=len(h)))
    for _ in range(280):
        i=torch.randint(len(h),(192,),device=h.device)
        j=torch.randint(len(h0),(384,),device=h.device)
        expected = student.actor(h[i])[0].tanh()
        prefix = student.actor(h0[j])[0].tanh()
        loss=(expected-a[i]).square().mean() + 2.2*(prefix-a0[j]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(),.6)
        optimizer.step()
    torch.save(dict(checkpoint,model=student.state_dict()),args.out/"guided_extension.pt")
    score={"full_replay":results,"trained_examples":len(h),"prefix_examples":len(h0),"action_mse":float(loss.detach())}
    for name,model in (("parent",guide),("student",student)):
        score[name]=[]
        for seed in (321719,321733):
            row=freeze(factory,ref,model,params,seed,0,36,180,ramp)
            score[name].append(row)
            save_json(args.out/"freeze.json",score)
            print(name,row,flush=True)
    save_json(args.out/"progress.json",dict(phase="finished",score=score))


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
