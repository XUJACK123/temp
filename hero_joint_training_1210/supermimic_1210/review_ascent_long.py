"""Complete seated evaluation of the gated 3 h ascent run."""
from collections import Counter
import copy
import hashlib
import json
import time
from unittest.mock import patch

import numpy as np
import torch

from standing_baseline import metrics
from standing_case7_ascent_train import AscentResidual, SeatedFamilyGate, setup
from standing_case24_screen import save_json
from standing_case24_train import RolloutHead
from train_fudan_recover import apply_seated_offsets


def count(rows):
    return dict(n=len(rows), entered=sum(r["first_ms"] is not None for r in rows),
                guards=sum(r["guard"]!=0 for r in rows), active=sum(r["applied"] for r in rows),
                stages=dict(Counter(r["stage"] for r in rows)),
                **{f"s{t}":sum(r["bounded_ms"]>=1000*t for r in rows) for t in (1,3,10)})


def reset(env,arm,seed,poses,arms,screen,paired,*,extra_target_poses=0):
    pose=env.ids//arms
    env.seat.copy_(torch.full_like(pose,2) if screen else pose%3)
    if extra_target_poses:
        if screen or not (0<extra_target_poses<=poses) or (poses-extra_target_poses)%3:
            raise ValueError("Need target starts followed by complete triplets of seated families")
        env.seat.copy_(torch.where(pose<extra_target_poses,2,(pose-extra_target_poses)%3))
    if paired:
        env.e.paired_gyro_sources=pose*arms
    env.reset(env.ids)
    extra={}
    if paired:
        for key in ("motor_effectiveness","spring_force_scale","encoder_deflection_scale"):
            array=getattr(env.e,key)
            array.copy_(array[pose*arms])
            extra[key]=array

    def offsets(target,_seed,_second):
        generator=torch.Generator(device=env.ids.device).manual_seed(seed)
        angles=torch.rand((poses,6),device=env.ids.device,generator=generator)
        delta=(angles[pose]*2-1)*(.15*torch.pi/180)
        apply_seated_offsets(target,target.ids,delta)
        return delta

    with patch("train_hero_fold_1207.vary_seated_starts",offsets):
        arm(env,seed)
    driver=env.e.wheel_plant.hero_port().driver
    fields=dict(qpos=env.e.qpos,qvel=env.e.qvel,history=env.history,parameters=env.parameter,
                drive=driver.value,delay=driver.buffer.transpose(0,1),**extra)
    for key,value in fields.items():
        grid=value.reshape(poses,arms,-1)
        if not torch.equal(grid,grid[:,:1].expand_as(grid)):
            raise ValueError(f"Mismatch across arms at reset: {key}")
    return {key:value[::arms].cpu().numpy().copy() for key,value in fields.items()}


class GroupHeads:
    def __init__(self,models,indices):
        self.groups=[(RolloutHead(model,False),lanes) for model,lanes in zip(models,indices,strict=True)
                     if model is not None]

    def correction(self,history,tick,amplitude,live):
        result=history.new_zeros((len(history),6))
        if 85<tick<151:
            for head,lanes in self.groups:
                result[lanes]=head.correction(history[lanes],tick,amplitude[lanes],live[lanes])
        return result


def run(folder,actor,factory,ref,config,teacher,env_type,arm,gate,models,identity,seed,poses,screen,
        *,diagnostic=None):
    labels=list(models)
    arms=len(labels)
    manifest=dict(identity,seed=seed,poses=poses,arms=labels,target_only=screen)
    path=folder/"rows.json"
    if path.exists():
        if json.loads((folder/"manifest.json").read_text())!=manifest:
            raise ValueError("Refusing to reuse incompatible evaluation rows")
        return json.loads(path.read_text())
    folder.mkdir(parents=True,exist_ok=True)
    save_json(folder/"manifest.json",manifest)
    trace_dir=folder/"trace"
    if trace_dir.exists():
        trace_dir.rename(folder/f"interrupted_{time.time_ns()}")
    torch.manual_seed(seed)
    env=env_type(factory,poses*arms,seed,ref)
    try:
        teacher.configure(env,config)
        paired=identity.get("paired_gyro",False)
        initial=reset(env,arm,seed,poses,arms,screen,paired)
        if paired:
            save_json(folder/"noise.json",dict(gyro_std_rad_s=torch.as_tensor(env.e.gyro_noise).tolist()))
        actor.reset_episode()
        # Randomize the lane occupied by each policy within a matched seated start.
        rng=np.random.default_rng(seed)
        order=np.stack([rng.permutation(arms) for _ in range(poses)])
        grouped=np.argsort(order,axis=1)+arms*np.arange(poses)[:,None]
        indices=torch.as_tensor(grouped.T.copy(),device=env.ids.device)
        if diagnostic is None:
            head=GroupHeads(models.values(),indices)
            control=AscentResidual(actor,head,gate)
        else:
            control=diagnostic(actor,gate,indices)
        trace=teacher.SupportTrace(trace_dir)
        trace.begin(env)
        record=identity.get("video",False)
        if record:
            import mujoco
            mujoco.mj_saveModel(env.e.mj,str(folder/"visual.mjb"),None)
        xy=[]
        peak=torch.zeros_like(env.elapsed,dtype=torch.float32)
        start=time.monotonic()
        for tick in range(1501):
            live=(env.e.phase>0)&~env.done
            trace.sample(env,live)
            xy.append((env.e.qpos if record else env.e.qpos[:,:2]).clone())
            if tick%250==0:
                save_json(folder/"progress.json",dict(tick=tick,live=int(live.sum()),seconds=time.monotonic()-start))
            if tick==1500 or bool(env.done.all()):
                break
            h=env.history.flatten(1)
            original=actor.actor(h)[0].tanh()
            action=control(h,original,tick,live)
            if tick==0:
                for vector in (actor.route,control.allowed):
                    matrix=vector.view(poses,arms)
                    if not torch.equal(matrix,matrix[:,:1].expand_as(matrix)):
                        raise ValueError("First-frame onboard routing differed within a matched pose")
            if 85<tick<151:
                peak=torch.maximum(peak,(action-original).abs().amax(1))
            env.step(action,1501)
        trace.finish(seed)
        positions=torch.stack(xy,dim=1).cpu().numpy()
        if record:
            np.save(folder/"motion.npy",positions)
            positions=positions[:,:,:2]
        np.savez_compressed(folder/"position.npz",xy=positions,order=order,**initial)
        with np.load(trace_dir/f"seed_{seed}.npz") as data:
            samples=data["samples"]
        seats=env.seat.tolist()
        routes=actor.route.tolist()
        allowed=control.allowed.tolist()
        amplitude=peak.tolist()
        rows=[]
        for i,group in enumerate(order.ravel()):
            if amplitude[i]>0 and (not allowed[i] or routes[i]!=1 or models[labels[group]] is None):
                raise ValueError("An inactive arm applied a correction")
            rows.append(dict(lane=i,pose=i//arms,arm=labels[group],seed=seed,seat=seats[i],
                             route=routes[i],gate=allowed[i],peak_correction=amplitude[i],
                             applied=amplitude[i]>0,**metrics(samples[i],positions[i])))
        save_json(path,rows)
        return rows
    finally:
        env.e.close()


@torch.inference_mode()
def review_long(out,actor,factory,ref,config,teacher,env_type,arm,*,paired=False,video=False):
    meta=json.loads((out/"manifest.json").read_text())
    complete=json.loads((out/"training_report.json").read_text())
    model,digest=setup(out,actor,config)
    if (meta["case7_sha256"]!=digest or complete["status"]!="budget_complete" or
            complete["physics"]!=meta["physics"] or config["physics"]!=meta["physics"]):
        raise ValueError("Incomplete training or incompatible frozen physics")
    g=meta["seat_gate"]
    device=next(model.parameters()).device
    gate=SeatedFamilyGate(torch.tensor(g["centers"],device=device),torch.tensor(g["scale"],device=device),g["margin"])
    review=out/"physical_review"
    review.mkdir(exist_ok=True)
    paths={"initial":out.parent/"case7_ascent_updates_1212/latest.pt"}
    paths.update({f"m{i:03d}":out/f"minute_{i:02d}.pt" for i in range(5,181,5)})
    models={"off":None}
    hashes={}
    updates={}
    for name,path in paths.items():
        hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
        state=torch.load(path,map_location="cpu",weights_only=True)
        if state["physics"]!=meta["physics"] or state["case7_sha256"]!=digest:
            raise ValueError(f"Incompatible weights: {name}")
        if name=="initial":
            if hashes[name]!=meta["initial_sha256"]:
                raise ValueError("The original short-run checkpoint changed")
        elif state["initial_sha256"]!=meta["initial_sha256"] or state["seat_gate"]!=g:
            raise ValueError(f"Unexpected source or gating for {name}")
        models[name]=copy.deepcopy(model).eval()
        models[name].load_state_dict(state["head"],strict=True)
        updates[name]=state["updates"]
    if updates["m180"]!=complete["updates"]:
        raise ValueError("Final checkpoint does not match the completed run")
    identity=dict(physics=meta["physics"],case7_sha256=digest,hashes=hashes,gate=g)
    args=(actor,factory,ref,config,teacher,env_type,arm,gate)
    if paired and not (review/"screen/rows.json").exists():
        raise ValueError("Run the original screen before paired confirmation")
    rows=run(review/"screen",*args,models,identity,564731,24,True)
    screen={name:count([r for r in rows if r["arm"]==name]) for name in models}
    ranked=sorted(list(models)[2:],key=lambda k:(screen[k]["s10"],screen[k]["s3"],
                  screen[k]["s1"],-screen[k]["guards"]),reverse=True)
    save_json(review/"screen.json",dict(seed=564731,updates=updates,counts=screen,ranking=ranked))
    selected=list(dict.fromkeys(["off","initial","m180",*ranked[:3]]))
    candidates={key:models[key] for key in selected}
    if paired:
        if video:
            cast={key:models[key] for key in ("initial","m110","m180")}
            run(review/"video_564809",*args,cast,dict(**identity,paired_gyro=True,video=True),564809,192,True)
            return
        # Repeat the initial head to measure any remaining lane-to-lane variation.
        candidates["initial_repeat"]=models["initial"]
        rows=run(review/"paired_564787",*args,candidates,dict(**identity,paired_gyro=True),564787,192,True)
        counts={key:count([r for r in rows if r["arm"]==key]) for key in candidates}
        save_json(review/"paired.json",dict(seed=564787,paired_gyro=True,counts=counts))
        return
    cohorts=[]
    for seed in (564743,564761):
        rows=run(review/f"validation_{seed}",*args,candidates,identity,seed,36,False)
        results={}
        for name in candidates:
            subset=[r for r in rows if r["arm"]==name]
            results[name]=dict(all=count(subset),by_seat=[count([r for r in subset if r["seat"]==i])
                                                        for i in range(3)])
        cohorts.append(dict(seed=seed,results=results))
        save_json(review/"validation_progress.json",cohorts)
    save_json(review/"report.json",dict(**identity,selected=selected,cohorts=cohorts))
