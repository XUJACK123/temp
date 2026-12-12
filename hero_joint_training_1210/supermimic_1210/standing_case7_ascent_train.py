"""Learn a bounded Case 7 residual only during wheel-supported ascent."""
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from standing_baseline import evaluate_parent, metrics
from standing_case24_screen import save_json
from standing_case24_train import Head, RolloutHead
from standing_ppo import StandingReward, update
from standing_route_bank import matched_starts
from standing_selection import attach, performance
from train_fudan_recover import apply_seated_offsets


class SeatedFamilyGate:
    def __init__(self,centers,scale,margin):
        self.centers,self.scale,self.margin=centers,scale,margin

    def applies(self,history):
        frame=history[:,-32:]
        observed=frame[:,(3,4,5,9,10,11,12)]
        distances=((observed[:,None]-self.centers)/self.scale).norm(dim=-1)
        return distances[:,:2].amin(1)-distances[:,2]>self.margin


class AscentResidual:
    def __init__(self,actor,head,seat_gate=None):
        self.actor=actor
        self.head=head
        self.seat_gate=seat_gate
        self.allowed=None

    def __call__(self,history,action,tick,live):
        envelope=.08*max(0.,min(1.,(tick-85)/6.,(151-tick)/8.))
        enabled=live&(self.actor.route==1)
        if self.seat_gate is not None:
            if tick==0:
                self.allowed=self.seat_gate.applies(history)
            enabled&=self.allowed
        correction=self.head.correction(history,tick,envelope*enabled,live)
        return torch.where(enabled[:,None],(action+correction).clamp(-1,1),action)


def setup(out,actor,config):
    prior=json.loads((out.parent/"case7_recheck/report.json").read_text())
    pace=json.loads((out.parent/"case7_progress_trial/report.json").read_text())
    source=out.parent/"selective_fold/minute_15.pt"
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    if prior["physics"]!=config["physics"] or pace["physics"]!=config["physics"] or prior["case7_sha256"]!=digest:
        raise ValueError("Case 7 ascent training requires the frozen evaluated controller and physics")
    attach(actor,source,config["physics"])
    actor.requires_grad_(False)
    obs=actor.second.observer
    return Head(obs.x_mean,obs.x_std,6).to(obs.x_mean.device),digest


def arm_mixed(env,arm,world,known_seed,*,target_seat=None):
    # Third of rollouts repeat the verified Case 7 start. The rest use
    # the normal three pose families and independently seeded jitter.
    env.seat[:12]=1
    if target_seat is not None:
        env.seat[12:]=target_seat
    env.reset(env.ids)
    device=env.ids.device
    def vary(target,_seed,_second_seed):
        def draw(seed):
            generator=torch.Generator(device=device).manual_seed(seed)
            return (torch.rand((36,6),generator=generator,device=device)*2-1)*(.15*torch.pi/180.)
        offset=draw(world)
        offset[:12]=draw(known_seed)[7]
        apply_seated_offsets(target,target.ids,offset)
        return offset
    with patch("train_hero_fold_1207.vary_seated_starts",vary):
        arm(env,world)


def arm_known(env,arm,seed,expected_qpos):
    env.seat.fill_(1)
    env.reset(env.ids)
    generator=torch.Generator(device=env.ids.device).manual_seed(seed)
    displacement=(torch.rand((36,6),device=env.ids.device,generator=generator)[7]*2-1)*(.15*torch.pi/180)

    def starts(target,_seed,_next_seed):
        offsets=displacement.expand(env.n,-1)
        apply_seated_offsets(target,target.ids,offsets)
        return offsets

    with patch("train_hero_fold_1207.vary_seated_starts",starts):
        arm(env,seed)
    port=env.e.wheel_plant.hero_port().driver
    for field in (env.e.qpos,env.e.qvel,env.history,env.parameter,port.value):
        if not torch.equal(field,field[:1].expand_as(field)):
            raise ValueError("The known trials are not matched at the full seated reset")
    if not torch.equal(port.buffer,port.buffer[:,:1].expand_as(port.buffer)):
        raise ValueError("The known trials have different actuator delay histories")
    if not np.allclose(env.e.qpos.cpu().numpy(),expected_qpos,rtol=0,atol=1e-7):
        raise ValueError("The batched known posture does not match the previously verified reset")


def train(out,actor,factory,ref,config,teacher,env_type,arm,known_seed,*,update_budget=None,long_training=False):
    model,digest=setup(out,actor,config)
    checkpoint_source=None
    confirmation=None
    seat_gate=None
    if long_training:
        source=out.parent/"case7_ascent_updates_1212"
        approved=[]
        for relative in ("seat_gate/report.json","report.json","known_grid/report.json"):
            path=source/"review"/relative
            if path.is_file():
                record=json.loads(path.read_text())
                if record["physics"]==config["physics"] and record["case7_sha256"]==digest and record["suitable_for_long_training"]:
                    approved.append((path,record))
        if not approved:
            raise ValueError("Case 7 long training requires improvement in both cohorts and preserved known starts")
        confirmation,report=approved[0]
        eligible=report["suitable_for_long_training"]
        if "seat_gate" in report:
            g=report["seat_gate"]
            device=next(model.parameters()).device
            seat_gate=SeatedFamilyGate(torch.tensor(g["centers"],device=device),
                                      torch.tensor(g["scale"],device=device),g["margin"])

        def rank(name):
            rows=report["route_one"][name]
            return (sum(r["s10"] for r in rows),sum(r["s3"] for r in rows),report["known"][name]["s10"])

        initial=source/(max(eligible,key=rank)+".pt")
        checkpoint_source=hashlib.sha256(initial.read_bytes()).hexdigest()
        archive=torch.load(initial,map_location=next(model.parameters()).device,weights_only=True)
        if (archive["physics"]!=config["physics"] or archive["case7_sha256"]!=digest
                or report["checkpoint_hashes"][initial.stem]!=checkpoint_source):
            raise ValueError("The Case 7 long-training checkpoint does not match the complete-reset review")
        model.load_state_dict(archive["head"],strict=True)
    if update_budget is not None:
        prior=json.loads((out.parent/"case7_ascent_1212/review/report.json").read_text())
        if prior["physics"]!=config["physics"] or prior["case7_sha256"]!=digest or prior["chosen"]:
            raise ValueError("The initial ascent trial must be complete without an eligible checkpoint")
    out.mkdir()
    horizon=600 if long_training or update_budget is not None else 1500
    source_seed=562800 if long_training else 562500 if update_budget is not None else 562300
    wall_minutes=180 if long_training else 12 if update_budget is not None else 6
    save_interval=5 if long_training else 3
    manifest=dict(physics=config["physics"],case7_sha256=digest,training_horizon_ms=horizon*10,
                  wall_minutes=wall_minutes,update_budget=update_budget)
    if long_training:
        manifest.update(initial_checkpoint=str(initial),initial_sha256=checkpoint_source,
                        validation=str(confirmation),save_every_minutes=save_interval,full_rollout_every=5,
                        pid=os.getpid(),started_at_utc=datetime.now(timezone.utc).isoformat(),
                        trainable=["Case 7 ascent correction"],status="training",
                        seat_gate=report.get("seat_gate"))
    save_json(out/"manifest.json",manifest)
    torch.manual_seed(618621 if long_training else 618613 if update_budget is not None else 618611)
    device=next(model.parameters()).device
    critic=nn.Sequential(nn.Linear(160,64),nn.Tanh(),nn.Linear(64,1)).to(device)
    optimizer=torch.optim.Adam([*model.parameters(),*critic.parameters()],lr=.0002)
    head=RolloutHead(model,True)
    progress=[]
    updates=0
    started=time.monotonic()
    due=save_interval

    def save_checkpoint(name,elapsed):
        path=out/(name+".pt")
        tmp=path.with_suffix(".partial")
        state=dict(physics=config["physics"],case7_sha256=digest,training_horizon_ms=horizon*10,
                   head=model.state_dict(),updates=updates,seconds=elapsed)
        if long_training:
            state.update(initial_sha256=checkpoint_source,critic=critic.state_dict(),
                         optimizer=optimizer.state_dict(),last_completed_iteration=len(progress),
                         seat_gate=report.get("seat_gate"))
        torch.save(state,tmp)
        tmp.replace(path)

    def checkpoint():
        nonlocal due
        elapsed=time.monotonic()-started
        if update_budget is not None:
            return elapsed>=wall_minutes*60
        while due<=wall_minutes and elapsed>=60*due:
            save_checkpoint(f"minute_{due:02d}",elapsed)
            due+=save_interval
        if long_training and due>wall_minutes:
            save_json(out/"training_report.json",dict(physics=config["physics"],updates=updates,
                seconds=elapsed,final_checkpoint=f"minute_{wall_minutes:02d}.pt",status="budget_complete"))
        return due>wall_minutes

    for i in range(1,10000):
        if checkpoint():
            return
        world=source_seed+i
        rollout_ticks=1500 if long_training and i%5==0 else horizon
        env=env_type(factory,36,world,ref)
        try:
            with torch.no_grad():
                teacher.configure(env,config)
                arm_mixed(env,arm,world,known_seed,target_seat=2 if seat_gate is not None else None)
                actor.reset_episode()
                head.samples.clear()
                control=AscentResidual(actor,head,seat_gate)
                score=StandingReward(env,teacher)
                rewards=[]
                for tick in range(rollout_ticks):
                    if checkpoint():
                        return
                    h=env.history.flatten(1)
                    live=(env.e.phase>0)&~env.done
                    a=actor.actor(h)[0].tanh()
                    env.step(control(h,a,tick,live),1501)
                    rewards.append(score(live))
                    if long_training and i==1 and tick==250:
                        explored=int(torch.stack([sample[4] for sample in head.samples]).sum())
                        save_json(out/"first_rollout.json",dict(physics=config["physics"],seed=world,pid=os.getpid(),
                            elapsed_seconds=time.monotonic()-started,simulated_ms=(tick+1)*10,
                            active_lanes=int(live.sum()),case7_lanes=int((actor.route==1).sum()),
                            exploration_frames=explored))
                    if bool(env.done.all()):
                        break
            active=update(head,critic,optimizer,torch.stack(rewards),actor.route==1,None)
            updates+=int(active>0)
            elapsed=time.monotonic()-started
            if update_budget is not None and active>0:
                save_checkpoint("latest",elapsed)
                if updates==2:
                    save_checkpoint("update_02",elapsed)
            progress.append(dict(iteration=i,updates=updates,seconds=elapsed,horizon_ms=rollout_ticks*10,
                                 active_frames=active,route1_lanes=int((actor.route==1).sum())))
            save_json(out/"progress.json",progress)
            if update_budget is not None and updates>=update_budget:
                return
        finally:
            env.e.close()


@torch.inference_mode()
def evaluate_development_grid(out,actor,factory,ref,config,teacher,env_type,arm,seed,checkpoints,
                              *,known_qpos=None):
    names=("frozen",*checkpoints)
    identity=dict(physics=config["physics"],seed=seed,
                  checkpoints={name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in checkpoints.items()})
    if known_qpos is not None:
        identity["known_pose"]=True
    path=out/"rows.json"
    manifest=out/"manifest.json"
    if path.is_file():
        if json.loads(manifest.read_text())!=identity:
            raise ValueError("The cached cohort does not match the model weights or simulator")
        return json.loads(path.read_text())
    out.mkdir(parents=True,exist_ok=True)
    save_json(manifest,identity)
    physical=out/"trace"
    if physical.exists():
        physical.rename(physical.with_name(f"trace_incomplete_{time.time_ns()}"))
    torch.manual_seed(seed)
    arms=len(names)
    poses=12 if known_qpos is not None else 36
    env=env_type(factory,poses*arms,seed,ref)
    try:
        teacher.configure(env,config)
        if known_qpos is None:
            matched_starts(env,arm,seed,replicates=arms)
        else:
            arm_known(env,arm,seed,known_qpos)
        actor.reset_episode()
        group=(env.ids%arms+env.ids//arms)%arms
        observer=actor.second.observer
        controls=[]
        for i,checkpoint in enumerate(checkpoints.values(),1):
            archive=torch.load(checkpoint,map_location=env.ids.device,weights_only=True)
            model=Head(observer.x_mean,observer.x_std,6).to(env.ids.device)
            model.load_state_dict(archive["head"],strict=True)
            controls.append(AscentResidual(actor,RolloutHead(model.eval(),False,lanes=group==i)))
        trace=teacher.SupportTrace(physical)
        trace.begin(env)
        positions=[]
        for tick in range(1501):
            live=(env.e.phase>0)&~env.done
            trace.sample(env,live)
            positions.append(env.e.qpos[:,:2].clone())
            if tick==1500 or bool(env.done.all()):
                break
            history=env.history.flatten(1)
            action=actor.actor(history)[0].tanh()
            if tick==0:
                routes=actor.route.reshape(poses,arms)
                if not torch.equal(routes,routes[:,:1].expand_as(routes)):
                    raise ValueError("Matched development starts selected different onboard routes")
            for control in controls:
                action=control(history,action,tick,live)
            env.step(action,1501)
        trace.finish(seed)
        xy=torch.stack(positions,dim=1).cpu().numpy()
        with np.load(physical/f"seed_{seed}.npz") as trace_file:
            samples=trace_file["samples"]
        labels=group.cpu().tolist()
        rows=[dict(pose=lane//arms,arm=names[labels[lane]],seat=int(env.seat[lane]),route=int(actor.route[lane]),
                   **metrics(samples[lane],xy[lane])) for lane in range(env.n)]
        save_json(path,rows)
        return rows
    finally:
        env.e.close()


def review(out,actor,factory,ref,config,teacher,env_type,arm,known_seed,*,update_budget=None):
    model,digest=setup(out,actor,config)
    destination=out/"review"
    cases={}
    names=("frozen","minute_03","minute_06")
    seeds=(561247,561253)
    if update_budget is not None:
        latest=out/"latest.pt"
        names=("frozen",)
        if latest.is_file():
            archive=torch.load(latest,map_location="cpu",weights_only=True)
            if archive["updates"]>2:
                names+=("update_02",)
            names+=("latest",)
        seeds=(561259,561263)
    checkpoint_updates={}
    checkpoint_hashes={}
    identical_to_frozen=[]
    route_one={}
    specialist_leads=[]
    if update_budget is not None and len(names)>1:
        paths={name:out/(name+".pt") for name in names[1:]}
        for name,path in paths.items():
            archive=torch.load(path,map_location="cpu",weights_only=True)
            if archive["physics"]!=config["physics"] or archive["case7_sha256"]!=digest:
                raise ValueError("The ascent residual does not match the frozen configuration")
            checkpoint_updates[name]=archive["updates"]
            checkpoint_hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
        for seed in seeds:
            cohort=evaluate_development_grid(destination/f"matched_{seed}",actor,factory,ref,config,teacher,
                                             env_type,arm,seed,paths)
            for name in names:
                subset=[r for r in cohort if r["arm"]==name]
                cases.setdefault(name,[]).append({f"s{t}":[sum(
                    r["seat"]==seat and r["bounded_ms"]>=t*1000 for r in subset) for seat in range(3)]
                    for t in (1,3,10)})
                route_one.setdefault(name,[]).append({f"s{t}":sum(r["route"]==1 and
                    r["bounded_ms"]>=t*1000 for r in subset) for t in (1,3,10)})
            save_json(destination/"development.json",cases)
        for name in names[1:]:
            if all(new["s1"]>=old["s1"] and new["s3"]>old["s3"] and new["s10"]>=old["s10"]
                   for old,new in zip(route_one["frozen"],route_one[name],strict=True)):
                specialist_leads.append(name)
    for name in names:
        if name in cases:
            continue
        control=None
        if name!="frozen":
            archive=torch.load(out/(name+".pt"),map_location=next(model.parameters()).device,weights_only=True)
            if archive["physics"]!=config["physics"] or archive["case7_sha256"]!=digest:
                raise ValueError("The ascent residual does not match the frozen configuration")
            model.load_state_dict(archive["head"],strict=True)
            model.eval()
            checkpoint_updates[name]=archive["updates"]
            if archive["updates"]==0 and all(not torch.count_nonzero(p).item()
                                              for p in model.actor[-1].parameters()):
                identical_to_frozen.append(name)
                cases[name]=cases["frozen"]
                save_json(destination/"development.json",cases)
                continue
            control=lambda env: AscentResidual(actor,RolloutHead(model,False))
        dev=[]
        for seed in seeds:
            folder=destination/name/str(seed)
            evaluate_parent(folder,actor,factory,ref,config,teacher,env_type,arm,known_seed,
                            runs=(0,),development_seed=seed,prepare_control=control)
            rows=json.loads((folder/"baseline.json").read_text())
            dev.append({f"s{t}":[sum(r["seat"]==seat and r["bounded_ms"]>=t*1000 for r in rows)
                                for seat in range(3)] for t in (1,3,10)})
        cases[name]=dev
        save_json(destination/"development.json",cases)
    known={}
    joint_leads=[]
    for name in names[1:]:
        if name in identical_to_frozen:
            continue
        gains=[sum(new["s1"])-sum(old["s1"]) for old,new in zip(cases["frozen"],cases[name],strict=True)]
        joint_ready=min(gains)>=0 and sum(gains)>=2 and any(min(batch["s1"])>0 for batch in cases[name])
        if joint_ready:
            joint_leads.append(name)
        if not joint_ready and name not in specialist_leads:
            continue
        archive=torch.load(out/(name+".pt"),map_location=next(model.parameters()).device,weights_only=True)
        model.load_state_dict(archive["head"],strict=True)
        folder=destination/name/"known"
        evaluate_parent(folder,actor,factory,ref,config,teacher,env_type,arm,known_seed,
                        runs=range(1,13),known_lanes=(7,),
                        prepare_control=lambda env: AscentResidual(actor,RolloutHead(model,False)))
        counts=performance(json.loads((folder/"baseline.json").read_text()),7)
        known[name]=counts
        save_json(folder/"report.json",dict(checkpoint=name,counts=counts,eligible=counts["s10"]>=9))
    eligible=[name for name in joint_leads if known[name]["s10"]>=9]
    suitable_for_long=[name for name in specialist_leads if known[name]["s10"]>=9]
    chosen=max(eligible,key=lambda name:sum(sum(batch["s1"]) for batch in cases[name])) if eligible else None
    save_json(destination/"report.json",dict(physics=config["physics"],case7_sha256=digest,
        development=cases,known=known,chosen=chosen,checkpoint_updates=checkpoint_updates,
        identical_to_frozen=identical_to_frozen,development_seeds=seeds,route_one=route_one,
        suitable_for_long_training=suitable_for_long,checkpoint_hashes=checkpoint_hashes))


def confirm_known_grid(out,actor,factory,ref,config,teacher,env_type,arm,seed):
    _,digest=setup(out,actor,config)
    review=out/"review"
    seeds=(561259,561263)
    route_one={}
    hashes={}
    for development_seed in seeds:
        folder=review/f"matched_{development_seed}"
        manifest=json.loads((folder/"manifest.json").read_text())
        if manifest["physics"]!=config["physics"] or manifest["seed"]!=development_seed:
            raise ValueError("The fresh cohorts do not match the frozen simulator")
        if hashes and hashes!=manifest["checkpoints"]:
            raise ValueError("The fresh cohorts evaluated different weights")
        hashes=manifest["checkpoints"]
        rows=json.loads((folder/"rows.json").read_text())
        for name in ("frozen",*hashes):
            route_one.setdefault(name,[]).append({f"s{t}":sum(r["arm"]==name and r["route"]==1 and
                r["bounded_ms"]>=t*1000 for r in rows) for t in (1,3,10)})
    candidates={name:out/(name+".pt") for name in hashes if all(
        b["s1"]>=a["s1"] and b["s3"]>a["s3"] and b["s10"]>=a["s10"]
        for a,b in zip(route_one["frozen"],route_one[name],strict=True))}
    if not candidates:
        raise ValueError("No candidate improved the Case 7 branch in both fresh cohorts")
    for name,path in candidates.items():
        if hashlib.sha256(path.read_bytes()).hexdigest()!=hashes[name]:
            raise ValueError("The candidate weights differ from their two development evaluations")
    original=out.parent/"case7_recheck/selective_fold/known_01/position.npz"
    with np.load(original) as archived:
        known_qpos=archived["initial_qpos"][7].copy()
    folder=review/"known_grid"
    rows=evaluate_development_grid(folder,actor,factory,ref,config,teacher,env_type,arm,seed,candidates,
                                   known_qpos=known_qpos)
    if any(r["route"]!=1 or r["seat"]!=1 for r in rows):
        raise ValueError("Known Case 7 confirmation used the wrong seated family or controller")
    known={name:{f"s{t}":sum(r["arm"]==name and r["bounded_ms"]>=1000*t for r in rows)
                 for t in (1,3,10)} for name in ("frozen",*candidates)}
    ready=[name for name in candidates if known[name]["s10"]>=max(9,known["frozen"]["s10"])]
    save_json(folder/"report.json",dict(physics=config["physics"],case7_sha256=digest,
        development_seeds=seeds,route_one=route_one,known=known,known_seed=seed,
        known_resets_per_arm=12,checkpoint_hashes=hashes,suitable_for_long_training=ready))


@torch.inference_mode()
def confirm_seat_gate(out,actor,factory,ref,config,teacher,env_type,arm,seed):
    model,digest=setup(out,actor,config)
    device=next(model.parameters()).device
    campaign=out.parent
    fit=campaign/"case7_route_bank"
    sample=json.loads((fit/"rows.json").read_text())
    labels=torch.tensor([r["seat"] for r in sample[::4]],device=device)
    with np.load(fit/"board_episodes.npz") as archive:
        history=torch.as_tensor(archive["initial_history"][::4],device=device)
    x=actor.pose(history)
    families=[x[labels==i] for i in range(3)]
    centers=torch.stack([samples.mean(0) for samples in families])
    scale=torch.stack([samples.std(0,unbiased=False) for samples in families]).mean(0).clamp_min(.005)
    gate=SeatedFamilyGate(centers,scale,.15)
    gate_state=dict(centers=centers.cpu().tolist(),scale=scale.cpu().tolist(),margin=.15,enabled_seat=2)
    candidate=out/"latest.pt"
    checksum=hashlib.sha256(candidate.read_bytes()).hexdigest()
    checkpoint=torch.load(candidate,map_location=device,weights_only=True)
    if checkpoint["physics"]!=config["physics"] or checkpoint["case7_sha256"]!=digest:
        raise ValueError("The scoped correction does not match the frozen controller")
    model.load_state_dict(checkpoint["head"],strict=True)
    review=out/"review"
    gated_counts={name:[] for name in ("frozen","latest")}
    gates=[]
    for world in (561259,561263):
        folder=review/f"matched_{world}"
        checked=json.loads((folder/"manifest.json").read_text())
        if checked["physics"]!=config["physics"] or checked["checkpoints"]["latest"]!=checksum:
            raise ValueError("The candidate checksum does not match both physical development replays")
        rows=json.loads((folder/"rows.json").read_text())
        env=env_type(factory,len(rows),world,ref)
        try:
            teacher.configure(env,config)
            matched_starts(env,arm,world,replicates=len(checked["checkpoints"])+1)
            applies=gate.applies(env.history.flatten(1))
            if not torch.equal(applies,env.seat==2):
                raise ValueError(f"First-frame gate misclassified a physical replay start for seed {world}")
            included=set((env.ids[applies]//(len(checked["checkpoints"])+1)).cpu().tolist())
        finally:
            env.e.close()
        gates.append(dict(seed=world,poses=len(rows)//(len(checked["checkpoints"])+1),
                          enabled_poses=sorted(included)))
        for name in gated_counts:
            active=[r for r in rows if r["arm"]==name and r["route"]==1 and r["pose"] in included]
            gated_counts[name].append({f"s{t}":sum(r["bounded_ms"]>=t*1000 for r in active) for t in (1,3,10)})
    original=campaign/"case7_recheck/selective_fold/known_01/position.npz"
    with np.load(original) as archived:
        known_qpos=archived["initial_qpos"][7].copy()
    env=env_type(factory,12,seed,ref)
    try:
        teacher.configure(env,config)
        arm_known(env,arm,seed,known_qpos)
        h=env.history.flatten(1)
        if gate.applies(h).any():
            raise ValueError("The seat gate would intervene on the previously validated Case 7 start")
        actor.reset_episode()
        action=actor.actor(h)[0].tanh()
        control=AscentResidual(actor,RolloutHead(model.eval(),False),seat_gate=gate)
        control(h,action,0,~env.done)
        diagnostic_action=control(h,action,100,~env.done)
        if control.allowed.any() or not torch.equal(action,diagnostic_action):
            raise ValueError("A disabled gate changed the known controller output")
    finally:
        env.e.close()
    original_report=json.loads((campaign/"case7_recheck/report.json").read_text())
    known=original_report["checks"]["selective_fold"]["known_case7"]
    suitable=(original_report["physics"]==config["physics"] and original_report["case7_sha256"]==digest
              and known["s10"]>=9 and all(b["s1"]>=a["s1"] and b["s3"]>a["s3"] and b["s10"]>a["s10"]
              for a,b in zip(gated_counts["frozen"],gated_counts["latest"],strict=True)))
    destination=review/"seat_gate"
    destination.mkdir(parents=True,exist_ok=True)
    save_json(destination/"report.json",dict(physics=config["physics"],case7_sha256=digest,seat_gate=gate_state,
        development_seeds=[g["seed"] for g in gates],activation=gates,route_one=gated_counts,
        known={"latest":known},known_basis="First-frame gate verified off at the known seated reset; frozen policy retained",
        checkpoint_hashes={"latest":checksum},suitable_for_long_training=["latest"] if suitable else []))


@torch.inference_mode()
def compare_from_common_state(out,actor,factory,ref,config,teacher,env_type,arm,duplicate_lane):
    trial=out.parent/"case7_ascent_1212"
    model,digest=setup(trial,actor,config)
    path=trial/"minute_06.pt"
    archive=torch.load(path,map_location=next(model.parameters()).device,weights_only=True)
    if archive["physics"]!=config["physics"] or archive["case7_sha256"]!=digest or not archive["updates"]:
        raise ValueError("The paired ascent diagnostic requires a trained checkpoint in the frozen physics")
    model.load_state_dict(archive["head"],strict=True)
    model.eval()
    seed=561247
    fork_tick=85
    poses=18
    torch.manual_seed(seed)
    env=env_type(factory,3*poses,seed,ref)
    try:
        teacher.configure(env,config)
        initial=matched_starts(env,arm,seed,replicates=3,pose_count=poses)
        actor.reset_episode()
        grid=env.ids.reshape(poses,3)
        group=(env.ids%3+env.ids//3)%3
        trace=teacher.SupportTrace(out)
        trace.begin(env)
        control=AscentResidual(actor,RolloutHead(model,False,lanes=group==2))
        xy=[]
        forked=False
        for tick in range(1501):
            if tick==fork_tick:
                for lanes in grid:
                    source=lanes[:1]
                    duplicate_lane(env,source,lanes)
                    actor.copy_episode_lanes(source,lanes)
                forked=True
            live=(env.e.phase>0)&~env.done
            trace.sample(env,live)
            xy.append(env.e.qpos[:,:2].clone())
            if tick==1500 or bool(env.done.all()):
                break
            history=env.history.flatten(1)
            action=actor.actor(history)[0].tanh()
            if tick==fork_tick:
                commands=action.reshape(poses,3,-1)
                if not torch.allclose(commands,commands[:,:1].expand_as(commands),atol=1e-6,rtol=0):
                    raise ValueError("Actuation differed at the common state before applying the residual")
            env.step(control(history,action,tick,live),1501)
        if not forked:
            raise ValueError("No rollout reached the planned ascent comparison frame")
        trace.finish(seed)
        positions=torch.stack(xy,dim=1).cpu().numpy()
        with np.load(out/f"seed_{seed}.npz") as captured:
            samples=captured["samples"].copy()
        lane_groups=grid.cpu().numpy()
        for lanes in lane_groups:
            # Every counterfactual uses its source's original history before the fork.
            samples[lanes,:fork_tick]=samples[lanes[0],:fork_tick]
            positions[lanes,:fork_tick]=positions[lanes[0],:fork_tick]
        rows=[dict(pose=i//3,group=int(group[i]),seat=int(env.seat[i]),route=int(actor.route[i]),
                   **metrics(samples[i],positions[i])) for i in range(env.n)]
        np.savez_compressed(out/"forked_episodes.npz",samples=samples,xy=positions,
                            lane_groups=lane_groups,**{f"initial_{k}":v for k,v in initial.items()})
    finally:
        env.e.close()
    names=("nominal_a","nominal_b","residual")
    rows.sort(key=lambda r:(r["pose"],r["group"]))
    save_json(out/"rows.json",rows)
    cases=[dict(zip(names,rows[i:i+3],strict=True)) for i in range(0,len(rows),3)]
    route_one=[case for case in cases if case["residual"]["route"]==1]
    counts={name:{f"s{t}":sum(case[name]["bounded_ms"]>=1000*t for case in route_one)
                  for t in (1,3,10)} for name in names}
    clear={f"s{t}":sum(case["residual"]["bounded_ms"]>=1000*t and
                       all(case[name]["bounded_ms"]<1000*t for name in names[:2])
                       for case in route_one) for t in (1,3,10)}
    save_json(out/"report.json",dict(physics=config["physics"],checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        seed=seed,fork_ms=fork_tick*10,matched_poses=poses,route_one_poses=len(route_one),counts=counts,
        candidate_success_both_controls_failed=clear))
