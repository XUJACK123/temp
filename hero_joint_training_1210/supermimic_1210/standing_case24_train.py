"""Train only the Case 24 entry and sustained-balance corrections."""
import hashlib
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from standing_baseline import evaluate_parent
from standing_case24_residual import HighRateCorrection
from standing_case24_screen import ApproachControl, case24_offsets, make_gate, outcomes, run_batch, save_json
from standing_feedback import FoldCorrection
from standing_ppo import StandingReward, arm_training, update
from standing_selection import attach, performance


class Head(FoldCorrection):
    def __init__(self, mean, scale, channels):
        super().__init__(mean,scale)
        if channels!=6:
            self.actor[-1]=nn.Linear(self.actor[-1].in_features,channels)
            nn.init.zeros_(self.actor[-1].weight)
            nn.init.zeros_(self.actor[-1].bias)


class RolloutHead:
    def __init__(self,model,exploring,lanes=None):
        self.model,self.exploring=model,exploring
        self.lanes=lanes
        self.samples=[]

    def correction(self,history,tick,amplitude,live):
        if self.lanes is not None:
            amplitude=amplitude*self.lanes
        mean=self.model.location(history)
        if not self.exploring:
            return amplitude[:,None]*mean.tanh()
        distribution=Normal(mean,.35)
        latent=distribution.sample()
        self.samples.append((tick,history.clone(),latent,distribution.log_prob(latent).sum(1),
                             live&(amplitude>0)))
        return amplitude[:,None]*latent.tanh()


class Case24Control:
    def __init__(self, env, actor, hip_slope, pre, post, approach_gate=None):
        self.actor=actor
        self.pre,self.post=pre,post
        geom=ApproachControl(env,0,0)
        self.nominal=HighRateCorrection(env,actor,env.ids.new_full((env.n,),3),geom,hip_slope)
        self.quiet=torch.zeros_like(env.elapsed)
        self.held=torch.zeros_like(env.done)
        self.post_amplitude=torch.zeros_like(env.elapsed,dtype=torch.float)
        self.approach_gate=approach_gate

    def __call__(self, history, action, tick, live):
        deterministic=self.nominal.delta(history,action,tick)
        plant=self.actor.second.plant
        if plant is not None:
            y=plant.y
            still = (y[:,21]>=.145)&(y[:,21]<=.183)&(y[:,27]>.5)&(y[:,22:24].amin(1)>=.12)
            still &= (y[:,22:24].sum(1)>=.55)&(y[:,5:7].abs().amax(1)<=.13962634)
            still &= (history[:,-32:-30].abs().amax(1)<=.125)
            self.quiet=torch.where(still,self.quiet+1,0)
            self.held|=(self.quiet>=3)&(self.nominal.started>=0)
        on_branch=(self.actor.route==0)&live
        self.post_amplitude=(self.post_amplitude+.02*self.held).clamp(max=.10)
        if self.approach_gate is not None:
            pre_weight=.08*self.approach_gate(history,tick)*~self.held*on_branch
        else:
            pre_weight=.10*self.nominal.height.weight*~self.held*on_branch
        post_weight=self.post_amplitude*on_branch
        early=self.pre.correction(history,tick,pre_weight,live)
        late=self.post.correction(history,tick,post_weight,live)
        hip,wheel=early.unbind(1)
        zeros=torch.zeros_like(hip)
        entry=torch.stack((hip,zeros,wheel,-hip,zeros,wheel),dim=1)
        correction=(deterministic+entry+late).clamp(-.10,.10)
        return torch.where(on_branch[:,None],(action+correction).clamp(-1,1),action)


def setup_candidate(out,actor,config):
    campaign=out.parent.parent
    result=json.loads((out.parent/"rate_correction.json").read_text())
    reward=json.loads((out.parent/"position_reward_audit.json").read_text())
    if result["physics"]!=config["physics"] or result["chosen"]!="wheel_and_hip_when_needed" or not reward["ranking_pass"]:
        raise ValueError("The Case 24 physical comparison and reward audit must pass before PPO")
    selection=json.loads((campaign/"combined_gate.json").read_text())
    case7=campaign/"selective_fold/minute_15.pt"
    if hashlib.sha256(case7.read_bytes()).hexdigest()!=selection["selected"]["7"]["sha256"]:
        raise ValueError("Frozen Case 7 correction does not match the selection record")
    actor.requires_grad_(False)
    attach(actor,case7,config["physics"])
    actor.second.fold_correction.requires_grad_(False)
    observer=actor.second.observer
    device=next(actor.parameters()).device
    models=(Head(observer.x_mean,observer.x_std,2).to(device),
            Head(observer.x_mean,observer.x_std,6).to(device))
    return result["hip_slope"],models


def train(out,actor,factory,ref,config,teacher,env_type,arm,seed,calibration,*,initial=None,long_training=False,
          early_training=False):
    slope,models=setup_candidate(out,actor,config)
    duration=15
    source_sha=None
    early_trial=early_training and not long_training
    if early_training:
        lead=json.loads((out.parent/"early_gate_validation.json").read_text())["totals"]
        if lead["hits_in_100_to_300_ms"]<.8*lead["entered"] or lead["failed_triggered"]:
            raise ValueError("The onboard detector lacks a repeatable lead before strict entry")
        models[1].requires_grad_(False)
    if long_training:
        if initial is None:
            raise ValueError("Case 24 long training needs a validated checkpoint")
        confirmation=(initial.parent/"review/report.json" if early_training else
                      out.parent/"minute05_both_confirmation/route0_report.json")
        paired=json.loads(confirmation.read_text())
        source_sha=hashlib.sha256(initial.read_bytes()).hexdigest()
        if (paired["physics"]!=config["physics"] or paired["checkpoint_sha256"]!=source_sha
                or not paired["suitable_for_long_training"]):
            raise ValueError("The Case 24 corrections did not repeat their improvement on fresh starts")
        archive=load_checkpoint(initial,models,slope,config["physics"])
        if archive.get("early_gate",False)!=early_training:
            raise ValueError("The saved correction uses a different activation window")
        duration=180
    elif early_trial:
        duration=12
    elif initial is not None:
        paired=json.loads((out.parent/"minute05_paired/report.json").read_text())
        source_sha=hashlib.sha256(initial.read_bytes()).hexdigest()
        if paired["physics"]!=config["physics"] or paired["checkpoint_sha256"]!=source_sha or not paired["improved"]:
            raise ValueError("Resume requires a verified improvement for this checkpoint")
        if paired["eligible_for_merge"]:
            raise ValueError("The checkpoint already qualifies for the combined review")
        load_checkpoint(initial,models,slope,config["physics"])
        duration=10
    if out.exists():
        raise FileExistsError(f"A Case 24 run already exists in {out}")
    out.mkdir()
    training_seed=617411 if early_training else 617311 if long_training else 617211
    torch.manual_seed(training_seed)
    device=next(actor.parameters()).device
    explorers=[RolloutHead(model,not early_training or i==0) for i,model in enumerate(models)]
    critics=[nn.Sequential(nn.Linear(160,64),nn.Tanh(),nn.Linear(64,1)).to(device) for _ in models]
    optimizers=[torch.optim.Adam([*model.parameters(),*critic.parameters()],lr=.0002)
                for model,critic in zip(models,critics,strict=True)]
    _,offsets=case24_offsets(calibration,seed,device)
    started=time.monotonic()
    next_minute=5
    updates=[0,0]
    progress=[]
    if early_trial:
        save_json(out/"manifest.json",dict(physics=config["physics"],mode="onboard_approach_gate",
            training_seed=training_seed,horizon_ms=6000,budget_updates=5,wall_minutes=duration,
            trainable=["Case 24 correction before strict entry"],hold_correction="zero"))
    if long_training:
        save_json(out/"manifest.json",dict(physics=config["physics"],initial_sha256=source_sha,
            validation=str(confirmation),duration_minutes=duration,save_every_minutes=5,training_seed=training_seed,
            pid=os.getpid(),started_at_utc=datetime.now(timezone.utc).isoformat(),horizon_ms=15000,
            trainable=["Case 24 correction before strict entry"] if early_training else
            ["Case 24 entry correction","Case 24 holding correction"],status="training"))

    def save_checkpoint(name,elapsed):
        final=out/(name+".pt")
        tmp=final.with_suffix(".partial")
        state=dict(parent="candidate_23.pt",physics=config["physics"],hip_slope=slope,
                   updates=updates.copy(),seconds=elapsed,initial_sha256=source_sha,pre=models[0].state_dict(),
                   post=models[1].state_dict(),early_gate=early_training)
        if long_training:
            state.update(critics=[critic.state_dict() for critic in critics],
                         optimizers=[opt.state_dict() for opt in optimizers],
                         last_completed_iteration=len(progress))
        torch.save(state,tmp)
        tmp.replace(final)

    def checkpoint():
        nonlocal next_minute
        elapsed=time.monotonic()-started
        if early_trial:
            return elapsed>=duration*60
        while next_minute<=duration and elapsed>=60*next_minute:
            save_checkpoint(f"minute_{next_minute:02d}",elapsed)
            next_minute+=5
        if long_training and next_minute>duration:
            save_json(out/"training_report.json",dict(physics=config["physics"],updates=updates.copy(),
                seconds=elapsed,final_checkpoint=f"minute_{duration:02d}.pt",status="budget_complete"))
        return next_minute>duration

    for iteration in range(1,10000):
        if checkpoint():
            break
        world=seed+2000+iteration if early_training else seed+1000+iteration if long_training and iteration%5 else seed
        env=env_type(factory,36,world,ref)
        try:
            with torch.no_grad():
                teacher.configure(env,config)
                arm_training(env,24,world,offsets,arm)
                actor.reset_episode()
                for head in explorers:
                    head.samples.clear()
                gate=make_gate(out.parent,device) if early_training else None
                controller=Case24Control(env,actor,slope,*explorers,approach_gate=gate)
                score=StandingReward(env,teacher)
                rewards=[]
                for tick in range(600 if early_trial or (early_training and iteration%5) else 1500):
                    if checkpoint():
                        return
                    history=env.history.flatten(1)
                    live=(env.e.phase>0)&~env.done
                    action=actor.actor(history)[0].tanh()
                    action=controller(history,action,tick,live)
                    env.step(action,1501)
                    rewards.append(score(live))
                    if long_training and iteration==1 and tick==250:
                        save_json(out/"first_rollout.json",dict(seed=world,pid=os.getpid(),
                            elapsed_seconds=time.monotonic()-started,simulated_ms=(tick+1)*10,
                            case24_lanes=int((actor.route==0).sum()),
                            active_lanes=int(live.sum()),physics=config["physics"]))
                    if bool(env.done.all()):
                        break
                route=actor.route==0
                returns=torch.stack(rewards)
            if not route.any():
                raise ValueError("No Case 24 lanes routed to their native branch")
            frames=[]
            for i,(explorer,critic,optimizer) in enumerate(zip(explorers,critics,optimizers,strict=True)):
                n=0 if early_training and i==1 else update(explorer,critic,optimizer,returns,route,None)
                updates[i]+=int(n>0)
                frames.append(n)
            progress.append(dict(iteration=iteration,seed=world,seconds=time.monotonic()-started,updates=updates.copy(),
                                 active_frames=frames,controlled_lanes=int(route.sum()),
                                 return_mean=float(returns[:,route].sum(0).mean())))
            save_json(out/"progress.json",progress)
            if early_trial and frames[0]>0:
                save_checkpoint("latest",progress[-1]["seconds"])
                if updates[0]==2:
                    save_checkpoint("update_02",progress[-1]["seconds"])
                if updates[0]>=5:
                    return
        finally:
            env.e.close()


def review(out,actor,factory,ref,config,teacher,env_type,arm,seed,*,minutes=(5,10,15),report_folder="ppo_reviews"):
    slope,models=setup_candidate(out,actor,config)
    reviews=out.parent/report_folder
    reviews.mkdir(exist_ok=True)
    result=dict(physics=config["physics"],checks={},chosen=None)
    best=None
    for minute in minutes:
        name=f"minute_{minute:02d}"
        archive=load_checkpoint(out/(name+".pt"),models,slope,config["physics"])
        def prepare(env):
            return Case24Control(env,actor,slope,*(RolloutHead(model,False) for model in models))
        dest=reviews/name
        evaluate_parent(dest,actor,factory,ref,config,teacher,env_type,arm,seed,runs=range(1,13),
                        known_lanes=(24,),prepare_control=prepare)
        rows=json.loads((dest/"baseline.json").read_text())
        counts=performance(rows,24)
        guards=sum(r["guard"]!=0 for r in rows)
        travel=max((r["max_excursion_m"] for r in rows),default=0.)
        counts.update(guards=guards,max_excursion_m=travel,updates=archive["updates"])
        result["checks"][name]=counts
        rank=(counts["s10"],counts["s3"],counts["s1"],-guards,-travel)
        if counts["entered"]==12 and counts["s1"]>=8 and counts["s3"]>=2 and (best is None or rank>best):
            best=rank
            result["chosen"]=name
        save_json(reviews/"report.json",result)


def load_checkpoint(path,models,slope,physics):
    device=next(models[0].parameters()).device
    archive=torch.load(path,map_location=device,weights_only=True)
    if archive["physics"]!=physics or archive["parent"]!="candidate_23.pt" or archive["hip_slope"]!=slope:
        raise ValueError("Invalid physical controller checkpoint")
    for key,model in zip(("pre","post"),models,strict=True):
        model.load_state_dict(archive[key],strict=True)
        model.eval()
    return archive


def compare_saved(out,actor,factory,ref,config,teacher,env_type,arm,seed):
    """Compare the saved specialist and the identical controller with zero learned correction."""
    slope,models=setup_candidate(out,actor,config)
    folder=out.parent/"minute05_paired"
    folder.mkdir(exist_ok=True)
    checkpoint=out/"minute_05.pt"
    digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    identity=dict(physics=config["physics"],checkpoint_sha256=digest,seed=seed)
    manifest=folder/"manifest.json"
    if manifest.exists() and json.loads(manifest.read_text())!=identity:
        raise ValueError("Cannot reuse evaluation rows with different weights or physics")
    save_json(manifest,identity)
    report=dict(**identity,pairs=[],counts={})
    baseline_states=[{k:v.clone() for k,v in model.state_dict().items()} for model in models]
    archive=load_checkpoint(checkpoint,models,slope,config["physics"])
    trained_states=[archive[name] for name in ("pre","post")]
    names=("nominal","minute_05")
    def prepare(env):
        return Case24Control(env,actor,slope,*(RolloutHead(model,False) for model in models))
    for run in range(1,13):
        # Alternate evaluation order across the pairs.
        for name in (names if run%2 else names[::-1]):
            states=baseline_states if name=="nominal" else trained_states
            for model,state in zip(models,states,strict=True):
                model.load_state_dict(state,strict=True)
            evaluate_parent(folder/name,actor,factory,ref,config,teacher,env_type,arm,seed,
                            runs=(run,),known_lanes=(24,),prepare_control=prepare)
        name=f"known_{run:02d}"
        pair=[]
        initial=[]
        for label in names:
            episode=folder/label/name
            pair.append(json.loads((episode/"rows.json").read_text())[0])
            with np.load(episode/"position.npz") as pose:
                initial.append(pose["initial_qpos"][24])
        if not np.array_equal(*initial) or pair[0]["route"]!=pair[1]["route"]:
            raise ValueError(f"Pair {run} has different initial pose or native route")
        report["pairs"].append(dict(zip(names,pair,strict=True)))
        for label in names:
            rows=[r[label] for r in report["pairs"]]
            report["counts"][label]=dict(entered=sum(r["first_ms"] is not None for r in rows),
                guards=sum(r["guard"]!=0 for r in rows),
                **{f"s{t}":sum(r["bounded_ms"]>=t*1000 for r in rows) for t in (1,3,10)})
        save_json(folder/"progress.json",report)
    a,b=(report["counts"][name] for name in names)
    report["improved"]=(b["entered"]>=a["entered"] and b["guards"]<=a["guards"] and
                        any(b[k]>a[k] for k in ("s1","s3","s10")) and all(b[k]>=a[k] for k in ("s1","s3","s10")))
    report["eligible_for_merge"]=b["entered"]==12 and b["s1"]>=8 and b["s3"]>=2
    report["saved_updates"]=archive["updates"]
    save_json(folder/"report.json",report)


def compare_components(out,actor,factory,ref,config,teacher,env_type,arm,seed,data,*,confirm=False,early=False):
    """Isolate the two saved corrections on matched perturbed seated starts."""
    checkpoint=out/("latest.pt" if early else "minute_05.pt")
    digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if not early:
        paired=json.loads((out.parent/"minute05_paired/report.json").read_text())
        if paired["physics"]!=config["physics"] or paired["checkpoint_sha256"]!=digest or len(paired["pairs"])!=12:
            raise ValueError("Complete the paired Case 24 review with the same checkpoint first")
    slope,models=setup_candidate(out,actor,config)
    archive=load_checkpoint(checkpoint,models,slope,config["physics"])
    names=("nominal","entry_only","hold_only","both")
    folder=out.parent/"minute05_components"
    if early:
        if not archive["early_gate"] or not archive["updates"][0] or archive["updates"][1]:
            raise ValueError("The early review requires weights learned with the onboard approach detector")
        if not confirm:
            raise ValueError("The early review requires replicated treatment and control arms")
        names=("nominal_a","nominal_b","both_a","both_b")
        folder=out/"review"/str(seed)
    elif confirm:
        screen=json.loads((folder/"report.json").read_text())
        if screen["checkpoint_sha256"]!=digest or screen["selected_for_confirmation"]!="both":
            raise ValueError("This confirmation requires both corrections to win the component comparison")
        names=("nominal_a","nominal_b","both_a","both_b")
        folder=out.parent/"minute05_both_confirmation"
        seed=515087
    component=None

    class ComponentControl(Case24Control):
        def __init__(self, env, actor, group, _):
            nonlocal component
            pre=RolloutHead(models[0],False,group>=2 if confirm else (group&1)!=0)
            post=RolloutHead(models[1],False,(group>=2 if confirm else (group&2)!=0)&(not early))
            gate=make_gate(out.parent,env.ids.device) if early else None
            super().__init__(env,actor,slope,pre,post,approach_gate=gate)
            self.env=env
            self.entry_onset=torch.full_like(env.elapsed,-1)
            self.hold_onset=torch.full_like(env.elapsed,-1)
            component=self

        @property
        def started(self):
            return self.nominal.started

        def delta(self,history,action,tick):
            live=(self.env.e.phase>0)&~self.env.done
            corrected=self(history,action,tick,live)
            on_route=(self.actor.route==0)&live
            window=(self.approach_gate.age>1)&(self.approach_gate.age<31) if early else self.nominal.height.weight>0
            entry=on_route&self.pre.lanes&window&~self.held
            hold=on_route&self.post.lanes&(self.post_amplitude>0)
            self.entry_onset=torch.where(entry&(self.entry_onset<0),tick*10,self.entry_onset)
            self.hold_onset=torch.where(hold&(self.hold_onset<0),tick*10,self.hold_onset)
            return corrected-action

    record=folder/"report.json"
    if early and record.is_file():
        previous=json.loads(record.read_text())
        if previous["checkpoint_sha256"]!=digest or previous["seed"]!=seed or previous["physics"]!=config["physics"]:
            raise ValueError("The cached early response is from a different configuration")
        return audit_confirmation(folder,early=True)
    rows=run_batch(folder,out.parent,actor,factory,ref,config,teacher,env_type,arm,seed,
                   data,"checkpoint_components",count=48,control_grid=ComponentControl,grid_arms=4,
                   native_routing=True)
    groups={name:[r for r in rows if r["group"]==i] for i,name in enumerate(names)}
    if any(len(rs)!=12 for rs in groups.values()):
        raise ValueError("The Case 24 component comparison is missing starts")
    counts={name:outcomes(rs) for name,rs in groups.items()}
    onset={phase:values.cpu().tolist() for phase,values in
           (("entry",component.entry_onset),("hold",component.hold_onset))}
    for row in rows:
        for phase,values in onset.items():
            ms=values[row["lane"]]
            row[f"{phase}_learned_onset_ms"]=ms if ms>=0 else None
    save_json(folder/"rows.json",rows)
    report=dict(physics=config["physics"],seed=seed,checkpoint_sha256=digest,counts=counts,
        route0_starts=sum(r["native_route"]==0 for r in groups[names[0]]),
        learned_enabled={name:{phase:sum(r[f"{phase}_learned_onset_ms"] is not None for r in rs)
                               for phase in onset} for name,rs in groups.items()},
        continuous_ms={name:[r["bounded_ms"] for r in rs] for name,rs in groups.items()})
    if confirm:
        control,candidate=[{key:sum(counts[name][key] for name in arms) for key in counts[names[0]]}
                           for arms in (names[:2],names[2:])]
        paired={name:{r["pair"]:r for r in arm_rows} for name,arm_rows in groups.items()}
        gains={}
        losses={}
        for t in (1,3,10):
            a,b=[{pose for pose in range(12) if all(paired[name][pose]["bounded_ms"]>=t*1000 for name in arms)}
                 for arms in (names[:2],names[2:])]
            gains[f"s{t}"]=sorted(b-a)
            losses[f"s{t}"]=sorted(a-b)
        report.update(control=control,candidate=candidate,replicated_gains=gains,replicated_losses=losses,
            suitable_for_long_training=(candidate["entered"]>=control["entered"] and
                candidate["guards"]<=control["guards"] and candidate["s1"]>=control["s1"] and
                candidate["s3"]>=control["s3"]+2 and len(gains["s3"])>len(losses["s3"])))
    else:
        base=counts["nominal"]

        def improves(result):
            return (result["entered"]>=base["entered"] and result["guards"]<=base["guards"] and
                    all(result[k]>=base[k] for k in ("s1","s3","s10")) and
                    any(result[k]>=base[k]+2 for k in ("s1","s3","s10")))

        candidates=[name for name in names[1:] if improves(counts[name])]
        report["selected_for_confirmation"]=max(candidates,key=lambda name:tuple(
            counts[name][k] for k in ("s10","s3","s1"))) if candidates else None
    save_json(folder/"report.json",report)
    if early:
        return audit_confirmation(folder,early=True)


def audit_confirmation(folder,*,early=False):
    report=json.loads((folder/"report.json").read_text())
    rows=json.loads((folder/"rows.json").read_text())
    if len(rows)!=48 or not all("hold_learned_onset_ms" in r for r in rows):
        raise ValueError("Missing physical confirmation trajectories or recorded activations")
    arms=("nominal_a","nominal_b","both_a","both_b")
    pairs={}
    for r in rows:
        matched=pairs.setdefault(r["pair"],{})
        matched[arms[r["group"]]]=r
    if len(pairs)!=12 or any(len(p)!=4 or len({r["native_route"] for r in p.values()})!=1
                              for p in pairs.values()):
        raise ValueError("The same 12 initial poses must be present for every controller")
    applicable={pose:p for pose,p in pairs.items() if p["nominal_a"]["native_route"]==0}
    control,candidate=[outcomes([p[name] for p in applicable.values() for name in names])
                       for names in (arms[:2],arms[2:])]

    def applied_standing(row,seconds):
        entry=row["first_ms"]
        if early:
            started=row["entry_learned_onset_ms"]
            return row["bounded_ms"]>=seconds*1000 and started is not None and entry is not None and started<entry
        activation=[row[f"{phase}_learned_onset_ms"] for phase in ("entry","hold")]
        return (row["bounded_ms"]>=seconds*1000 and entry is not None and
                all(t is not None and t<entry+seconds*1000 for t in activation))

    wins={}
    losses={}
    for t in (1,3,10):
        wins[f"s{t}"]=[pose for pose,p in applicable.items() if
            all(applied_standing(p[name],t) for name in arms[2:]) and
            all(p[name]["bounded_ms"]<t*1000 for name in arms[:2])]
        losses[f"s{t}"]=[pose for pose,p in applicable.items() if
            all(p[name]["bounded_ms"]>=t*1000 for name in arms[:2]) and
            all(p[name]["bounded_ms"]<t*1000 for name in arms[2:])]
    result=dict(physics=report["physics"],checkpoint_sha256=report["checkpoint_sha256"],seed=report["seed"],
        route0_poses=len(applicable),control=control,candidate=candidate,replicated_wins=wins,replicated_losses=losses,
        suitable_for_long_training=(len(applicable)>=8 and candidate["entered"]>=control["entered"] and
            candidate["guards"]<=control["guards"] and candidate["s1"]>=control["s1"] and
            candidate["s3"]>=control["s3"]+2 and len(wins["s3"])>len(losses["s3"])))
    save_json(folder/"route0_report.json",result)
    return result


def review_early(out,actor,factory,ref,config,teacher,env_type,arm,data):
    destination=out/"review"
    destination.mkdir(parents=True,exist_ok=True)
    if not (out/"latest.pt").is_file():
        save_json(destination/"report.json",dict(physics=config["physics"],cohorts=[],suitable_for_long_training=False))
        return
    cohorts=[]
    for seed in (515093,515099):
        findings=compare_components(out,actor,factory,ref,config,teacher,env_type,arm,seed,data,
                                    confirm=True,early=True)
        cohorts.append(findings)
        save_json(destination/"progress.json",cohorts)
    digest=cohorts[0]["checkpoint_sha256"]
    save_json(destination/"report.json",dict(physics=config["physics"],checkpoint_sha256=digest,cohorts=cohorts,
        suitable_for_long_training=all(r["suitable_for_long_training"] for r in cohorts)))


def review_combined(out,actor,factory,ref,config,teacher,env_type,arm,seed):
    """Review the selected corrections together with onboard routing from each start."""
    campaign=out.parent.parent
    frozen=json.loads((campaign/"case7_recheck/report.json").read_text())
    if not frozen["case7_passed"] or frozen["physics"]!=config["physics"]:
        raise ValueError("Case 7 independent evaluation and the Case 24 candidate must share the physics")
    checkpoint=None
    paired=out.parent/"minute05_paired/report.json"
    if paired.exists():
        r=json.loads(paired.read_text())
        eligible=out/"minute_05.pt"
        if r["eligible_for_merge"] and r["physics"]==config["physics"] and hashlib.sha256(
                eligible.read_bytes()).hexdigest()==r["checkpoint_sha256"]:
            checkpoint=eligible
    for name,source,required in (("ppo_resume_reviews",out.with_name("ppo_1212_resume"),{"minute_05","minute_10"}),
                                  ("ppo_reviews",out,{"minute_05","minute_10","minute_15"})):
        path=out.parent/name/"report.json"
        if not path.exists():
            continue
        r=json.loads(path.read_text())
        if r["chosen"] and set(r["checks"])==required and r["physics"]==config["physics"]:
            checkpoint=source/(r["chosen"]+".pt")
            break
    if checkpoint is None:
        raise ValueError("Complete the Case 24 review and select an eligible checkpoint first")
    slope,models=setup_candidate(out,actor,config)
    load_checkpoint(checkpoint,models,slope,config["physics"])
    digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    folder=campaign/"combined_1212"/digest[:16]
    def prepare(env):
        return Case24Control(env,actor,slope,*(RolloutHead(model,False) for model in models))
    dev_seed=561239
    evaluate_parent(folder,actor,factory,ref,config,teacher,env_type,arm,seed,
                    development_seed=dev_seed,prepare_control=prepare)
    rows=json.loads((folder/"baseline.json").read_text())
    a,b=performance(rows,7),performance(rows,24)
    dev=[sum(r["reset"]==0 and r["seat"]==seat and r["bounded_ms"]>=1000 for r in rows) for seat in range(3)]
    parent=frozen["checks"]["parent"]["known_case7"]["s10"]
    allowed=(a["s1"]>=8 and a["s10"]>=parent and b["entered"]==12 and b["s1"]>=8 and b["s3"]>=2 and min(dev)>0)
    from_bank=frozen["checks"]["selective_fold"]["known_case7"]["s10"]
    save_json(folder/"report.json",dict(physics=config["physics"],case24_sha256=digest,
        case7_sha256=frozen["case7_sha256"],case24_checkpoint=str(checkpoint.relative_to(campaign)),
        development_seed=dev_seed,known_case7=a,known_case24=b,development=dev,joint_allowed=allowed,
        case7_parent_long_count=parent,case7_frozen_long_count=from_bank,
        case7_long_count_change=a["s10"]-from_bank))
