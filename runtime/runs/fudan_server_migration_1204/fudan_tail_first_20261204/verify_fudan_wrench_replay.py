"""Replay the complete seated approach and transfer actions as a single episode."""
import argparse
import json
from pathlib import Path

import torch

import coordination_target_control as pd
from fudan_recover import HORIZON, SIDE_ORDER
from probe_fudan_contact_path_capture import ContactPathTargets
from search_fudan_seated_transfer import spawn
from train_fudan_tail_first_v11 import CONFIG, TailEnv, action, counters, load_policy, save_json, setup, status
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


def add_third_piece(plans, frontier, trials):
    probes=json.loads((trials/"paired_review.json").read_text())
    result=[]
    for i,options in enumerate(probes):
        sources=json.loads((frontier/f"seated_origins_{i}.json").read_text())
        if [s["seat"] for s in sources] != [1,2,3]:
            raise RuntimeError("A complete physical state bank needs three original templates")
        added=[]
        for j,src in enumerate(sources):
            arm=max(options[1:],key=lambda a:(a["cases"][j]["lift_ms"]>=50,
                    a["cases"][j]["stop_reason"]==0,a["cases"][j]["peak_support_percent"],a["cases"][j]["transfer_ms"]))
            base=plans[src["plan"]][j]
            added.append(dict(base,original_row=src["row"],third_tick=src["enabled_ticks"],third_recipe=arm["recipe"]))
        result.append(added)
    return result


@torch.no_grad()
def replay(factory,actor,state,paths,plans,seed,expected=None,record=False,capture=False,brake=0.,
           student=None,student_fraction=None,record_recovery=False,zero_output=None,snapshot_sink=None,
           profile="ordered",capture_loaded=False,target_margin=None,observer=None):
    count=len(state["history"])
    env=TailEnv(factory,count,seed,CONFIG[profile],False)
    e=env.e
    c=e.coordination_target_controller
    env.restore(env.ids,{k:v.to(env.device) for k,v in state.items()},env.ids)
    if zero_output is not None:
        c.mask[zero_output]=False
    if len(plans)!=3:
        raise RuntimeError("Missing a template-specific prefix or transfer motion")
    targets=ContactPathTargets(env,paths,e.tensor([p["contact_recipe"] for p in plans])[env.seat])
    continuation=e.tensor([p["transfer_recipe"] for p in plans])[env.seat]
    switch=e.tensor([p["switch"] for p in plans])[env.seat].long()
    extras=[p.get("extra_stages", [(p["third_tick"],p["third_recipe"])] if "third_tick" in p else []) for p in plans]
    if len({len(r) for r in extras}) != 1:
        raise ValueError("All seated templates need the same number of continuation segments")
    segments=[(e.tensor(ticks)[env.seat].long(), e.tensor(recipes)[env.seat],
               torch.zeros_like(env.done), c.action.clone(), torch.zeros_like(c.action[:,list(pd.WHEELS)]))
              for ticks,recipes in (tuple(zip(*rows,strict=True)) for rows in zip(*extras,strict=True))]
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
    stop_ms=torch.full_like(env.elapsed,-1)
    stop_hip=torch.zeros((env.n,2),device=env.device,dtype=env.peak.dtype)
    stop_hip_velocity=torch.zeros_like(stop_hip)
    replay_states=[]
    anchors={}
    continued_duration=torch.zeros_like(env.elapsed)
    continued_best=torch.zeros_like(continued_duration)
    lift_duration=torch.zeros_like(env.elapsed)
    lift_best=torch.zeros_like(continued_duration)
    lift_height=torch.zeros_like(env.peak)
    load_above_65=torch.zeros_like(env.elapsed)
    best_above_65=torch.zeros_like(env.elapsed)
    reward_total=torch.zeros_like(env.peak)
    lower,upper=c.minimum,c.maximum
    extra_frames=torch.zeros_like(c.action,dtype=torch.long)
    assess=segments[-1][0] if segments else switch
    for step in range(int(e.pre_enable_wait.max())+int(assess.max())+140):
        if snapshot_sink is not None:
            relative=env.elapsed-switch
            nearby=(relative==-12)|(relative==-6)|(relative==-2)
            if student_fraction is not None:
                nearby&=(student_fraction==0.).all(1)
            if zero_output is not None:
                nearby&=~zero_output
            slots=(nearby&(e.phase>0)&~env.done&(env.sequence.times[:,0]>=0)).nonzero().flatten()
            if slots.numel():
                row=env.capture(slots)
                row.update({"counter."+k:v[slots] for k,v in counters(env).items() if v.ndim and len(v)==env.n})
                row.update({"seq."+k:v[slots] for k,v in env.sequence.data().items()})
                row["sample.seat"]=env.seat[slots]
                snapshot_sink.append({k:v.cpu() for k,v in row.items()})
        new=(~late)&(e.phase>0)&~env.done&(env.elapsed>=switch)
        late|=new
        if target_margin is not None:
            margin=target_margin*late[:,None]/c.scale
            c.minimum,c.maximum=lower-margin,upper+margin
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
        if brake:
            hips=list(pd.HIPS)
            q=e.qpos[:,[7,10]]
            forecast=q+.12*e.qvel[:,[6,9]]
            safe=forecast.clamp(env.hip_range[0]+.035,env.hip_range[1]-.035)
            enabled=late&(env.elapsed-switch>=15)
            corrected[:,hips]+=brake*(safe-forecast)*enabled[:,None]/c.scale[hips]
        for segment_no, (segment_start, recipe, active, saved_action, saved_sign) in enumerate(segments):
            advance=(~active)&(e.phase>0)&~env.done&(env.elapsed>=segment_start)
            active.logical_or_(advance)
            saved_action.copy_(torch.where(advance[:,None],c.action,saved_action))
            saved_sign.copy_(torch.where(advance[:,None],rotation,saved_sign))
            if expected is not None and segment_no == len(segments)-1:
                gap.copy_(torch.where(advance,(e.qpos[:,2]-compare[:,2]).abs()*1000.,gap))
                jdiff=(e.qpos[:,7:]-compare[:,7:])[:,legs].abs().amax(1)
                error.copy_(torch.where(advance,jdiff,error))
            phase=evaluate_interpolation(recipe,env.elapsed-segment_start,env.ids)
            final=saved_action.clone()
            final[:,legs]+=phase[:,:4]/c.scale[legs]
            final[:,wheels]+=saved_sign*phase[:,4:]/c.scale[wheels]
            corrected=torch.where(active[:,None],final,corrected)
        command=torch.where(late[:,None],corrected,reference).clamp(c.minimum,c.maximum)[:,SIDE_ORDER]
        teaching_target=command
        if student is not None:
            fraction=torch.where(late,student_fraction[:,1],student_fraction[:,0])
            if segments:
                fraction=torch.where(segments[0][2],student_fraction[:,2],fraction)
            command=command.lerp(action(student,env),fraction[:,None])
        if zero_output is not None:
            command=command.masked_fill(zero_output[:,None],0.)
        if target_margin is not None:
            applied=command[:,SIDE_ORDER]
            extra_frames.add_(((applied<lower-1.e-5)|(applied>upper+1.e-5))&~env.done[:,None])
        if record:
            hips=e.qpos[:,[7,10]]
            margin=torch.minimum(hips-env.hip_range[0],env.hip_range[1]-hips).amin(1)
            accepted=(e.phase>0)&~env.done&(margin>.014)
            replay_states.append((env.history.cpu(),teaching_target.cpu(),accepted.cpu(),(10*env.elapsed).cpu()))
        reward,ended,_=env.step(command,HORIZON)
        reward_total.add_(reward)
        first_stop=ended&(stop_ms<0)
        stop_ms.copy_(torch.where(first_stop,10*env.elapsed,stop_ms))
        stop_hip.copy_(torch.where(first_stop[:,None],e.qpos[:,[7,10]],stop_hip))
        stop_hip_velocity.copy_(torch.where(first_stop[:,None],e.qvel[:,[6,9]],stop_hip_velocity))
        wheels_load,belly_touch,forbidden=e._contact_values()
        n=env.belly_force()
        good=late&~env.done&~forbidden&(wheels_load.amin(1)>=.12)&(env.wheel_ground_gap().amax(1)<=.003)
        loaded=torch.minimum(wheels_load.sum(1),1.-n).clamp(0.,1.)
        avg.lerp_(torch.where(good,loaded,0.),.25)
        share_best.copy_(share_best.maximum(avg))
        yes=good&(loaded>=.5)
        continued_duration.copy_(torch.where(yes,continued_duration+1,0))
        continued_best.copy_(continued_best.maximum(continued_duration))
        carried=good&~belly_touch&(wheels_load.sum(1)>=.55)
        height=e._clearance()
        lift_height.copy_(lift_height.maximum(torch.where(carried,1000.*height,0.)))
        lift_duration.copy_(torch.where(carried&(height>=.003),lift_duration+1,0))
        lift_best.copy_(lift_best.maximum(lift_duration))
        load_above_65.copy_(torch.where(good&(loaded>=.65),load_above_65+1,0))
        best_above_65.copy_(best_above_65.maximum(load_above_65))
        if observer is not None:
            observer(env)
        if capture and step%4==3:
            hips=e.qpos[:,[7,10]]
            margin=torch.minimum(hips-env.hip_range[0],env.hip_range[1]-hips).amin(1)
            ready=good&(avg>=.447)&(margin>=.01)&(env.sequence.times[:,0]>=0)
            quality=avg+.04*(env.sequence.times[:,1]>=0)-.003*e.qvel[:,3:6].norm(dim=1)
            if capture_loaded:
                ready&=(avg>=.52)&(continued_duration>=5)&(env.sequence.times[:,1]>=0)
                quality=avg+.004*continued_duration.clamp_max(15)-.005*e.qvel[:,3:6].norm(dim=1)
            for seat in range(3):
                scores=torch.where(ready&(env.seat==seat),quality,-100.)
                index=scores.argmax()
                value=float(scores[index])
                if value>-1 and (seat not in anchors or value>anchors[seat]["quality"]):
                    current=env.capture(index.reshape(1))
                    anchors[seat]=dict(quality=value,share=float(avg[index]),row=int(index),
                        enabled_ticks=int(env.elapsed[index]),transfer=bool(env.sequence.times[index,1]>=0),
                        state={k:v.cpu() for k,v in current.items()})
    times=env.sequence.times.cpu().tolist()
    rows=[]
    demos=[]
    if record:
        history,commands,active,times_recorded=(torch.stack(k,dim=1) for k in zip(*replay_states,strict=True))
    for i,t in enumerate(times):
        stopped=int(stop_ms[i])
        successful=t[0]>=0 and t[1]>=0 and (stopped<0 or stopped-t[1]>=50)
        rows.append(dict(seat=int(env.seat[i])+1,tail=t[0]>=0,transfer=t[1]>=0,lift=t[2]>=0,
                         peak_support_percent=100.*float(share_best[i]),stop_reason=int(env.reason[i]),
                         max_carried_mm=float(lift_height[i]),carried_lift_ms=10*int(lift_best[i]),
                         support_above_65_ms=10*int(best_above_65[i]),
                         reward=float(reward_total[i]),
                         target_extra_frames=extra_frames[i].tolist(),
                         transfer_ms=10*int(continued_best[i]),switch_vertical_error_mm=float(gap[i]),stop_ms=stopped,
                         stop_hip_rad=stop_hip[i].tolist(),stop_hip_rate=stop_hip_velocity[i].tolist(),
                         switch_joint_error_rad=float(error[i])))
        if record and successful:
            recovery_end=max(t[1]+350,t[2]+150) if record_recovery else t[1]+80
            finish=min(recovery_end,stopped-40) if stopped>=0 else recovery_end
            elapsed=times_recorded[i]
            live=active[i]&(elapsed<=finish)&((elapsed>=t[1]-1000)|(elapsed<1200)|(elapsed%40==0))
            demos.append(dict(seat=int(env.seat[i]),history=history[i,live],action=commands[i,live],
                              time_ms=elapsed[live],transfer_at_ms=t[1],score=rows[-1]))
    env.e.close()
    return rows,demos,anchors


def main():
    args=argparse.ArgumentParser(description=__doc__)
    for k in ("inputs","checkpoint","paths","frontier","continuation","out"):
        args.add_argument("--"+k,required=True,type=Path)
    args.add_argument("--export-frontier",action="store_true")
    args.add_argument("--skip-matched",action="store_true")
    args.add_argument("--brake",type=float,default=0.)
    args.add_argument("--collect-only",action="store_true")
    args.add_argument("--third-frontier",type=Path)
    args.add_argument("--third-trials",type=Path)
    opt=args.parse_args()
    opt.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    plans=active_plans(opt.frontier,opt.paths,opt.continuation)
    if opt.third_frontier is not None:
        plans=add_third_piece(plans,opt.third_frontier,opt.third_trials)
    paths=json.loads((opt.paths/"contact_path.json").read_text())
    save_json(opt.out/"candidate_recipes.json",plans)
    with torch.cuda.stream(torch.cuda.Stream()):
        factory=setup(opt.inputs,opt.out)
        actor=load_policy(opt.checkpoint)
        if opt.collect_only:
            examples=[]
            for seed in (657151,657153):
                status(opt.out,"collecting_seated_transfer_examples",seed=seed)
                state=spawn(factory,seed,18)
                for plan in plans:
                    _,fresh,_=replay(factory,actor,state,paths,plan,seed,record=True,brake=opt.brake)
                    examples.extend(fresh)
            if examples:
                torch.save(examples,opt.out/"seated_transfer_demos.pt")
            status(opt.out,"seated_transfer_examples_checked",trajectories=len(examples),
                   covered_templates=sorted({r["seat"]+1 for r in examples}))
            return
        matched=[]
        independent=[]
        demonstrations=[]
        recorded_seeds=(657101,657103) if opt.third_frontier else (657017,657019)
        matched_seeds=() if opt.skip_matched else recorded_seeds
        for i,seed in enumerate(matched_seeds):
            status(opt.out,"matching_seated_changeover",seed=seed)
            state=spawn(factory,seed,36)
            selected=[r["original_row"] for r in plans[i]]
            initial={k:v[selected] for k,v in state.items()}
            reference_bank=opt.third_frontier or opt.frontier
            exact=torch.load(reference_bank/f"complete_seated_bank_{i}.pt",map_location="cpu",weights_only=True)
            actual,demos,_=replay(factory,actor,initial,paths,plans[i],seed,expected=exact["sim.qpos"],record=True,
                                  brake=opt.brake)
            matched.append(dict(seed=seed,rows=actual))
            demonstrations.extend(demos)
        save_json(opt.out/"matched.json",matched)
        if demonstrations:
            torch.save(demonstrations,opt.out/"seated_transfer_demos.pt")
        evaluation_seeds=(657271,657277) if opt.third_frontier else (657101,657103)
        for index,seed in enumerate(evaluation_seeds):
            status(opt.out,"independent_complete_seated",seed=seed)
            state=spawn(factory,seed,36)
            rows=[]
            bank={}
            for plan_index,plan in enumerate(plans):
                actual,_,anchors=replay(factory,actor,state,paths,plan,seed,capture=opt.export_frontier,brake=opt.brake)
                rows.append(actual)
                for seat,entry in anchors.items():
                    if seat not in bank or entry["quality"]>bank[seat]["quality"]:
                        bank[seat]=dict(entry,plan=plan_index)
            independent.append(dict(seed=seed,rows=rows))
            save_json(opt.out/"independent.json",independent)
            if len(bank)==3:
                merged={k:torch.cat([bank[j]["state"][k] for j in range(3)]) for k in bank[0]["state"]}
                torch.save(merged,opt.out/f"complete_seated_bank_{index}.pt")
                save_json(opt.out/f"seated_origins_{index}.json",[dict(seat=j+1,seed=seed,
                          **{k:v for k,v in item.items() if k!="state"}) for j,item in sorted(bank.items())])
    status(opt.out,"seated_transfer_replay_checked")


if __name__=="__main__":
    main()
