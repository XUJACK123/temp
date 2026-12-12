"""Can the supported ascent controller catch a state reached from the floor?"""

import argparse
from itertools import product
import json
from pathlib import Path

import torch

from hero_fold_depth_probe_1208 import blend_fold, configure_fold
from hero_standing_feedback_1208 import SCALE, state
from train_hero_fold_1207 import FoldEnv, arm, digest, new_policy, ref_data, setup
from train_pure_rl import save_json
from verify_hero_loaded_extension_1208 import scheduled_offset


class CaptureBalance:
    def __init__(self, env, poses, gains, recipes, enabled, *, ceiling_mm=None):
        self.env = env
        e = env.e
        self.enabled = enabled
        self.scale, self.blend, self.rate, entry = e.tensor(recipes).T
        self.height = e.tensor([p["height_mm"] for p in poses])
        ceiling = self.height[-1] if ceiling_mm is None else e.tensor(ceiling_mm)
        self.ceiling = ceiling.clamp(self.height[0], self.height[-1]).expand(env.n)
        self.nominal = e.tensor([p["targets"] for p in poses])
        self.target = torch.zeros((len(poses), len(SCALE)), device=e.device)
        self.target[:, 5:7] = e.tensor([p["vector"][:2] for p in poses])
        self.target[:, 11:15] = e.tensor([p["vector"][2:] for p in poses])
        self.gain = e.tensor([g["matrix"] for g in gains])
        self.trim = e.tensor([g["trim"] for g in gains])
        self.norm = e.tensor(SCALE)
        self.entry = entry
        self.origin = state(env)
        self.origin_xy = self.origin[:, (0, 1, 7)].clone()
        self.previous_goal = self.origin.clone()
        self.initial = e._clearance().mul(1000).add(entry).clamp(self.height[0], self.ceiling)
        self.stage = self.initial.clone()

    def arm_lanes(self, starts, measurement, height_m):
        self.enabled |= starts
        self.origin[starts] = measurement[starts]
        self.origin_xy[starts] = measurement[starts][:, (0, 1, 7)]
        self.previous_goal[starts] = measurement[starts]
        self.stage[starts] = (height_m[starts] * 1000. + self.entry[starts]).clamp(self.height[0], self.ceiling[starts])

    def step(self, base, t, *, wheel_feedback_scale=None, progress_scale=1., measurement=None):
        env, e = self.env, self.env.e
        current = state(env) if measurement is None else measurement
        wheel = e._contact_values()[0]
        safe = (wheel.amin(1)>.08) & (wheel.sum(1)>.45)
        safe &= (current[:,5:7].abs().amax(1)<.22) & (current[:,8:10].abs().amax(1)<1.65)
        safe &= e._clearance().mul(1000)>self.stage-30.
        self.stage = (self.stage+.01*self.rate*safe*(t>8)*progress_scale).minimum(self.ceiling)
        hi = torch.searchsorted(self.height, self.stage.contiguous(), right=True).clamp(1,len(self.height)-1)
        lo = hi-1
        w = (self.stage-self.height[lo])/(self.height[hi]-self.height[lo])
        fraction = (t/self.blend).clamp(0.,1.)
        fade = fraction.square()*(3.-2.*fraction)
        target = self.target[lo].lerp(self.target[hi],w[:,None])
        target[:,(0,1,7)] = self.origin_xy
        goal = self.origin.lerp(target,fade[:,None])
        dq = ((goal-self.previous_goal)*100.).clamp(-5.,5.)
        self.previous_goal.copy_(goal)
        goal[:,8:10] = dq[:,5:7]
        goal[:,15:19] = dq[:,11:15]
        k = self.gain[lo].lerp(self.gain[hi],w[:,None,None])
        error = (current-goal)/self.norm
        adjustment = torch.bmm(k,error[:,:,None]).squeeze(2)
        if wheel_feedback_scale is not None:
            adjustment[:,(2,5)] *= wheel_feedback_scale[:,None]
        feed = self.trim[lo].lerp(self.trim[hi],w[:,None])
        target_action = self.nominal[lo].lerp(self.nominal[hi],w[:,None])
        action = (target_action+self.scale[:,None]*(feed-adjustment)).clamp(-1.,1.)
        return base.lerp(action,(self.enabled*fade)[:,None])


@torch.inference_mode()
def collect(factory, ref, actor, checkpoint, plan, seed, switch_times):
    source = FoldEnv(factory,84,seed,ref)
    try:
        source.parameter[:] = checkpoint["control_parameters"]
        source.apply_control()
        source.e.ramp_s = checkpoint["startup_ramp_ms"]*.001
        arm(source,seed)
        configure_fold(source,plan["fold_recipe"])
        selected = source.ids.new_tensor([d["case"] for d in plan["desc"]])
        start, offsets = plan["bank"]["decision_tick"], plan["offsets"][:,0]
        captures, descriptors = [], []
        for tick in range(max(switch_times)+1):
            if tick in switch_times:
                obs = source.observation()[1]
                valid = ~source.done[selected] & (obs[selected,2]>.020) & (obs[selected,:2].amin(1)>.05)
                valid &= obs[selected,4]<.5
                keep = torch.nonzero(valid).flatten()
                if len(keep):
                    world = selected[keep]
                    captures.append(source.capture(world))
                    xs = state(source)[world]
                    for lane, h, pose in zip(keep.tolist(),obs[world,2].tolist(),xs.tolist(),strict=True):
                        descriptors.append(dict(case=plan["desc"][lane]["case"],lane=lane,tick=tick,
                                                height_mm=h*1000,pitch_rad=pose[6],pitch_rate=pose[9]))
            base = actor.actor(source.history.flatten(1))[0].tanh()
            action = blend_fold(source,base,plan["fold_recipe"]["start"],plan["fold_recipe"]["end"])
            action[selected] = (action[selected]+scheduled_offset(offsets,tick,start)).clamp(-1.,1.)
            source.step(action,180)
        if not captures:
            raise RuntimeError("No initial states from the floor met the two-wheel approach criterion")
        snapshot = {k:torch.cat([b[k] for b in captures]) for k in captures[0]}
        return snapshot, descriptors
    finally:
        source.e.close()


@torch.inference_mode()
def evaluate(factory,ref,actor,checkpoint,plan,bank,desc,poses,gains,recipes,ticks,
             record=False,perturbations=((0.,0.),)):
    trials=list(product(recipes,perturbations))
    env=FoldEnv(factory,len(desc)*len(trials),490003,ref)
    try:
        e=env.e
        env.parameter[:] = checkpoint["control_parameters"]
        env.apply_control()
        e.ramp_s = checkpoint["startup_ramp_ms"]*.001
        pick=env.ids//len(trials)
        env.restore(env.ids,bank,pick)
        d=e.tensor([noise for _,noise in trials]).repeat(len(desc),1)
        e.qvel[:,4]+=d[:,0]
        e.qvel[:,2]+=d[:,1]
        lane=env.ids.new_tensor([r["lane"] for r in desc])[pick]
        clock=env.ids.new_tensor([r["tick"] for r in desc])[pick]
        env.elapsed.copy_(clock)
        env.past_belly.copy_(e._contact_values()[1])
        start=plan["bank"]["decision_tick"][lane]
        offsets=plan["offsets"][lane,0]
        expanded=e.tensor([r for r,_ in trials]).repeat(len(desc),1)
        controller=CaptureBalance(env,poses,gains,expanded,(env.ids%len(trials))>=len(perturbations))
        history,actions,live=[],[],[]
        for t in range(ticks):
            observed=env.history.flatten(1)
            original=actor.actor(observed)[0].tanh()
            original=(original+scheduled_offset(offsets,clock+t,start)).clamp(-1.,1.)
            action=controller.step(original,t)
            if record:
                history.append(observed.half())
                actions.append(action.half())
                live.append(~env.done)
            env.step(action,1800)
            if bool(env.done.all()):
                break
        durations=((env.longest-1).clamp_min(0)*10).tolist()
        rows=[]
        for i,(low,high,stand) in enumerate(durations):
            j,k=divmod(i,len(trials))
            recipe,noise=trials[k]
            rows.append(dict(desc[j],recipe=recipe,feedback_enabled=k>=len(perturbations),
                             pitch_rate_delta=noise[0],vertical_velocity_delta=noise[1],
                             low_ms=low,high_ms=high,stand_ms=stand,
                             peak_mm=float(env.peak[i])*1000,reason=int(env.reason[i])))
        lessons=[]
        if record:
            histories=torch.stack(history,dim=1)
            commands=torch.stack(actions,dim=1)
            alive=torch.stack(live,dim=1)
            for i,row in enumerate(rows):
                if row["feedback_enabled"] and row["high_ms"]>=1000:
                    lessons.append(dict(history=histories[i,alive[i]].cpu(),
                                        action=commands[i,alive[i]].cpu(),metrics=row))
        return rows,lessons
    finally:
        env.e.close()


def rank_captures(rows):
    groups={}
    for row in rows:
        if row["feedback_enabled"]:
            key=(row["case"],row["tick"],tuple(row["recipe"]))
            groups.setdefault(key,[]).append(row)
    summary=[]
    for trials in groups.values():
        nominal=next(r for r in trials if r["pitch_rate_delta"]==0. and r["vertical_velocity_delta"]==0.)
        summary.append(dict(nominal,perturbation_count=len(trials),
                            supported_count=sum(r["high_ms"]>=1000 for r in trials),
                            min_high_ms=min(r["high_ms"] for r in trials),
                            min_stand_ms=min(r["stand_ms"] for r in trials)))
    return sorted(summary,key=lambda r:(r["supported_count"],r["min_high_ms"],r["min_stand_ms"],
                                        r["stand_ms"],r["high_ms"]),reverse=True)


@torch.inference_mode()
def continuous(factory,ref,actor,checkpoint,plan,poses,gains,row,seed,ticks,record=False):
    """Replay the selected support transition as one unbroken seated episode."""
    env=FoldEnv(factory,84,seed,ref)
    e=env.e
    try:
        env.parameter[:] = checkpoint["control_parameters"]
        env.apply_control()
        e.ramp_s = checkpoint["startup_ramp_ms"]*.001
        arm(env,seed)
        configure_fold(env,plan["fold_recipe"])
        selected=env.ids.new_tensor([d["case"] for d in plan["desc"]])
        start,offsets=plan["bank"]["decision_tick"],plan["offsets"][:,0]
        case=row["case"]
        controller=None
        reached_start=None
        enabled=env.ids==case
        limit=row["tick"]
        high_trajectory=[]
        demo_history,demo_targets=[],[]
        reward_inputs=[]
        snapshots=[]
        for tick in range(ticks):
            original=actor.actor(env.history.flatten(1))[0].tanh()
            original=blend_fold(env,original,plan["fold_recipe"]["start"],plan["fold_recipe"]["end"])
            original[selected]=(original[selected]+scheduled_offset(offsets,tick,start)).clamp(-1.,1.)
            if tick==limit:
                metrics=env.observation()[1][case]
                reached_start=dict(height_mm=float(metrics[2])*1000,
                                   right_load=float(metrics[0]),left_load=float(metrics[1]),
                                   active=bool(~env.done[case]))
                if row["feedback_enabled"]:
                    controller=CaptureBalance(env,poses,gains,[row["recipe"]]*env.n,enabled)
            action=original if controller is None else controller.step(original,tick-limit)
            if record:
                demo_history.append(env.history[case].flatten().clone())
                demo_targets.append(action[case].clone())
            env.step(action,ticks+1)
            if record:
                observation=env.observation()[1][case,:5]
                pose=env.angles(e.qpos[:,3:7])[case,:2]
                belly=(e.contacts.data.net_forces_w[case,e.belly_contact,2]/e.weight)
                reward_inputs.append(torch.cat((observation,pose,e.qvel[case,3:5],e.qvel[case,2:3],
                                                belly.reshape(-1),env.duration[case,2:3].float(),
                                                env.elapsed[case:case+1].float())))
                if tick>=78 and tick%15==0 and not bool(env.done[case]):
                    if bool((observation[2]>.020)&(observation[:2].amin()>.05)&(observation[4]<.5)):
                        ids=env.ids[case:case+1]
                        snapshots.append(dict(env.capture(ids),decision_tick=env.elapsed[ids].clone()))
            if tick >= limit and tick % 5 == 0:
                height=e._clearance()[case]
                angles=env.angles(e.qpos[:,3:7])[case]
                high_trajectory.append([tick*10,float(height)*1000,float(angles[1]),float(e.qvel[case,4])])
            if bool(env.done[case]):
                break
        low,high,stand=((env.longest[case]-1).clamp_min(0)*10).tolist()
        result=dict(case=case, switch_tick=limit, feedback_enabled=row["feedback_enabled"],
                    recipe=row["recipe"], from_floor=True, low_ms=low,high_ms=high,stand_ms=stand,
                    deep_fold=bool(env.deep_folded[case]), peak_mm=float(env.peak[case])*1000,
                    reason=int(env.reason[case]), switch_state=reached_start,trace=high_trajectory)
        if record:
            bank={k:torch.cat([b[k].cpu() for b in snapshots]) for k in snapshots[0]} if snapshots else {}
            return result, dict(history=torch.stack(demo_history).cpu(),action=torch.stack(demo_targets).cpu(),
                                case=case,seed=seed,switch_tick=limit,reward_inputs=torch.stack(reward_inputs).cpu(),
                                bank=bank)
        return result, None
    finally:
        e.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("inputs","reference","checkpoint","plan","fit","out"):
        p.add_argument(f"--{field}",type=Path,required=True)
    p.add_argument("--poses",type=Path,action="append",required=True)
    p.add_argument("--seed",type=int,default=479313)
    p.add_argument("--continuous-from",type=Path,help="Recheck a candidate without restoring a snapshot.")
    p.add_argument("--ticks",type=int,default=600)
    p.add_argument("--save-demo",action="store_true",
                   help="Save actions only for continuous rollouts reaching one second at 80 mm.")
    p.add_argument("--save-branch-demo",action="store_true",
                   help="Save feedback labels from successful continuations of real seated rollouts.")
    p.add_argument("--robust-screen",action="store_true",
                   help="Compare small velocity errors at and around the known capture frame.")
    p.add_argument("--case",type=int,help="Zero-based seated case for the robustness screen.")
    p.add_argument("--capture-tick",type=int,action="append",
                   help="Select the captured step. Repeat for multiple steps.")
    p.add_argument("--clearance-offset-mm",type=float,action="append",
                   help="Initial support target relative to current clearance.")
    p.add_argument("--candidate-only",action="store_true",
                   help="Skip the already evaluated no-feedback control.")
    p.add_argument("--record-reward",action="store_true",
                   help="Save per-step reward inputs for successful and failed comparison rollouts.")
    p.add_argument("--repeat",type=int,default=2)
    a=p.parse_args()
    if a.repeat<1:
        p.error("At least one candidate replay is required")
    if a.robust_screen and a.case is None:
        p.error("Specify the seated case whose capture robustness should be tested")
    a.out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(a.seed)
    actor=new_policy()
    ck=torch.load(a.checkpoint,map_location="cuda",weights_only=True)
    actor.load_state_dict(ck["model"])
    actor.eval()
    plan=torch.load(a.plan,map_location="cuda",weights_only=True)
    fit=json.loads(a.fit.read_text(encoding="utf-8"))
    poses={r["height_mm"]:r for pth in a.poses for r in json.loads(pth.read_text(encoding="utf-8"))}
    aligned=[poses[x["height_mm"]] for x in fit]
    factory=setup(a.inputs,a.out)
    ref=ref_data(a.reference,"held")
    if a.continuous_from is not None:
        screened=json.loads(a.continuous_from.read_text(encoding="utf-8"))
        if all("pitch_rate_delta" in r for r in screened):
            selected=rank_captures(screened)[0]
        else:
            selected=max((r for r in screened if r["feedback_enabled"]),
                         key=lambda r:(r["stand_ms"],r["high_ms"],r["low_ms"]))
        cases=[selected]*a.repeat
        if not a.candidate_only:
            cases.insert(0,dict(selected,feedback_enabled=False))
        cpu_state,cuda_state=torch.get_rng_state(),torch.cuda.get_rng_state()
        results=[]
        for index,row in enumerate(cases):
            torch.set_rng_state(cpu_state)
            torch.cuda.set_rng_state(cuda_state)
            record=a.record_reward or (a.save_demo and row["feedback_enabled"])
            result,demo=continuous(factory,ref,actor,ck,plan,aligned,fit,row,a.seed,a.ticks,record)
            results.append(result)
            if demo is not None and a.record_reward:
                torch.save(dict(physics=digest(a.inputs/"wheel_plant.json"),state=demo["reward_inputs"],
                                metrics={k:v for k,v in result.items() if k!="trace"}),
                           a.out/f"reward_trace_{index}.pt")
            if demo is not None and row["feedback_enabled"] and result["high_ms"]>=1000:
                torch.save(dict(demo,physics=digest(a.inputs/"wheel_plant.json"),
                                metrics={k:v for k,v in result.items() if k!="trace"}),
                           a.out/f"demonstration_{index}.pt")
            save_json(a.out/"continuous.json",results)
            print({k:v for k,v in result.items() if k!="trace"},flush=True)
        return
    default_times=(84,86,88) if a.robust_screen else (80,83,86,89)
    switch_times=tuple(sorted(set(a.capture_tick or default_times)))
    bank,desc=collect(factory,ref,actor,ck,plan,a.seed,switch_times)
    if a.robust_screen:
        keep=[i for i,row in enumerate(desc) if row["case"]==a.case]
        if not keep:
            raise RuntimeError("The reference full-seated case did not reach the balance window")
        bank={k:v[keep] for k,v in bank.items()}
        desc=[desc[i] for i in keep]
    bank["decision_tick"]=torch.tensor([r["tick"] for r in desc],device="cuda")
    save_json(a.out/"seated_transitions.json",desc)
    torch.save(dict(bank={k:v.cpu() for k,v in bank.items()},descriptor=desc,
                    physics=digest(a.inputs/"wheel_plant.json"),seed=a.seed),
               a.out/"capture_bank.pt")
    if a.robust_screen:
        offsets=a.clearance_offset_mm or (-30.,-18.)
        recipes=[(0.,5.,0.,0.),*product((1.,1.35),(1.5,4.),(65.,110.),offsets)]
        noise=((0.,0.),(-.28,0.),(.28,0.),(0.,-.20),(0.,.20),(-.28,.20),(.28,-.20))
    else:
        recipes=[(0.,5.,0.,0.),*product((.65,1.35),(4.,8.),(0.,65.,110.),(-18.,0.))]
        noise=((0.,0.),)
    rows,lessons=evaluate(factory,ref,actor,ck,plan,bank,desc,aligned,fit,recipes,300,a.save_branch_demo,noise)
    save_json(a.out/"capture.json",rows)
    if a.robust_screen:
        save_json(a.out/"robust_rank.json",rank_captures(rows))
    if lessons:
        torch.save(dict(physics=digest(a.inputs/"wheel_plant.json"),branches=lessons),
                   a.out/"standing_branches.pt")
    print(sorted(rows,key=lambda r:(r["stand_ms"],r["high_ms"],r["low_ms"]),reverse=True)[:6],flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
