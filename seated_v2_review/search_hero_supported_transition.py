"""Find and replay low-speed grounded ascent in the actual Warp plant."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from hero_capture_balance_1208 import CaptureBalance
from hero_standing_feedback_1208 import SCALE, state as balance_state
from probe_hero_grounded_handoff import configure, ground_summary, load_balance
from screen_hero_grounded_checkpoints import SupportTrace
from search_hero_grounded_beam import frame_metrics
from train_hero_fold_1207 import FoldEnv, arm, digest, ref_data, setup
from train_hero_grounded_cycle import load_grounded_policy
from train_pure_rl import save_json


WORLDS = 36


def ready_for_ascent(carrying, height, tilt, rate, vertical_speed):
    return (carrying & (height>=.047) & (height<=.105) & (tilt.abs().amax(1)<.28)
            & (rate.abs().amax(1)<1.60) & (vertical_speed.abs()<.33))


@torch.no_grad()
def policy_action_projection(actor, *, heads=("load_correction", "recatch_approach", "standing_hold", "early_transfer")):
    """Limit a simulated teacher to commands the correction heads can express."""
    if not hasattr(actor, "load_correction"):
        raise ValueError("Bounded recovery search requires board-observation corrections")
    bounds = []
    for sign in (-1., 1.):
        extreme = deepcopy(actor)
        for name in heads:
            layer = getattr(extreme, name, None)
            if layer is not None:
                layer[-1].weight.zero_()
                layer[-1].bias.fill_(sign * 8.)
        bounds.append(extreme)

    def project(observed, action, _live, _tick):
        negative, positive = (model.actor(observed)[0].tanh() for model in bounds)
        return action.clamp(torch.minimum(negative, positive), torch.maximum(negative, positive))

    return project


class AscentFeedback:
    def __init__(self, env, poses, gains, origin):
        e = env.e
        self.origin = origin
        self.heights = e.tensor([p["height_mm"] for p in poses])*.001
        self.nominal = e.tensor([p["targets"] for p in poses])
        self.states = e.tensor([p["vector"] for p in poses])
        self.gain = e.tensor([g["matrix"] for g in gains])
        self.trim = e.tensor([g["trim"] for g in gains])
        self.norm = e.tensor(SCALE)

    def __call__(self, env, height, pitch_target, strength, *, ids=None):
        hi = torch.searchsorted(self.heights,height.contiguous(),right=True).clamp(1,len(self.heights)-1)
        lo = hi-1
        fraction = ((height-self.heights[lo])/(self.heights[hi]-self.heights[lo])).clamp(0.,1.)
        actual = balance_state(env)
        if ids is not None:
            actual = actual[ids]
        goal = torch.zeros_like(actual)
        goal[:,(0,1,7)] = self.origin
        desired = self.states[lo].lerp(self.states[hi],fraction[:,None])
        goal[:,5:7], goal[:,11:15] = desired[:,:2],desired[:,2:]
        goal[:,6] += pitch_target
        feedback = torch.bmm(self.gain[lo].lerp(self.gain[hi],fraction[:,None,None]),
                             ((actual-goal)/self.norm)[:,:,None]).squeeze(2)
        trim = self.trim[lo].lerp(self.trim[hi],fraction[:,None])
        return (self.nominal[lo].lerp(self.nominal[hi],fraction[:,None])
                + strength[:,None]*(trim-feedback)).clamp(-1.,1.)


def apply_recipe(env, feedback, normal, previous, recipe, *, selected=None):
    strength, blend, lookahead, brake, pitch = recipe[:, :5].unbind(1)
    height = env.e._clearance()
    rate = env.e.qvel[:, 4]
    if selected is not None:
        height = height[selected]
        rate = rate[selected]
    corrected = feedback(env,height+lookahead,pitch,strength,ids=selected)
    proposed = normal.lerp(corrected,blend[:,None])+recipe[:,5:]
    proposed[:,(2,5)] += (brake*torch.tanh(rate/2.))[:,None]
    slew = env.e.tensor([.19,.21,.36,.19,.21,.36])
    return (previous+(proposed-previous).clamp(-slew,slew)).clamp(-1.,1.)


@torch.inference_mode()
def acquire(factory, ref, cfg, actor, seed, fork, horizon, out, cases_per_seat, seats=(1, 2, 3)):
    torch.manual_seed(seed)
    env = FoldEnv(factory,WORLDS,seed,ref)
    try:
        configure(env,cfg)
        arm(env,seed)
        monitor = SupportTrace(out)
        monitor.begin(env)
        monitor.sample(env,(env.e.phase>0)&~env.done)
        lost = torch.zeros_like(env.done)
        snapshots = None
        for tick in range(horizon):
            live = (env.e.phase>0)&~env.done
            action = actor.actor(env.history.flatten(1))[0].tanh()
            if tick == fork:
                h, loads, gap, _, angles, rates, _, _, _, _ = frame_metrics(env)
                eligible = live & ~lost & (gap.amax(1)<.008) & (angles.abs().amax(1)<.7)
                ready = (loads.amin(1)/.14).clamp_max(1.)-.1*rates[:,1].abs()+h.clamp(0.,.045)*5.
                snapshots = env.capture(env.ids)
                anchor = balance_state(env)[:,(0,1,7)].clone()
                previous = action.clone()
            env.step(action,horizon+1)
            lost |= frame_metrics(env)[-2] & live
            monitor.sample(env,live)
            if tick > fork and tick % 30 == 0 and bool(env.done.all()):
                break
        proof = monitor.finish(seed)
        rows = proof["cases"]
        ready = ready.tolist()
        chosen = []
        for seat in seats:
            group = [i for i,row in enumerate(rows) if eligible[i] and row["seat"]==seat]
            def rank(i):
                row = rows[i]
                first = row["first_low_ms"]
                near = first is not None and first < (fork+27)*10
                return (near,row["low_ms"],ready[i])
            chosen.extend(sorted(group,key=rank,reverse=True)[:cases_per_seat])
        if not chosen:
            raise RuntimeError(f"Seed {seed} has no eligible grounded fork")
        pick = env.ids.new_tensor(chosen)
        snapshot = {k:v[pick] for k,v in snapshots.items()}
        return snapshot,chosen,anchor[pick],previous[pick],[rows[i] for i in chosen]
    finally:
        env.e.close()


def segment_candidates(env, count, generator, block):
    variant = env.ids % count
    family = variant % 6
    strength = env.e.tensor([.45,.68,1.,1.22,.83,1.05])[family]
    blend = env.e.tensor([0.,.32,.55,.85,1.,.66])[family]
    response = env.e.tensor([.01,.02,.04,.058,.083,.055])[family]
    brake = env.e.tensor([0.,-.12,.12,-.18,.18,0.])[family]
    pulse = torch.randn((env.n,6),device=env.device,generator=generator).clamp(-2.,2.)
    pulse *= env.e.tensor([.13,.15,.22,.13,.15,.22])*(1. if block<7 else .65)
    pulse[variant<6] = 0.
    pitch_target = ((variant//6)%2==1)*.07
    pitch_target = torch.where(variant<6,0.,pitch_target-.035)
    return strength,blend,response,brake,pulse,pitch_target


@torch.inference_mode()
def beam(factory, ref, cfg, actor, seed, snapshot, cases, anchors, previous, poses,
         fork, blocks, stride, beams, choices, out, capture_ready=False, project_action=None):
    count = len(cases)
    env = FoldEnv(factory,count*beams*choices,seed,ref)
    try:
        configure(env,cfg)
        root = env.ids//(beams*choices)
        parent = env.ids//choices
        env.seat.copy_(env.ids.new_tensor([case%3 for case in cases])[root])
        n = count*beams
        first = env.ids[:n]//beams
        snapshots = {key:value[first] for key,value in snapshot.items()}
        feedback = AscentFeedback(env,*poses,anchors[root])
        previous = previous[first]
        tape = previous.new_empty((n,0,6))
        recipes = previous.new_empty((n,0,11))
        lost = torch.zeros(n,device=env.device,dtype=torch.bool)
        stopped = lost.clone()
        accumulator = previous.new_zeros((5,n))
        rng = torch.Generator(device=env.device).manual_seed(seed+177)
        history = []
        for block in range(blocks):
            tick = fork+block*stride
            env.restore(env.ids,snapshots,parent)
            env.elapsed.fill_(tick)
            env.done.copy_(stopped[parent])
            env.reason.zero_()
            off = lost[parent].clone()
            score, run, longest, peak, standing = accumulator[:,parent].clone()
            strength,blend,lookahead,brake,pulse,pitch_target = segment_candidates(env,choices,rng,block)
            recipe = torch.column_stack((strength,blend,lookahead,brake,pitch_target,pulse))
            old = previous[parent]
            commands = []
            for j in range(stride):
                live = (env.e.phase>0)&~env.done
                observed = env.history.flatten(1)
                baseline = actor.actor(observed)[0].tanh()
                action = apply_recipe(env,feedback,baseline,old,recipe)
                if project_action is not None:
                    action = project_action(observed, action, live, tick+j)
                commands.append(action)
                old = action
                env.step(action,fork+blocks*stride+45)
                h, loads, gap, line, tilt, rates, dz, belly, air, carrying = frame_metrics(env)
                off |= air & live
                eligible = live & ~off & ~env.done
                carrying &= eligible
                high = carrying & (h>=.080)
                ready = ready_for_ascent(carrying,h,tilt,rates,dz) if capture_ready else high
                run = torch.where(ready,run+1.,0.)
                longest = torch.maximum(run,longest)
                peak = torch.maximum(peak,torch.where(carrying,h,0.))
                standing += high & (env.duration[:,2]>0)
                minimum = torch.minimum(loads.amin(1)/.16,loads.sum(1)/.60).clamp(0.,1.)
                low_rate = torch.exp(-.4*rates.square().sum(1))
                pose = torch.exp(-tilt.square().sum(1)/.12)
                smooth = torch.exp(-((dz-.12)/.55).square())
                height_score = (h/.105).clamp(0.,1.1)
                contact = minimum*torch.exp(-gap.clamp_min(0.).amax(1)/.009)*(1-belly).clamp(0.,1.)
                aligned = torch.exp(-line.abs().mean(1)/.10)
                support_score = contact*(.25+.55*height_score+.18*aligned)
                swing_cost = .12*(rates[:,1].abs()/4.).clamp_max(1.5)+.15*((-dz-.08)/.5).clamp(0.,1.)
                step = support_score + carrying*(.18*low_rate*pose+.16*height_score*smooth) - swing_cost
                if capture_ready:
                    # Seek a state the slow-ascent feedback can hold before rewarding more height.
                    entry_height = ((h-.012)/.042).clamp(0.,1.)*((.120-h)/.045).clamp(0.,1.)
                    quiet = torch.exp(-((dz-.02)/.30).square())
                    step = contact*(.28+.52*entry_height+.95*entry_height*quiet*low_rate*pose)
                    step = step+.40*ready-swing_cost
                score = .973*score + step*eligible
            strict = score+.25*run+.24*longest+.28*standing+8.*peak
            if capture_ready:
                strict = strict+.55*run+.48*longest
            invalid = off | env.done
            strict -= invalid*1000.
            boards = (
                strict,
                strict+2.5*low_rate*pose*contact,
                strict+2.5*height_score*contact,
                strict+2.2*aligned*contact,
                strict+.34*run+.27*standing,
                strict+3.*contact*smooth,
            )
            available = torch.ones((count,beams*choices),device=env.device,dtype=torch.bool)
            top = []
            for index in range(beams):
                values = boards[index%len(boards)].reshape(count,beams*choices)
                k = values.masked_fill(~available,-1.e9).argmax(1,keepdim=True)
                available.scatter_(1,k,False)
                top.append(k+env.ids[:count,None]*(beams*choices))
            selected = torch.cat(top,1).flatten()
            tape = torch.cat((tape[parent[selected]],torch.stack(commands,1)[selected]),1)
            recipes = torch.cat((recipes[parent[selected]],recipe[selected,None].expand(-1,stride,-1)),1)
            previous = old[selected]
            snapshots = env.capture(selected)
            lost, stopped = off[selected],env.done[selected]
            accumulator = torch.stack((score,run,longest,peak,standing))[:,selected]
            hold_key = "ready_ms" if capture_ready else "high_ms"
            history.append(dict(until_ms=(tick+stride)*10,
                                surviving=(~invalid[selected]).reshape(count,beams).sum(1).tolist(),
                                peak_mm=(1000*accumulator[3].reshape(count,beams).amax(1)).tolist(),
                                **{hold_key: ((accumulator[2].reshape(count,beams).amax(1)-1)*10)
                                              .clamp_min(0).tolist()}))
            save_json(out/"beam.json",dict(phase="searching",seed=seed,cases=cases,history=history))
            if block%4==0 or block+1==blocks:
                print(seed,history[-1],flush=True)
            if bool(invalid[selected].all()):
                break
        merit = .1*accumulator[0]+accumulator[2]+.5*accumulator[4]+30*accumulator[3]
        merit -= 1000*(lost|stopped)
        winners = merit.reshape(count,beams).argsort(1,descending=True)
        order = winners+env.ids[:count,None]*beams
        save_json(out/"beam.json",dict(phase="finished",seed=seed,cases=cases,history=history))
        return tape[order[:,:2]].cpu(), recipes[order[:,:2]].cpu()
    finally:
        env.e.close()


@torch.inference_mode()
def replay(factory, ref, cfg, actor, seed, cases, tape, fork, horizon, out, *,
           recipe=None, poses=None, stand_early=False, stand_ramp_ms=0, stand_load_guard=False,
           capture_ready=False, record_transition_bank=False, project_action=None):
    torch.manual_seed(seed)
    env = FoldEnv(factory,WORLDS,seed,ref)
    try:
        configure(env,cfg)
        arm(env,seed)
        select = env.ids.new_tensor(cases)
        monitor = SupportTrace(out)
        monitor.begin(env)
        monitor.sample(env,(env.e.phase>0)&~env.done)
        planned = tape.to(env.device)
        rules = None if recipe is None else recipe.to(env.device)
        continuable = torch.zeros(len(cases),device=env.device,dtype=torch.bool)
        continued_ticks = torch.zeros_like(continuable,dtype=torch.long)
        handoff_tick = torch.full_like(continued_ticks,-1)
        max_standing_mix = torch.zeros(len(cases),device=env.device)
        observations, decisions, usable = [],[],[]
        transition_states=[]
        off = torch.zeros_like(env.done)
        if capture_ready:
            enabled = torch.zeros_like(env.done)
            capture = CaptureBalance(env,*poses,[(1.20,11.,65.,-12.)]*env.n,enabled)
        for tick in range(horizon):
            live = (env.e.phase>0)&~env.done
            observed = env.history.flatten(1)
            action = actor.actor(observed)[0].tanh()
            if rules is not None and tick == fork:
                origin = balance_state(env)[select][:,(0,1,7)]
                replay_feedback = AscentFeedback(env,*poses,origin)
                previous = action[select]
                if stand_early:
                    continuing = AscentFeedback(env,*poses,origin.clone())
                    previous_clearance = env.e._clearance()[select]
                    standing_height = previous_clearance.clone()
            if rules is None and fork<=tick<fork+planned.shape[1]:
                action[select] = planned[:,tick-fork]
            if stand_early and not capture_ready and tick>=fork:
                height,loads,_,_,pose,rate,_,_,_,carrying = frame_metrics(env)
                clearance = height[select]
                speed = (clearance-previous_clearance)*100.
                previous_clearance = clearance
                # Begin to settle on the way up. The captured open-loop paths
                # overshot the high stance before the searched tape ended.
                ahead = clearance+.070*speed.clamp(0.,1.2)
                enter = (~continuable & carrying[select] & (clearance>=.080) & ~off[select]
                         & (ahead>=.115) & (pose[select].abs().amax(1)<.23)
                         & (rate[select].abs().amax(1)<1.6))
                continuable |= enter
                handoff_tick = torch.where(enter,env.elapsed[select],handoff_tick)
                position = balance_state(env)[select][:,(0,1,7)]
                continuing.origin = torch.where(enter[:,None],position,continuing.origin)
                standing_height = torch.where(enter,clearance.clamp(.080,.155),standing_height)
                standing_height = (standing_height+.0006).clamp_max(.155)
                zero = torch.zeros_like(standing_height)
                requested = continuing(env,standing_height,zero,zero+1.,ids=select)
                slew = env.e.tensor([.12,.14,.32,.12,.14,.32])
                standing_action = (previous+(requested-previous).clamp(-slew,slew)).clamp(-1.,1.)
                mix = continuable.float()
                if stand_ramp_ms:
                    mix = mix*(10.*(env.elapsed[select]-handoff_tick)/stand_ramp_ms).clamp(0.,1.)
                if stand_load_guard:
                    # Keep some of the existing leg extension when the weak
                    # wheel is unloading during the change of target.
                    weak = loads[select].amin(1)
                    mix = mix.minimum(((weak-.12)/.20).clamp(0.,1.))
                max_standing_mix = torch.maximum(max_standing_mix,mix)
            if rules is not None and tick>=fork:
                nominal = action[select]
                if tick<fork+planned.shape[1]:
                    nominal = apply_recipe(env,replay_feedback,nominal,previous,rules[:,tick-fork],
                                           selected=select)
                previous = nominal.lerp(standing_action,mix[:,None]) if stand_early and not capture_ready else nominal
                action[select] = previous
                if capture_ready:
                    h,_,_,_,tilt,rates,dz,_,_,carrying = frame_metrics(env)
                    enter = (ready_for_ascent(carrying,h,tilt,rates,dz)[select] &
                             live[select] & ~off[select] & ~continuable)
                    enter_full = torch.zeros_like(env.done)
                    enter_full[select] = enter
                    capture.arm_lanes(enter_full,balance_state(env),h)
                    continuable |= enter
                    handoff_tick = torch.where(enter,env.elapsed[select],handoff_tick)
                    age = torch.zeros_like(env.elapsed)
                    age[select] = torch.where(continuable,env.elapsed[select]-handoff_tick,0)
                    action = capture.step(action,age)
                    previous = action[select]
                    blend = (age[select]/capture.blend[select]).clamp(0.,1.)
                    max_standing_mix = torch.maximum(max_standing_mix,blend.square()*(3.-2.*blend))
                continued_ticks += continuable & live[select]
            if project_action is not None and tick >= fork:
                action[select] = project_action(observed[select], action[select], live[select], tick)
                if rules is not None:
                    previous = action[select]
            if record_transition_bank and fork<=tick<=fork+50 and tick%2==0:
                h,_,_,_,_,_,_,_,_,supported=frame_metrics(env)
                valid = live[select]&~off[select]&supported[select]&(h[select]>=.015)&(h[select]<=.095)
                ids=select[valid]
                if len(ids):
                    transition_states.append(dict(ids=ids.cpu(),tick=env.elapsed[ids].cpu(),
                        height=h[ids].cpu(),seat=env.seat[ids].cpu(),action=action[ids].cpu(),
                        bank={key:value.cpu() for key,value in env.capture(ids).items()}))
            observations.append(observed[select].clone())
            decisions.append(action[select].clone())
            usable.append((live&~off)[select])
            env.step(action,horizon+1)
            off |= frame_metrics(env)[-2]&live
            monitor.sample(env,live)
            if tick>fork+30 and tick%30==0 and bool(env.done[select].all()):
                break
        result = monitor.finish(seed)
        rows = [result["cases"][i] for i in cases]
        with np.load(out/f"seed_{seed}.npz") as archive:
            summary = ground_summary(rows,archive["samples"][cases],seed,out.name)
        if rules is not None:
            summary["standing_feedback_ms"] = (10*continued_ticks).tolist()
            summary["standing_handoff_ms"] = [10*t if t>=0 else None for t in handoff_tick.tolist()]
            summary["standing_max_mix"] = max_standing_mix.tolist()
        if transition_states:
            successful=torch.tensor([case for case,row in zip(cases,rows,strict=True) if row["high_ms"]>=120],
                                    dtype=torch.long)
            retained=[(batch,torch.isin(batch["ids"],successful)) for batch in transition_states]
            retained=[(batch,mask) for batch,mask in retained if bool(mask.any())]
            if retained:
                fields={name:torch.cat([batch[name][mask] for batch,mask in retained])
                        for name in ("ids","tick","height","seat","action")}
                bank={key:torch.cat([batch["bank"][key][mask] for batch,mask in retained])
                      for key in retained[0][0]["bank"]}
                band=torch.bucketize(fields["height"],fields["height"].new_tensor([.035,.055,.075]))
                torch.save(dict(physics=cfg["physics"],bank=bank,height_band=band,**fields),out/"transition_bank.pt")
                summary["transition_states"]=len(band)
        observations,decisions,usable = [torch.stack(parts,1).cpu() for parts in (observations,decisions,usable)]
        return summary,[dict(seed=seed,case=case,handoff_ms=fork*10,metrics=row,
                             history=obs[keep],actions=act[keep])
                        for case,row,obs,act,keep in zip(cases,rows,observations,decisions,usable,strict=True)
                        if row["high_ms"]>=120]
    finally:
        env.e.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--seed",type=int,action="append",required=True)
    parser.add_argument("--fork",type=int,default=70)
    parser.add_argument("--blocks",type=int,default=29)
    parser.add_argument("--stride",type=int,default=6)
    parser.add_argument("--beams",type=int,default=6)
    parser.add_argument("--choices",type=int,default=14)
    parser.add_argument("--per-seat",type=int,default=2)
    parser.add_argument("--seat",type=int,choices=(1,2,3),action="append",
                        help="Restrict the search to selected seated templates")
    parser.add_argument("--standing-replay-ticks", type=int,
                        help="Extend the full-floor standing replay, preserving the searched prefix")
    parser.add_argument("--closed-feedback",action="store_true",
                        help="Recompute the searched feedback on each actual replay state and try a high-stance continuation")
    parser.add_argument("--capture-ready",action="store_true",
                        help="Seek stable double support before handing off to the slow-ascent feedback")
    parser.add_argument("--settle-sweep",type=Path,
                        help="Compare two gradual high-stance handoffs using previously saved feedback plans")
    parser.add_argument("--replay-plans",type=Path,
                        help="Repeat the tracked and settled replays from existing saved plans")
    parser.add_argument("--record-transition-bank",action="store_true",
                        help="Save early supported states only from verified complete seated replays")
    parser.add_argument("--bound-to-policy",action="store_true",
                        help="Project teacher actions into the policy's trainable range during search and replay")
    args = parser.parse_args()
    if args.capture_ready and (not args.closed_feedback or args.settle_sweep):
        parser.error("A capture-ready search needs closed feedback and its own beam search")
    if args.seat and (args.settle_sweep or args.replay_plans):
        parser.error("A saved plan already fixes the selected seated templates")
    seats = sorted(set(args.seat)) if args.seat else (1, 2, 3)
    default_horizon = max(270,args.fork+args.blocks*args.stride+(420 if args.closed_feedback or args.settle_sweep else 25))
    horizon = args.standing_replay_ticks if args.standing_replay_ticks is not None else default_horizon
    if horizon < args.fork + args.blocks * args.stride:
        parser.error("Standing replay must include the whole searched prefix")
    plant = args.root/"motor_envelope_1208"/"candidate_frozen"
    cfg = torch.load(args.checkpoint,map_location="cuda",weights_only=True)
    if cfg["physics"]!=digest(plant/"wheel_plant.json"):
        raise ValueError("The checkpoint must match the frozen PD plant")
    args.out.mkdir(parents=True,exist_ok=False)
    factory = setup(plant,args.out)
    ref = ref_data(args.root/"calibration","held")
    actor = load_grounded_policy(cfg).eval()
    project_action = policy_action_projection(actor) if args.bound_to_policy else None
    poses = load_balance(args.root,plant)
    journal = dict(phase="searching",physics=cfg["physics"][:12],fork_ms=args.fork*10,
                   closed_feedback=args.closed_feedback or args.settle_sweep is not None,
                   capture_ready=args.capture_ready, standing_replay_ticks=horizon,
                   bound_to_policy=args.bound_to_policy,
                   seats=list(seats),
                   reused_plans=str(args.settle_sweep or args.replay_plans)
                   if args.settle_sweep or args.replay_plans else None,results=[])
    save_json(args.out/"progress.json",journal)
    lessons = []
    for seed in args.seed:
        folder = args.out/f"seed_{seed}"
        folder.mkdir()
        runs = []
        if args.settle_sweep or args.replay_plans:
            previous_plans=args.settle_sweep or args.replay_plans
            plan = torch.load(previous_plans/folder.name/"plan.pt",map_location="cpu",weights_only=True)
            if (plan["physics"],plan["seed"],plan["fork"]) != (cfg["physics"],seed,args.fork):
                raise ValueError("A gradual handoff requires the same plant, initial seed and start time")
            if args.replay_plans and plan["update"]!=cfg["updates"]:
                raise ValueError("A verified replay requires its original prefix policy")
            cases,baseline = plan["cases"],None
            tape,rules = plan["actions"],plan["feedback_recipe"]
            if args.replay_plans:
                options = (("closed_track",tape,rules,False,0,False),
                           ("closed_settle",tape,rules,True,0,False))
            else:
                options = (("ramp_80",tape,rules,True,80,False),
                           ("ramp_80_guard",tape,rules,True,80,True))
        else:
            snapshot,cases,anchors,previous,baseline = acquire(
                factory,ref,cfg,actor,seed,args.fork,210,folder/"original",args.per_seat,seats)
            plans,recipes = beam(factory,ref,cfg,actor,seed,snapshot,cases,anchors,previous,poses,
                                 args.fork,args.blocks,args.stride,args.beams,args.choices,folder,
                                 capture_ready=args.capture_ready,project_action=project_action)
            torch.save(dict(physics=cfg["physics"],seed=seed,cases=cases,fork=args.fork,
                            actions=plans[:,0],feedback_recipe=recipes[:,0],update=cfg["updates"]),
                       folder/"plan.pt")
            if args.closed_feedback:
                options = (("closed_track",plans[:,0],recipes[:,0],False,0,False),
                           ("closed_settle",plans[:,0],recipes[:,0],True,0,False))
            else:
                options = [(f"replay_{i}",tape,None,False,0,False) for i,tape in enumerate(plans.unbind(1))]
        for name,tape,rules,stand_early,ramp,guard in options:
            end = horizon if stand_early else max(270,args.fork+args.blocks*args.stride+25)
            result,labels = replay(factory,ref,cfg,actor,seed,cases,tape,args.fork,end,
                                   folder/name,recipe=rules,poses=poses,stand_early=stand_early,
                                   stand_ramp_ms=ramp,stand_load_guard=guard,
                                   capture_ready=args.capture_ready and stand_early,
                                   record_transition_bank=args.record_transition_bank,project_action=project_action)
            runs.append(result)
            lessons.extend(labels)
        journal["results"].append(dict(seed=seed,cases=cases,baseline=baseline,replays=runs))
        print(seed,cases,"full-floor high ms:",[row["strict_high_max"] for row in runs],flush=True)
        torch.save(dict(physics=cfg["physics"],labels=lessons),args.out/"demonstrations.pt")
        save_json(args.out/"progress.json",journal)
    save_json(args.out/"progress.json",dict(journal,phase="finished",lessons=len(lessons)))


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
