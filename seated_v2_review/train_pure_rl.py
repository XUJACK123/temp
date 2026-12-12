"""Budgeted single-policy PPO for the November 26 reverse curriculum."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import time

import torch
from torch import nn

from full_env import HASH, HERE
from pure_rl_env import BRIDGE_BANDS, DYNAMIC_COURSES, FRAME, HISTORY, PRIVILEGED, RiseEnv, SEATS, setup

ACTION_CONTRACT = "nominal_zero_damped_wheels_v2"

class Policy(nn.Module):
    def __init__(self, privileged, *, features=FRAME*HISTORY, state_features=PRIVILEGED):
        super().__init__()
        actor_size = features+state_features if privileged else features
        self.privileged = privileged
        self.encoder = nn.Sequential(nn.Linear(actor_size,192),nn.ELU(),
                                     nn.Linear(192,128),nn.ELU())
        self.speed_head = nn.Linear(128,3)
        self.action_head = nn.Sequential(nn.Linear(131,96),nn.ELU(),nn.Linear(96,6))
        self.critic = nn.Sequential(nn.Linear(features+state_features,192),nn.ELU(),
                                    nn.Linear(192,96),nn.ELU(),nn.Linear(96,1))
        self.log_std = nn.Parameter(torch.full((6,),math.log(.20)))
        with torch.no_grad():
            self.action_head[-1].weight.mul_(.05)
            self.action_head[-1].bias.zero_()

    def actor(self, history, state=None):
        x = torch.cat((history,state),dim=1) if self.privileged else history
        latent = self.encoder(x)
        velocity = self.speed_head(latent)
        mean = self.action_head(torch.cat((latent,velocity),1))
        return mean, velocity

    def value(self, history, state):
        return self.critic(torch.cat((history,state),1)).squeeze(1)

    def std(self):
        return self.log_std.clamp(math.log(.05),math.log(.65)).exp()


def log_probability(sample, mean, std):
    z = (sample-mean)/std
    return (-.5*z.square()-std.log()).sum(1)


def replace_with_retry(pending, path):
    for attempt in range(20):
        try:
            pending.replace(path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(.25)


def save_json(path, data):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    replace_with_retry(pending, path)


def checkpoint(network, optimizer, state, folder, name):
    path = folder / f"{name}.pt"
    pending = path.with_suffix(".pending")
    torch.save({"model":network.state_dict(),"optimizer":optimizer.state_dict(),
                "run":state,"bundle":HASH},pending)
    replace_with_retry(pending, path)
    return path


@torch.no_grad()
def sample(env, net, steps):
    frames = []
    for _ in range(steps):
        history, state, velocity = env.observation()
        history = history.clone()
        mean, _ = net.actor(history,state)
        std = net.std().detach().clone()
        noise = mean+torch.randn_like(mean)*std
        value = net.value(history,state)
        reward, done, enabled = env.step(noise.tanh())
        frames.append((history,state,velocity,noise,value,reward,done,enabled,
                       log_probability(noise,mean,std),mean,std.expand_as(mean),env.kind.clone()))
        ids = done.nonzero().flatten()
        if len(ids):
            env.reset(ids)
    h,s,_ = env.observation()
    future = net.value(h,s)
    sample_data = tuple(torch.stack(field) for field in zip(*frames))
    values, rewards, ended = sample_data[4:7]
    gae = torch.zeros_like(future)
    advantages = []
    for value,reward,done in zip(values.flip(0),rewards.flip(0),ended.flip(0)):
        alive = ~done
        gae = reward+.995*future*alive-value+.995*.95*alive*gae
        advantages.append(gae)
        future = value
    advantages = torch.stack(advantages[::-1])
    returns = advantages+values
    return tuple(x.flatten(0,1) for x in (*sample_data,advantages,returns))


def update(net, optimizer, data, minibatch, max_lr, reference=None, bc_weight=0., *, cache_reference=False,
           fixed_behavior_std=False, entropy_coef=.002, auxiliary_coef=.25, epochs=4,
           desired_kl=.01, value_coef=.5, std_max=.65, supervision=None, action_slice=slice(None),
           minimum_lr=None, normalized_command_noise=False):
    h,s,v,z,old_value,_,_,enabled,log_old,old_mean,old_std,kind,advantage,returns=data
    if fixed_behavior_std and net.log_std.requires_grad:
        raise ValueError("Per-state exploration scale requires a frozen base standard deviation")
    if normalized_command_noise and reference is not None:
        raise ValueError("Normalized exploration uses the explicit supervision callback for action anchors")
    active_adv = advantage[enabled]
    if len(active_adv)>1:
        advantage = (advantage-active_adv.mean())/active_adv.std().clamp_min(1e-5)
    else:
        advantage = torch.zeros_like(advantage)
    total = h.new_zeros(4)
    batches = 0
    reference_cache = None
    if cache_reference and reference is not None and bc_weight > 0:
        reference_cache = torch.zeros_like(old_mean)
        anchor_ids = ((kind == 0) | (kind == 1)).nonzero(as_tuple=True)[0]
        with torch.no_grad():
            for anchors in anchor_ids.split(minibatch):
                if len(anchors):
                    reference_cache[anchors] = reference.actor(h[anchors].float(), s[anchors].float())[0]
    for _ in range(epochs):
        for ids in torch.randperm(len(h),device=h.device).split(minibatch):
            history,state = h[ids].float(),s[ids].float()
            mean,prediction = net.actor(history,state)
            if normalized_command_noise:
                mean = mean.tanh()
            base_std = net.std()[action_slice]
            std = old_std[ids, action_slice] if fixed_behavior_std else base_std
            ratio = (log_probability(z[ids, action_slice], mean[:, action_slice], std)-log_old[ids]).clamp(-6,6).exp()
            valid = enabled[ids]
            objective = torch.minimum(ratio*advantage[ids],ratio.clamp(.8,1.2)*advantage[ids])
            actor_loss = -(objective*valid).sum()/valid.sum().clamp_min(1)
            current_value = net.value(history,state)
            clipped = old_value[ids]+(current_value-old_value[ids]).clamp(-.2,.2)
            value_loss = torch.maximum((current_value-returns[ids]).square(),(clipped-returns[ids]).square()).mean()
            auxiliary = (prediction-v[ids]).square().mean()
            loss = actor_loss+value_coef*value_loss+auxiliary_coef*auxiliary-entropy_coef*base_std.log().sum()
            anchor = ((kind[ids]==0)|(kind[ids]==1)).float()
            if reference_cache is not None:
                bc = ((mean-reference_cache[ids]).square().mean(1)*anchor).sum()/anchor.sum().clamp_min(1)
                loss = loss+bc_weight*bc
            elif reference is not None and bc_weight>0 and anchor.sum()>0:
                with torch.no_grad():
                    reference_mean,_ = reference.actor(history,state)
                bc = ((mean-reference_mean).square().mean(1)*anchor).sum()/anchor.sum().clamp_min(1)
                loss = loss+bc_weight*bc
            if supervision is not None:
                loss = loss + supervision(net)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            optimizer.step()
            with torch.no_grad():
                net.log_std[action_slice].clamp_(math.log(.05),math.log(std_max))
                previous_std = old_std[ids, action_slice]
                mean_shift = old_mean[ids, action_slice] - mean[:, action_slice]
                kl = (std.log() - previous_std.log() +
                      (previous_std.square() + mean_shift.square()) / (2 * std.square()) - .5).sum(1)
                kl_mean = (kl*valid).sum()/valid.sum().clamp_min(1) if fixed_behavior_std else kl.mean()
                total.add_(torch.stack((actor_loss,value_loss,auxiliary,kl_mean)))
            batches += 1
    actor,value,aux,kl = (total/batches).tolist()
    if not all(math.isfinite(x) for x in (actor,value,aux,kl)):
        raise FloatingPointError("Nonfinite PPO objective")
    lr = optimizer.param_groups[0]["lr"]
    if kl > 2 * desired_kl:
        floor = min(1e-5, max_lr) if minimum_lr is None else minimum_lr
        lr = max(floor,lr/1.5)
    elif 0. < kl < .5 * desired_kl:
        lr = min(max_lr,lr*1.5)
    for group in optimizer.param_groups:
        group["lr"] = lr
    return dict(actor_loss=actor,value_loss=value,velocity_rmse=math.sqrt(aux),kl=kl,lr=lr)


def evaluate(env, net, kind, *, deadline, seed, ticks=2305):
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(seed)
        env.rng.manual_seed(seed)
        env.e.random.manual_seed(seed)
        return evaluate_seeded(env,net,kind,deadline=deadline,ticks=ticks)


@torch.no_grad()
def evaluate_seeded(env, net, kind, *, deadline, ticks):
    ws = env.worlds
    device = env.e.device
    levels = [1.] if env.anchored_stance else ([.85,1.] if env.privileged else [.85,1.,1.15])
    group = (env.ids//3).remainder(len(levels))
    spring = env.e.tensor(levels)[group]
    env.reset(kind=kind,spring=spring)
    starts=env.kind.clone()
    active = torch.ones(ws,device=device,dtype=torch.bool)
    solved = torch.zeros_like(active)
    lifted = solved.clone()
    load = solved.clone()
    high = solved.clone()
    max_distance = env.e.qpos.new_zeros(ws)
    saturation = env.e.qpos.new_zeros(ws)
    peak_height = env.e.qpos.new_zeros(ws)
    ready_best = torch.zeros_like(env.ids)
    late_speed = env.e.qpos.new_zeros(ws)
    late_ticks = torch.zeros_like(env.ids)
    outcome = torch.zeros_like(env.ids)
    rmse = env.e.qpos.new_zeros(())
    frames = 0
    for tick in range(ticks):
        h,s,v = env.observation()
        action,prediction = net.actor(h,s)
        _,done,enabled = env.step(action.tanh())
        solved |= active & env.succeeded
        lifted |= active & env.lifted
        load |= active & (env.load_best>=100)
        high |= active & (env.high_best>=50)
        ready_best.copy_(torch.maximum(ready_best,env.ready_streak*active))
        max_distance.copy_(torch.maximum(max_distance,torch.where(active,env.peak_distance,0.)))
        fraction = env.saturation_ticks.float()/env.active_ticks.clamp_min(1)
        saturation.copy_(torch.where(active,fraction,saturation))
        peak_height.copy_(torch.maximum(peak_height,torch.where(active,env.peak_clearance,0.)))
        outcome.copy_(torch.where(active & done,env.failure_bits,outcome))
        include=active & enabled
        if tick >= 100:
            late_speed.add_(torch.where(include,v[:, 0].abs(),0.))
            late_ticks.add_(include)
        rmse.add_(((prediction-v).square().mean(1)*include).sum())
        frames += int(include.sum())
        ended = (active & done).nonzero().flatten()
        active &= ~done
        if not bool(active.any()):
            break
        if len(ended):
            env.reset(ended,kind=0,spring=1.)
        if tick%50==0 and time.time()>=deadline:
            raise TimeoutError("Evaluation exceeded the short-run deadline")
    summary = {"worlds":ws,"lift":int(lifted.sum()),"load1s":int(load.sum()),"high150":int(high.sum()),
               "stand10":int(solved.sum()),"velocity_rmse":math.sqrt(float(rmse)/max(frames,1)),
               "max_distance_m":float(max_distance.max()),"distance_p90_m":float(max_distance.quantile(.90)),
               "late_mean_abs_forward_m_s":float(late_speed.sum()/late_ticks.sum().clamp_min(1)),
               "saturation_fraction_mean":float(saturation.mean()),
               "peak_clearance_m":float(peak_height.max()),
               "exit_bits_histogram":{str(code):int((outcome==code).sum()) for code in outcome.unique().tolist()},
               "ready1s":int((ready_best>=100).sum()),"by_spring":{},"by_start":{}}
    for index in starts.unique().tolist():
        member=starts==index
        name=("static","high","mid","low","seated")[index]
        summary["by_start"][name]={"worlds":int(member.sum()),"stand10":int((solved & member).sum()),
                                   "ready1s":int(((ready_best>=100) & member).sum()),
                                   "median_ready_ms":float(ready_best[member].float().median()*10),
                                   "load1s":int((load & member).sum()),
                                   "saturation_fraction_mean":float(saturation[member].mean())}
    for index,level in enumerate(levels):
        member = group==index
        summary["by_spring"][str(level)] = {"worlds":int(member.sum()),"lift":int((lifted & member).sum()),
            "stand10":int((solved & member).sum()),"load1s":int((load & member).sum()),
            "stand10_by_seat":[int((solved & member & (env.seat==i)).sum()) for i in range(3)]}
    return summary


def stage_one_evaluation(env, net, seed, deadline):
    kinds=(env.ids>=env.worlds//2).long()
    if env.course=="quiet":
        kinds.zero_()
    result=evaluate(env,net,kinds,deadline=deadline,seed=seed)
    result["scope"]="near_static" if env.course=="quiet" else "stage_1"
    groups=list(result["by_start"].values())
    result["validation_target_met"]=all(
        r["stand10"] >= math.ceil(r["worlds"]*40/48) and r["saturation_fraction_mean"] < .20 for r in groups)
    result["promotion_target_met"]=all(
        r["stand10"] >= math.ceil(r["worlds"]*.85) and r["saturation_fraction_mean"] < .20 for r in groups)
    return result


def score(result):
    groups=list(result["by_start"].values())
    return (int(result["promotion_target_met"]),min(r["stand10"] for r in groups),result["stand10"],
            result.get("ready1s",0),result["load1s"],
            -max(r["saturation_fraction_mean"] for r in groups))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("privileged","actor"))
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--seconds",type=int,default=1600)
    parser.add_argument("--deadline-unix",type=float,required=True)
    parser.add_argument("--envs",type=int,default=2048)
    parser.add_argument("--eval-worlds",type=int,default=48,help="validation worlds per Stage 1 starting condition")
    parser.add_argument("--updates",type=int)
    parser.add_argument("--course",choices=("mixed","quiet",*DYNAMIC_COURSES),default="mixed")
    parser.add_argument("--eval-every",type=int)
    parser.add_argument("--skip-eval",action="store_true")
    parser.add_argument("--anti-drift",action="store_true")
    parser.add_argument("--drift-delay-ms",type=int,choices=(0,250,500),default=250)
    parser.add_argument("--bridge-level",type=int,choices=range(len(BRIDGE_BANDS)),default=0)
    parser.add_argument("--seated-fraction",type=float,default=.10)
    parser.add_argument("--low-fraction",type=float,default=.10)
    parser.add_argument("--moderate-fraction",type=float,default=.05)
    parser.add_argument("--high-band",type=float,nargs=3,metavar=("TILT","RATE","SPEED"))
    parser.add_argument("--lr-cap",type=float,default=.0003)
    parser.add_argument("--lr-start",type=float)
    parser.add_argument("--reference",type=Path)
    parser.add_argument("--bc-weight",type=float,default=0.)
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--init",type=Path)
    parser.add_argument("--seed",type=int,default=26113021)
    args = parser.parse_args()
    if args.seconds>1800 or args.seconds<=0 or args.envs<4:
        parser.error("Use a positive short-training budget of at most 30 minutes")
    if (args.eval_every is not None and args.eval_every<1) or (args.resume and args.init):
        parser.error("Use a positive evaluation interval and only one checkpoint source")
    if not math.isfinite(args.lr_cap) or args.lr_cap<1e-5:
        parser.error("Use a finite learning-rate cap between the PPO floor and the desired maximum")
    lr_start = args.lr_cap if args.lr_start is None else args.lr_start
    if not math.isfinite(lr_start) or lr_start<1e-5 or lr_start>args.lr_cap:
        parser.error("Use a finite start learning rate between the PPO floor and the cap")
    if not math.isfinite(args.bc_weight) or args.bc_weight<0:
        parser.error("Use a non-negative anchor weight")
    if not (0.<=args.seated_fraction<=.8) or not (0.<=args.low_fraction<=.4) or (
            args.seated_fraction+args.low_fraction>.90):
        parser.error("Keep the seated and low start fractions within the non-high remainder")
    if not (0.<=args.moderate_fraction<=.20):
        parser.error("Keep the moderate high fraction within the high start share")
    if args.high_band is not None and not (0. < args.high_band[0] <= 1.0):
        parser.error("Use a positive tilt bound no larger than 1 rad")
    if args.drift_delay_ms!=250 and not args.anti_drift:
        parser.error("A delayed drift penalty requires --anti-drift")
    if args.bridge_level and args.course!="mid_bridge":
        parser.error("Bridge difficulty requires the mid-height bridge course")
    start = time.time()
    deadline = min(args.deadline_unix,start+args.seconds)
    if deadline<=start:
        raise TimeoutError("The requested attempt deadline has expired")
    args.out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(args.seed)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.set_float32_matmul_precision("high")
    os.environ["V2_SEATS"] = SEATS
    os.environ["V2_FAST"] = "1"
    os.environ["WHEELLEG_GENERATED_ROOT"] = str(args.out/"generated")
    privileged = args.mode=="privileged"
    torch.set_num_threads(2)
    bundle,factory=setup()
    banks=HERE/"runs/posture_balance_local_1125"
    train=RiseEnv(bundle,factory,args.envs,args.seed,banks/"bank_ready/course_bank.pt",privileged,
                  course=args.course,anti_drift=args.anti_drift,drift_delay_ticks=args.drift_delay_ms//10,
                  bridge_level=args.bridge_level,seated_fraction=args.seated_fraction,
                  low_fraction=args.low_fraction,moderate_fraction=args.moderate_fraction,
                  high_band=tuple(args.high_band) if args.high_band else None)
    net=Policy(privileged).cuda()
    opt=torch.optim.Adam(net.parameters(),lr=lr_start,fused=True)
    state={"phase":"initializing","mode":args.mode,"stage":1,"updates":0,"steps":0,"seed":args.seed,
           "envs":args.envs,"bundle":HASH,"bank_counts":train.bank_counts,"observations":HISTORY*FRAME,
           "critic_extras":PRIVILEGED,"began_unix":start,"deadline_unix":deadline,"evaluations":[],
           "action_contract":ACTION_CONTRACT,"stance_course":args.course,
           "anti_drift":args.anti_drift,"lr_cap":args.lr_cap,"lr_start":lr_start,
           "bc_weight":args.bc_weight,"drift_delay_ms":args.drift_delay_ms,
           "seated_fraction":args.seated_fraction,"low_fraction":args.low_fraction,
           "moderate_fraction":args.moderate_fraction,
           "high_band":list(args.high_band) if args.high_band else None,
           "reference":str(args.reference) if args.reference else None}
    static_starts = int((train.stage_one_start==0).sum())
    high_starts = int((train.stage_one_start==1).sum())
    state["course"] = {"static":static_starts/args.envs, "high":high_starts/args.envs}
    if args.course in DYNAMIC_COURSES:
        state["light_high_pool"] = len(train.light_high)
    if args.course in ("dynamic_progression","mid_preview","mid_bridge","seated_unload"):
        moderate = int(train.moderate_start.sum())
        state["start_counts"] = {"static":static_starts, "light":high_starts-moderate, "moderate":moderate}
        state["moderate_high_pool"] = len(train.moderate_high)
        if args.course in ("mid_preview","mid_bridge"):
            mid_starts = args.envs-static_starts-high_starts
            state["start_counts"]["mid"] = mid_starts
            state["course"]["mid"] = mid_starts/args.envs
        if args.course=="mid_bridge":
            recorded = int(train.bridge_recorded.sum())
            state["start_counts"].update(mid_controlled=mid_starts-recorded,mid_recorded=recorded)
            state["bridge_level"] = args.bridge_level
            state["bridge_band"] = BRIDGE_BANDS[args.bridge_level]
            state["recorded_mid_pool"] = len(train.recorded_mid)
        if args.course=="seated_unload":
            low = int((train.stage_one_start==3).sum())
            seated = int((train.stage_one_start==4).sum())
            state["start_counts"].update(low=low,seated=seated)
            state["course"].update(low=low/args.envs,seated=seated/args.envs)
    state["start_spring_counts"]={
        name:{format(level.item(),".2f"):int(((train.stage_one_start==kind) & (train.training_spring==level)).sum())
              for level in train.training_spring.unique()}
        for kind,name in enumerate(("static","high"))}
    if args.resume:
        data=torch.load(args.resume,map_location="cuda",weights_only=True)
        if data["bundle"]!=HASH or data["run"]["mode"]!=args.mode:
            raise ValueError("Wrong environment or policy input for resumed checkpoint")
        if data["run"].get("action_contract")!=ACTION_CONTRACT or data["run"]["stage"]!=1:
            raise ValueError("The checkpoint predates the current Stage 1 action contract")
        if data["run"].get("stance_course","mixed")!=args.course:
            raise ValueError("Resume requires an identical stance course")
        if (data["run"].get("anti_drift",False)!=args.anti_drift
                or data["run"].get("lr_cap",.0003)!=args.lr_cap
                or data["run"].get("lr_start",data["run"].get("lr_cap",.0003))!=lr_start
                or data["run"].get("bc_weight",0.)!=args.bc_weight
                or data["run"].get("seated_fraction",.10)!=args.seated_fraction
                or data["run"].get("low_fraction",.10)!=args.low_fraction
                or data["run"].get("moderate_fraction",.05)!=args.moderate_fraction
                or data["run"].get("high_band",None)!=(list(args.high_band) if args.high_band else None)):
            raise ValueError("Resume requires the same reward configuration, anchor, mix and learning-rate cap")
        if data["run"].get("drift_delay_ms",250)!=args.drift_delay_ms:
            raise ValueError("Resume requires the same drift penalty timing")
        net.load_state_dict(data["model"])
        opt.load_state_dict(data["optimizer"])
        for key in ("updates","steps","evaluations","began_unix"):
            state[key]=data["run"][key]
        if "initial_weights" in data["run"]:
            state["initial_weights"]=data["run"]["initial_weights"]
        if "best" in data["run"]:
            state["best"]=data["run"]["best"]
    if args.init:
        data=torch.load(args.init,map_location="cuda",weights_only=True)
        predecessor = {"dynamic":("quiet",), "dynamic_progression":("dynamic","dynamic_progression"),
                       "mid_preview":("dynamic_progression","mid_preview"),
                       "mid_bridge":("dynamic_progression","mid_bridge"),
                       "seated_unload":("dynamic","dynamic_progression","seated_unload")}
        if args.course not in predecessor or data["bundle"]!=HASH or data["run"]["mode"]!=args.mode or (
            data["run"].get("action_contract")!=ACTION_CONTRACT or data["run"].get("stance_course") not in predecessor[args.course]
        ):
            raise ValueError("Dynamic initialization requires a matching predecessor course checkpoint")
        net.load_state_dict(data["model"])
        state["initial_weights"]=str(args.init)
    reference=None
    if args.reference is not None:
        ref=torch.load(args.reference,map_location="cuda",weights_only=True)
        if ref["bundle"]!=HASH or ref["run"]["mode"]!=args.mode:
            raise ValueError("The standing anchor must match the environment and policy input")
        reference=Policy(privileged).cuda().eval()
        reference.load_state_dict(ref["model"])
        state["reference_weights"]=str(args.reference)
    train.reset()
    save_json(args.out/"progress.json",state)
    starting_steps = state["steps"]
    min_eval=170
    eval_interval=args.eval_every or 80
    eval_worlds=args.eval_worlds*(1 if args.course=="quiet" else 2)
    hot = 0
    next_temperature = start
    while time.time()<deadline-(0 if args.skip_eval else min_eval):
        if args.updates is not None and state["updates"]>=args.updates:
            break
        state.update(phase="training",stage=train.stage,updated_unix=time.time())
        save_json(args.out/"progress.json",state)
        batch=sample(train,net,48)
        limit=args.lr_cap
        for group in opt.param_groups:
            group["lr"]=min(group["lr"],limit)
        metrics=update(net,opt,batch,8192,limit,reference,args.bc_weight)
        del batch
        state["updates"]+=1
        state["steps"]+=args.envs*48
        state.update(metrics=metrics,updated_unix=time.time(),
                     samples_per_second=round((state["steps"]-starting_steps)/max(1,time.time()-start)))
        if time.time()>=next_temperature:
            query=subprocess.check_output(["nvidia-smi","--query-gpu=temperature.gpu","--format=csv,noheader,nounits"],text=True)
            temperature=int(query.splitlines()[0])
            hot=hot+1 if temperature>=85 else 0
            state.update(temperature_c=temperature,consecutive_hot_samples=hot)
            next_temperature=time.time()+10
        if state["updates"]%5==0 or hot>=3:
            checkpoint(net,opt,state,args.out,f"update_{state['updates']:04d}")
        if hot>=3:
            state["phase"]="thermal_pause"
            save_json(args.out/"progress.json",state)
            return
        last_eval=max((entry["update"] for entry in state["evaluations"]),default=0)
        if (not args.skip_eval and (args.eval_every or not state["evaluations"])
                and state["updates"]-last_eval>=eval_interval
                and time.time()<deadline-2*min_eval):
            eval_env=RiseEnv(bundle,factory,eval_worlds,args.seed+10000,
                             banks/"bank_validation/course_bank.pt",privileged,course=args.course)
            state.update(phase="validating")
            save_json(args.out/"progress.json",state)
            result=stage_one_evaluation(eval_env,net,args.seed+10000,deadline-min_eval)
            best=max(map(score,state["evaluations"]),default=None)
            state["evaluations"].append({"update":state["updates"],**result})
            if best is None or score(result)>best:
                state["best"]=str(checkpoint(net,opt,state,args.out,"stage_1_best"))
            eval_env.e.close()
            del eval_env
        save_json(args.out/"progress.json",state)
        if state["updates"]%5==0 or state["updates"]<=2:
            print(json.dumps(state),flush=True)

    checkpoint(net,opt,state,args.out,"last")
    if not args.skip_eval:
        state.update(phase="validating",updated_unix=time.time())
        save_json(args.out/"progress.json",state)
        eval_env=RiseEnv(bundle,factory,eval_worlds,args.seed+10000,
                         banks/"bank_validation/course_bank.pt",privileged,course=args.course)
        state["final"]=stage_one_evaluation(eval_env,net,args.seed+10000,deadline)
        if not state["evaluations"] or score(state["final"])>=max(map(score,state["evaluations"])):
            state["best"]=str(checkpoint(net,opt,state,args.out,"stage_1_best"))
        target_met=state["final"]["promotion_target_met"]
        state["quiet_candidate"]=args.course=="quiet" and target_met
        state["stage_1_candidate"]=args.course!="quiet" and target_met
    state.update(phase="complete",updated_unix=time.time())
    save_json(args.out/"progress.json",state)
    print(json.dumps(state),flush=True)


if __name__=="__main__":
    main()
