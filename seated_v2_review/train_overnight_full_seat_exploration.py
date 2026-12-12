"""Run complete-seat exploration with a verified start and a fixed wall clock deadline."""

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import signal
import time

import torch
from torch import nn

from replay_student_27_transfer import load_model
from train_board_field import gpu, save_checkpoint, setup
from train_pure_rl import save_json, update
from train_recover_ppo import PLANT, POLICY, RecoverEnv, sample
from train_recovery_context_gate import ContextPolicy
from train_late_catch_residual import LateCatchPolicy
from train_student_load_transfer import TransferEnv, review

PROBE_SEEDS = (310727, 310741)
DEV = (310211, 310223)
REVIEW_INTERVAL = 8
LR = 8e-5
END_GRACE_SECONDS = 90


class ExplorePolicy(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy.requires_grad_(False)
        self.log_std = nn.Parameter(policy.log_std.detach().clone())
        self.critic = deepcopy(policy.anchor.critic).requires_grad_(True)
        self.adjust = nn.Sequential(nn.Linear(160,128),nn.ELU(),nn.Linear(128,6)).to(self.log_std.device)
        nn.init.zeros_(self.adjust[-1].weight)
        nn.init.zeros_(self.adjust[-1].bias)

    def actor(self, history, state=None):
        mean, speed = self.policy.actor(history)
        gate = ((self.policy.probability(history) - .74) / .18).clamp(0,1)
        return mean + 3. * gate * self.adjust(history).tanh(), speed

    def value(self, history, state):
        return self.critic(torch.cat((history,state),1)).squeeze(1)

    def std(self):
        return self.log_std.clamp(math.log(.05),math.log(.65)).exp()


class OvernightEnv(TransferEnv):
    def __init__(self, factory, n, seed):
        super().__init__(factory, n, seed, .75)
        self.prior_requested = self.zero.clone()

    def reset(self, ids):
        super().reset(ids)
        short = (ids // 3) % 4 < 3
        self.limits[ids] = torch.where(short, self.limits[ids] + 40, 2000)
        if hasattr(self,"prior_requested"):
            self.prior_requested[ids] = 0.

    def step(self, action, horizon):
        active = (self.e.phase > 0) & ~self.done
        reward, ended, timeout = super().step(action,horizon)
        paid = active & ~ended
        wheel,belly,other = self.e._contact_values()
        clearance=self.e._clearance()
        attitude = self.angles(self.e.qpos[:,3:7])[:,:2]
        level=(-attitude.square().sum(1)/.261799388**2).exp()
        shared=torch.minimum(wheel.amin(1)/.12,wheel.sum(1)/.55).clamp(0.,1.)
        height=((clearance-.004)/.076).clamp(0.,1.)
        reward += .012*height*level*shared*paid*~(belly|other)
        reward -= .001*(action-self.prior_requested).square().mean(1)*paid
        self.prior_requested.copy_(torch.where(active[:,None],action,0.))
        return reward,ended,timeout


@torch.no_grad()
def probe(factory, net, seed, sigma):
    cases=72
    env=RecoverEnv(factory,cases,seed,stress="light")
    try:
        generator=torch.Generator(device=env.device).manual_seed(seed+91)
        for tick in range(310):
            x=env.history.flatten(1).half().float()
            mean=net.actor(x)[0]
            noise=torch.randn(mean.shape,device=env.device,generator=generator)
            env.step((mean+sigma*noise).tanh(),180)
            if tick%8==7 and bool(env.done.all()):
                break
        elapsed=(env.longest[:,0]-1).clamp_min(0)*10
        return dict(seed=seed,n=cases,lift=int(env.lifted.sum()),
                    low100=int((elapsed>=100).sum()), low200=int((elapsed>=200).sum()),
                    low70=int((elapsed>=70).sum()), longest_ms=int(elapsed.max()),
                    lift_by_seat=[int(env.lifted[i::3].sum()) for i in range(3)])
    finally:
        env.e.close()


def recommended(rows):
    return (all(row["lift"]>=3 and row["longest_ms"]>=70 for row in rows)
            and sum(row["low100"] for row in rows)>=1)


def rank(evaluation):
    return tuple(sum(row["score"][k] for row in evaluation["seated"]) for k in
                 ("stand10","stand3","load1000","low200","low100","lift"))


def run(args):
    args.out.mkdir(parents=True,exist_ok=True)
    if hashlib.sha256((args.inputs/"wheel_plant.json").read_bytes()).hexdigest()!=PLANT:
        raise ValueError("Unexpected frozen physics")
    if hashlib.sha256(args.anchor.read_bytes()).hexdigest()!=POLICY:
        raise ValueError("Unexpected #305")
    if args.deadline-time.time()<600:
        raise ValueError("Morning deadline leaves less than ten minutes")
    status_file=args.out/"status.json"
    phase=dict(phase="exploration",worlds=args.worlds,update=0,deadline_unix=args.deadline,
               projected_net_end_unix=args.deadline,started_unix=time.time())
    remembered = {}
    if status_file.exists():
        remembered = json.loads(status_file.read_bytes()).get("probe_results", {})
    stop_requested=False

    def stop(signum, frame):
        nonlocal stop_requested
        stop_requested=True

    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)

    def status(**fields):
        phase.update(fields,updated_unix=time.time(),gpu=gpu())
        phase["remaining_net_seconds"]=max(0.,args.deadline-time.time())
        save_json(status_file,phase)

    def stop_now(estimate):
        return stop_requested or (time.time()+max(END_GRACE_SECONDS, 1.6 * estimate) >= args.deadline)

    try:
        status(state="baseline_evaluation")
        factory=setup(args.inputs,args.out)
        anchor=load_model(args.anchor)
        rise=load_model(args.coherent/"supervised/best.pt")
        saved=torch.load(args.context/"supervised/best.pt",weights_only=True,map_location="cuda")
        if "rise.base.log_std" in saved["model"]:
            rise=LateCatchPolicy(rise)
        base=ContextPolicy(anchor,rise)
        base.load_state_dict(saved["model"])
        frozen=saved["review"]
        if frozen["standing"]["stand10"]<44:
            raise RuntimeError("Start checkpoint did not preserve at least 44/48 standing")
        stage=args.out/"exploration"
        stage.mkdir(exist_ok=True)
        save_json(stage/"review_0000.json",frozen)
        policy=ExplorePolicy(base)
        ramps={float(s): rows for s, rows in remembered.items()}
        for sigma in (.10,.18,.25,.35,.50,.62):
            if stop_now(60):
                break
            if sigma in ramps:
                continue
            status(state="exploration_probe",probe_sigma=sigma,frozen_update=0,
                   standing10=frozen["standing"]["stand10"])
            ramps[sigma]=[probe(factory,policy,seed,sigma) for seed in PROBE_SEEDS]
            status(probe_results=ramps)
            print("probe", sigma,ramps[sigma],flush=True)
        good=[(sigma,runs) for sigma,runs in ramps.items() if recommended(runs)]
        qualification="100ms"
        if not good:
            # Overnight exploratory training can start from reproducible subthreshold contact.
            # Frozen 100/200 ms scores still determine which actual policies improved.
            good=[(sigma,runs) for sigma,runs in ramps.items()
                  if all(row["lift"]>=3 and row["low70"]>=1 for row in runs)
                  and sum(row["low70"] for row in runs)>=3]
            qualification="repeated_70ms"
        if not good:
            status(state="exploration_stopped",reason="probe_gate",finished_unix=time.time())
            return
        sigma,_=max(good,key=lambda item:(sum(r["low200"] for r in item[1]),sum(r["low100"] for r in item[1]),
                                         sum(r["low70"] for r in item[1]),-item[0]))
        with torch.no_grad():
            policy.log_std.fill_(math.log(sigma))
        optimizer=torch.optim.AdamW((p for p in policy.parameters() if p.requires_grad),lr=LR,fused=True)
        env=OvernightEnv(factory,args.worlds,310753)
        best=frozen
        completed=0
        expected=100.
        net_seconds=0.
        last_full=time.time()
        status(state="sampling",chosen_sigma=sigma,frozen_update=0,probe_results=ramps,discount_gamma=.995,qualification=qualification)
        save_checkpoint(stage/"best.pt",dict(model=policy.state_dict(),review=frozen,update=0))
        try:
            while not stop_now(expected):
                began=time.monotonic()
                batch, collected=sample(env,policy,524288,steps=48,horizon=2000)
                losses=update(policy,optimizer,batch,16384,LR,auxiliary_coef=0.,entropy_coef=.01,std_max=.25)
                del batch
                completed+=1
                # Keep a durable recovery point even if the transport or a later review fails.
                save_checkpoint(stage/"latest.pt",dict(model=policy.state_dict(),optimizer=optimizer.state_dict(),
                    update=completed,deadline=args.deadline,chosen_sigma=sigma))
                spent=time.monotonic()-began
                net_seconds += spent
                expected=max(25.,spent)
                status(state="training",update=completed,enabled_frames=collected,losses=losses,
                       sigma=policy.std().detach().tolist(),
                       starts_by_seat=[int(env.attempts[j::3].sum()) for j in range(3)],
                       training_outcomes=env.episodes.sum(0).tolist(),
                       net_seconds=net_seconds)
                if completed%REVIEW_INTERVAL or stop_now(150):
                    continue
                full=time.time()-last_full>=1500
                status(state="evaluating")
                current=review(factory,policy,DEV,full=full,original=frozen if full else None)
                save_json(stage/f"review_{completed:04d}.json",current)
                updates=dict(frozen_update=completed)
                if full:
                    last_full=time.time()
                    standing=current["standing"]["stand10"]
                    updates["standing10"]=standing
                    if standing>=44 and rank(current)>rank(best):
                        best=current
                        save_checkpoint(stage/"best.pt",dict(model=policy.state_dict(),review=current,update=completed))
                status(state="training",**updates)
                print("frozen",completed,rank(current),current.get("standing"),flush=True)
            status(state="exploration_complete",reason="deadline" if not stop_requested else "signal",
                   finished_unix=time.time(),update=completed)
        finally:
            env.e.close()
    except Exception as error:
        status(state="failed",error=str(error),finished_unix=time.time())
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("inputs","anchor","coherent","context","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--deadline",type=float,required=True)
    parser.add_argument("--worlds",type=int,default=73728)
    torch.set_float32_matmul_precision("high")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(parser.parse_args())