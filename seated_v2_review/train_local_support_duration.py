"""Train sustained seated load transfer with fresh, learner-reached pre-loss states."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import statistics
import time

import torch

from fudan_recover_explore import collect, update
import train_fudan_tail_first_v11 as tail
import verify_fudan_wrench_replay as seated
from probe_local_support_loss import initial

CONFIG = replace(tail.CONFIG["sustain_real_transfer"], tail=.020, transfer=.16, front=.24,
                 weak=.035, weak_rate=.00045, geometry=.02, recovery=.02,
                 sustained_transfer_budget=0., lr=.00007, short_min=360, short_max=520)
OWN = ("current_integral", "best_integral", "initial_belly", "origin_set", "best_height")
TERMS = ("sustained_shared_load", "loaded_height_gain", "loaded_stability")


class DurationEnv(tail.TailEnv):
    reward_config = CONFIG

    def __init__(self, factory, n, seed, config, training):
        self.bank = None
        super().__init__(factory, n, seed, self.reward_config, training)
        self.current_integral = torch.zeros_like(self.peak)
        self.best_integral = torch.zeros_like(self.peak)
        self.best_height = torch.zeros_like(self.peak)
        self.initial_belly = torch.zeros_like(self.peak)
        self.origin_set = torch.zeros_like(self.done)
        self.extra = self.peak.new_zeros((n, len(TERMS)))
        self.totals = self.peak.new_zeros(len(TERMS))
        self.reset_counts = self.ids.new_zeros(2)

    def reset(self, ids):
        super().reset(ids)
        if not hasattr(self, "extra"):
            return
        for key in OWN:
            getattr(self, key)[ids] = 0
        self.extra[ids] = 0.
        if self.bank is None:
            return
        # Reuse only complete, naturally reached student states in the contact window.
        use = ids[(ids // 3) % 4 == 0]
        self.reset_counts[0] += len(ids) - len(use)
        self.reset_counts[1] += len(use)
        if not len(use):
            return
        positions = torch.empty_like(use)
        for seat, pool in enumerate(self.pools):
            match = self.seat[use] == seat
            num = int(match.sum())
            if num:
                positions[match] = pool[torch.randint(len(pool), (num,), device=self.device, generator=self.rng)]
        horizon = self.horizon[use].clone()
        self.restore(use, self.bank, positions)
        for key, dst in self.state_fields().items():
            dst[use] = self.bank[key][positions]
        self.horizon[use] = horizon

    def state_fields(self):
        fields = {"counter."+k: v for k,v in tail.counters(self).items()
                  if k not in ("actions_taken","early_actions") and v.ndim and len(v) == self.n}
        fields.update({"seq."+k:v for k,v in self.sequence.data().items()})
        fields.update({"pay."+k:getattr(self,k) for k in OWN})
        return fields

    def step(self, targets, horizon=None):
        enabled = (self.e.phase > 0) & ~self.done
        first = enabled & ~self.origin_set
        self.initial_belly.copy_(torch.where(first, self.belly_force(), self.initial_belly))
        self.origin_set |= first
        r, ended, timeout = super().step(targets, horizon)
        w, belly_contact, other = self.e._contact_values()
        near = self.wheel_ground_gap().amax(1) <= .003
        live = enabled & ~ended & ~other
        both = live & near & (w.amin(1) >= .12)
        support_pay = self.support_credit(w, both)
        bearing = both & (w.sum(1) >= .55) & ~belly_contact
        height = self.e._clearance()
        height_progress = ((height-.001)/.020).clamp(0.,1.) * bearing
        height_gain = (height_progress-self.best_height).clamp_min(0.)
        self.best_height.add_(height_gain)
        angular_rate = self.e.qvel[:, 3:5].square().sum(1)
        steady = (bearing & (height >= .003)) * (-angular_rate).exp()
        paid = torch.stack((support_pay,.55*height_gain,.003*steady),1)
        self.extra.add_(paid)
        self.totals.add_(paid.sum(0))
        return r + paid.sum(1), ended, timeout

    def support_credit(self, wheels, both):
        w1, w2, belly = self.sequence.filtered.unbind(1)
        share = torch.minimum(w1+w2, 1.-belly)
        quality = ((share-.40)/.22).clamp(0.,1.) * ((self.initial_belly-belly)/.12).clamp(0.,1.)
        quality *= both & (self.sequence.times[:,0] >= 0)
        self.current_integral.copy_(torch.where(quality > 0, self.current_integral + .01*quality, 0.))
        level = (self.current_integral/.25).clamp_max(1.)
        gain = (level-self.best_integral).clamp_min(0.)
        self.best_integral.add_(gain)
        return .30*gain


def read(p):
    return json.loads(p.read_text())


@torch.no_grad()
def audit(factory, job, policy, out, *, env_type=DurationEnv, seed=661183, observer=None, panel=0):
    import verify_fudan_stitched_lift as lifted
    import train_fudan_wsl_transfer_90m as old
    paths = read(job/"contact_path_seated/contact_path.json")
    plans = read(job/"actual_loaded_prefix_full_review/candidate_recipes.json")
    prototype = tail.load_policy(job/"run_audited/round_05/probe_02.pt")
    width = 12
    score = {}
    extra_arrays = []
    def construct(*args):
        e = env_type(*args)
        extra_arrays.append(e.extra)
        return e
    original, oldlift = seated.TailEnv, lifted.TailEnv
    seated.TailEnv = lifted.TailEnv = construct
    try:
        state, _ = initial(factory, seed, width)
        state = {k: v.repeat((3,)+(1,)*(v.ndim-1)) for k,v in state.items()}
        mix = torch.zeros((width*3,3),device="cuda")
        mix[2*width:] = 1.
        zero = torch.arange(width*3,device="cuda") < width
        replay_args = {} if observer is None else {"observer": observer}
        result,_,_ = seated.replay(factory, prototype, state, paths, plans[panel], seed, student=policy,
                                   student_fraction=mix, zero_output=zero, brake=2.5, **replay_args)
        paid = extra_arrays[-1].cpu()
        for i,name in enumerate(("zero","script","parent")):
            rows = result[i*width:(i+1)*width]
            section = paid[i*width:(i+1)*width]
            score[name] = dict(mean=statistics.mean(r["reward"] for r in rows), max=max(r["reward"] for r in rows),
                               transfer=sum(r["transfer"] for r in rows), terms=section.mean(0).tolist(),
                               transfer_by_seat=[sum(r["transfer"] for r in rows[k::3]) for k in range(3)])
        continuation = job/"search_loaded_lift_v3_retry"
        origins = read(continuation/"initial_state_origins.json")
        earlier = job/next(iter({Path(r["source"]).parent.name for group in origins for r in group if "tick" in r}))
        opts, base = read(continuation/"paired_review.json"), read(earlier/"paired_review.json")
        cases = []
        for i,s in enumerate(old.supported_starts(job/"support_dynamics_probe")):
            phase, expected, switch = lifted.initial_transition(earlier,base[i],origins[i],s)
            value = lifted.replay(factory,s,phase,expected,switch,opts[i],656301+i)
            if isinstance(value,tuple):
                value=value[0]
            components=extra_arrays[-1].cpu()
            for j,group in enumerate(value):
                for k,row in enumerate(group):
                    if row["loaded_lift_ms"]>=50 and not row["stop_reason"]:
                        cases.append(dict(template=k+1, lift_ms=row["loaded_lift_ms"], terms=components[j*3+k].tolist()))
        passed = (score["zero"]["max"]<.015 and score["script"]["transfer"]>=2 and
                  score["script"]["mean"] > score["parent"]["mean"] and
                  len({r["template"] for r in cases})>=2 and all(r["terms"][1]>0 and r["terms"][2]>0 for r in cases))
        tail.save_json(out/"reward_audit.json",dict(passed=passed, full_seat=score, loaded_starts=cases, seed=seed, n=width))
        if not passed:
            raise RuntimeError("Physical trajectory reward ordering failed; see reward_audit.json")
    finally:
        seated.TailEnv, lifted.TailEnv = original, oldlift


@torch.no_grad()
def build_bank(factory, actor, pilot, out):
    batches = read(pilot)["batches"]
    if len(batches)!=2:
        raise ValueError("Paired pilot is incomplete")
    centers = []
    for t in range(3):
        times=[ms for b in batches for ms,s in zip(b["reference"]["first_loss_ms"],b["reference"]["seat"])
               if ms>0 and s==t]
        centers.append(int(statistics.median(times)/10) if times else None)
    seed, n = 661211, 48
    state, wait = initial(factory,seed,n)
    env = DurationEnv(factory,n,seed,CONFIG,False)
    env.restore(env.ids,state,env.ids)
    pieces=[]
    try:
        for _ in range(wait+360):
            env.step(tail.action(actor,env), tail.HORIZON)
            w,_,other=env.e._contact_values()
            valid=(env.e.phase>0)&~env.done&~other&(env.sequence.times[:,0]>=0)&(w.amin(1)>=.12)&(env.wheel_ground_gap().amax(1)<=.003)
            selected=torch.zeros_like(valid)
            for seat,center in enumerate(centers):
                if center is not None:
                    for lead in (8,16,24):
                        selected |= (env.seat==seat)&(env.elapsed==center-lead)
            ids=(valid&selected).nonzero().flatten()
            if len(ids):
                piece=env.capture(ids)
                piece.update({k:v[ids].clone() for k,v in env.state_fields().items()})
                piece["seat_id"]=env.seat[ids].clone()
                pieces.append(piece)
    finally:
        env.e.close()
    if not pieces:
        raise RuntimeError("No loaded pre-loss states from the current student")
    bank={k:torch.cat([p[k] for p in pieces]) for k in pieces[0]}
    counts=torch.bincount(bank["seat_id"],minlength=3).tolist()
    if min(counts)==0:
        raise RuntimeError(f"Seated template missing in curriculum: {counts}")
    tail.save_json(out/"curriculum.json",dict(seed=seed,samples=counts,loss_center_ms=[x*10 if x else None for x in centers],
                  full_reset_fraction=.75, pre_loss_fraction=.25))
    return bank


def main():
    cli=argparse.ArgumentParser()
    for name in ("inputs","out","checkpoint"):
        cli.add_argument("--"+name,type=Path,required=True)
    args=cli.parse_args()
    out,job=args.out,Path.cwd()
    if (out/"final.pt").exists():
        raise FileExistsError(out/"final.pt")
    if (tail.digest(args.inputs/"wheel_plant.json"),tail.digest(args.inputs/"starts.json"))!=(tail.PHYSICS,tail.STARTS):
        raise ValueError("Frozen physical inputs differ")
    worlds=1024
    train_seed=661243
    torch.set_num_threads(1)
    torch.manual_seed(train_seed)
    net,updates=0.,0
    with torch.cuda.stream(torch.cuda.Stream()):
        factory=tail.setup(args.inputs,out)
        parent,actor=(tail.load_policy(args.checkpoint) for _ in range(2))
        tail.save_json(out/"manifest.json",dict(physics=tail.PHYSICS,parent=tail.digest(args.checkpoint),config=asdict(CONFIG),
            worlds=worlds,seconds=900,training_seed=train_seed,review_net_minutes=[3,15],
            holdout=[661309,661327],sigma_bounds=[1.10,1.20],term_names=TERMS))
        tail.status(out,"reward_audit")
        audit(factory,job,parent,out)
        tail.status(out,"capturing_student_states")
        bank=build_bank(factory,parent,out.parent/"probe/paired.json",out)
        env=DurationEnv(factory,worlds,train_seed,CONFIG,True)
        env.bank=bank
        env.pools=[(bank["seat_id"]==s).nonzero().flatten() for s in range(3)]
        env.reset(env.ids)
        opt=actor.optimizers()
        ckpt=torch.load(args.checkpoint,map_location="cpu",weights_only=False)
        for o,data in zip(opt,ckpt["optimizers"],strict=True):
            o.load_state_dict(data)
            for group in o.param_groups:
                group["lr"]=CONFIG.lr
        del ckpt
        tail.status(out,"sampling",worlds=worlds,update=0)
        for minute,seeds,n,horizon in ((3,(661271,661283),24,650),(15,(661309,661327),72,1500)):
            while net < minute*60:
                torch.cuda.synchronize()
                t=time.monotonic()
                samples,std,_=collect(env,actor,32)
                frames=len(samples[0])
                if frames<4:
                    continue
                stats=update(actor,opt,samples,std,std_floor=1.10,lr_cap=CONFIG.lr)
                with torch.no_grad():
                    actor.std.clamp_(1.10,1.20)
                del samples,std
                torch.cuda.synchronize()
                dt=time.monotonic()-t
                net+=dt
                updates+=1
                if updates==1 or updates%25==0:
                    tail.save(out,"latest.pt",actor,opt,updates,net)
                tail.status(out,"training",update=updates,net_seconds=net,worlds=worlds,valid_frames=frames,
                    frames_per_s=frames/dt,reward_terms=env.totals.tolist(),resets=env.reset_counts.tolist(),
                    event_counts=env.event_totals.tolist(),sigma=actor.std.detach().tolist(),kl=stats["kl"],
                    eta_training_only=time.time()+max(0.,900-net))
            tail.save(out,f"minute_{minute:02d}.pt",actor,opt,updates,net)
            tail.status(out,"frozen_review",minute=minute,net_seconds=net,update=updates)
            result=tail.review(factory,[parent,actor],seeds,n,decisions_after_enable=horizon)
            tail.save_json(out/f"eval_{minute:02d}.json",dict(net_seconds=net,batches=result))
        tail.save(out,"final.pt",actor,opt,updates,net)
        env.e.close()
        tail.status(out,"complete",net_seconds=net,update=updates)


if __name__=="__main__":
    main()
