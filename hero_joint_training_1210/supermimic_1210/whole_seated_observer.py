"""Board-only state estimation for the identified seated-balance feedback law."""

import torch
from torch import nn

from itertools import product
import numpy as np
from train_pure_rl import save_json


def collect(run, student, directory, seed):
    directory.mkdir(exist_ok=False)
    base = ("closed",0.,0.,False,1.35,1.,98.)
    records = []
    for repeat in range(4):
        # Include teacher, learner, and learner departures at different phases.
        windows = [(0,0),(0,0),(7,1100)]
        for start in (72,81,87,94,103,115,132,157):
            for length in (3,8,18,40):
                windows.append((start+repeat,start+length+repeat))
        student.reset_episode()
        folder = directory / f"reset_{repeat+1}"
        rows = run(folder,seed,7,7,[(None,0.,0.,False)]+[base]*(len(windows)-1),
                   1100,student_windows=windows,impact=[(0.,0.,0.)]+[(0.,.16,0.)]*(len(windows)-1),
                   record_estimator_targets=True)
        records.append(dict(folder=folder.name,standing=sum(r["stand_ms"]>=1000 for r in rows),teacher=rows[1]))
        save_json(directory/"collection.json",dict(resets=records))


class StateObserver(nn.Module):
    def __init__(self, features, targets):
        super().__init__()
        self.register_buffer("x_mean",features.mean(0))
        self.register_buffer("x_std",features.std(0).clamp_min(.01))
        self.register_buffer("y_mean",targets.mean(0))
        self.register_buffer("y_std",targets.std(0).clamp_min(.005))
        self.linear = nn.Linear(features.shape[1],targets.shape[1])
        self.residual = nn.Sequential(nn.Linear(features.shape[1],160),nn.SiLU(),nn.Linear(160,128),
                                      nn.SiLU(),nn.Linear(128,targets.shape[1]))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def scaled(self,x):
        x = ((x-self.x_mean)/self.x_std).clamp(-20,20)
        return self.linear(x)+self.residual(x)

    def forward(self,x):
        return self.scaled(x)*self.y_std+self.y_mean


def observer_batch(folder,device,window=None):
    record = torch.load(folder/"corrections.pt", map_location="cpu",weights_only=True)
    y = record["estimator_targets"].clone()
    # The controller refers pose to its own capture origin. Absolute world coordinates cancel.
    y[:,:,(0,1,7)] -= y[:,:1,(0,1,7)].clone()
    live = record["live"].bool()
    if window is not None:
        ticks = torch.arange(live.shape[1])+record["sample_tick"]
        live = live & (ticks>=window[0]) & (ticks<window[1])
    return record["history"][live].to(device), y[live].to(device)


def fit_observer(directory,device):
    import json

    rows = json.loads((directory/"collection.json").read_text())["resets"]
    if len(rows)!=4:
        raise ValueError("Incomplete physical observer recordings")
    train = [observer_batch(directory / row["folder"],device) for row in rows[:3]]
    x,y = [torch.cat(col) for col in zip(*train)]
    valid_x,valid_y = observer_batch(directory/rows[3]["folder"],device)
    torch.manual_seed(71257)
    model = StateObserver(x,y).to(device)
    z = ((x-model.x_mean)/model.x_std).clamp(-20,20)
    target = (y-model.y_mean)/model.y_std
    with torch.no_grad():
        gram = z.T @ z + torch.eye(z.shape[1], device=device)*10.
        model.linear.weight.copy_(torch.linalg.solve(gram,z.T @ target).T)
        model.linear.bias.zero_()
    opt = torch.optim.AdamW(model.parameters(),lr=2e-4)
    best_loss, reports = float("inf"), []
    for update in range(1,3001):
        ix = torch.randint(len(x),(512,),device=device)
        err = model.scaled(x[ix])-target[ix]
        loss = nn.functional.smooth_l1_loss(err,torch.zeros_like(err),beta=.25)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step()
        if update % 500 == 0:
            with torch.no_grad():
                errors = torch.cat([(model(a)-b).abs() for a,b in zip(valid_x.split(4096),valid_y.split(4096))])
                score = float((errors/model.y_std).mean())
                reports.append(dict(update=update,mean_scaled_mae=score,mae=errors.mean(0).tolist()))
                if score < best_loss:
                    best_loss=score
                    torch.save(model.state_dict(),directory/"observer.pt")
    model.load_state_dict(torch.load(directory/"observer.pt",map_location=device,weights_only=True))
    windows = []
    with torch.no_grad():
        for start,end in ((70,85),(85,100),(100,140),(140,200),(200,350)):
            a,b = observer_batch(directory/rows[3]["folder"],device,(start,end))
            if len(a):
                prediction = torch.cat([model(batch) for batch in a.split(4096)])
                windows.append(dict(start=start,end=end,frames=len(a),mae=(prediction-b).abs().mean(0).tolist(),
                                    support_agreement=float(((prediction[:,27]>.5)==(b[:,27]>.5)).float().mean())))
    save_json(directory/"observer_fit.json",dict(training_frames=len(x),held_reset_frames=len(valid_x),reports=reports,
                                                  held_windows=windows))
    return model.eval()


class EstimatedPlant:
    """Matrix-feedback interface in estimated coordinates, rebuilt from board observations each tick."""
    def __init__(self, y):
        self.e = self
        self.n = len(y)
        self.device = y.device
        self.tensor = y.new_tensor
        self.qpos = y.new_zeros((len(y),13))
        self.qvel = y.new_zeros((len(y),12))
        self.update(y)

    def update(self,y):
        self.y = y
        self.qpos[:,:2] = y[:,:2]
        self.qpos[:,(7,8,10,11)] = y[:,11:15]
        self.qvel[:,:3] = y[:,2:5]
        self.qvel[:,3:6] = y[:,8:11]
        self.qvel[:,(6,7,9,10)] = y[:,15:19]
        self.qvel[:,(8,11)] = y[:,19:21]

    def angles(self,_):
        return self.y[:,5:8]

    def _clearance(self):
        return self.y[:,21]

    def _contact_values(self):
        return self.y[:,22:24].clamp_min(0),None,None


class ObserverPolicy(nn.Module):
    def __init__(self, original, prefix, observer, nominal, poses, recipe, law):
        super().__init__()
        self.original,self.prefix,self.observer = original,prefix,observer
        self.register_buffer("nominal",nominal)
        self.register_buffer("recipe",recipe)
        self.poses,self.law = poses,law
        self.projection = law.policy_action_projection(original)
        self.reset_episode()

    def reset_episode(self):
        self.tick,self.plant,self.previous = 0,None,None

    def copy_episode_lanes(self, source, targets):
        if self.previous is not None:
            self.previous[targets] = self.previous[source].clone()
        if self.plant is None:
            return
        for owner, names in (
            (self, ("active", "enter_tick", "reanchored")),
            (self.plant, ("y", "qpos", "qvel")),
            (self.ascent, ("origin",)),
            (self.capture, ("enabled", "origin", "origin_xy", "previous_goal", "stage")),
        ):
            for name in names:
                value = getattr(owner, name)
                value[targets] = value[source].clone()

    def actor(self,h):
        t = self.tick
        self.tick += 1
        normal,vel = self.original.actor(h)
        if t < 7:
            logits,vel = self.prefix.actor(h)
            self.previous = logits.tanh()
            return logits,vel
        if t < 70:
            cmd = self.nominal[t].expand(len(h),-1)
            correction = getattr(self, "fold_correction", None)
            if correction is not None:
                cmd = cmd + correction(h, t)
        else:
            y = self.observer(h)
            if t == 70:
                self.plant = EstimatedPlant(y)
                self.active = torch.zeros(len(h),device=h.device,dtype=torch.bool)
                self.enter_tick = torch.zeros_like(self.active,dtype=torch.long)
                self.reanchored = self.active.clone()
                self.ascent = self.law.AscentFeedback(self.plant,*self.poses,y[:,(0,1,7)].clone())
                self.capture = self.law.CaptureBalance(self.plant,*self.poses,[(1.2,11.,65.,-12.)]*len(h),self.active)
            else:
                self.plant.update(y)
            base = normal.tanh()
            if t-70 < len(self.recipe):
                base = self.law.apply_recipe(self.plant,self.ascent,base,self.previous,self.recipe[t-70].expand(len(h),-1))
            start_at,recenter_at,wheel_gain = self.settings.T
            support = y[:,27] > .5
            tilt,rate,height = y[:,5:7],y[:,8:10],y[:,21]
            ready = self.law.ready_for_ascent(support,height,tilt,rate,y[:,4])
            enter = ~self.active & torch.where(start_at < 0,ready,t==start_at)
            self.capture.arm_lanes(enter,y[:,:21],height)
            self.enter_tick = torch.where(enter,t,self.enter_tick)
            rec = self.active & ~self.reanchored & (t>=recenter_at) & support & (height>=.04)
            rec &= (tilt.abs().amax(1)<.24) & (rate.abs().amax(1)<2.2)
            self.capture.arm_lanes(rec,y[:,:21],height)
            self.reanchored |= rec
            progress_filter = getattr(self,"ascent_progress_filter",None)
            progress = progress_filter(h,y,t) if progress_filter is not None else 1.
            cmd = self.capture.step(base,torch.where(self.active,t-self.enter_tick,0),wheel_feedback_scale=wheel_gain,
                                    progress_scale=progress,measurement=y[:,:21])
            cmd = self.projection(h,cmd,None,t)
            if 85<=t<=97:
                risk = torch.maximum(((-rate[:,1]-1)/3).clamp(0,1),((y[:,4]-.08)/.45).clamp(0,1))
                knee = .16 * min(1.,(98-t)/4)*risk
                cmd[:,1] += knee
                cmd[:,4] -= knee
        self.previous = cmd.clamp(-1.,1.)
        return self.previous.clamp(-.9999999,.9999999).atanh(),vel


@torch.no_grad()
def validate_law(policy, folder, device, *, inferred=False):
    record = torch.load(folder/"corrections.pt",map_location=device,weights_only=True)
    truth = record["estimator_targets"][1]
    class RecordedMeasurements(nn.Module):
        def forward(self, h):
            i = policy.tick-1-record["sample_tick"]
            return truth[i:i+1]
    learned = policy.observer
    try:
        if not inferred:
            policy.observer = RecordedMeasurements()
        policy.settings = truth.new_tensor([[-1.,98.,1.35]])
        policy.reset_episode()
        policy.tick = record["sample_tick"]
        observed = record["history"][1]
        errors = []
        capture_tick, recenter_tick = None,None
        for i in range(min(420,len(observed))):
            if not bool(record["live"][1,i]):
                break
            cmd = policy.actor(observed[i:i+1])[0].tanh()[0]
            errors.append((cmd-record["actions"][1,i]).abs())
            if policy.plant is not None:
                if capture_tick is None and bool(policy.active[0]):
                    capture_tick = i+record["sample_tick"]
                if recenter_tick is None and bool(policy.reanchored[0]):
                    recenter_tick = i+record["sample_tick"]
        err = torch.stack(errors)
        return dict(frames=len(err),capture_tick=capture_tick,recenter_tick=recenter_tick,
                    max_by_channel=err.amax(0).tolist(),mean_by_channel=err.mean(0).tolist(),
                    first_delta_002=next((i+record["sample_tick"] for i,v in enumerate(err.amax(1).tolist()) if v>.02),None))
    finally:
        policy.observer = learned
        policy.reset_episode()


def evaluate_observer(combined, folder, factory, ref, config, seed, teacher, env_type, arm, duplicate_lane,
                      summarize, evaluate, source):
    local = combined.second
    device = next(local.parameters()).device
    out = folder/"policy"
    out.mkdir(exist_ok=False)
    selected = list(product((-1.,83.,85.,87.),(96.,98.,101.),(1.1,1.35,1.55)))
    trials = [[] for _ in selected]
    parity = [dict(truth=validate_law(local,folder/f"reset_{i}",device),
                   estimated=validate_law(local,folder/f"reset_{i}",device,inferred=True)) for i in range(1,5)]
    save_json(out/"law_parity.json",dict(resets=parity))
    with torch.inference_mode():
        for repeat in range(3):
            env = env_type(factory,36,seed,ref)
            try:
                teacher.configure(env,config)
                arm(env,seed)
                duplicate_lane(env,env.ids[7:8],env.ids[env.ids !=7])
                combined.reset_episode()
                order = [(i+11*repeat)%36 for i in range(36)]
                local.settings = env.e.tensor([selected[i] for i in order])
                output = out/f"screen_{repeat+1}"
                trace = teacher.SupportTrace(output)
                trace.begin(env)
                for tick in range(650):
                    trace.sample(env,(env.e.phase>0)&~env.done)
                    env.step(combined.actor(env.history.flatten(1))[0].tanh(),651)
                    if bool(env.done.all()):
                        break
                trace.sample(env,(env.e.phase>0)&~env.done)
                trace.finish(seed)
                with np.load(output/f"seed_{seed}.npz") as f:
                    samples=f["samples"]
                    for lane,i in enumerate(order):
                        trials[i].append(summarize(samples[lane],np.zeros((samples.shape[1],2)),7))
            finally:
                env.e.close()
        report=dict(screen=trials,settings=selected,checks=[],source=str(source))
        def rank(rows):
            return (sum(r["stand_ms"]>=1000 for r in rows),np.median([r["stand_ms"] for r in rows]),
                    sum(r["stand_ms"] for r in rows),sum(r["controlled_high_ms"] for r in rows))
        for i in sorted(range(36),key=lambda i:rank(trials[i]),reverse=True)[:3]:
            local.settings=torch.tensor([selected[i]],device=device)
            row=dict(settings=selected[i],independent=[])
            report["checks"].append(row)
            row["checkpoint"]=f"candidate_{i}.pt"
            torch.save(dict(physics=config["physics"],model=combined.state_dict(),settings=selected[i],
                            first_settings=combined.first.settings.tolist(),poses=local.poses,source=str(source)),
                       out/row["checkpoint"])
            for repeat in range(3):
                row["independent"].append(evaluate(factory,ref,combined,out/f"floor_{i}_{repeat+1}"))
                save_json(out/"result.json",report)
            if all(sum(r[j]["stand_ms"]>=1000 for r in row["independent"])>=2 for j in (0,1)):
                report["development"]=evaluate(factory,ref,combined,out/"development",world_seed=530001,horizon=1500)
                save_json(out/"result.json",report)
                break
