"""Fit board-feedback gains on successful teacher trajectories and test a seated start."""

from itertools import product
from copy import deepcopy
import json

import numpy as np
import torch
from torch import nn

from train_pure_rl import save_json


def board_features(history, indices):
    frame = history[..., -32:]
    earlier = history[..., -96:-64]
    delta = frame - earlier
    return torch.cat((frame[...,indices], delta[..., :6], delta[...,9:19]), -1)


def training_paths(root, case=24):
    recovery = root / "early_recovery"
    switch = 26 if case == 24 else 7
    pattern = "validate_case_24_candidate_1_repeat_*" if case == 24 else "impact/validate_candidate_1_repeat_*"
    for folder in sorted(recovery.glob(pattern)):
        yield folder, 1, switch
    for run in json.loads((recovery / "dagger/collection.json").read_text())["runs"]:
        if run["case"] == case:
            folder = recovery / "dagger" / run["folder"]
            yield folder, 1, switch
            for pair in run["pairs"]:
                if pair["accepted"]:
                    yield folder, pair["expert"], pair["cut"]
    if case != 24:
        for path in (recovery / name / "results.json" for name in ("feedback_pulses_7", "learner_queries_7")):
            if not path.is_file():
                continue
            for run in json.loads(path.read_text())["resets"]:
                for v in run["accepted"]:
                    yield path.parent / run["folder"],v["lane"],v["start"]
        return
    for log in sorted((root / "suffix_24").rglob("fit.json")):
        for entry in json.loads(log.read_text())["records"]:
            folder = log.parent / f"collect_{entry['minute']}"
            yield folder, 1, 26
            for lane, lag in enumerate((1,3,6,12,24), 3):
                if lag in entry["rescue_lags"]:
                    yield folder, lane, entry["boundary_ms"]//10 + lag


def collect_feedback_pulses(run, root, seed, summarize):
    """Label successful teacher recoveries after signed hip, knee and wheel pulses."""
    out = root / "early_recovery/feedback_pulses_7"
    out.mkdir(exist_ok=False)
    report = dict(resets=[])
    directions = np.array([[1,0,0,-1,0,0], [0,1,0,0,-1,0], [0,0,1,0,0,1]])
    settings = [(None,0.,0.,False)] + [("closed",0.,0.,False,1.35,1.,98.)]*31
    for repeat, times in enumerate(((72,80,87,97,110),(75,85,93,108,135),(79,90,101,125,155)),1):
        pulses, pairs, labels = {}, {}, []
        for k,tick in enumerate(times):
            for j,(direction,sign) in enumerate(product(directions,(-1.,1.))):
                lane = 2+6*k+j
                pairs.setdefault(tick,[]).append((1,lane))
                for t in range(tick,tick+3):
                    pulses.setdefault(t,np.zeros((36,6),dtype=np.float32))[lane] = direction*sign*.025
                labels.append((lane,tick))
        folder = out / f"reset_{repeat}"
        run(folder,seed,7,7,settings,675,impact=[(0.,0.,0.)]+[(0.,.16,0.)]*31,
            paired_decisions=pairs,action_pulses=pulses)
        accepted = []
        with np.load(folder / f"seed_{seed}.npz") as raw:
            samples = raw["samples"]
            for lane,tick in labels:
                commands_resume = tick+3
                trace = np.concatenate((samples[7,:7],samples[1,7:tick],samples[lane,tick:]))
                trace[:commands_resume+1,-1] = 0
                stats = summarize(trace,np.zeros((len(trace),2)),7)
                if stats["stand_ms"] >= 1000:
                    accepted.append(dict(lane=lane,start=commands_resume,stand_ms=stats["stand_ms"]))
        report["resets"].append(dict(folder=folder.name,probed=len(labels),accepted=accepted))
        save_json(out / "results.json",report)


def restore_seated(folder, trial, prefix, late, config, refs):
    seed_model = torch.load(folder / trial["checkpoint"], map_location=refs.device,weights_only=True)
    if seed_model["physics"] != config["physics"]:
        raise ValueError("Different physics for the student under diagnosis")
    weights = seed_model["model"]
    def branch(name, start):
        fitted = {k:weights[f"{name}.{k}"] for k in ("center","gains","nominal","features")}
        return FeedbackPolicy(deepcopy(prefix),deepcopy(late),fitted,start)
    actor = SeatedPolicy(branch("first",26),branch("second",7),refs)
    actor.load_state_dict(weights)
    actor.first.settings = refs.new_tensor(seed_model["preserved_settings"])
    actor.second.settings = refs.new_tensor([seed_model["settings"]])
    if seed_model.get("early_adjustment") is not None:
        actor.second.early_adjustment = refs.new_tensor([seed_model["early_adjustment"]])
    return actor.eval()


def query_learner(run, actor, root, seed, summarize, source, bounded):
    out = root / "early_recovery/learner_queries_7"
    out.mkdir(exist_ok=False)
    report = dict(source=str(source),projection_start_ms=980 if bounded else None,resets=[])
    for repeat in range(1,4):
        actor.reset_episode()
        cuts = list(range(70,165,3))
        base = ("closed",0.,0.,False,1.35,1.,98.)
        settings = [(None,0.,0.,False)] + [base]*(2+len(cuts))
        windows = [(0,0),(0,0),(7,700)]+[(7,c) for c in cuts]
        pairs = {c:[(2,lane)] for lane,c in enumerate(cuts,3)}
        folder = out/f"reset_{repeat}"
        run(folder,seed,7,7,settings,675,student_windows=windows,paired_decisions=pairs,
            impact=[(0.,0.,0.)]+[(0.,.16,0.)]*(len(settings)-1))
        accepted = []
        with np.load(folder/f"seed_{seed}.npz") as archive:
            samples = archive["samples"]
            baseline = np.concatenate((samples[7,:7],samples[2,7:]))
            student = summarize(baseline,np.zeros((len(baseline),2)),7)
            for lane,cut in enumerate(cuts,3):
                trace = np.concatenate((baseline[:cut],samples[lane,cut:]))
                trace[:cut+1,-1] = 0
                stats = summarize(trace,np.zeros((len(trace),2)),7)
                if stats["stand_ms"]>=1000 and student["stand_ms"]<1000:
                    accepted.append(dict(lane=lane,start=cut,stand_ms=stats["stand_ms"]))
        report["resets"].append(dict(folder=folder.name,probed=len(cuts),student=student,accepted=accepted))
        save_json(out/"results.json",report)


def estimate(root, seed, summarize, last_tick=355, case=24):
    features = torch.tensor([*range(6), *range(9,31)])
    states, commands, masks = [], [], []
    current_folder = None
    for folder, lane, start in training_paths(root, case):
        if folder != current_folder:
            current_folder = folder
            record = torch.load(folder / "corrections.pt", weights_only=True)
            with np.load(folder / f"seed_{seed}.npz") as archive:
                samples = archive["samples"]
        first = record["sample_tick"]
        frames = samples[lane]
        if lane == 1:
            frames = np.concatenate((samples[case,:first], frames[first:]))
            if summarize(frames, np.zeros((len(frames),2)),case)["stand_ms"] < 1000:
                continue
        end = min(last_tick+1, record["history"].shape[1] + first)
        if start >= end:
            continue
        valid = torch.zeros(last_tick+1, dtype=torch.bool)
        valid[start:end] = record["live"][lane,start-first:end-first]
        x = torch.zeros(last_tick+1,len(features)+16)
        u = torch.zeros(last_tick+1,6)
        x[start:end] = board_features(record["history"][lane,start-first:end-first], features)
        u[start:end] = record["actions"][lane,start-first:end-first]
        states.append(x)
        commands.append(u)
        masks.append(valid)
    x, u, m = torch.stack(states).double(), torch.stack(commands).double(), torch.stack(masks)
    count = m.sum(0)
    if count[26 if case == 24 else 7:].min() < 2:
        raise RuntimeError("Missing teacher feedback coverage")
    w = m[:,:,None]
    center = (x*w).sum(0)/count.clamp_min(1)[:,None]
    nominal = (u*w).sum(0)/count.clamp_min(1)[:,None]
    dx, du = (x-center)*w, (u-nominal)*w
    # Center within each control tick before borrowing neighboring samples.
    xx = dx.transpose(0,1).transpose(1,2) @ dx.transpose(0,1)
    xu = dx.transpose(0,1).transpose(1,2) @ du.transpose(0,1)
    gains = []
    for tick in range(last_tick+1):
        window = slice(max(0,tick-8),tick+9)
        gram = xx[window].sum(0)
        penalty = gram.diag().clamp_min(1e-3)*.025 + 2e-5
        gains.append(torch.linalg.solve(gram + penalty.diag(), xu[window].sum(0)))
    return dict(center=center.float(), nominal=nominal.float(), gains=torch.stack(gains).float(),
                features=features, counts=count)


class FeedbackPolicy(nn.Module):
    def __init__(self, prefix, late, fitted, start_tick=26):
        super().__init__()
        self.prefix = prefix
        self.late = late
        self.start_tick = start_tick
        self.project_after_rebound = None
        self.early_adjustment = None
        for name in ("center","nominal","gains","features"):
            self.register_buffer(name, fitted[name])
        self.reset_episode()

    def reset_episode(self):
        self.tick = 0
        self.late.reset_episode()

    def copy_episode_lanes(self, source, targets):
        if self.late.hidden is not None:
            self.late.hidden[:,targets] = self.late.hidden[:,source].clone()

    def actor(self, history):
        tick = self.tick
        self.tick += 1
        late, velocity = self.late.actor(history)
        if tick < self.start_tick:
            return self.prefix.actor(history)
        if tick >= len(self.nominal):
            return late, velocity
        gain_scale, end, fade = self.settings.T
        if len(end) not in (1,len(history)):
            raise ValueError("Invalid screening batch")
        delta = board_features(history, self.features) - self.center[tick]
        nominal = self.nominal[tick]
        extra = 0.
        if self.early_adjustment is not None and 70 <= tick < 170:
            tuning = self.early_adjustment
            stage = int(tick >= 85) + int(tick >= 98) + int(tick >= 115)
            gain_scale = gain_scale + tuning[:,stage]
            dx = (self.center[tick+1]-self.center[tick-1])*.5
            du = (self.nominal[tick+1]-self.nominal[tick-1])*.5
            offset = ((delta[:,:16] @ dx[:16]) / (dx[:16].square().sum()+1e-5)).clamp(-2.,2.)*tuning[:,4]
            nominal = nominal + offset[:,None]*du
            delta = delta-offset[:,None]*dx
            rate = (4*delta[:,1]+3*delta[:,3]).clamp(-2.,2.)
            hip,knee,wheel = (tuning[:,5:]*rate[:,None]).unbind(1)
            extra = torch.stack((hip,knee,wheel,-hip,-knee,wheel),1)
        local = nominal + (gain_scale[:,None]*(delta @ self.gains[tick])+extra).clamp(-.4,.4)
        fraction = ((tick-end+fade)/fade).clamp(0.,1.)[:,None]
        handoff = getattr(self, "handoff", None)
        if handoff is not None:
            fraction = handoff(history, tick, fraction)
        cmd = local.clamp(-1.,1.).lerp(late.tanh(), fraction)
        if self.project_after_rebound is not None and tick >= 98:
            cmd = self.project_after_rebound(history,cmd,None,tick)
        return cmd.clamp(-.9999999,.9999999).atanh(), velocity


class SeatedPolicy(nn.Module):
    def __init__(self, first, second, reference_history):
        super().__init__()
        self.first, self.second = first, second
        self.register_buffer("prototypes", self.pose(reference_history))
        self.reset_episode()

    @staticmethod
    def pose(history):
        frame = history[:, -32:]
        return torch.cat((frame[:,3:6], frame[:,9:13]), 1)

    def reset_episode(self):
        self.first.reset_episode()
        self.second.reset_episode()
        self.route = None

    def copy_episode_lanes(self, source, targets):
        self.first.copy_episode_lanes(source,targets)
        self.second.copy_episode_lanes(source,targets)
        if self.route is not None:
            self.route[targets] = self.route[source].clone()

    def actor(self, history):
        if self.route is None:
            nearest = torch.cdist(self.pose(history), self.prototypes).argmin(1)
            mapping = getattr(self, "prototype_routes", None)
            self.route = nearest if mapping is None else mapping[nearest]
            override = getattr(self, "route_override", None)
            if override is not None:
                self.route = override(self.pose(history), self.route)
        a,v = self.first.actor(history)
        correction=getattr(self,"standing_correction",None)
        if correction is not None:
            adjustment=correction(history,self.first.tick-1)
            corrected=(a.tanh()+adjustment).clamp(-.9999999,.9999999).atanh()
            a=torch.where(adjustment==0,a,corrected)
        b,_ = self.second.actor(history)
        return torch.where(self.route[:,None]==0, a,b),v


@torch.inference_mode()
def experiment(factory, ref, config, prefix, late, root, seed, env_type, teacher, arm,
               duplicate_lane, summarize, evaluate, late_path, refine=False, preserve=None):
    case = 7 if preserve is not None else 24
    folder_7 = "local_feedback_7_augmented" if (root/"early_recovery/feedback_pulses_7/results.json").is_file() else "local_feedback_7"
    if (root/"early_recovery/learner_queries_7/results.json").is_file():
        folder_7 = "local_feedback_7_on_policy"
    output = root / (folder_7 if case==7 else "local_feedback_24_refined" if refine else "local_feedback_24")
    output.mkdir(exist_ok=False)
    fitted = estimate(root, seed, summarize, last_tick=1249 if case==7 else 355, case=case)
    device = next(late.parameters()).device
    local = FeedbackPolicy(prefix, late, fitted, 7 if case==7 else 26).to(device).eval()
    actor = local
    if preserve is not None:
        checkpoint, refs = preserve
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        if state["physics"] != config["physics"]:
            raise ValueError("Preserved controller uses different physics")
        first = FeedbackPolicy(deepcopy(prefix), deepcopy(late), state["model"]).to(device)
        first.load_state_dict(state["model"])
        first.settings = torch.tensor([state["settings"]],device=device)
        actor = SeatedPolicy(first,local,refs.to(device)).to(device).eval()
    candidates = list(product((0.,.5,1.,1.5), (125,175,225,300), (2.,12.)))
    if refine:
        candidates = list(product((.96,1.,1.04),(205,215,225,235),(8.,12.,20.)))
    if case == 7:
        candidates = list(product((0.,.5,.85,1.,1.15,1.5),(225,300,1500),(2.,12.)))
    adaptive = case==7 and folder_7 == "local_feedback_7_on_policy"
    rng = np.random.default_rng(75197)
    scale = np.array([.3,.3,.35,.3,.5,.035,.04,.09])
    def population(center, spread, elites):
        draw = np.clip(rng.normal(center,spread,(36-len(elites),8)),-2*scale,2*scale)
        return np.vstack((elites,draw)).tolist()
    if adaptive:
        candidates = population(np.zeros(8),scale,[np.zeros(8)])
    def set_candidate(values):
        settings = torch.tensor(values,device=device,dtype=torch.float32)
        if adaptive:
            local.early_adjustment = settings
            local.settings = settings.new_tensor([[1.,1500.,2.]])
        else:
            local.settings = settings
    screens = []
    def screen(repeat):
        env = env_type(factory, 36, seed, ref)
        try:
            return screen_env(env,repeat)
        finally:
            env.e.close()
    def screen_env(env, repeat):
        teacher.configure(env, config)
        arm(env,seed)
        duplicate_lane(env, env.ids[case:case+1], env.ids[env.ids != case])
        actor.reset_episode()
        order = [(lane + 11*(repeat-1)) % len(candidates) for lane in range(env.n)]
        set_candidate([candidates[i] for i in order])
        folder = output / f"screen_{repeat}"
        trace = teacher.SupportTrace(folder)
        trace.begin(env)
        for tick in range(600):
            trace.sample(env, (env.e.phase>0) & ~env.done)
            env.step(actor.actor(env.history.flatten(1))[0].tanh(),601)
            if bool(env.done.all()):
                break
        trace.sample(env, (env.e.phase>0) & ~env.done)
        trace.finish(seed)
        with np.load(folder / f"seed_{seed}.npz") as archive:
            samples = archive["samples"]
            return [dict(settings=setting, **summarize(samples[order.index(i)],np.zeros((samples.shape[1],2)),case))
                    for i,setting in enumerate(candidates)]
    def rank(i):
        rows = [r[i] for r in screens]
        return (sum(r["stand_ms"] >= 1000 for r in rows), np.median([r["stand_ms"] for r in rows]),
                sum(r["stand_ms"] for r in rows),sum(r["controlled_high_ms"] for r in rows),
                min(r["peak_mm"] for r in rows))
    generations = []
    for generation in range(3 if adaptive else 1):
        screens = []
        for repeat in range(2 if adaptive else 3 if refine else 1):
            screens.append(screen(3*generation+repeat+1))
            save_json(output/"screens.json",dict(resets=screens,previous=generations))
        if adaptive and generation < 2:
            generations.append(screens)
            elite = np.asarray([candidates[i] for i in sorted(range(36),key=rank,reverse=True)[:6]])
            candidates = population(elite.mean(0),np.maximum(elite.std(0),scale*.25),elite)
    report = dict(trials=[], min_examples=int(fitted["counts"][local.start_tick:].min()))
    for i in sorted(range(len(candidates)),key=rank,reverse=True)[:3 if refine else 1]:
        setting = candidates[i]
        set_candidate([setting])
        trial = dict(settings=setting, independent=[])
        report["trials"].append(trial)
        torch.save(dict(physics=config["physics"], model=actor.state_dict(), settings=local.settings[0].tolist(),
                        early_adjustment=setting if adaptive else None,
                        late_source=str(late_path), preserved_settings=actor.first.settings.tolist() if case==7 else None),
                   output/f"candidate_{i}.pt")
        trial["checkpoint"] = f"candidate_{i}.pt"
        for repeat in range(3):
            trial["independent"].append(evaluate(factory,ref,actor,output/f"floor_{i}_{repeat+1}"))
            if case == 7:
                trial.setdefault("routes", []).append(actor.route[[24,7]].tolist())
            save_json(output/"result.json",report)
        required = (0,1) if case==7 else (0,)
        if all(sum(r[j]["stand_ms"] >= 1000 for r in trial["independent"])>=2 for j in required):
            if case==7:
                report["development"] = evaluate(factory,ref,actor,output/f"development_{i}",world_seed=530001,horizon=1500)
                save_json(output/"result.json",report)
            break
