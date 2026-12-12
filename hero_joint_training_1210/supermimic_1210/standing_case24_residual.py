"""Paired physical screen for bounded coupled Case 24 feedback."""
import json

import torch

from standing_case24_screen import Case24HeightHold, outcomes, run_batch, save_json


# [wheel angle/rate feedback amplitude, hip feedback amplitude, enable height feedback].
VARIANTS = {
    "legacy": (0., 0., 0.),
    "height": (0., 0., 1.),
    "wheel_negative": (-.055, 0., 0.),
    "wheel_positive": (.055, 0., 0.),
    "hip_negative": (0., -.045, 0.),
    "hip_positive": (0., .045, 0.),
    "wheel_negative_hip_negative": (-.055, -.045, 0.),
    "wheel_negative_hip_positive": (-.055, .045, 0.),
    "wheel_positive_hip_negative": (.055, -.045, 0.),
    "wheel_positive_hip_positive": (.055, .045, 0.),
    "height_hip_negative": (0., -.045, 1.),
    "height_hip_positive": (0., .045, 1.),
}


class CoupledResidual:
    """Use onboard pitch and pitch rate with bounded common wheel and mirrored hip corrections."""
    def __init__(self, env, actor, group, control, variants):
        self.actor = actor
        self.parameters = env.e.tensor([VARIANTS[n] for n in variants])[group]
        self.height = Case24HeightHold(env,torch.where(group!=0,1,0),actor.second.observer,control,.165)
        self.started = self.height.started

    def delta(self, history, action, tick):
        plant = self.actor.second.plant
        if plant is None:
            return torch.zeros_like(action)
        estimate = plant.y
        height = self.height.delta(history,action,tick,estimate)
        self.started = self.height.started
        rate = history[:,-31]*4
        error = ((estimate[:,6]+.12*rate)/.15).clamp(-1,1)
        steer = error*self.height.weight
        wheel = steer*self.parameters[:,0]
        hip = steer*self.parameters[:,1]
        delta = torch.stack((hip,torch.zeros_like(hip),wheel,-hip,torch.zeros_like(hip),wheel),dim=1)
        return (delta+height*self.parameters[:,2:]).clamp(-.10,.10)


def checks(folder,actor,factory,ref,config,teacher,env_type,arm,seed,data,names,offset_scale):
    file = folder/"rows.json"
    rows = json.loads(file.read_text()) if file.exists() else run_batch(
        folder,folder.parent,actor,factory,ref,config,teacher,env_type,arm,seed,data,"coupled_residual",
        count=12*len(names),grid_arms=len(names),offset_scale=offset_scale,
        control_grid=lambda env,actor,group,control: CoupledResidual(env,actor,group,control,names))
    controls = {r["pair"]:r for r in rows if r["group"]==0}
    result = {}
    for i,name in enumerate(names):
        group = [row for row in rows if row["group"]==i]
        if len(group)!=12:
            raise ValueError(f"{name} must have twelve complete starts")
        changed = [r for r in group if r["first_correction_ms"] is not None]
        gained = {f"corrected_pair_s{t}_gain":sum(int(r["bounded_ms"]>=1000*t)-
                  int(controls[r["pair"]]["bounded_ms"]>=1000*t) for r in changed) for t in (1,3)}
        result[name] = dict(**outcomes(group),best_ms=max(r["bounded_ms"] for r in group),
                            active=len(changed),**gained)
    return result


def improved(results):
    base = results["legacy"]
    candidates = [n for n,r in results.items() if n!="legacy" and r["entered"]>=base["entered"] and
                  r["guards"]<=base["guards"] and any(r[f"s{t}"]>=base[f"s{t}"]+2 and
                                                       r[f"corrected_pair_s{t}_gain"]>0 for t in (1,3))]
    return sorted(candidates,key=lambda n:tuple(results[n][k] for k in ("s3","s1","recovered")),reverse=True)


def experiment(folder,actor,factory,ref,config,teacher,env_type,arm,seed,data):
    previous = json.loads((folder/"high_capture.json").read_text())
    if previous["physics"]!=config["physics"] or previous["chosen"] is not None:
        raise ValueError("Run the identification and frozen coupled-handoff screening first")
    args = (actor,factory,ref,config,teacher,env_type,arm,seed,data)
    first = checks(folder/"coupled_grid",*args,tuple(VARIANTS),1.)
    picks = improved(first)[:2]
    report = dict(physics=config["physics"],seed=seed,design=VARIANTS,screen=first,
                  advanced_to_confirmation=picks,chosen=None)
    save_json(folder/"coupled_grid.json",report)
    if picks:
        # Compare complete seated starts again. Contracted historical offsets
        # supply different initial cases without changing the plant.
        report["confirmation"] = checks(folder/"coupled_confirmation",*args,("legacy",*picks),.67)
        selected = improved(report["confirmation"])
        if selected:
            report["chosen"] = selected[0]
        save_json(folder/"coupled_grid.json",report)


class ReplayCollection(CoupledResidual):
    """Collect measured high-phase response to small, independently signed actions."""
    def __init__(self, env, actor, group, control):
        super().__init__(env,actor,group,control,("legacy","wheel_positive","wheel_positive"))
        self.group = group
        generator = torch.Generator(device=group.device).manual_seed(633311)
        self.signs = (2*torch.randint(2,(len(group),20,3),generator=generator,device=group.device)-1).float()

    def delta(self, history, action, tick):
        nominal = super().delta(history,action,tick)
        age_ms = tick*10-self.started
        block = torch.div(age_ms.clamp_min(0),40,rounding_mode="floor").clamp_max(self.signs.shape[1]-1)
        sign = self.signs[torch.arange(len(block),device=block.device),block]
        hip,knee,wheel = (sign*sign.new_tensor([.022,.018,.024])).unbind(1)
        pulse = torch.stack((hip,knee,wheel,-hip,-knee,wheel),dim=1)
        active = (self.group==2)&(self.started>=0)&(age_ms<800)
        return (nominal+pulse*(active*self.height.weight)[:,None]).clamp(-.10,.10)


def collect_high_balance(folder,actor,factory,ref,config,teacher,env_type,arm,seed,data):
    result = json.loads((folder/"coupled_grid.json").read_text())
    if result["physics"]!=config["physics"] or result["chosen"] is not None:
        raise ValueError("Recovery collection applies when the coupled screen needs more data")
    target = folder/"high_balance_bank"
    path = target/"rows.json"
    rows = json.loads(path.read_text()) if path.exists() else run_batch(
        target,folder,actor,factory,ref,config,teacher,env_type,arm,seed,data,"high_balance_bank",
        count=108,grid_arms=3,offset_scale=.82,control_grid=ReplayCollection,record_full=True)
    groups = {}
    for i,name in enumerate(("legacy","wheel_positive","wheel_positive_explored")):
        batch = [r for r in rows if r["group"]==i]
        phase = [r for r in batch if r["grid_start_ms"]>=0]
        groups[name] = dict(**outcomes(batch),n=len(batch),high_phase_frames=sum(
            max(0,(min(r["first_guard_ms"] or 15000,r["grid_start_ms"]+800)-r["grid_start_ms"])//10) for r in phase),
            demonstration_lanes=[r["lane"] for r in batch if r["bounded_ms"]>=3000],
            stage_counts={stage:sum(r["stage"]==stage for r in batch) for stage in sorted({r["stage"] for r in batch})})
    save_json(folder/"high_balance_bank.json",dict(physics=config["physics"],seed=seed,n=len(rows),groups=groups,
        board_action="high_balance_bank/board_action.npz",trajectory="high_balance_bank/replay.npz"))


class HighRateCorrection(CoupledResidual):
    """Inject hip damping only when an already supported posture approaches excessive pitch rate."""
    def __init__(self,env,actor,group,control,hip_slope):
        super().__init__(env,actor,group,control,("legacy","wheel_positive","legacy","wheel_positive"))
        self.group = group
        self.hip_slope = hip_slope

    def delta(self,history,action,tick):
        nominal = super().delta(history,action,tick)
        plant = self.actor.second.plant
        if plant is None:
            return nominal
        y = plant.y
        rate = history[:,-31]*4
        supported = (y[:,21]>=.144)&(y[:,27]>.5)&(y[:,22:24].amin(1)>=.10)
        near_upright = y[:,5:7].abs().amax(1)<.14
        active = (self.group>=2)&supported&near_upright
        excessive = (rate.abs()-.26).clamp_min(0)*rate.sign()
        hip = (-.65*excessive/self.hip_slope).clamp(-.035,.035)*self.height.weight*active
        result = nominal.clone()
        result[:,0] += hip
        result[:,3] -= hip
        return result.clamp(-.10,.10)


def screen_rate_correction(folder,actor,factory,ref,config,teacher,env_type,arm,seed,data):
    fit = json.loads((folder/"high_balance_bank/response_fit.json").read_text())
    pitch = fit["targets"]["delta_pitch_rate"]
    hip = pitch["local_slope_per_normalized_action"]["hips"]
    if fit["physics"]!=config["physics"] or hip>=-1. or pitch["mae_with_applied_residual"]>=(
            .95*pitch["mae_without_applied_residual"]):
        raise ValueError("The held-out Case 24 data do not support the proposed local pitch response")
    test = folder/"rate_correction"
    path = test/"rows.json"
    rows = json.loads(path.read_text()) if path.exists() else run_batch(
        test,folder,actor,factory,ref,config,teacher,env_type,arm,seed,data,"rate_correction",
        count=48,grid_arms=4,offset_scale=.55,
        control_grid=lambda env,actor,group,control: HighRateCorrection(env,actor,group,control,hip))
    controls = {r["pair"]:r for r in rows if r["group"]==0}
    result = {}
    for i,name in enumerate(("legacy","wheel_positive","hip_when_needed","wheel_and_hip_when_needed")):
        group = [r for r in rows if r["group"]==i]
        if len(group)!=12:
            raise ValueError(f"{name} must have twelve complete starts")
        active = [r for r in group if r["first_correction_ms"] is not None]
        result[name] = dict(**outcomes(group),best_ms=max(r["bounded_ms"] for r in group),active=len(active),
            **{f"corrected_pair_s{t}_gain":sum(int(r["bounded_ms"]>=1000*t)-
                int(controls[r["pair"]]["bounded_ms"]>=1000*t) for r in active) for t in (1,3)})
    ordered = improved(result)
    save_json(folder/"rate_correction.json",dict(physics=config["physics"],hip_slope=hip,groups=result,
                                                chosen=ordered[0] if ordered else None))
