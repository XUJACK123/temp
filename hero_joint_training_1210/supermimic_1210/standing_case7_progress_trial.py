"""Review a continuous support-dependent ascent slowdown on fresh complete starts."""
import hashlib
import json

import numpy as np
import torch

from standing_baseline import metrics
from standing_case24_screen import save_json
from standing_case7_support_fit import SupportCheck
from standing_route_bank import matched_starts
from standing_selection import attach


class SupportProgress:
    """Use the fitted score as a bounded pace cue, leaving contact decisions unchanged."""
    def __init__(self,model,chosen,frames):
        self.model,self.chosen,self.frames=model,chosen,frames
        self.streak=torch.zeros_like(chosen,dtype=torch.long)
        self.first=torch.full_like(self.streak,-1)
        self.slow_frames=torch.zeros_like(self.streak)

    def __call__(self,h,y,tick):
        if tick<85 or tick>150:
            return 1.
        confidence=self.model(self.model.features(h,y))
        doubt=self.model.threshold-confidence
        safe_original=(y[:,22:24].amin(1)>.08)&(y[:,22:24].sum(1)>.45)
        uncertain=(doubt>0)&safe_original&self.chosen
        self.streak=torch.where(uncertain,self.streak+1,0)
        applies=self.streak>=self.frames
        self.first=torch.where(applies&(self.first<0),tick*10,self.first)
        self.slow_frames+=applies
        return 1.-.60*doubt.clamp(0,1)*applies


@torch.inference_mode()
def screen(out,actor,factory,ref,config,teacher,env_type,arm):
    root=out.parent
    metadata=json.loads((root/"case7_recheck/report.json").read_text())
    if not metadata["case7_passed"] or metadata["development_passed"] or metadata["physics"]!=config["physics"]:
        raise ValueError("Expected the preserved Case 7 branch and an open development gap")
    selected=root/"selective_fold/minute_15.pt"
    if hashlib.sha256(selected.read_bytes()).hexdigest()!=metadata["case7_sha256"]:
        raise ValueError("The validated Case 7 branch changed")
    file=root/"case7_route_bank/progress_cue_experiment.pt"
    device=next(actor.parameters()).device
    saved=torch.load(file,map_location=device,weights_only=True)
    if saved["physics"]!=config["physics"]:
        raise ValueError("Support pace cue does not match the frozen physics")
    state=saved["model"]
    model=SupportCheck(state["mean"],state["scale"]).to(device)
    model.load_state_dict(state,strict=True)
    model.eval()
    seed=561233
    torch.manual_seed(seed)
    attach(actor,selected,config["physics"])
    env=env_type(factory,72,seed,ref)
    try:
        teacher.configure(env,config)
        initial=matched_starts(env,arm,seed,replicates=2)
        actor.reset_episode()
        variant=(env.ids%2+env.ids//2)%2
        trace=teacher.SupportTrace(out)
        trace.begin(env)
        progress=SupportProgress(model,variant==1,saved["frames"])
        actor.second.ascent_progress_filter=progress
        poses=[]
        for tick in range(1501):
            trace.sample(env,(env.e.phase>0)&~env.done)
            poses.append(env.e.qpos.clone())
            if tick==1500 or bool(env.done.all()):
                break
            action=actor.actor(env.history.flatten(1))[0].tanh()
            env.step(action,1501)
        trace.finish(seed)
        qpos=torch.stack(poses,dim=1).cpu().numpy()
        np.savez_compressed(out/"replay.npz",qpos=qpos,**{f"initial_{k}":v for k,v in initial.items()})
        with np.load(out/f"seed_{seed}.npz") as physical:
            samples=physical["samples"]
        rows=[dict(case=i//2,group=int(variant[i]),seat=int(env.seat[i]),route=int(actor.route[i]),
                   cue_start_ms=int(progress.first[i]),slow_frames=int(progress.slow_frames[i]) if actor.route[i]==1 else 0,
                   **metrics(samples[i],qpos[i,:,:2])) for i in range(env.n)]
        save_json(out/"rows.json",rows)
    finally:
        if hasattr(actor.second,"ascent_progress_filter"):
            del actor.second.ascent_progress_filter
        env.e.close()
    split=[[r for r in rows if r["group"]==i] for i in (0,1)]
    baseline={r["case"]:r for r in split[0]}
    summary=[{f"s{t}":[sum(r["seat"]==seat and r["bounded_ms"]>=1000*t for r in group)
                      for seat in range(3)] for t in (1,3,10)} for group in split]
    applied=[r for r in split[1] if r["slow_frames"]]
    gain=sum(int(r["bounded_ms"]>=1000)-int(baseline[r["case"]]["bounded_ms"]>=1000) for r in applied)
    save_json(out/"report.json",dict(physics=config["physics"],seed=seed,original=summary[0],tested=summary[1],
                  pace_adjusted=len(applied),applied_s1_gain=gain,selected=False))
