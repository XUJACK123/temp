"""Select independent feedback heads by complete-reset physical outcomes."""
import hashlib
import json
from pathlib import Path
import torch
from standing_baseline import evaluate_parent
from standing_feedback import FoldCorrection, StandingCorrection, SelectiveFoldCorrection, LatchedStandingCorrection


@torch.inference_mode()
def zero_parity(out,source,actor):
    from io import BytesIO
    device=next(actor.parameters()).device
    data=torch.load(source/"confirmation/floor_6/commands.pt",weights_only=True)
    # The logged starts include both router branches and continue through late standing.
    observations=data["history"][:,:420].to(device)
    def replay():
        actor.reset_episode()
        return torch.stack([actor.actor(h)[0].tanh() for h in observations.unbind(1)])
    base=replay()
    obs=actor.second.observer
    fold=FoldCorrection(obs.x_mean,obs.x_std).to(device)
    balance=StandingCorrection(obs.x_mean,obs.x_std,observations[0,0,-23:-19],observations[0,224,-23:-19]).to(device)
    actor.second.fold_correction=fold
    actor.standing_correction=balance
    memory=BytesIO()
    torch.save(actor.state_dict(),memory)
    memory.seek(0)
    actor.load_state_dict(torch.load(memory,map_location=device,weights_only=True),strict=True)
    actual=replay()
    delta=(actual-base).abs().amax((0,1)).cpu().tolist()
    result=dict(frames=base.shape[0],lanes=base.shape[1],route=actor.route.tolist(),
                max_abs_by_channel=delta,passed=torch.equal(base,actual))
    (out/"zero_parity.json").write_text(json.dumps(result,indent=2))
    if not result["passed"]:
        raise ValueError("Zero-initialized branches changed the frozen parent actions")


def attach(actor,path,physics):
    device=next(actor.parameters()).device
    record=torch.load(path,map_location=device,weights_only=True)
    if record["parent"]!="candidate_23.pt" or record["physics"]!=physics:
        raise ValueError("Incompatible branch checkpoint")
    state=record["model"]
    if "entry_scale" in state:
        head=LatchedStandingCorrection(state["mean"],state["scale"],state["centers"],state["entry_scale"],state["radius"])
        actor.standing_correction=head.to(device)
    elif "entry" in state:
        head=StandingCorrection(state["mean"],state["scale"],state["seated"],state["entry"])
        actor.standing_correction=head.to(device)
    elif "board_scale" in state:
        head=SelectiveFoldCorrection(state["mean"],state["scale"],state["good"],state["bad"],state["board_scale"])
        actor.second.fold_correction=head.to(device)
    else:
        head=FoldCorrection(state["mean"],state["scale"])
        actor.second.fold_correction=head.to(device)
    head.load_state_dict(state)
    head.eval()


def performance(rows,lane):
    known=[r for r in rows if r["reset"] and r["lane"]==lane]
    if len(known)!=12:
        raise ValueError("Incomplete known-pose evaluation")
    return dict(entered=sum(r["first_ms"] is not None for r in known),
                **{f"s{t}":sum(r["bounded_ms"]>=t*1000 for r in known) for t in (1,3,10)})


def selective_review(out,actor,factory,ref,config,teacher,env_type,arm,seed,case=7):
    parent=performance(json.loads((out/"baseline.json").read_text()),case)
    training,review,summary=(("selective_fold","selective_reviews","selective_selection") if case==7
                             else ("latched_balance","latched_reviews","latched_selection"))
    report=dict(parent=parent,checks={},selected=None)
    best=None
    for minute in (5,10,15):
        checkpoint=out/training/f"minute_{minute:02d}.pt"
        attach(actor,checkpoint,config["physics"])
        output=out/review/checkpoint.stem
        evaluate_parent(output,actor,factory,ref,config,teacher,env_type,arm,seed)
        rows=json.loads((output/"baseline.json").read_text())
        counts=performance(rows,case)
        known=[r for r in rows if r["reset"] and r["lane"]==case]
        enabled=([r for r in known if r["fold_correction_enabled"]] if case==7 else
                 [r for r in known if r["balance_enabled_ms"] is not None])
        report["checks"][checkpoint.stem]=dict(known={i:performance(rows,i) for i in (7,24)},
            gate_active=len(enabled),active_s1=sum(r["bounded_ms"]>=1000 for r in enabled),
            active_s10=sum(r["bounded_ms"]>=10000 for r in enabled),
            development=[sum(not r["reset"] and r["seat"]==i and r["bounded_ms"]>=1000 for r in rows)
                         for i in range(3)])
        if case==7:
            score=(counts["s1"],counts["s10"])
            improved=counts["s1"]>parent["s1"] and counts["s10"]>=parent["s10"]
        else:
            score=(counts["s3"],counts["s10"],counts["s1"])
            improved=counts["s3"]>parent["s3"] and counts["entered"]>=parent["entered"]
        if improved and (best is None or score>best):
            best=score
            report["selected"]=str(checkpoint)
        (out/f"{summary}.json").write_text(json.dumps(report,indent=2))


def experiment(out,actor,factory,ref,config,teacher,env_type,arm,seed):
    baseline=json.loads((out/"baseline.json").read_text())
    report=dict(parent={k:performance(baseline,k) for k in (7,24)},checks={},selected={})
    def evaluate(name):
        directory=out/"reviews"/name
        evaluate_parent(directory,actor,factory,ref,config,teacher,env_type,arm,seed)
        rows=json.loads((directory/"baseline.json").read_text())
        dev=[r for r in rows if not r["reset"]]
        if sorted(sum(r["seat"]==i for r in dev) for i in range(3))!=[12]*3:
            raise ValueError("Unbalanced development set")
        report["checks"][name]=dict(known={k:performance(rows,k) for k in (7,24)},
                                     development=[sum(r["seat"]==i and r["bounded_ms"]>=1000 for r in dev)
                                                  for i in range(3)])
        (out/"selection.json").write_text(json.dumps(report,indent=2))

    heads={}
    for case,folder in ((7,"fold_ppo"),(24,"balance_ppo")):
        best=None
        for minute in (5,10,15):
            checkpoint=out/folder/f"minute_{minute:02d}.pt"
            attach(actor,checkpoint,config["physics"])
            name=f"{folder}_{minute:02d}"
            evaluate(name)
            counts=report["checks"][name]["known"][case]
            parent=report["parent"][case]
            if case==7:
                improved=counts["s1"]>parent["s1"] and counts["s10"]>=parent["s10"]
                score=(counts["s1"],counts["s10"])
            else:
                improved=counts["s3"]>parent["s3"] and counts["entered"]>=parent["entered"]
                score=(counts["s3"],counts["s10"],counts["s1"])
            if improved and (best is None or score>best):
                heads[case]=checkpoint
                best=score
        if case==7:
            del actor.second.fold_correction
        else:
            del actor.standing_correction
    for case,path in heads.items():
        report["selected"][case]=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        attach(actor,path,config["physics"])
    report["joint_allowed"]=False
    if len(heads)==2:
        evaluate("combined")
        combo=report["checks"]["combined"]
        a,b=combo["known"][7],combo["known"][24]
        report["joint_allowed"]=(a["s1"]>=8 and a["s10"]>=report["parent"][7]["s10"]
                                 and b["s1"]>=8 and b["s3"]>=2 and min(combo["development"])>0)
    (out/"selection.json").write_text(json.dumps(report,indent=2))


def combine_reviewed(out,actor,factory,ref,config,teacher,env_type,arm,seed):
    """Combine only heads with complete physical evaluations and re-evaluate the resulting policy."""
    baseline=json.loads((out/"baseline.json").read_text())
    options={7:[],24:[]}
    for case,train,review in ((7,"fold_ppo","reviews"),(24,"balance_ppo","reviews"),
                              (7,"selective_fold","selective_reviews"),(24,"latched_balance","latched_reviews")):
        parent=performance(baseline,case)
        for minute in (5,10,15):
            name=f"minute_{minute:02d}"
            path=out/train/(name+".pt")
            folder=out/review/(f"{train}_{minute:02d}" if review=="reviews" else name)
            rows=json.loads((folder/"baseline.json").read_text())
            counts=performance(rows,case)
            if case==7:
                ok=counts["s1"]>parent["s1"] and counts["s10"]>=parent["s10"]
                score=(counts["s1"],counts["s10"])
            else:
                ok=counts["s3"]>parent["s3"] and counts["entered"]>=parent["entered"]
                score=(counts["s3"],counts["s10"],counts["s1"])
            if ok:
                options[case].append((score,path))
    selected={}
    for case,items in options.items():
        if items:
            _,path=max(items,key=lambda item:item[0])
            attach(actor,path,config["physics"])
            selected[case]=dict(relative=str(path.relative_to(out)),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    report=dict(selected=selected,joint_allowed=False,physics=config["physics"])
    if len(selected)==2:
        folder=out/"combined_review"
        identity=json.dumps(report,sort_keys=True)
        folder=folder/hashlib.sha256(identity.encode()).hexdigest()[:16]
        evaluate_parent(folder,actor,factory,ref,config,teacher,env_type,arm,seed)
        rows=json.loads((folder/"baseline.json").read_text())
        a,b=[performance(rows,case) for case in (7,24)]
        development=[sum(r["reset"]==0 and r["seat"]==i and r["bounded_ms"]>=1000 for r in rows)
                     for i in range(3)]
        report.update(known={7:a,24:b},development=development,evaluation=str(folder.relative_to(out)),
                      joint_allowed=(a["s1"]>=8 and a["s10"]>=performance(baseline,7)["s10"] and
                                     b["s1"]>=8 and b["s3"]>=2 and min(development)>0))
    (out/"combined_gate.json").write_text(json.dumps(report,indent=2))


@torch.inference_mode()
def inspect_corrections(root):
    """Measure the saved heads on actual board histories without advancing physics."""
    out=root/"standing_campaign"
    traces=root/"observer_7"/"confirmation"
    summary={}
    for checkpoint in sorted(out.glob("*_ppo/minute_*.pt")):
        rec=torch.load(checkpoint,map_location="cpu",weights_only=True)
        state=rec["model"]
        balance="entry" in state
        model=(StandingCorrection(state["mean"],state["scale"],state["seated"],state["entry"]) if balance
               else FoldCorrection(state["mean"],state["scale"]))
        model.load_state_dict(state,strict=True)
        values=[]
        for p in sorted(traces.glob("floor_*/commands.pt")):
            data=torch.load(p,weights_only=True)
            slot=0 if balance else 1
            obs=data["history"][slot]
            ticks=torch.arange(len(obs))
            mask=data["live"][slot].bool()
            if balance:
                mask &= model.amplitude_for(obs).flatten()>0
                values.append(model(obs[mask],0))
            else:
                mask &= (ticks>=7)&(ticks<70)
                amp=torch.tensor([model.amplitude(int(t)) for t in ticks[mask]])
                values.append(amp[:,None]*model.location(obs[mask]).tanh())
        res=torch.cat(values)
        if not len(res) or not torch.isfinite(res).all() or res.abs().max()>.100001:
            raise ValueError(f"Invalid board correction output: {checkpoint}")
        summary[str(checkpoint.relative_to(out))]=dict(seconds=rec["seconds"],updates=rec["update"],
                                                      frames=len(res),mean_absolute=res.abs().mean(0).tolist(),
                                                      max_absolute=float(res.abs().max()),
                                                      fraction_above_095=float((res.abs()>.095).float().mean()))
    (out/"saved_correction_audit.json").write_text(json.dumps(summary,indent=2))


if __name__=="__main__":
    inspect_corrections(Path(__file__).resolve().parent/"whole_seated_prefix_audit_cuda")
