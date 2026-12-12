"""Train only corrections supported by repeated closed-loop interventions."""
import json
import time
import torch
from whole_seated_observer import observer_batch


def run_short(out, directory, policy, frozen, evaluate):
    paired=json.loads((out/"diagnosis.json").read_text())["paired"]
    handoff=json.loads((out/"handoff.json").read_text())
    if len(paired)!=6 or len(handoff)!=6:
        raise ValueError("Incomplete paired diagnostics")
    device=next(policy.parameters()).device
    report=dict(branches={},reviews={})
    def save():
        (out/"short_result.json").write_text(json.dumps(report,indent=2))
    def saves(branch, loss_fn, parameters):
        optimizer=torch.optim.Adam(parameters,lr=2e-5)
        start=time.monotonic()
        for minute in (2,5):
            while time.monotonic()-start < minute*60:
                optimizer.zero_grad()
                loss=loss_fn()
                loss.backward()
                optimizer.step()
            torch.cuda.synchronize()
            weights=dict(frozen,model=policy.state_dict(),settings=policy.second.settings[0].tolist())
            torch.save(weights,out/f"{branch}_{minute}.pt")
    def restore():
        policy.load_state_dict(frozen["model"])
        policy.second.settings=torch.tensor([frozen["settings"]],device=device)
        policy.requires_grad_(False)
    def wins(rows,base,lane):
        return sum(r[base]["stand_ms"]<1000<=r[lane]["stand_ms"] for r in rows)
    restore()
    rescues=[wins(paired,0,i) for i in (1,2)]
    report["branches"]["7"]=dict(observer_rescues=rescues,timing_rescues=[wins(handoff,3,i) for i in (4,5,6)])
    if max(rescues)>=2:
        obs=policy.second.observer
        obs.requires_grad_(True)
        pairs=[observer_batch(directory/f"reset_{i}",device,w) for i in (1,2,3) for w in (None,(78,111))]
        cols=[4,5,6,8,9] if rescues[0]>=rescues[1] else list(range(21,28))
        def estimate():
            x,y=pairs[int(torch.randint(len(pairs),(1,)))]
            ix=torch.randint(len(x),(512,),device=device)
            error=(obs(x[ix])-y[ix])/obs.y_std
            return error.abs().mean()+error[:,cols].abs().mean()
        saves("observer",estimate,list(obs.parameters()))
    elif max(report["branches"]["7"]["timing_rescues"])>=2:
        best=report["branches"]["7"]["timing_rescues"].index(max(report["branches"]["7"]["timing_rescues"]))
        settings=list(frozen["settings"])
        index,value=((0,83),(0,87),(2,1.35))[best]
        settings[index]=value
        torch.save(dict(frozen,settings=settings),out/"switch.pt")
    restore()
    examples=[]
    head=policy.first.late.residual
    for rep,r in enumerate(handoff,1):
        for lane,tick in ((1,224),(2,254)):
            if r[lane]["stand_ms"]<=max(1000,r[0]["stand_ms"]+200):
                continue
            history,action,live=torch.load(out/f"labels_{rep}.pt",weights_only=True)
            for slot in (lane,0):
                x=history[:,slot].to(device)
                with torch.no_grad():
                    latent,_=policy.first.late.memory(x[None,:,-32:])
                    latent=latent[0]
                    logits,_=policy.first.late.backbone.actor(x)
                    logits+=policy.first.late.physical_feedback(policy.first.late.physical_head(latent))
                end=r[slot]["stand_start_ms"]
                if end is None:
                    continue
                ticks=torch.arange(len(x))+220
                mask=live[:,slot]&(ticks>=max(tick+5, int(policy.first.settings[0,1])))&(ticks<=(end+r[slot]["stand_ms"])//10)
                if mask.any():
                    examples.append((rep,latent[mask],logits[mask],action[mask,slot].to(device)))
    report["branches"]["24"]=dict(helpful_resets=len({r[0] for r in examples}))
    if len({r[0] for r in examples})>=2:
        x,base,target=[torch.cat(v) for v in zip(*(e[1:] for e in examples))]
        head.requires_grad_(True)
        def correction():
            idx=torch.randint(len(x),(256,),device=device)
            return ((head(x[idx])+base[idx]).tanh()-target[idx]).square().mean()
        saves("balance",correction,list(head.parameters()))
    save()
    def review(name):
        p=out/f"{name}.pt"
        restore()
        saved=torch.load(p,map_location=device,weights_only=True)
        policy.load_state_dict(saved["model"])
        policy.second.settings=torch.tensor([saved["settings"]],device=device)
        report["reviews"][name]=[evaluate(out/f"{name}_reset_{i}") for i in range(6)]
        save()
    for name in ("observer_2","observer_5","switch","balance_2","balance_5"):
        if (out/f"{name}.pt").exists():
            review(name)
    def counts(name,slot):
        times=[r[slot]["stand_ms"] for r in report["reviews"][name]]
        return sum(t>=1000 for t in times),max(times)
    def passes(name,slot):
        n,longest=counts(name,slot)
        return n>=4 and longest>=(3000 if slot==0 else 10000)
    best=[]
    for slot,names in enumerate((("balance_2","balance_5"),("observer_2","observer_5","switch"))):
        names=[n for n in names if n in report["reviews"] and passes(n,slot)]
        if names:
            best.append(max(names,key=lambda n:counts(n,slot)))
    if len(best)==2 and not any(all(passes(n,i) for i in (0,1)) for n in best):
        left,right=[torch.load(out/f"{n}.pt",map_location=device,weights_only=True) for n in best]
        merged={k:v if k.startswith("first.") else right["model"][k] for k,v in left["model"].items()}
        torch.save(dict(right,model=merged),out/"merged.pt")
        review("merged")
    eligible=[n for n in report["reviews"] if all(passes(n,i) for i in (0,1))]
    report["known_gate"]=bool(eligible)
    if eligible:
        name=max(eligible,key=lambda n:(counts(n,0),counts(n,1)))
        saved=torch.load(out/f"{name}.pt",map_location=device,weights_only=True)
        policy.load_state_dict(saved["model"])
        policy.second.settings=torch.tensor([saved["settings"]],device=device)
        rows=evaluate(out/"development",world_seed=530001)
        report["development"]=dict(candidate=name,rows=rows,passed=any(r["stand_ms"]>=1000 for r in rows))
    save()
