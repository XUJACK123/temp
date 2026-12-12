"""Fit an entry detector and check timing on excluded entire rollouts."""
import json
from pathlib import Path
import torch
from standing_feedback import LatchedStandingCorrection


def fit_gate(root):
    out=root/"standing_campaign"
    source=root/"observer_7"
    audit=json.loads((out/"entry_audit.json").read_text())
    columns=LatchedStandingCorrection.columns
    obs=[]
    entry=[]
    for row in audit:
        obs.append(torch.load(source/"confirmation"/row["reset"]/"commands.pt",weights_only=True)["history"][0])
        entry.append(row["first_ms"]//10)
    # Wheel and joint rates can legitimately differ on arrival. Give pose more
    # weight than rates, which are supplementary evidence of the ascent phase.
    scale=torch.tensor([.075,.075,.005,.005,.005,.01,.01,.01,.01,.10,.10,.10,.10,.10,.10])
    def parameters(indices):
        groups=[obs[i][entry[i]-4:entry[i]+5,-32:][:,columns] for i in indices]
        dist=[torch.cdist(g/scale,torch.cat([v for j,v in enumerate(groups) if j!=k])/scale).amin(1)
              for k,g in enumerate(groups)]
        centers=torch.cat(groups)
        early=torch.cat([obs[i][:entry[i]-20,-32:][:,columns] for i in indices])
        near_early=torch.cdist(early/scale,centers/scale).amin()
        typical=torch.cat(dist).quantile(.95).clamp_min(.5)
        return centers,scale,(typical+near_early)*.5
    def onset(h,p):
        centers,scale,radius=p
        matches=torch.cdist(h[:,-32:][:,columns]/scale,centers/scale).amin(1)<=radius
        ok=(matches[2:]&matches[1:-1]&matches[:-2]).nonzero().flatten()
        return (int(ok[0])+2)*10 if len(ok) else None
    held=[]
    for i,h in enumerate(obs):
        held.append(dict(expected=entry[i]*10,observed=onset(h,parameters([j for j in range(len(obs)) if i!=j]))))
    p=parameters(list(range(len(obs))))
    prior=next(r for r in json.loads((source/"policy/result.json").read_text())["checks"] if r["checkpoint"]=="candidate_23.pt")
    independent=[]
    for i,r in enumerate(prior["independent"],1):
        h=torch.load(source/"policy"/f"floor_23_{i}"/"commands.pt",weights_only=True)["history"][0]
        independent.append(dict(expected=r[0]["stand_start_ms"],observed=onset(h,p)))
    passed=all(r["observed"] is not None and r["expected"] is not None and
               -200<=r["observed"]-r["expected"]<=100 for r in held+independent)
    (out/"latched_gate_fit.json").write_text(json.dumps(dict(leave_one_out=held,prior=independent,passed=passed),indent=2))
    if passed:
        torch.save(dict(centers=p[0],entry_scale=p[1],radius=p[2]),out/"latched_gate.pt")


if __name__=="__main__":
    fit_gate(Path(__file__).resolve().parent/"whole_seated_prefix_audit_cuda")
