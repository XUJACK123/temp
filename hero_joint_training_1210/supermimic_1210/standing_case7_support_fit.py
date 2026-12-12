"""Fit a conservative Case 7 support check on physically labeled board replays."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from standing_case24_screen import save_json
from whole_seated_observer import StateObserver


class SupportCheck(nn.Module):
    def __init__(self,mean,scale):
        super().__init__()
        self.register_buffer("mean",mean)
        self.register_buffer("scale",scale)
        self.register_buffer("threshold",mean.new_tensor(0.))
        self.linear=nn.Linear(len(mean),1)

    @staticmethod
    def features(h,estimated):
        board=h.reshape(-1,5,32)
        return torch.cat((board[:,:,[0,1,3,4,5,*range(9,19)]].flatten(1),estimated[:,[4,21,22,23,27]]),dim=1)

    def forward(self,x):
        return self.linear(((x-self.mean)/self.scale).clamp(-10,10)).squeeze(1)


def load_examples(root):
    p=root/"standing_campaign/case7_route_bank"
    metadata=json.loads((p/"bank_report.json").read_text())
    rows=json.loads((p/"rows.json").read_text())
    archive=torch.load(root/"observer_7/policy/candidate_23.pt",weights_only=True,map_location="cpu")
    if archive["physics"]!=metadata["physics"]:
        raise ValueError("Case 7 labels and onboard observer have different physics")
    ids=[r["lane"] for r in rows if r["route"]==1]
    with np.load(p/"board_episodes.npz") as board, np.load(p/f'seed_{metadata["seed"]}.npz') as physical:
        b=torch.from_numpy(board["board"][ids,:170])
        s=torch.from_numpy(physical["samples"][ids,:170])
    indices=torch.arange(85,min(151,b.shape[1]))
    history=b[:,(indices[:,None]-torch.arange(4,-1,-1)).clamp_min(0)].flatten(2)
    truth=s[:,indices]
    valid=(truth[:,:,1]>0)&(truth[:,:,2]==0)
    safe=(truth[:,:,8:10].amin(2)>.08)&(truth[:,:,8:10].sum(2)>.45)&(truth[:,:,4:6].amax(2)==0)
    observer=StateObserver(torch.zeros(2,160),torch.zeros(2,28)).eval()
    key="second.observer."
    observer.load_state_dict({k.removeprefix(key):v for k,v in archive["model"].items() if k.startswith(key)})
    with torch.no_grad():
        y=observer(history[valid])
        x=SupportCheck.features(history[valid],y)
    old=(y[:,22:24].amin(1)>.08)&(y[:,22:24].sum(1)>.45)
    lane=torch.tensor(ids)[:,None].expand_as(valid)[valid]
    tick=indices[None,:].expand_as(valid)[valid]
    phase=torch.tensor([rows[i]["case"]//3%3 for i in ids])[:,None].expand_as(valid)[valid]
    seat=torch.tensor([rows[i]["seat"] for i in ids])[:,None].expand_as(valid)[valid]
    return p,metadata["physics"],x,safe[valid],old,phase,seat,lane,tick


def check(actual,estimated,which):
    return dict(frames=int(which.sum()),safe_frames=int((actual&which).sum()),
                unsafe_frames=int((~actual&which).sum()),
                false_support=int((~actual&estimated&which).sum()),
                false_unload=int((actual&~estimated&which).sum()))


def sustained(mask,lane,tick,frames):
    out=mask.clone()
    for delay in range(1,frames):
        out &= mask.roll(delay)&(lane==lane.roll(delay))&(tick-tick.roll(delay)==delay)
    return out


def fit(root,temporal=False):
    folder,physics,x,y,old,phase,seat,lane,tick=load_examples(root)
    train,calibrate,held=(phase==i for i in range(3))
    model=SupportCheck(x[train].mean(0),x[train].std(0).clamp_min(.01))
    optimization=torch.optim.LBFGS(model.parameters(),max_iter=75,line_search_fn="strong_wolfe")
    xt,yt=x[train],y[train].float()
    def closure():
        optimization.zero_grad(set_to_none=True)
        loss=nn.functional.binary_cross_entropy_with_logits(model(xt),yt)+.008*model.linear.weight.square().sum()
        loss.backward()
        return loss
    optimization.step(closure)
    with torch.no_grad():
        logit=model(x)
        safe_count=int((calibrate&y).sum())
        limit=int((.02 if temporal else .03)*safe_count)
        best=-float("inf")
        selected=0
        selected_frames=2 if temporal else 1
        for frames in ((2,3) if temporal else (1,)):
            for threshold in np.linspace(-3.5,1.5,101):
                accepted=old&~sustained(logit<threshold,lane,tick,frames)
                added=int((old&~accepted&y&calibrate).sum())
                removed=int((old&~accepted&~y&calibrate).sum())
                if added<=limit and removed>selected:
                    best,selected,selected_frames=float(threshold),removed,frames
        model.threshold.fill_(best if np.isfinite(best) else -10.)
        accepted=old&~sustained(logit<model.threshold,lane,tick,selected_frames)
        a,b=(check(y,mask,held) for mask in (old,accepted))
        passed=(a["false_support"]>0 and b["false_support"]<=.8*a["false_support"] and
                b["false_unload"]<=a["false_unload"]+int(.03*a["safe_frames"]))
        per_seat=[{name:check(y,mask,held&(seat==i)) for name,mask in (("frozen",old),("conservative",accepted))}
                  for i in range(3)]
        data=dict(physics=physics,threshold=float(model.threshold),consecutive_frames=selected_frames,
                  provisional_held_audit=temporal,held_passed=passed,
                  fit_lanes=sorted(set(lane[train].tolist())),
                  calibration_lanes=sorted(set(lane[calibrate].tolist())),
                  held_lanes=sorted(set(lane[held].tolist())),held_frozen=a,held_conservative=b,
                  held_by_seat=per_seat)
    name="temporal_support" if temporal else "conservative_support"
    save_json(folder/(name+"_fit.json"),data)
    if passed:
        torch.save(dict(physics=physics,frames=selected_frames,model=model.state_dict()),folder/(name+".pt"))
    if temporal:
        torch.save(dict(physics=physics,frames=selected_frames,model=model.state_dict(),hard_gate_passed=passed),
                   folder/"progress_cue_experiment.pt")
    print(json.dumps({k:v for k,v in data.items() if not k.endswith("_lanes")}))


if __name__=="__main__":
    import sys

    fit(Path(__file__).parent/"whole_seated_prefix_audit_cuda",temporal="--temporal" in sys.argv)
