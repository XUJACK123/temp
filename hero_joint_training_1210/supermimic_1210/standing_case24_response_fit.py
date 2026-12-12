"""Measure Case 24's local pitch response in complete seated recovery replays."""
import json
from pathlib import Path

import numpy as np
import torch

from standing_case24_screen import save_json
from whole_seated_observer import StateObserver


def fit_linear(x,y):
    center = x.mean(0)
    scale = x.std(0).clip(.02)
    z = (x-center)/scale
    bias = y.mean()
    penalty = np.eye(z.shape[1])*2
    weights = np.linalg.solve(z.T@z+penalty,z.T@(y-bias))
    return center,scale,weights,bias


def predictions(model,x):
    center,scale,weights,bias = model
    return (x-center)/scale@weights+bias


@torch.inference_mode()
def audit(bank):
    bank_meta=json.loads((bank.parent/"high_balance_bank.json").read_text())
    names=("hips","knees","wheels")
    rows=json.loads((bank/"rows.json").read_text())
    archive=bank.parent.parent.parent/"observer_7/policy/candidate_23.pt"
    policy=torch.load(archive,map_location="cpu",weights_only=True)
    if policy["physics"]!=bank_meta["physics"]:
        raise ValueError("The response audit and observer must share the frozen dynamics")
    observer=StateObserver(torch.zeros(2,160),torch.zeros(2,28)).eval()
    prefix="second.observer."
    observer.load_state_dict({k.removeprefix(prefix):v for k,v in policy["model"].items() if k.startswith(prefix)})
    with np.load(bank/"board_action.npz") as board, np.load(bank/f'seed_{bank_meta["seed"]}.npz') as truth:
        h,action=board["board"],board["action"]
        samples=truth["samples"]
    cases=[]
    histories=[]
    for r in rows:
        start=r["grid_start_ms"]
        if r["group"]!=2 or start is None or start<0:
            continue
        lane=r["lane"]
        for frame in range(start//10+12,min(h.shape[1]-4,start//10+80),4):
            # A new signed perturbation is held for this exact four-tick window.
            before,after=samples[lane,frame],samples[lane,frame+4]
            if not before[1] or not after[1] or after[2] or before[3]<130 or before[8:10].min()<.08:
                continue
            command=action[lane,frame:frame+4]
            actual_offset=(command[:,1]-command[:,0]).mean(0)
            residual=[(actual_offset[0]-actual_offset[3])*.5,(actual_offset[1]-actual_offset[4])*.5,
                      (actual_offset[2]+actual_offset[5])*.5]
            if max(abs(v) for v in residual)<.005:
                continue
            histories.append(h[lane,frame-4:frame+1].reshape(160))
            cases.append(dict(pair=r["pair"],lane=lane,phase_ms=frame*10-start,delta_pitch_rate=float(after[13]-before[13]),
                              min_total_load_bw=float(samples[lane,frame+1:frame+5,8:10].sum(1).min()),
                              state=h[lane,frame],base=command[0,0],residual=residual))
    if len(cases)<40:
        result=dict(physics=bank_meta["physics"],usable_blocks=len(cases),usable=False)
        save_json(bank/"response_fit.json",result)
        return result
    estimates=observer(torch.tensor(np.asarray(histories))).numpy()
    # Keep held-out posture offsets 4 and 5 and never assign parts of one
    # physical episode to different folds.
    train=np.array([c["pair"]%3!=2 if c["pair"]<18 else (c["pair"]-18)%6<4 for c in cases])
    x=np.array([[*y[[4,6,8,9,21,22,23]],*c["state"][9:19],*c["base"],c["phase_ms"]*.001]
                for c,y in zip(cases,estimates,strict=True)])
    u=np.array([c["residual"] for c in cases])
    if train.sum()<30 or (~train).sum()<12:
        result=dict(physics=bank_meta["physics"],usable_blocks=len(cases),fit_blocks=int(train.sum()),
                    held_blocks=int((~train).sum()),usable=False)
        save_json(bank/"response_fit.json",result)
        return result
    report={}
    combined=np.column_stack((x,u))
    for target in ("delta_pitch_rate","min_total_load_bw"):
        y=np.array([c[target] for c in cases])
        base=fit_linear(x[train],y[train])
        coupled=fit_linear(combined[train],y[train])
        a=predictions(base,x[~train])
        b=predictions(coupled,combined[~train])
        slope=coupled[2][-3:]/coupled[1][-3:]
        report[target]=dict(mae_without_applied_residual=float(abs(a-y[~train]).mean()),
                            mae_with_applied_residual=float(abs(b-y[~train]).mean()),
                            local_slope_per_normalized_action=dict(zip(names,slope.tolist(),strict=True)))
    result=dict(physics=bank_meta["physics"],usable_blocks=len(cases),fit_blocks=int(train.sum()),
                held_blocks=int((~train).sum()),fit_lanes=sorted({c["lane"] for c,selected in zip(cases,train,strict=True) if selected}),
                held_lanes=sorted({c["lane"] for c,selected in zip(cases,train,strict=True) if not selected}),
                diagnostic_only=True,targets=report)
    save_json(bank/"response_fit.json",result)
    return result


if __name__=="__main__":
    root=Path(__file__).parent/"whole_seated_prefix_audit_cuda/standing_campaign/case24_approach"
    print(json.dumps(audit(root/"high_balance_bank")))
