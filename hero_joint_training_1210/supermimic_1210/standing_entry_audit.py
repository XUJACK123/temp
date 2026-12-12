"""Align board observations and support criteria to the actual Case 24 entry."""
import json
from pathlib import Path
import numpy as np
import torch
from standing_baseline import metrics


def audit(root):
    source=root/"observer_7/confirmation"
    output=[]
    for folder in sorted(source.glob("floor_*")):
        raw=np.load(folder/"seed_515013.npz")["samples"][24]
        board=torch.load(folder/"commands.pt",weights_only=True)["history"][0,:,-32:].numpy()
        result=metrics(raw,np.zeros((len(raw),2)))
        entry,exit_ms=result["standing_intervals_ms"][0]
        points=[]
        for event,t in (("before",entry-100),("entry",entry),("before_exit",exit_ms-100),("exit",exit_ms+10)):
            i=int(np.searchsorted(raw[:,0],t))
            s=raw[i]
            h=board[i]
            points.append(dict(event=event,ms=int(t),roll_pitch=s[10:12].tolist(),rate=s[12:14].tolist(),
                               wheel_rad_s=(h[[15,18]]*20).tolist(),wheel_load_bw=s[8:10].tolist(),
                               clearance_mm=float(s[3]),belly=bool(s[4]),other=bool(s[5]),upright=bool(s[14])))
        output.append(dict(reset=folder.name,points=points,**result))
    out=root/"standing_campaign"/"entry_audit.json"
    out.write_text(json.dumps(output,indent=2))


if __name__=="__main__":
    audit(Path(__file__).resolve().parent/"whole_seated_prefix_audit_cuda")
