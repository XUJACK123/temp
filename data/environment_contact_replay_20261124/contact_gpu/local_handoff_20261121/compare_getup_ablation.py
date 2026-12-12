"""Summarize paired first-episode divergence in measured quantities."""
import json
import numpy as np
from ablate_getup_contact import OUT, save

SIGNALS = dict(belly_N=20., right_N=10., left_N=10., clearance_m=.005, pitch_deg=1.,
               right_knee_pos_rad=np.deg2rad(2.), left_knee_pos_rad=np.deg2rad(2.),
               right_knee_delivered_Nm=1., left_knee_delivered_Nm=1.,
               right_knee_effort_Nm=1., left_knee_effort_Nm=1.)

def load(path):
    with np.load(path) as data:
        z=data["frames"]
        names=data["columns"]
    cols={k:z[...,i] for i,k in enumerate(names)}
    done=cols["done"]
    alive=(np.cumsum(done,axis=0)-done)==0
    return cols,alive

def summarize():
    base,a=load(OUT/"rest.npz")
    results={}
    for file in sorted([*OUT.glob("*.npz"), *(OUT / "reversals").glob("*.npz")]):
        target,b=load(file)
        length=min(len(a),len(b))
        valid=a[:length]&b[:length] & (base["age"][:length]==target["age"][:length])
        valid &= base["age"][:length]>=102
        signals={}
        for name,limit in SIGNALS.items():
            curve=[]
            for i in range(length):
                v=valid[i]
                curve.append(float(np.median(np.abs(target[name][i,v]-base[name][i,v]))) if v.sum()>=48 else 0.)
            hits=next((i for i in range(length-2) if min(curve[i:i+3])>=limit),None)
            signals[name]={"threshold":limit,"first_ms":None if hits is None else (hits+1-102)*10,
                           "peak_paired_median":max(curve)}
        results[file.stem]=signals
    save(OUT/"paired_deltas.json",results)
    for key,rows in results.items():
        print(key,sorted([(p["first_ms"],n) for n,p in rows.items() if p["first_ms"] is not None])[:6])
if __name__ == "__main__":
    summarize()
