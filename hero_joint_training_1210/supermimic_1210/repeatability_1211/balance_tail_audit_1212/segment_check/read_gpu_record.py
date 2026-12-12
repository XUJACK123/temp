"""Read existing closed-loop trace with NumPy on CPU. Starts no GPU process."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
from pathlib import Path
import json
import sys
import numpy as np

here=Path(__file__).resolve().parent
trial=sys.argv[1] if len(sys.argv)>1 else "damping1"
assert trial.isalnum()
src=here.parents[2]/"whole_seated_prefix_audit_cuda/standing_campaign/recovery12"/trial
rows=json.loads((src/"rows.json").read_text())
manifest=json.loads((src/"manifest.json").read_text())
ids={label:np.array([i for i,r in enumerate(rows) if r["arm"]==label]) for label in manifest["arms"]}
assert all([rows[i]["pose"] for i in ix]==list(range(manifest["poses"])) for ix in ids.values())
with np.load(src/"energy.npz") as data:
    raw=data["frames"]
    valid=data["valid4"]
    net=data["net4"]
    assert int(data["motor_ticks"])==len(raw)//4
    assert raw.shape==(manifest["horizon"]*20,len(rows),2,6)
    assert list(data["fields"])==["q_before","q_after","v_before","v_after","damping_Nm","work_J"]
    active=data["active"]
    assert np.isfinite(raw).all()
q=np.max(np.abs(raw[...,:2]),axis=(2,3))
early=np.arange(len(raw))[:,None]*.5<np.asarray([r["guard_at"] if r["guard_at"] is not None else 1.e9 for r in rows])[None,:]
never_cross=np.logical_and.accumulate((q<=3.95)&early&active,axis=0)
use=valid & never_cross.reshape(-1,8,len(rows)).all(1)
same=np.min(np.stack([use[:,ix] for ix in ids.values()]),axis=0)
delta=raw[...,4]*(raw[...,1]-raw[...,0])
assert np.array_equal(delta,raw[...,5])
subsum=delta.reshape(-1,8,len(rows),2).sum((1,3))
np.testing.assert_allclose(net[use],subsum[use],atol=1.e-5)
pos=np.maximum(delta,0).reshape(-1,8,len(rows),2).sum((1,3))
q4=q.reshape(-1,8,len(rows)).max(1)

def percentiles(x):
    return np.percentile(x,[5,50,95,100]).tolist()

def stats(label,a,b,common=False):
    ix=ids[label]
    ok=(same if common else use[:,ix]).copy()
    tick=np.arange(len(ok))[:,None]*4
    ok &= (tick>=a)&(tick+4<=b)
    selected=ok.any(0)
    damp=np.where(ok,net[:,ix],0.)
    significant=damp>.01
    chains=significant[2:]&significant[1:-1]&significant[:-2]
    sample=np.where(ok,pos[:,ix],0.)
    lost=np.maximum(-damp,0).sum(0)
    added=np.maximum(damp,0).sum(0)
    return dict(reached_n=int(selected.sum()),valid_windows=int(ok.sum()),
            peak_net4_J=percentiles(damp.max(0)[selected]) if selected.any() else None,
            net_total_J=percentiles(damp.sum(0)[selected]) if selected.any() else None,
            positive_4ms_total_J=percentiles(added[selected]) if selected.any() else None,
            positive_substep_total_J=percentiles(sample.sum(0)[selected]) if selected.any() else None,
            above_0_001_J_n=int((damp>.001).any(0).sum()),above_0_01_J_n=int(significant.any(0).sum()),
            above_0_1_J_n=int((damp>.1).any(0).sum()),three_above_0_01_J_n=int(chains.any(0).sum()),
            positive_4ms_to_negative_ratio=float(added.sum()/max(1.e-12,lost.sum())),
            peak_q_abs_rad=percentiles(np.where(ok,q4[:,ix],0).max(0)[selected]) if selected.any() else None)

with np.load(src/"motion.npz") as f:
    trace=f["s"]
times=np.arange(trace.shape[1])*10
first_belly=np.min(np.where((trace[...,4]>0)&(trace[...,1]>0)&(times>=900),times,1.e9),axis=1)
comparisons={}
for label,ix in ids.items():
    ref=ids["base"]
    diff=np.max(np.abs(raw[...,0][:,ref]-raw[...,0][:,ix]),axis=2)
    first=(diff>1.e-4)&active[:,ref]&active[:,ix]
    ms=np.asarray([rows[i]["ms"] for i in ix])
    ms0=np.asarray([rows[i]["ms"] for i in ref])
    onset=np.min(np.where(first,np.arange(len(raw))[:,None],len(raw)),axis=0)*.5
    t=np.arange(len(net))[:,None]*4
    event=np.where((net[:,ix]>.01)&(t>=800)&(t+4<=1500)&same,t+4,1.e9).min(0)
    count=event<1.e9
    comparisons[label]=dict(peak_initial_difference=float(np.max(diff[0])),knee_difference_gt_1e_minus4_rad_n=int(first.any(0).sum()),
        first_difference_ms_or_end=percentiles(onset),first_difference_before_700_ms_n=int((onset<700).sum()),
        positive_10mJ_800_1500_n=int(count.sum()),positive_10mJ_and_bounded1s_n=int((count&(ms>=1000)).sum()),
        positive_10mJ_before_first_belly_after_900_n=int((event<first_belly[ix]).sum()),
        positive_10mJ_800_1500_first_end_ms=event[count].tolist(),
        bounded_1s=int((ms>=1000).sum()),improved_to_1s=int(((ms>=1000)&(ms0<1000)).sum()),
        lost_1s=int(((ms<1000)&(ms0>=1000)).sum()),same_guard_n=int(sum(rows[a]["guard"]==rows[b]["guard"] for a,b in zip(ix,ref))))
windows={f"{a}_{b}":{label:stats(label,a,b,True) for label in ids} for a,b in [(0,400),(400,800),(800,1500),(0,1500),(0,4000)]}
out=dict(source=str(src),manifest=manifest,comparison=comparisons,paired_common=windows,individual_0_1500={k:stats(k,0,1500) for k in ids},
         method="Existing GPU output analyzed on CPU. Quantiles [5,50,95,100]. Each non-overlapping 4 ms window must end before guard, deactivation or first |knee|>3.95 on either side. Paired windows are common to all four variants of the same pose. Positive substep work and positive net 4 ms work differ. Thresholds describe magnitudes only. Bounded standing metric covers 4 s total rollout.")
(here/(trial+"_audit.json")).write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
print(comparisons,flush=True)
for label,d in windows["0_1500"].items():
    print(label,d["peak_net4_J"],d["positive_4ms_total_J"],d["net_total_J"],d["above_0_01_J_n"],d["three_above_0_01_J_n"])
