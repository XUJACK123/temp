"""CPU-only historical motion audit. No model tuning, optimization, or GPU execution."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key]="1"
os.environ["CUDA_VISIBLE_DEVICES"]=""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
HERE=Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import replay_clock as rc
import mujoco

model=rc.model
plant=model.plant
assert plant.minimum.device.type=="cpu"

def limits(q, t, b):
    """Exact float32 lookup. Compare against the unmodified Plant.spring flag."""
    x=torch.as_tensor(q,dtype=torch.float32)
    u=(x[:,plant.knees]-plant.minimum)/plant.spacing
    invalid_table=(u<0)|(u>len(plant.tables[0])-1)
    lengths=[]
    for i,table in enumerate(plant.tables):
        z=u[:,i].clamp(0,len(table)-1)
        lo=z.long().clamp_max(len(table)-2)
        lengths.append(torch.lerp(table[lo,0],table[lo+1,0],z-lo))
    compression=plant.config["free_pin_distance_m"]-torch.stack(lengths,1)
    under=compression < -.0001
    over=compression > plant.config["stroke_m"]+.0001
    crossed=(invalid_table|under|over).any(1)
    assert torch.equal(crossed,plant.spring(x,torch.zeros_like(x))[1])
    knee=x[:,plant.knees].numpy()
    lo,hi=model.knee_bounds.T
    excess=np.maximum(knee-hi,lo-knee)
    def when(mask):
        idx=np.flatnonzero(mask)
        return float(t[idx[0]]-b) if idx.size else None
    masks=dict(table=invalid_table.numpy(),extension=under.numpy(),compression=over.numpy(),
               knee_bounds=excess>1e-6,knee_guard=excess>.02)
    first=None
    if crossed.any():
        j=int(np.flatnonzero(crossed)[0])
        first=dict(t_ms=float(t[j]),db_ms=float(t[j]-b),knee_rad=knee[j].tolist(),
                   compression_mm=(compression[j]*1000).tolist(),
                   reasons={k:np.flatnonzero(v[j]).tolist() for k,v in masks.items() if v[j].any()})
    return dict(n=len(t),first=first,flag_n=int(crossed.sum()),
                first_db_ms={k:when(v.any(1)) for k,v in masks.items()},
                by_side={k:v.sum(0).tolist() for k,v in masks.items()},
                knee_excess_max_rad=excess.max(0).tolist(),
                compression_min_mm=(compression.min(0).values*1000).tolist(),
                compression_max_mm=(compression.max(0).values*1000).tolist())

class InputReady(Exception):
    pass

def prepare(folder,i,raw,baseline):
    # Reuse exact measured-clock alignment and assertions from the previous audit.
    data={}
    def capture(token,q,v,t,*args,**kwargs):
        data.update(token=token,q=q,v=v,t=t)
        raise InputReady
    try:
        with patch.object(model,"forward",capture):
            rc.replay(folder,i,raw)
    except InputReady:
        pass
    b=baseline["cpu_balance_ms"]
    token,q,v,t=data.values()
    # Check unresampled telemetry too. Historical firmware reports L,R. Model uses R,L.
    rows=rc.rows(folder/"control_imu_legs.csv")
    stamp=rc.matrix(rows,("control_us",))[:,0]*.001
    bi=next(j for j,row in enumerate(rows) if row["startup_stage"]=="balance")
    stamp=stamp-stamp[bi]+b
    mask=(stamp>=-1.e-6)&(stamp<=b+200.)
    length=rc.matrix(rows,("right_leg_length","left_leg_length"))[mask]
    angle=rc.matrix(rows,("right_leg_angle","left_leg_angle"))[mask]
    hub=np.stack((-length*np.sin(angle),-length*np.cos(angle)),axis=-1)
    assert np.all((length>=np.abs(model.u-model.v))&(length<=model.u+model.v))
    unc=model.inverse(hub,limit=False)
    raw_audit=limits(unc,stamp[mask],b)
    unc2=model.inverse(token["hub"],limit=False)
    data.update(b=b,raw_audit=raw_audit,interp_audit=limits(unc2,t,b))
    return data

def errors(sim,token,mask):
    if not mask.any():
        return None
    d=(sim[mask,:4].reshape(-1,2,2)-token["hub"][mask])*1000.
    pitch=np.rad2deg(sim[mask,4]+token["rpy"][mask,1])
    dx=np.linalg.norm(sim[mask,:4].reshape(-1,2,2),axis=-1)-np.linalg.norm(token["hub"][mask],axis=-1)
    return dict(n=int(mask.sum()),axle_mm=np.sqrt((d**2).sum(2).mean(0)).tolist(),
                leg_bias_mm=(dx.mean(0)*1000).tolist(),pitch_deg=float(np.sqrt(np.mean(pitch**2))))

def segment(data,interval=None,keep_xy=False,feedback=False):
    """Only local, measured pose resets. Preserve full CAN filtering, speed envelope and delay."""
    token,q,v,t,b=[data[k] for k in ("token","q","v","t","b")]
    idx=int(np.searchsorted(t,b))
    state=[]
    original=model.trace
    def trace():
        j=len(state)
        if interval is not None and j>=idx and (j-idx)%(interval//2)==0:
            linear=model.data.qvel[:2].copy()
            model.set_start(q[j],token["rpy"][j,:3],v[j],token["rpy"][j,3:])
            if keep_xy:
                model.data.qvel[:2]=linear
                mujoco.mj_forward(model.model,model.data)
        hub,pitch,gaps=original()
        state.append(np.r_[hub.ravel(),pitch,gaps,model.data.qpos[7:]])
        return hub,pitch,gaps
    unstable=None
    with patch.object(model,"trace",trace):
        try:
            pred,_,bad=model.forward(token,q,v,t,"feedback" if feedback else "can_hero_response",rc.driver,online_geometry=True)
        except ArithmeticError as exc:
            unstable=str(exc)
    sim=np.array(state)
    assert len(sim)==len(t)
    valid=limits(sim[:,8:],t,b)
    if not unstable:
        assert bad==valid["flag_n"]
        np.testing.assert_array_equal(sim,pred)
    # Forward responses are measured at 2 ms, before application of each new torque.
    # Exclude the artificially exact sample at each reset, even for full replays.
    windows={}
    for a,z in [(0,40),(40,80),(80,120),(120,160),(160,200),(0,200),(0,60)]:
        mask=(np.arange(len(t))>=idx+a//2)&(np.arange(len(t))<idx+z//2)
        mask&=(np.arange(len(t))-idx)%20!=0
        windows[f"{a}_{z}"]=None if (unstable and z>60) else errors(sim,token,mask)
    return dict(limits=valid,unstable=unstable,windows=windows)

def summary(cases,ids):
    rows=[cases[i] for i in ids]
    out={}
    for key in ("raw","interpolated",*rows[0]["tests"].keys()):
        results=[x[key] if key in x else x["tests"][key]["limits"] for x in rows]
        f=[r["first"] for r in results if r["first"]]
        out[key]=dict(n=len(results),flag_runs=len(f),
                      first_by_reason={k:sum(k in r["reasons"] for r in f) for k in results[0]["by_side"]},
                      any_by_reason={k:sum(sum(r["by_side"][k])>0 for r in results) for k in results[0]["by_side"]},
                      compression_span_mm=[min(min(r["compression_min_mm"]) for r in results),max(max(r["compression_max_mm"]) for r in results)])
        if key in rows[0]["tests"]:
            tests=[x["tests"][key] for x in rows]
            out[key]["unstable_n"]=sum(x["unstable"] is not None for x in tests)
            out[key]["windows"]={}
            for k in tests[0]["windows"]:
                valid=[x["windows"][k] for x in tests if x["windows"][k]]
                if not valid:
                    continue
                bias=np.array([x["leg_bias_mm"] for x in valid])
                out[key]["windows"][k]=dict(n=len(valid),axle_mm=float(np.mean([x["axle_mm"] for x in valid])),
                   by_side_mm=np.mean([x["axle_mm"] for x in valid],0).tolist(),
                   pitch_deg=float(np.mean([x["pitch_deg"] for x in valid])),
                   leg_bias_mm=bias.mean(0).tolist(),leg_longer_n=(bias>0).sum(0).tolist())
    return out

def main():
    prior=rc.read(HERE.parent/"clock_replay.json")["cases"]
    header=rc.read(rc.root/"calibration/measured_prefix.json")
    paths=[Path(r["path"]) for r in header["train"]+header["held"]+[header["left_video_case"]]]
    config=dict(frozen_sha256=rc.digest,free_mm=1000*plant.config["free_pin_distance_m"],
                stroke_mm=1000*plant.config["stroke_m"],knee_bounds_rad=model.knee_bounds.tolist(),
                table_min_rad=plant.minimum.tolist(),
                table_max_rad=(plant.minimum+(len(plant.tables[0])-1)*plant.spacing).tolist(),
                integration_dt_s=model.model.opt.timestep,
                convention="0 right, 1 left. CPU control clock, command and RX timing relative to first TX. Positions measured in body frame. Control rows before interpolation and 2 ms after interpolation checked with no knee clipping.",
                limitations="Reset body height by minimum gap, root translation velocity zero unless _xy (keeps simulated vx/vy). IMU offset fixed once at start, derived joint velocity centered difference, CAN filter history preserved. Not a deployable estimator. RX feedback is a sensitivity check only. Averages exclude every 40 ms grid origin in all variants. 200 ms errors for unstable rollouts omitted, flags retained.")
    cases=[]
    tests=dict(full={},at_balance=dict(interval=200),every40=dict(interval=40),every40_xy=dict(interval=40,keep_xy=True),every40_feedback=dict(interval=40,feedback=True))
    with np.load(rc.root/"calibration/measured_prefix.npz") as raw:
        for i,p in enumerate(paths):
            d=prepare(p,i,raw,prior[i])
            trials={k:segment(d,**kw) for k,kw in tests.items()}
            assert trials["full"]["limits"]["first"]["t_ms"]==prior[i]["first_spring_flag_ms"]
            cases.append(dict(id=i,b_ms=d["b"],raw=d["raw_audit"],interpolated=d["interp_audit"],tests=trials))
            print(i,d["raw_audit"]["flag_n"],[r["limits"]["flag_n"] for r in trials.values()],flush=True)
    data=dict(config=config,all13=summary(cases,range(13)),held8=summary(cases,(*rc.HELD,*rc.VIDEOS)),held6=summary(cases,rc.HELD),tune5=summary(cases,rc.TUNE),cases=cases)
    rc.write(HERE/"result.json",data)
    print(config,flush=True)

if __name__=="__main__":
    main()
