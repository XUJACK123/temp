"""Check whether the two large held-motion errors survive numerical bookkeeping changes."""
from prefix400 import HERE,Path,metrics,model,mujoco,np,patch,prepare,rc,replay,step
from mapping import torch

coef=torch.as_tensor(model.end_damping,dtype=torch.float32)

def f32(d):
    onset,width,maximum=coef.T
    q=torch.as_tensor(d.qpos[[8,11]],dtype=torch.float32)
    v=torch.as_tensor(d.qvel[[7,10]],dtype=torch.float32)
    x=((q.abs()[:,None]-onset)/width).clamp(0,1)
    return (-(maximum*x.square()*(3-2*x)).sum(1)*v).numpy()

def kernel(period):
    stride=int(period*2)
    assert stride in (1,2)
    def refresh(m,d,nstep):
        assert nstep==4
        base=d.qfrc_applied[[7,10]].astype("float32")-f32(d)
        for j in range(0,4,stride):
            if j:
                d.qfrc_applied[[7,10]]=base+f32(d)
            step(m,d,nstep=stride)
    return refresh

def run(d,period,proxy):
    token={k:v[:201] for k,v in d["token"].items()}
    q,v,t=[d[k][:201] for k in ("q","v","t")]
    assert np.array_equal(t,np.arange(0,402,2))
    saved=model.model.opt.tolerance
    try:
        if proxy:
            model.model.opt.tolerance=1.e-10
        if proxy and period!=2.:
            with patch.object(mujoco,"mj_step",kernel(period)):
                pred,_,bad=model.forward(token,q,v,t,"can_hero_response",rc.driver,online_geometry=True)
        else:
            pred,_,bad=replay(d,period,400.)
    finally:
        model.model.opt.tolerance=saved
    rmse=metrics(t,token,pred,0,400)
    hub=pred[:,:4].reshape(-1,2,2)
    errors=np.linalg.norm(hub-token["hub"],axis=2)*1000
    def first(mask):
        a=np.flatnonzero(mask)
        return int(t[a[0]]) if a.size else None
    return dict(metrics=rmse,spring_flags=int(bad),first_wheel_gap_lt_1mm_ms=[first(pred[:,j]<.001) for j in (6,7)],
        first_ge100mm_by_side_ms=[first(errors[:,j]>=100) for j in (0,1)],
        first_hip_error_gt10deg_ms=[first(np.abs(np.rad2deg(np.unwrap((pred[:,8:14]-q)[:,j])))>10) for j in (0,3)],
        hip_delta_end_deg=np.rad2deg((pred[-1,8:14]-q[-1])[[0,3]]).tolist(),
        wheel_gap_mm_at_120_180_240_300_400=(pred[[60,90,120,150,200],6:8]*1000).tolist(),
        pitch_error_deg_at_120_180_240_300_400=np.rad2deg((pred[:,4]+token["rpy"][:,1])[[60,90,120,150,200]]).tolist())

def main():
    header=rc.read(rc.root/"calibration/measured_prefix.json")
    paths=[Path(r["path"]) for r in header["train"]+header["held"]+[header["left_video_case"]]]
    prior=rc.read(HERE.parent/"clock_replay.json")["cases"]
    baseline=rc.read(HERE/"prefix400.json")
    rows=[]
    with np.load(rc.root/"calibration/measured_prefix.npz") as raw:
        for i,p in enumerate(paths):
            d=prepare(p,i,raw,prior[i])
            row=dict(id=i)
            for period,key in [(2.,"ms2"),(1.,"ms1"),(.5,"ms05")]:
                row[key]=run(d,period,True)
                if i in (5,6):
                    row[key+"_native"]=run(d,period,False)
                    assert abs(row[key+"_native"]["metrics"]["axle_mm"]-baseline["cases"][i][key]["cpu"]["0_400"]["axle_mm"])<1.e-6
            rows.append(row)
            print(i,[round(row[k]["metrics"]["axle_mm"],3) for k in ("ms2","ms1","ms05")],flush=True)
    def summarize(ids):
        results={}
        for key in ("ms2","ms1","ms05"):
            r=[rows[i][key] for i in ids]
            out={metric:float(np.mean([run["metrics"][metric] for run in r])) for metric in ("axle_mm","hip_deg","knee_deg","pitch_deg")}
            out["max_axle_mm"]=max(run["metrics"]["axle_mm"] for run in r)
            out["axle_above_50mm"]=[i for i in ids if rows[i][key]["metrics"]["axle_mm"]>50]
            out["flags"]=sum(run["spring_flags"] for run in r)
            results[key]=out
        return results
    held=summarize((*rc.HELD,*rc.VIDEOS))
    rc.write(HERE/"prefix400_precision.json",dict(held8=held,held6=summarize(rc.HELD),tune5=summarize(rc.TUNE),
            method="CPU sensitivity only, not a Warp run. Native solver tolerance 1e-10 and float32 substep correction matching the GPU diagnostic arithmetic. Same 0.5ms physics, 2ms motor update and other settings. Original arithmetic rerun for cases 5/6. No parameter fit or initial state change.",rows=rows))
    print(held,flush=True)

if __name__=="__main__":
    main()
