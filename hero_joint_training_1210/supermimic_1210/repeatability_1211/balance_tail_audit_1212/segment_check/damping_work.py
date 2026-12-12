"""Check mechanical work of stale damping from a common measured pose, before knee limits."""
from mapping import HERE,Path,cushion,model,mujoco,np,patch,prepare,rc,step

def work(data):
    token,q,v,t,b=[data[k] for k in ("token","q","v","t","b")]
    idx=int(np.searchsorted(t,b))
    end=idx+11
    token={k:value[:end] for k,value in token.items()}
    q,v,t=q[:end],v[:end],t[:end]
    original=model.trace
    def trial(skip):
        record=[]
        count=-1
        def trace():
            nonlocal count
            count+=1
            if count==idx:
                model.set_start(q[count],token["rpy"][count,:3],v[count],token["rpy"][count,3:])
            return original()
        def dynamics(m,d,nstep):
            if count<idx:
                return step(m,d,nstep=nstep)
            applied=d.qfrc_applied[[7,10]].copy()+cushion(d)
            for j in range(nstep):
                if j%skip==0:
                    damp=-cushion(d)
                    if j:
                        d.qfrc_applied[[7,10]]=applied+damp
                q0=d.qpos[[8,11]].copy()
                v0=d.qvel[[7,10]].copy()
                step(m,d)
                q1=d.qpos[[8,11]].copy()
                v1=d.qvel[[7,10]].copy()
                dwork=damp*(q1-q0)
                record.append(dict(ms=(len(record)+1)*.5,q_before=q0.tolist(),q_after=q1.tolist(),
                    dq_before=v0.tolist(),dq_after=v1.tolist(),applied_nm=applied.tolist(),
                    damping_nm=damp.tolist(),damping_work_j=dwork.tolist(),
                    initial_power_w=(damp*v0).tolist(),
                    in_bounds=bool(max(np.abs(np.r_[q0,q1]))<=3.95)))
        with patch.object(model,"trace",trace),patch.object(mujoco,"mj_step",dynamics):
            pred,_,_=model.forward(token,q,v,t,"can_hero_response",rc.driver,online_geometry=True)
        assert len(record)==40
        return record
    trials={"hold2":trial(4),"hold1":trial(2),"hold05":trial(1)}
    for k,r in trials.items():
        assert r[0]==trials["hold2"][0]
        assert all(x["applied_nm"]==trials["hold2"][0]["applied_nm"] for x in r[:4])
    common=next((i for i in range(40) if not all(x[i]["in_bounds"] for x in trials.values())),40)
    windows={}
    for key,r in trials.items():
        stats={}
        for name,span in (("first_2_ms",4),("first_4_ms",8),("first_6_ms",12),("first_8_ms",16),("common",common)):
            if span>common:
                stats[name]=None
                continue
            dw=np.array([x["damping_work_j"] for x in r[:span]])
            pw=np.array([x["initial_power_w"] for x in r[:span]])
            dq=np.array([x["dq_after"] for x in r[:span]])
            stats[name]=dict(n=span,net_j=float(dw.sum()),positive_j=float(np.maximum(dw,0).sum()),
                positive_power_ticks=int(np.sum(np.max(pw,1)>1e-6)),peak_abs_rad_s=float(np.abs(dq).max()))
        windows[key]=stats
    return dict(reset_ms=t[idx],elapsed_from_balance_ms=t[idx]-b,common_clean_ms=.5*common,windows=windows,trials=trials)

def summarize(cases,ids):
    rows=[cases[i] for i in ids]
    result={}
    for name in rows[0]["windows"]:
        items={}
        for span in rows[0]["windows"][name]:
            valid=[x["windows"][name][span] for x in rows if x["windows"][name][span] is not None]
            if not valid:
                continue
            items[span]=dict(n=len(valid),net_positive=sum(x["net_j"]>1.e-6 for x in valid),
               any_positive_work=sum(x["positive_j"]>1.e-6 for x in valid),
               any_positive_power=sum(x["positive_power_ticks"]>0 for x in valid),
               peak_abs_rad_s_median=float(np.median([x["peak_abs_rad_s"] for x in valid])),
               median_net_j=float(np.median([x["net_j"] for x in valid])),
               median_positive_j=float(np.median([x["positive_j"] for x in valid])))
        result[name]=items
    return result

def main():
    prior=rc.read(HERE.parent/"clock_replay.json")["cases"]
    header=rc.read(rc.root/"calibration/measured_prefix.json")
    paths=[Path(r["path"]) for r in header["train"]+header["held"]+[header["left_video_case"]]]
    cases=[]
    with np.load(rc.root/"calibration/measured_prefix.npz") as raw:
        for i,p in enumerate(paths):
            d=prepare(p,i,raw,prior[i])
            result=work(d)
            cases.append(result)
            print(i,result["common_clean_ms"],[round(v["common"]["net_j"],4) for v in result["windows"].values()],flush=True)
    rc.write(HERE/"work.json",dict(method="One local reset at first 2 ms tick >= balance. Exact same prefix, IMU/joint velocities, actuator history and initial motor + spring effort. Driver updates every 2 ms, numerical step 0.5 ms, isolated damping sampled every 2/1/0.5 ms. Mechanical work per knee is the actual held damping torque times angular displacement in each integrator step. Power is computed with the beginning-of-substep velocity. All summarized windows end before any variant crosses the configured 3.95 rad bound in either knee. Last 20 ms shown for inspection only, never interpreted as a real trajectory.",
        all13=summarize(cases,range(13)),held8=summarize(cases,(*rc.HELD,*rc.VIDEOS)),cases=cases))

if __name__=="__main__":
    main()
