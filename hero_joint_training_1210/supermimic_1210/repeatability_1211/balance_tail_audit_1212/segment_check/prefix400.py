"""Held-out open-loop 0..400 ms; vary only the refresh of the deep-fold damping term."""
from mapping import HERE,Path,cushion,model,mujoco,np,patch,prepare,rc,step,substep
from check import limits
from replay_hero_fold_1207 import compare,wrap

def refresh1(m,d,nstep):
    assert nstep==4
    base=d.qfrc_applied[[7,10]].copy()+cushion(d)
    step(m,d,nstep=2)
    d.qfrc_applied[[7,10]]=base-cushion(d)
    step(m,d,nstep=2)

def replay(data,period,end):
    mask=data["t"]<=end
    token={k:value[mask] for k,value in data["token"].items()}
    q,v,t=[data[k][mask] for k in ("q","v","t")]
    assert t[0]==0 and t[-1]==end and np.all(np.diff(t)==2)
    assert model.model.opt.timestep==.0005 and model.steps==4
    kernel={2.:step,1.:refresh1,.5:substep}[period]
    # Preserve the CAN hold, initial contact correction, envelope and model integrator.
    with patch.object(mujoco,"mj_step",kernel):
        pred,gaps,bad=model.forward(token,q,v,t,"can_hero_response",rc.driver,online_geometry=True)
    invalid=limits(pred[:,8:14],t,0.)
    assert bad==invalid["flag_n"]
    return pred,gaps,bad

def metrics(t,real,pred,start,stop):
    mask=(t>=start)&(t<=stop)
    joints=model.inverse(real["hub"],limit=False)
    assert np.max(np.abs(joints[:,[1,4]]))<3.95
    sim=pred[:,8:14]
    delta=wrap(sim-joints)
    # Estimate equivalent joint rates identically on measured and simulated outputs.
    # Do not differentiate over wrapped angle jumps and do not use any future sample >400ms.
    speed=(np.gradient(np.unwrap(sim,axis=0),rc.DT,axis=0)
           -np.gradient(np.unwrap(joints,axis=0),rc.DT,axis=0))
    velmask=mask.copy()
    velmask[0]=velmask[-1]=False
    pred_hub=pred[:,:4].reshape(-1,2,2)
    dx=(pred_hub-real["hub"])*1000.
    pitch=np.rad2deg(pred[:,4]+real["rpy"][:,1])
    def rms(x,valid=mask):
        return np.sqrt((x[valid]**2).mean(0))
    axle=rms(np.linalg.norm(dx,axis=-1))
    hip,knee=[np.rad2deg(rms(delta[:,ids])) for ids in ([0,3],[1,4])]
    hip_speed,knee_speed=[rms(speed[:,ids],velmask) for ids in ([0,3],[1,4])]
    return dict(axle_mm=float(axle.mean()),axle_by_side_mm=axle.tolist(),
                hip_deg=float(hip.mean()),hip_by_side_deg=hip.tolist(),
                knee_deg=float(knee.mean()),knee_by_side_deg=knee.tolist(),
                hip_speed_rad_s=float(hip_speed.mean()),knee_speed_rad_s=float(knee_speed.mean()),
                pitch_deg=float(rms(pitch)),leg_bias_mm=(1000*(np.linalg.norm(pred_hub[mask],axis=2)
                           -np.linalg.norm(real["hub"][mask],axis=2))).mean(0).tolist())

def summarize(cases,ids,ref):
    held=[cases[i] for i in ids]
    output={}
    for period in ("ms2","ms1","ms05"):
        trials=[c[period] for c in held]
        result=dict(n=len(held),flagged=[h["id"] for h in held if h[period]["bad"]],windows={})
        for interval in trials[0][ref]:
            stats={}
            for key in trials[0][ref][interval]:
                values=np.array([c[period][ref][interval][key] for c in held])
                base=np.array([c["ms2"][ref][interval][key] for c in held])
                stats[key]=dict(mean=values.mean(0).tolist(),median=np.median(values,0).tolist(),
                    improved=(values<base-1.e-6).sum(0).tolist(),worse=(values>base+1.e-6).sum(0).tolist(),
                    max=values.max(0).tolist(),mean_without_worst_axle=None)
                if key=="axle_mm":
                    stats[key]["worst_id"]=int(held[values.argmax()]["id"])
                    stats[key]["mean_without_worst_axle"]=float(np.delete(values,values.argmax()).mean())
            result["windows"][interval]=stats
        result["missed_bilateral_200mm"]=[h["id"] for h in held if h[period]["events"][ref]["200"][1] is None]
        result["reference_missed_bilateral_200mm"]=[h["id"] for h in held if h[period]["events"][ref]["200"][0] is None]
        output[period]=result
    return output

def main():
    header=rc.read(rc.root/"calibration/measured_prefix.json")
    paths=[Path(r["path"]) for r in header["train"]+header["held"]+[header["left_video_case"]]]
    prior=rc.read(HERE.parent/"clock_replay.json")["cases"]
    manifest=rc.read(rc.cfgpath.parent/"calibration_manifest.json")
    assert manifest["plant_sha256"]==rc.digest
    assert tuple(map(int,manifest["comparison_cases"]))==(*rc.HELD,*rc.VIDEOS)
    cases=[]
    with np.load(rc.root/"calibration/measured_prefix.npz") as raw:
        for i,p in enumerate(paths):
            d=prepare(p,i,raw,prior[i])
            case=dict(id=i,balance_ms=d["b"],nominal_balance_ms=prior[i]["nominal_balance_ms"])
            end=max(400.,prior[i]["nominal_balance_ms"])
            t,nom=rc.archived_case(raw,i,end)
            assert d["b"]>400 and np.array_equal(nom["command"],d["token"]["command"][:len(t)])
            nom["rpy"][:,:3]+=rc.corrected(model,nom,model.inverse(nom["hub"]),[0.,0.])
            assert np.allclose(nom["rpy"][0],d["token"]["rpy"][0])
            for period,key in [(2.,"ms2"),(1.,"ms1"),(.5,"ms05")]:
                pred,gaps,bad=replay(d,period,end)
                entry=dict(bad=bad,events={})
                if key=="ms2":
                    original=t<=prior[i]["nominal_balance_ms"]
                    r=compare(t[original],{k:x[original] for k,x in nom.items()},pred[original],gaps,bad)
                    err=np.max(np.abs(np.array(r["axle_rmse_mm"])-prior[i]["old"]["axle_rmse_mm"]))
                    assert err<1.e-6
                    case["reproduction_error_mm"]=float(err)
                    base=pred
                entry["first_1mm_divergence_ms"]=None
                divergence=np.linalg.norm((pred[:201,:4]-base[:201,:4]).reshape(-1,2,2),axis=-1).max(1)>.001
                if divergence.any():
                    entry["first_1mm_divergence_ms"]=float(t[np.flatnonzero(divergence)[0]])
                for ref,token in [("cpu",d["token"]),("nominal",nom)]:
                    sub={k:x[:201] for k,x in token.items()}
                    entry[ref]={f"{a}_{b}":metrics(t[:201],sub,pred[:201],a,b)
                        for a,b in [(0,400),(0,100),(100,200),(200,300),(300,400),(0,220),(222,400)]}
                    entry["events"][ref]=compare(t[:201],sub,pred[:201],gaps,bad)["reach_time_measured_sim_ms"]
                case[key]=entry
            cases.append(case)
            print(i,[round(case[key]["cpu"]["0_400"]["axle_mm"],3) for key in ("ms2","ms1","ms05")],flush=True)
    result=dict(frozen_sha256=rc.digest,phase=manifest["phase"],physical_step_ms=.5,can_update_ms=2.,
           primary_clock="Elapsed control_us, separately anchored to the first leg command >0.25 Nm. The archived nominal t_ms is a sensitivity reference. Both use identical held CAN commands and the same initial orientation correction. Absolute inter-clock offset unresolved.",
           method="Native CPU open loop from seated initial state, no resets, only end-of-travel damping refresh changes. 0 through 400ms inclusive at 2ms. RMSE per side then mean across sides and cases. Hip and knee are equivalent joint angles from reported axle geometry without clipping, rates use matched centered finite differences. Not directly measured motor shaft angles or velocities.",
           side_order=["right","left"],reproduction_error_mm=max(c["reproduction_error_mm"] for c in cases),
           held8=summarize(cases,(*rc.HELD,*rc.VIDEOS),"cpu"),held6=summarize(cases,rc.HELD,"cpu"),
           tune5=summarize(cases,rc.TUNE,"cpu"),nominal8=summarize(cases,(*rc.HELD,*rc.VIDEOS),"nominal"),
           cases=cases)
    rc.write(HERE/"prefix400.json",result)
    for group in ("held8","held6","nominal8","tune5"):
        for p,v in result[group].items():
            row=v["windows"]["0_400"]
            print(group,p,[round(row[k]["mean"],3) for k in ("axle_mm","hip_deg","knee_deg","pitch_deg")])

if __name__=="__main__":
    main()
