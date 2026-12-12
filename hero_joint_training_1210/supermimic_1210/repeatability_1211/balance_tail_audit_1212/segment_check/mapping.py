"""Raw encoder cross-check plus a near-boundary replay and numerical sensitivity test."""
from check import HERE,Path,errors,limits,model,mujoco,np,patch,plant,prepare,rc,torch
import hashlib
from replay_hero_fold_1207 import HERO_LOWER, HERO_UPPER

def lengths(k):
    bend=model.bend0+(np.asarray(k)-model.ref[[1,4]])*model.axis_k
    return 1000*np.sqrt(model.u**2+model.v**2+2*model.u*model.v*np.cos(bend))

def geometry():
    maximum=np.array([-3.95,3.95])
    bounds=np.array([plant.minimum[0].item(),(plant.minimum[1]+(len(plant.tables[1])-1)*plant.spacing[1]).item()])
    nodes=[]
    for s,table in enumerate(plant.tables):
        x=(torch.arange(len(table))*plant.spacing[s]+plant.minimum[s]).numpy()
        comp=1000*(plant.config["free_pin_distance_m"]-table[:,0].numpy())
        order=np.argsort(comp)
        nodes.append(np.interp(80.1,comp[order],x[order]))
    return dict(min_leg_knee_limit_mm=lengths(maximum).tolist(),leg_table_end_mm=lengths(bounds).tolist(),
                knee_at_guard_rad=nodes,leg_at_guard_mm=lengths(nodes).tolist(),link_m=[model.u.tolist(),model.v.tolist()])

def mapping(p):
    rows=rc.rows(p/"control_imu_legs.csv")
    motors=rc.rows(p/"six_motor_can.csv")
    start=next(i for i,r in enumerate(rows) if r["startup_stage"]=="balance")
    dt=(rc.matrix(rows,("control_us",))[:,0]-float(rows[start]["control_us"]))/1000.
    mask=(dt>=0)&(dt<=200.01)
    leg=rc.matrix(rows,("right_leg_length","left_leg_length"))[mask]
    axis=rc.matrix(motors,("axis_angle_rad",)).reshape(-1,6)[mask]
    half=((axis[:,(3,1)]-axis[:,(2,0)])%(2*np.pi))*.5
    inferred=HERO_UPPER*np.cos(half)+np.sqrt(HERO_LOWER**2-(HERO_UPPER*np.sin(half))**2)
    raw=model.inverse(np.stack((leg*0,-leg),axis=-1),limit=False)
    censored=model.inverse(np.stack((leg*0,-leg),axis=-1))
    guard=limits(raw,dt[mask],0.)
    return dict(n=len(leg),first_ms=guard["first_db_ms"],
                peak_knee_rad=np.abs(raw[:,[1,4]]).max(0).tolist(),
                axis_reconstruction_rmse_mm=(np.sqrt(np.mean((inferred-leg)**2,0))*1000).tolist(),
                axis_reconstruction_max_mm=(np.abs(inferred-leg).max(0)*1000).tolist(),
                at_balance_mm=(leg[0]*1000).tolist(),minimum_mm=(leg.min(0)*1000).tolist(),
                clip_count=(np.abs(raw-censored)>1.e-8)[:,[1,4]].sum(0).tolist(),
                clip_delta_mm=(lengths(censored[:,[1,4]])-1000*leg).max(0).tolist())

def cushion(d):
    onset,width,maximum=np.asarray(model.end_damping).T
    level=np.clip((np.abs(d.qpos[[8,11]])[:,None]-onset)/width,0.,1.)
    return (maximum*level**2*(3.-2.*level)).sum(1)*d.qvel[[7,10]]

step=mujoco.mj_step

def substep(m,d,nstep):
    # CPU diagnostic only. Keep the same transmitted drive + spring force for 2 ms,
    # recompute the already-present damping term at the solver cadence.
    applied=d.qfrc_applied[[7,10]].copy()+cushion(d)
    for j in range(nstep):
        if j:
            d.qfrc_applied[[7,10]]=applied-cushion(d)
        step(m,d)

def probe(data,reset=True,fast=False,feedback=False,match_solver=False):
    token,q,v,t,b=[data[k] for k in ("token","q","v","t","b")]
    end=int(np.searchsorted(t,b+40.))
    # Save CPU time by cutting off after 40 ms. No approximation to the prefix or actuator history.
    token={k:value[:end] for k,value in token.items()}
    q,v,t=q[:end],v[:end],t[:end]
    idx=int(np.searchsorted(t,b))
    assert idx+19<len(t)
    state=[]
    original=model.trace
    def trace():
        j=len(state)
        if reset and j in (idx-60,idx-40,idx-20,idx):
            model.set_start(q[j],token["rpy"][j,:3],v[j],token["rpy"][j,3:])
        hub,pitch,gaps=original()
        state.append(np.r_[hub.ravel(),pitch,gaps,model.data.qpos[7:],model.data.qvel[6:],cushion(model.data)])
        return hub,pitch,gaps
    opt=model.model.opt
    mode="feedback" if feedback else "can_hero_response"
    sol=(opt.iterations,opt.ls_iterations,opt.tolerance)
    unstable=None
    try:
        if match_solver:
            opt.iterations,opt.ls_iterations,opt.tolerance=12,6,min(opt.tolerance,1e-10)
        with patch.object(model,"trace",trace),patch.object(mujoco,"mj_step",substep if fast else step):
            try:
                model.forward(token,q,v,t,mode,rc.driver,online_geometry=True)
            except ArithmeticError as exc:
                unstable=str(exc)
    finally:
        opt.iterations,opt.ls_iterations,opt.tolerance=sol
    s=np.array(state)
    windows={}
    for start,stop in [(-120,-80),(-80,-40),(-40,0),(0,10),(0,40)]:
        mask=(np.arange(len(t))>idx+start//2)&(np.arange(len(t))<idx+stop//2)
        windows[f"{start}_{stop}"]=errors(s,token,mask)
    peak=np.abs(s[idx:][:,[15,18]]).max(0)
    invalid=limits(s[idx:,8:14],t[idx:],b)
    return dict(unstable=unstable,windows=windows,initial_knee_velocity=s[idx,[15,18]].tolist(),
                peak_knee_velocity=peak.tolist(),peak_abs_cushion_nm=np.max(np.abs(s[idx:,-2:]),0).tolist(),
                first=invalid["first"])

def summary(cases,ids):
    rows=[cases[i] for i in ids]
    stats={}
    for k in rows[0]["map"]:
        if k=="first_ms":
            stats[k]={}
            for what in rows[0]["map"][k]:
                valid=[r["map"][k][what] for r in rows if r["map"][k][what] is not None]
                stats[k][what]=[min(valid),float(np.median(valid)),max(valid)] if valid else None
        else:
            stats[k]=np.percentile([r["map"][k] for r in rows],[0,50,100],axis=0).tolist()
    metrics={}
    for key in rows[0]["tests"]:
        trials=[r["tests"][key] for r in rows]
        valid=[r for r in trials if not r["unstable"]]
        clean=[r for r in valid if not r["first"]]
        windows={}
        for k in valid[0]["windows"]:
            values=[r["windows"][k] for r in valid]
            bias=np.array([x["leg_bias_mm"] for x in values])
            windows[k]=dict(axle_mm=float(np.mean([x["axle_mm"] for x in values])),leg_bias_mm=bias.mean(0).tolist(),
                            leg_longer_n=(bias>0).sum(0).tolist(),pitch_deg=float(np.mean([x["pitch_deg"] for x in values])))
        metrics[key]=dict(n=len(trials),without_numerical_warning=len(valid),without_warning_or_flag=len(clean),
                median_peak_knee_speed=np.median([r["peak_knee_velocity"] for r in valid],0).tolist(),
                median_peak_cushion_nm=np.median([r["peak_abs_cushion_nm"] for r in valid],0).tolist(),windows=windows)
    return dict(mapping_min_median_max=stats,replay=metrics)

def main():
    root=HERE.parents[2]/"whole_seated_prefix_audit_cuda"
    ports=[root,root/"standing_campaign/case7_ascent_3h_1212/physical_review/paired_runtime",root/"standing_campaign/feedback_probe_1212/runtime"]
    configs={}
    for port in ports:
        file=port/"wheel_plant.json"
        if not file.is_file():
            continue
        configs[str(port.relative_to(root))]=dict(sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
            parsed_equal=rc.read(file)==rc.cfg,hero_profile_equal=rc.read(file)["hero_fold_profile"]==rc.profile)
    opt=model.model.opt
    settings=dict(native=[opt.iterations,opt.ls_iterations,opt.tolerance],
        generated_portable_warp=[12,6,1.e-10],runtime_config=configs,
        details="Matched solver is a CPU proxy only, not a GPU run. 40 ms local resets at b-120, -80, -40 and 0 with measured IMU/joint velocities, zero root linear velocity. Prefix carries driver response. Excludes reset samples, same input CAN held 2 ms. Fast refreshes only the end-stop damping effort at each 0.5 ms. RX current is a sensitivity only. Timings and motion reflect historic fold, not the current get-up policy.")
    print(geometry(),settings,flush=True)
    prior=rc.read(HERE.parent/"clock_replay.json")["cases"]
    header=rc.read(rc.root/"calibration/measured_prefix.json")
    paths=[Path(r["path"]) for r in header["train"]+header["held"]+[header["left_video_case"]]]
    cases=[]
    with np.load(rc.root/"calibration/measured_prefix.npz") as raw:
        for i,p in enumerate(paths):
            d=prepare(p,i,raw,prior[i])
            tests=dict(full=dict(reset=False),local={},local_rx=dict(feedback=True),local_12_6=dict(match_solver=True),
                       local_fast=dict(fast=True),full_fast=dict(reset=False,fast=True))
            result={k:probe(d,**kwargs) for k,kwargs in tests.items()}
            info=mapping(p)
            cases.append(dict(id=i,map=info,tests=result))
            print(i,info["minimum_mm"],info["axis_reconstruction_max_mm"],[round(np.mean(x["windows"]["0_40"]["axle_mm"]),1) for x in result.values()],flush=True)
    rc.write(HERE/"mapping.json",dict(settings=settings,geometry=geometry(),all13=summary(cases,range(13)),
        held8=summary(cases,(*rc.HELD,*rc.VIDEOS)),held6=summary(cases,rc.HELD),tune5=summary(cases,rc.TUNE),cases=cases))

if __name__=="__main__":
    main()
