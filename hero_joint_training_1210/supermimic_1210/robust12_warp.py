"""Independent GPU CAN replay, adapted from check_hero_fold_warp_1207.run at 1ms damping."""
from pathlib import Path
import sys
B=Path(__file__).resolve().parent
sys.path.insert(0,str(B/'repeatability_1211/balance_tail_audit_1212'))
import replay_clock as rc
from check_hero_fold_warp_1207 import (wp,mjw,mujoco,torch,np,Plant,AXES,HERO_LOWER,HERO_UPPER,
                                        source_axis_speed,motoring_envelope,command_tape)
def run(ctx, calibration, cases, profile, online=False):
    device = "cuda:0"
    m = ctx.model
    count = len(cases)
    starts, velocities, tapes, gaps = [], [], [], []
    steps = max(len(t) for t,_ in cases)
    adaptive = "speed_slope" in profile
    if adaptive and not online:
        raise ValueError("Speed-dependent torque limits require the simulated axis state")
    for t,case in cases:
        q = ctx.inverse(case["hub"])[0]
        gaps.append(ctx.set_start(q,case["rpy"][0,:3],np.zeros(6),case["rpy"][0,3:]))
        starts.append(ctx.data.qpos.copy())
        velocities.append(ctx.data.qvel.copy())
        tape = case["command"] if adaptive else command_tape(case,t,profile,online)
        tapes.append(np.pad(tape,((0,steps-len(tape)),(0,0)),mode="edge"))

    wp.init()
    stream=wp.stream_from_torch(torch.cuda.current_stream())
    with wp.ScopedStream(stream):
        wm=mjw.put_model(m)
        data=mjw.put_data(m,mujoco.MjData(m),nworld=count,nconmax=96,njmax=384)
    qpos,qvel,applied=map(wp.to_torch,(data.qpos,data.qvel,data.qfrc_applied))

    def tensor(v):
        return torch.as_tensor(np.asarray(v),device=device,dtype=torch.float32)

    qpos.copy_(tensor(starts))
    qvel.copy_(tensor(velocities))
    tape=tensor(np.stack(tapes,1))
    plant=Plant(ctx.spec,calibration,device)
    a,b,lower,base,hs,ks,sign=map(tensor,(ctx.u,ctx.v,ctx.bend0,ctx.ref[[1,4]],
                                           ctx.axis_h,ctx.axis_k,AXES))
    history=[]
    invalid=torch.zeros(count,dtype=torch.int32,device=device)
    if adaptive:
        filtered = torch.zeros_like(tape[0])
        recorded = torch.empty_like(tape)
        alpha,gain,slope,onset=map(tensor,(profile["alpha"],profile["gain"],
                                         profile["speed_slope"],profile["speed_onset"]))
        delay=torch.as_tensor(profile["delay"],dtype=torch.long,device=device)
        channels=torch.arange(6,device=device)
    with wp.ScopedStream(stream):
        mjw.forward(wm,data)
        for i,frame in enumerate(tape):
            history.append(qpos.clone())
            z=qpos[:,7:]
            bend=lower+(z[:,[1,4]]-base)*ks
            radius2=a.square()+b.square()+2*a*b*bend.cos()
            length = radius2.sqrt()
            dlen=-a*b*bend.sin()/length*ks
            dtheta=b*(b+a*bend.cos())/radius2*ks
            if online:
                l=length.clamp(abs(HERO_LOWER-HERO_UPPER)+.005,HERO_LOWER+HERO_UPPER-.001)
                c=((l.square()+HERO_UPPER**2-HERO_LOWER**2)/(2*HERO_UPPER*l)).clamp(-.999,.999)
                s=(1.-c.square()).sqrt()
                deriv=-HERO_UPPER*s-HERO_UPPER**2*s*c/(HERO_LOWER**2-(HERO_UPPER*s).square()).sqrt()
                if adaptive:
                    speed=source_axis_speed(qvel[:,6:],dlen,dtheta,hs,deriv)
                    recorded[i]=motoring_envelope(frame,speed,slope,onset)
                    past=recorded[(i-delay).clamp_min(0),:,channels].T
                    filtered.lerp_(past,alpha)
                    frame=filtered*gain
                front,back=frame[:,[2,0]],frame[:,[3,1]]
                axial=(back-front)/deriv
                polar=-(front+back)
                wheels=-frame[:,[5,4]]
            else:
                axial,polar,wheels=frame.split(2,dim=1)
            k = sign * plant.linkage(z)*(dlen*axial+dtheta*polar)
            h = sign * hs * polar - k
            force,bad=plant.effort(z,qvel[:,6:],torch.stack((h,k,wheels),dim=-1).flatten(1))
            if ctx.end_damping is not None:
                depth=z[:,[1,4]].abs()
                coefficient=torch.zeros_like(depth)
                for onset,width,kp in np.atleast_2d(ctx.end_damping):
                    g=((depth-onset)/width).clamp(0.,1.)
                    coefficient+=kp*g.square()*(3.-2.*g)
                undamped=force[:,[1,4]].clone()
                force[:,[1,4]]-=coefficient*qvel[:,[7,10]]
            invalid+=bad.int()
            applied[:,6:]=force
            for micro in range(ctx.steps):
                mjw.step(wm,data)
                if micro==1:
                    depth=z[:,[1,4]].abs()
                    rate=qvel[:,[7,10]]
                    new=torch.zeros_like(depth)
                    for onset,width,kp in np.atleast_2d(ctx.end_damping):
                        g=((depth-onset)/width).clamp(0.,1.)
                        new+=kp*g.square()*(3-2*g)
                    applied[:,[7,10]]=undamped-new*rate
    joints=torch.stack(history).cpu().numpy()
    if not np.isfinite(joints).all():
        raise ArithmeticError("Warp returned a non-finite measured-input trajectory")
    out=[]
    for i,((time,case),reason) in enumerate(zip(cases,invalid.cpu().tolist(),strict=True)):
        pred=[]
        for j in range(len(time)):
            ctx.data.qpos[:]=joints[j,i]
            axle,pitch,gap=ctx.trace()
            pred.append(np.r_[axle.ravel(),pitch,gap,joints[j,i,7:]])
        out.append((np.asarray(pred),reason))
    return out



out=B/'whole_seated_prefix_audit_cuda/standing_campaign/recovery12/confirmRobustReal1'
audit=rc.read(out/'audit.json')
assert audit['physics']==rc.digest
src=np.load(out/'native.npz')
cases=[(np.arange(201)*2,{k:src[f'run{i:02d}_'+k] for k in ('rpy','hub','command')}) for i in range(13)]
res=run(rc.model,rc.stock['calibration'],cases,rc.driver,True)
records=[]
for i,(pred,bad) in enumerate(res):
    native=src[f'run{i:02d}_pred']
    def distance(ref):
        err=pred[:,:4].reshape(-1,2,2)-ref
        return float(np.sqrt((err**2).sum(-1).mean(0)).mean()*1000)
    records.append(dict(case=i,bad=int(bad),cpu_gpu_mm=distance(native[:,:4].reshape(-1,2,2)),
        measured_mm=distance(cases[i][1]['hub']),pitch_rms_deg=float(np.rad2deg(np.sqrt(np.mean((native[:,4]-pred[:,4])**2))))))
held=[r for r in records if r['case'] in (*rc.HELD,*rc.VIDEOS)]
report={k:float(np.mean([r[k] for r in held])) for k in ['bad','cpu_gpu_mm','measured_mm','pitch_rms_deg']}
print(report)
rc.write(out/'warp.json',dict(physics=rc.digest,held8=report,rows=records))
np.savez(out/'warp.npz',pred=np.stack([r[0] for r in res]))
