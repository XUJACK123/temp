"""Prespecified screening, mixed development and independent random sampling."""
from robust12_eval import (np,torch,time,read,sha,save_json,reset,substep,init_pose,contact,
                           perturb,servo,archive,Controller,metrics,history_data,describe,Path)
from collections import Counter
NAMES=['floor','tyre','joint','gain','delay','pose','imu','velocity']
DEFAULT=np.array([1.,1.,1.,1.,0.,0.,0.,0.])
WIDTH=np.array([.15,.15,.1,.05,2.,1.,1.,1.])

def singles(group):
    labels=['base','repeat']; rows=[DEFAULT,DEFAULT]
    for i in group:
        for u in ([-1,-.5,.5,1] if i<4 else [.25,.5,.75,1]):
            p=DEFAULT.copy()
            p[i]+=u*WIDTH[i]
            labels.append(f'{NAMES[i]}_{p[i]:.4g}')
            rows.append(p)
    return labels,np.array(rows)

def mixed(n,rng):
    assert n%27==0
    vals=rng.random((n,8))
    # 20 independent draws per seat x floor x tyre bin for n=540.
    cells=np.repeat(np.arange(9),n//27)
    for seat in range(3):
        ix=rng.permutation(cells)
        vals[seat::3,0]=(ix//3+vals[seat::3,0])/3
        vals[seat::3,1]=(ix%3+vals[seat::3,1])/3
    vals[:,:4]=2*vals[:,:4]-1
    vals[:,4]=rng.choice([0.,1.],n)
    vals[:,6]=1
    vals[:,7]=0
    return DEFAULT+WIDTH*vals

def prepare(out,env,arm,seed,n,m,params,fit=False):
    angles,data=history_data(out)
    rng=np.random.default_rng(seed+280001)
    e=env.e
    x=env.history.new_tensor
    src=[r['case'] for r in data if not fit or r['subset']=='fit']
    profile=rng.choice(src,n)
    original=reset(env,arm,seed,n,m,False,True)
    q=e.qpos
    old=torch.cat([env.angles(q[:,3:7])[:,:2],q[:,[7,8,10,11]]],1)
    pos=x(angles[profile]).repeat_interleave(m,0)
    p=x(params)
    delta=pos-old
    target=old+torch.atan2(delta.sin(),delta.cos())*p[:,5:6]
    if (p[:,5]>0).any():
        init_pose(env,target)
    bias=np.array([np.mean(data[j]['gyro'],axis=0) for j in profile])
    speeds=np.array([data[j]['speed'][rng.integers(data[j]['pre_n'])] for j in profile])
    assert not speeds.any(), 'Revisit wheel-speed history if stationary distribution changes'
    offset=x(bias).repeat_interleave(m,0)*p[:,6:7]*.25
    env.history[:,:,:3]+=offset[:,None]
    if (p[:,7]>0).any(): servo(env,p[:,7]>0)
    last=perturb(env,p)
    return dict(params=params,record=np.repeat(profile,m),seat=env.seat.cpu().numpy(),
                initial=e.qpos.cpu().numpy().copy(),velocity=e.qvel.cpu().numpy().copy(),
                gaps=env.wheel_ground_gap().cpu().numpy()*1000,mu=contact(env).cpu().numpy(),
                gyro_bias=offset.cpu().numpy()*4,friction=e.plant.friction.cpu().numpy().copy(),
                gain=e.wheel_plant.hero_port().gain.cpu().numpy().copy()),offset,last

def first(x):
    ix=np.flatnonzero(x)
    return int(ix[0])*10 if len(ix) else None

def summary(rows):
    n=len(rows)
    counts={f's{k}':sum(r['ms']>=1000*k and not r['guard'] for r in rows) for k in [1,3,5,10]}
    ok=[r for r in rows if not r['guard'] and r['ms']>=5000]
    p=len(ok)/n; w=1.96
    center=(p+w*w/(2*n))/(1+w*w/n)
    half=w*np.sqrt(p*(1-p)/n+w*w/(4*n*n))/(1+w*w/n)
    return dict(n=n,**counts,rate5=p,ci95=[center-half,center+half],
                guard=sum(bool(r['guard']) for r in rows),pressure=sum(r['pressure'] for r in rows),
                folded=sum(r['folded'] for r in rows),loaded=sum(r['load_ms']!=None for r in rows),
                high=sum(r['high_ms']!=None for r in rows),failures=dict(Counter(r['stage'] for r in rows if r['guard'] or r['ms']<5000)),
                median_entry_ms=float(np.median([r['entry'] for r in ok])) if ok else None,
                max_drift_m=max([r['drift'] for r in ok],default=None),
                median_final_height_mm=float(np.median([r['final_mm'] for r in ok])) if ok else None)

def analyze(out,s,xy,fold,pressure,setup,labels):
    rows=[]
    for i,z in enumerate(s):
        result=metrics(z,xy[i])
        _,on,g,h,b,o,gr,gl,fr,fl,roll,pitch,wr,wp,up=z.T
        enabled=on>0
        carry=enabled&(g==0)&(b==0)&(o==0)&(gr<=8)&(gl<=8)&(fr>=.12)&(fl>=.12)&(fr+fl>=.55)
        loss=enabled&(((gr>8)&(fr<.06))|((gl>8)&(fl<.06)))
        touch=enabled&(b>0)&np.maximum.accumulate(carry)
        k=result['first_ms']
        start=k//10 if k is not None else 0
        end=result['first_guard_ms']
        stop=end//10+1 if end!=None else len(z)
        rows.append(dict(lane=i,arm=labels[i%len(labels)],pair=i//len(labels),seat=int(setup['seat'][i]),
            case=int(setup['record'][i]),ms=int(result['bounded_ms']),guard=int(result['guard']),
            guard_ms=end,pressure=bool(pressure[i]),entry=k,stage=result['stage'],drift=float(result['max_excursion_m']),
            loss_ms=first(loss),contact_ms=first(touch),load_ms=first(carry),high_ms=first(carry&(h>=80)),
            folded=bool(fold[i]),max_pitch=float(abs(pitch[start:stop]).max(initial=0)),
            max_rate=float(abs(wp[start:stop]).max(initial=0)),final_mm=float(h[-1])))
    save_json(out/'rows.json',rows)
    scores={}
    for name in labels:
        group=[r for r in rows if r['arm']==name]
        scores[name]=summary(group)
        scores[name]['by_seat']=[summary([r for r in group if r['seat']==j]) for j in range(3)]
    save_json(out/'scores.json',scores)
    print({k:(r['s5'],r['guard']) for k,r in scores.items()},flush=True)
    return scores

@torch.inference_mode()
def trial(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,base,*,seed,n,labels,params,
          controller=None,horizon=1500):
    rec=archive(out,config)
    m=len(labels)
    started=time.monotonic()
    torch.manual_seed(seed)
    env=env_type(factory,n*m,seed,ref)
    try:
        teacher.configure(env,config)
        info=describe(env)
        setup,offset,last=prepare(out,env,arm,seed,n,m,params)
        np.savez(out/'setup.npz',**setup)
        digest=sha(out/'setup.npz')
        save_json(out/'manifest.json',dict(plant=info,labels=labels,columns=NAMES,n=n,seed=seed,
                  steps=horizon,physics=config['physics'],damping_ms=1.,setup=digest,code=sha(Path(__file__)),
                  env_sha=sha(Path(__file__).with_name('robust12_eval.py')),checkpoint=sha(out.parent/'confirmRobustPack1/rise206.pt')))
        policy=Controller(actor.second,model,rec) if controller is None else controller(actor.second,model,rec,env)
        e=env.e
        trace=teacher.SupportTrace(out/'trace')
        trace.begin(env)
        xy=[];cmd=[];hist=[];hubs=[];pressure=env.done.clone()
        chunks=[]
        def flush(t):
            path=out/f'segment_{t:04d}.npz'
            samples={}
            for k,seq in [('s',trace.samples),('xy',xy),('cmd',cmd),('history',hist),('hubs',hubs)]:
                if seq:
                    samples[k]=torch.stack(seq,1).cpu().numpy()
                    seq.clear()
            np.savez(path,**samples,folded=env.deep_folded.cpu().numpy(),pressure=pressure.cpu().numpy())
            chunks.append(path)
        with substep(env,1.):
            for t in range(horizon+1):
                live=(e.phase>0)&~env.done
                trace.sample(env,live)
                xy.append(e.qpos[:,:2].clone())
                if t%100==0: save_json(out/'progress.json',dict(tick=t,live=int(live.sum()),sec=time.monotonic()-started))
                if t==horizon:
                    flush(t)
                    break
                a=policy.step(env.history)
                if t<350:
                    cmd.append(a.clone());hist.append(env.history[:,-1].clone())
                    hubs.append(e.wheel_plant.geom_pos[:,e.wheel_plant.wheels].clone())
                env.step(a,1501)
                env.history[:,-1,:3]+=offset
                pressure|=live&e.pressure_limited
                if t%100==99: flush(t)
        def merge(key):
            parts=[]
            for path in chunks:
                with np.load(path) as sample:
                    if key in sample: parts.append(sample[key])
            return np.concatenate(parts,1)
        s=merge('s'); pos=merge('xy')
        assert s.shape==(n*m,horizon+1,15)
        assert np.isfinite(s).all() and np.isfinite(pos).all()
        assert np.allclose(setup['mu'],contact(env).cpu().numpy())
        np.savez(out/'motion.npz',s=s,xy=pos,cmd=merge('cmd'),history=merge('history'),hubs=merge('hubs'),
                 folded=env.deep_folded.cpu().numpy(),pressure=pressure.cpu().numpy())
        return analyze(out,s,pos,env.deep_folded.cpu().numpy(),pressure.cpu().numpy(),setup,labels)
    finally: env.e.close()

def entry(*args):
    out=args[0]
    mode=out.name[len('confirmRobust'):]
    if mode.startswith('Single'):
        group=int(mode[6])
        labels,table=singles(([0,1,2,3],[4,5,6])[group])
        if group==1:
            extra=DEFAULT.copy();extra[7]=1
            labels.append('velocity')
            table=np.vstack([table,extra])
        return trial(*args,seed=672471,n=108,labels=labels,params=np.tile(table,(108,1)))
    if mode.startswith('Mix'):
        seed=674572
        return trial(*args,seed=seed,n=540,labels=['mixed'],params=mixed(540,np.random.default_rng(seed)))
    from robust12_opt import experiment
    return experiment(*args)
