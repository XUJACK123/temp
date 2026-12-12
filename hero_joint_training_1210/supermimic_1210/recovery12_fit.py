"""CEM over a bounded board-feedback pulse. Scores only in the physical simulator."""
from pathlib import Path
import hashlib, json, time
import torch
import numpy as np
from recovery12 import reset, fork, run, AscentResidual, RolloutHead, save_json
from recovery12_substep import substep

def rewards(s,xy):
    # Recorded truth is used for scoring only. All episodes start seated.
    t,on,g,h,b,o,gr,gl,fr,fl,roll,pitch,wr,wp,up=s.transpose(2,0,1)
    on=on>0
    unloaded=np.maximum.accumulate(on&(((gr>8)&(fr<.06))|((gl>8)&(fl<.06))),axis=1)
    valid=(g==0)&on&~unloaded
    carried=valid&(b==0)&(o==0)&(gr<=8)&(gl<=8)&(fr>=.12)&(fl>=.12)&(fr+fl>=.55)
    strict=carried&(h>=80)&(up>0)&(np.maximum(abs(wr),abs(wp))<=.5)&(np.maximum(abs(roll),abs(pitch))<=np.deg2rad(8))
    # Exact bound used in standing_baseline.metrics: end of the first 30 cm excursion in each interval.
    i=np.arange(s.shape[1])
    anchor=np.maximum.accumulate(np.where(strict,0,i+1),axis=1).clip(max=len(i)-1)
    displacement=np.linalg.norm(xy-xy[np.arange(len(xy))[:,None],anchor],axis=2)
    excursion=np.maximum.accumulate(np.where(strict&(displacement>.30),i+1,0),axis=1)>anchor
    span=np.where(strict&~excursion,i-anchor,0).max(1)
    # No credit for ending early. Give +0.01 per 10 ms of the longest continuous hold.
    terms=dict(hold=.01*span, progress=.001*np.where(carried,h.clip(0,165),0).max(1),
          contact=.0006*carried[:,100:].sum(1),failure=-.18*(~valid[:,-1]),
          missing=-.001*(~valid[:,100:260]).sum(1),belly=-.002*(valid[:,100:]&(b[:,100:]>0)).sum(1))
    for name,v,weight in [('pitch',pitch/.22,.0008),('rate',wp/2,.0006),('roll_rate',wr/2,.0004),
                          ('asym',(gr-gl)/8,.0005)]:
        terms[name]=-weight*(np.nan_to_num(abs(v),nan=1).clip(0,1)*valid)[:,94:240].sum(1)
    return sum(terms.values()),span,terms


# onset, duration, mirror knee, common wheel, mirror hip, knee asymmetry, hip asymmetry,
# roll rate to differential knee, pitch rate to wheel, pitch rate to knee
ZERO=np.array([94.,11.,0,0,0,0,0,0,0,0])
FIXED=np.array([94.,11.,.035,.055,0,0,0,0,0,0])
INIT=np.array([93.7,11.,.057,.047,0,0,0,0,0,0])
LOW=np.array([90.,5.,-.04,-.08,-.05,-.05,-.045,-.04,-.06,-.04])
HIGH=np.array([99.,18.,.10,.14,.05,.05,.045,.04,.06,.04])
STD=np.array([1.25,2.2,.025,.036,.018,.014,.012,.015,.023,.016])

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Pulse:
    def __init__(self,candidates,template):
        self.candidates=candidates
        self.template=template
    def prepare(self,actor,env,gid,control):
        self.params=env.history.new_tensor(self.candidates)[gid]
        self.rates=env.history.new_tensor(self.template)
        self.control=control
    def act(self,actor,env,h,a,t,live):
        if not 90<=t<=116: return a
        start,length,k,w,p,ak,ap,roll_gain,w_gain,k_gain=self.params.T
        amp=torch.minimum((t-start+1.)/3,(start+length-t)/3).clamp(0,1)
        enabled=live&self.control.allowed&(actor.route==1)&(amp>0)
        amp=amp*enabled
        delta=(4*h[:,-32:-30]-self.rates[t-90]).clamp(-1.,1.)
        ak=ak+roll_gain*delta[:,0]
        k=k+k_gain*delta[:,1]
        w=w+w_gain*delta[:,1]
        corr=torch.stack([(p+ap).clamp(-.060,.060),(k+ak).clamp(-.105,.105),w.clamp(-.14,.14),
                    (-p+ap).clamp(-.060,.060),(-k+ak).clamp(-.105,.105),w.clamp(-.14,.14)],1)
        return torch.where(enabled[:,None],(a+amp[:,None]*corr).clamp(-1,1),a)


def validate_and_template(out):
    histories=[]
    records=[]
    for name in ('step1','step2'):
        r=out.parent/name
        a=np.load(r/'motion.npz')
        rows=json.loads((r/'rows.json').read_text())
        score,span,terms=rewards(a['s'],a['xy'])
        assert np.isfinite(score).all() and np.array_equal(10*span,[r['ms'] for r in rows])
        assert np.min(score[span>=100])>np.max(score[span==0])
        mask=(span>=100)&np.array([r['arm'] in ('base','mix94','knee2','knee94','mix2') for r in rows])
        histories.extend(a['history'][mask,25:52,:2]*4)
        records.append(dict(name=name,trajectories=len(rows),s1=int((span>=100).sum()),
                            stable_min=float(score[span>=100].min()),failed_max=float(score[span==0].max()),
                            mismatch_ms=0,used_for_reference=int(mask.sum())))
    save_json(out/'return_check.json',records)
    return np.median(histories,axis=0)


def persist(path,record):
    temp=path.with_suffix('.partial')
    torch.save(record,temp)
    temp.replace(path)


@torch.inference_mode()
def train(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,parent):
    if (out/'progress.json').exists(): raise FileExistsError(out)
    template=validate_and_template(out)
    rng=np.random.default_rng(583322)
    poses=128; groups=16; horizon=380
    center=INIT.copy(); scale=STD.copy(); best=INIT.copy()
    params=dict(physics=config['physics'],base=parent,substep=sha(Path(__file__).with_name('recovery12_substep.py')),
                algorithm=sha(Path(__file__)),period_ms=1.,method='CEM',reference=template.tolist(),
                poses_per_update=poses,groups=groups,steps=horizon,first_seed=583323,cut=89,
                initial=INIT.tolist(),std=STD.tolist(),lower=LOW.tolist(),upper=HIGH.tolist())
    save_json(out/'manifest.json',params)
    log=[]; due=5; deadline=900.
    start=time.monotonic()
    def clock(i,t):
        nonlocal due
        elapsed=time.monotonic()-start
        state=dict(iteration=i,tick=t,updates=len(log),seconds=elapsed,next_due_min=due)
        if t%50==0 or elapsed>=due*60:
            save_json(out/'progress.json',dict(**state,last=log[-1] if log else None))
        while due<=15 and elapsed>=due*60:
            persist(out/f'minute_{due:02d}.pt',dict(**params,**state,policy=center.tolist(),std_now=scale.tolist()))
            due+=5
        return elapsed>=deadline
    for i in range(1,100):
        seed=583322+i
        torch.manual_seed(seed)
        noise=rng.standard_normal((6,len(center)))
        candidates=np.vstack([ZERO,FIXED,center,best,center+scale*noise,center-scale*noise])
        candidates=np.clip(candidates,LOW,HIGH)
        # Round one uses complete randomised seated starts, with a common 890 ms
        # snapshot for each comparison. No state retained from other iterations.
        env=env_type(factory,poses*groups,seed,ref)
        try:
            teacher.configure(env,config)
            reset(env,arm,seed,poses,groups,True,True)
            order=np.stack([rng.permutation(groups) for _ in range(poses)])
            index=np.argsort(order,1)+groups*np.arange(poses)[:,None]
            gid=env.ids.new_tensor(order.ravel())
            origin=env.ids.new_tensor(index[:,0])[env.ids//groups]
            actor.reset_episode()
            control=AscentResidual(actor,RolloutHead(model,False),gate)
            pulse=Pulse(candidates,template)
            pulse.prepare(actor,env,gid,control)
            trace=teacher.SupportTrace(out/f'round_{i:03d}')
            trace.begin(env)
            xy=[]; pressure=[]
            finish=False
            with substep(env,1.):
                for t in range(horizon+1):
                    if clock(i,t):
                        finish=True
                        break
                    if t==89:
                        fork(env,actor,control,origin)
                        for seq in (xy,trace.samples,pressure):
                            for j in range(len(seq)):
                                seq[j]=seq[j][origin]
                    live=(env.e.phase>0)&~env.done
                    trace.sample(env,live)
                    xy.append(env.e.qpos[:,:2].clone())
                    if t==horizon: break
                    h=env.history.flatten(1)
                    action=control(h,actor.actor(h)[0].tanh(),t,live)
                    action=pulse.act(actor,env,h,action,t,live)
                    if t==89 and (action-action[origin]).abs().max().item()>1.e-5:
                        raise RuntimeError('Action mismatch at common state')
                    env.step(action,1501)
                    pressure.append(live&env.e.pressure_limited)
            if finish: break
            s=torch.stack(trace.samples,1).cpu().numpy()
            pos=torch.stack(xy,1).cpu().numpy()
            over=torch.stack(pressure,1).cpu().numpy()
            score,span,terms=rewards(s,pos)
            if not np.isfinite(score).all() or np.any(s[...,2].astype(int)&128):
                raise RuntimeError('Nonfinite rollout')
            lost=((s[...,6:8]>8)&(s[...,8:10]<.06)).any(-1)&(s[...,1]>0)
            eligible=~lost[index[:,0],:90].any(1)
            pre=np.maximum.accumulate(lost,axis=1)
            before=over&~pre[:,:-1]
            if (before[:,89:118]).any():
                save_json(out/'range_stop.json',dict(iteration=i,events=np.argwhere(before[:,89:118]).tolist()))
                raise RuntimeError('Range violation inside intervention window')
            if eligible.sum()<32: raise RuntimeError('Too few eligible states')
            score[over.any(1)]=np.minimum(score[over.any(1)],-.5)
            merit=score[index][eligible].mean(0)
            cnt=(span[index]>=100).sum(0)
            guards=(s[index,-1,2]>0).sum(0)
            raised=(span[index]>=100)&(span[index[:,0:1]]<100)
            dropped=(span[index]<100)&(span[index[:,0:1]]>=100)
            np.savez(trace.directory/'rollout.npz',candidates=candidates,order=order,score=score,span=span,
                     eligible=eligible,guard=s[:,-1,2],over=over.any(1),**terms)
            rank=np.argsort(-merit,kind='stable')
            elite=rank[rank!=0][:4]
            best=candidates[elite[0]].copy()
            center=.30*center+.70*candidates[elite].mean(0)
            scale=np.clip(.60*scale+.40*candidates[elite].std(0),.32*STD,1.15*STD)
            row=dict(update=i,seconds=round(time.monotonic()-start,1),seed=seed,eligible=int(eligible.sum()),
                     baseline=int(cnt[0]),fixed=int(cnt[1]),center=int(cnt[2]),top=int(cnt[elite[0]]),
                     added=int(raised[:,2].sum()),lost=int(dropped[:,2].sum()),guard=guards[:3].tolist(),
                     mean=round(float(cnt.mean()),2),merit=merit.tolist(),next_policy=center.tolist(),
                     range_events=int(over.any(1).sum()),range_before_loss=int(before.any(1).sum()))
            log.append(row)
            save_json(out/'training.json',log)
            print(json.dumps(row),flush=True)
        finally:
            env.e.close()
        if clock(i,horizon): break
    save_json(out/'done.json',dict(updates=len(log),seconds=time.monotonic()-start,checkpoints=[5,10,15],status='complete'))
