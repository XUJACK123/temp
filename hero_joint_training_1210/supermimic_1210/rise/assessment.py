"""Independent replay audit. No training, no simulator or GPU dependencies."""
import json
import numpy as np
from hashlib import sha256
from .spec import SPEC,mixed,check_grid
from .resume import read,commit

def digest(p):
    with p.open('rb') as f:
        h=sha256()
        for part in iter(lambda:f.read(2**20),b''): h.update(part)
        return h.hexdigest()

def bounded(trace,xy):
    """Count intervals, not sampled endpoints. A loss before rising invalidates future credit."""
    if not np.isfinite(trace).all() or not np.isfinite(xy).all():raise ValueError('Nonfinite trace')
    t,on,g,h,b,o,gr,gl,fr,fl,roll,pitch,wr,wp,up=trace.T
    loss=np.logical_or.accumulate((on>0)&(((gr>8)&(fr<.06))|((gl>8)&(fl<.06))))
    ok=(on>0)&(g==0)&(h>=80)&(b==0)&(o==0)&~loss&(up>0)
    ok&=(gr<=8)&(gl<=8)&(fr>=.12)&(fl>=.12)&(fr+fl>=.55)
    ok&=(np.maximum(abs(wr),abs(wp))<=.5)&(np.maximum(abs(roll),abs(pitch))<=np.deg2rad(8))
    edges=np.flatnonzero(np.diff(np.r_[False,ok,False]))
    longest=0
    for a,z in edges.reshape(-1,2):
        drift=np.linalg.norm(xy[a:z]-xy[a],axis=1)
        over=np.flatnonzero(drift>.30)
        end=a+int(over[0])-1 if len(over) else z-1
        if not np.all(np.diff(t[a:end+1])==SPEC.control_ms):
            raise ValueError('Inconsistent standing timestamps')
        longest=max(longest,end-a)
    return longest, bool((g!=0).any())

def audit(folder,*,randomized=False):
    manifest=read(folder/'manifest.json')
    scores=read(folder/'scores.json')
    rows=read(folder/'rows.json')
    if manifest['steps']!=SPEC.steps or manifest['damping_ms']!=SPEC.damping_ms:
        raise ValueError('Screen or wrong physics cannot qualify')
    if digest(folder/'setup.npz')!=manifest['setup']:raise ValueError('Setup changed')
    with np.load(folder/'setup.npz') as init:
        par=init['params']
        seat=init['seat']
        if not np.allclose(init['mu'],par[:,[0,1,1]]*manifest['plant']['mu']):
            raise ValueError('Friction readback mismatch')
        if not np.allclose(init['gain'],par[:,3:4]*manifest['plant']['gain']):
            raise ValueError('Motor readback mismatch')
        if np.max(abs(init['gaps']))>=8:raise ValueError('Initial contact geometry out of range')
        if randomized:
            check_grid(par,seat)
            if not np.array_equal(par,mixed(len(par),np.random.default_rng(manifest['seed']))):
                raise ValueError('Draws differ from seeded plan')
    with np.load(folder/'motion.npz') as data:
        s,x=data['s'],data['xy']
        if len(rows)!=len(par) or s.shape!=(len(rows),SPEC.steps+1,15) or x.shape!=s.shape[:2]+(2,):
            raise ValueError('Missing episodes or samples')
    labels=manifest['labels']
    if randomized and (len(labels)!=1 or len(rows)!=SPEC.batch):raise ValueError('Wrong blind batch')
    counts={k:dict(n=0,s1=0,s3=0,s5=0,s10=0,guard=0) for k in labels}
    for i,r in enumerate(rows):
        label=labels[i%len(labels)]
        if (r['arm'],r['seat'],r['lane'])!=(label,seat[i],i):raise ValueError('Episode mapping')
        ms,guard=bounded(s[i],x[i])
        if ms*10!=r['ms'] or guard!=bool(r['guard']):raise ValueError(('Metric mismatch',i))
        c=counts[label]
        c['n']+=1
        c['guard']+=int(guard)
        for sec in [1,3,5,10]:
            c['s'+str(sec)]+=int(ms*SPEC.control_ms>=sec*1000 and not guard)
    if any(scores[k][name]!=v for k,item in counts.items() for name,v in item.items()):
        raise ValueError('Published score mismatch')
    return dict(seed=manifest['seed'],episodes=len(s),counts=counts,
                files={k:digest(folder/k) for k in ['manifest.json','scores.json','rows.json','motion.npz','setup.npz']})

def verdict(reports):
    if len(reports)!=2 or reports[0]['seed']==reports[1]['seed']:
        raise ValueError('Two distinct batches required')
    totals=[]
    for item in reports:
        if len(item['counts'])!=1:raise ValueError('Only one frozen policy allowed')
        result=next(iter(item['counts'].values()))
        totals.append((result['n'],result['s5']))
    return dict(totals=totals,passed=SPEC.accepts(totals))
