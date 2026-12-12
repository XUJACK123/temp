"""Paired physical sensitivities of the retained controller, separate from model selection."""
import numpy as np
from .spec import DEFAULT,mixed
from .resume import read,commit
from .assessment import digest,audit
from .job import launch,R
import fcntl

def design(seed,n=216):
    rng=np.random.default_rng(seed)
    labels=['nominal','light','tyre','gain','delay','joint','pose','imu','mixed']
    a=np.tile(DEFAULT,(n,len(labels),1))
    a[:,1,:2]+=rng.uniform(-.05,.05,(n,2))
    a[:,1,5]=rng.uniform(0,.5,n)
    a[:,2,1]+=rng.uniform(-.15,.15,n)
    a[:,3,3]+=rng.uniform(-.05,.05,n)
    a[:,4,4]=2.
    a[:,5,2]+=rng.uniform(-.1,.1,n)
    a[:,6,5]=rng.random(n)
    a[:,7,6]=1.
    a[:,8]=mixed(n,rng)
    return labels,a.reshape(-1,len(DEFAULT))

def retained(root):
    v=read(root/'verified_selection.json')
    key=v['selected']
    if key=='base':raise ValueError('Pass the actual retained parent stage')
    path=root/(key+'.pt')
    if digest(path)!=v['source'][key]:raise ValueError('Changed model')
    return path,v['source'][key]

def execute(*args):
    from .training import admission
    from .runtime import Simulation
    from .evaluation import evaluate
    from .policy import build
    from robust12 import load
    import torch
    out=args[0]
    stage=out.name.split('Eval')[1].split('_')[0]
    root=R/('confirmRobustTrain'+stage)
    path,h=retained(root)
    ck=load(path)
    if ck['simulation']!=admission(R):raise ValueError('Plant mismatch')
    seed=read(root/'manifest.json')['seed']+50000
    labels,params=design(seed)
    factory=lambda env:build(args[1].second,args[8],env,ck)
    with torch.inference_mode():
        evaluate(out,Simulation(*args[2:8]),factory,seed=seed,count=216,labels=labels,
                 params=params,hashes={'retained':h})

def run_probe(root):
    from robust12_compare import compare
    path,h=retained(root)
    label='Eval'+root.name.split('Train')[1]+'_3'
    out=R/('confirmRobust'+label)
    with (R/'.gpu_job.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (out/'scores.json').is_file():launch(label)
        check=audit(out)
        manifest=read(out/'manifest.json')
        labels,p=design(check['seed'])
        with np.load(out/'setup.npz') as init:
            if manifest['policy_hashes']!={'retained':h} or not np.array_equal(p,init['params']):
                raise ValueError('Different candidate or draws')
        rows=read(out/'rows.json')
        groups={k:[r for r in rows if r['arm']==k] for k in labels}
        summary={k:compare(groups['nominal'],g) for k,g in groups.items()}
        c=check['counts']
        ready=c['nominal']['s5']>=.70*216 and c['light']['s5']>=.65*216
        commit(out/'probe.json',dict(audit=check,paired=summary,ready=ready))
        print('Out of 216 per condition', {k:s['s5'] for k,s in c.items()},'R1 passed',ready)
