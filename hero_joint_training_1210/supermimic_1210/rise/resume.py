"""Recover the search from committed generations; never infer state from a progress marker."""
import json
from pathlib import Path
import numpy as np

def iteration_path(folder,iteration):
    p=folder/f'iteration_{iteration:03d}'
    k=0
    while p.exists():
        k+=1
        p=folder/f'iteration_{iteration:03d}_attempt{k}'
    return p

def read(p):
    return json.loads(p.read_text())

def commit(path,value):
    temp=path.with_suffix('.writing')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temp.replace(path)

def update(candidates,merit,center,sigma,scale,lo,hi):
    rank=np.argsort(-merit,kind='stable')
    winners=candidates[rank[:4]]
    next_center=np.clip(.35*center+.65*winners.mean(0),lo,hi)
    next_sigma=np.clip(.6*sigma+.4*winners.std(0),.25*scale,1.2*scale)
    return next_center,next_sigma,winners[0].copy()

def population(rng,m,baseline,initial,center,best,sigma,lo,hi):
    variation=rng.normal(size=((m-4)//2,len(center)))*sigma
    table=np.vstack([baseline,initial,center,best,center+variation,center-variation])
    table[4:]=np.clip(table[4:],lo,hi)
    return table

def restore(folder,manifest,distribution,rng):
    initial,base,scale,lo,hi=[np.array(manifest[k]) for k in ('center','baseline','sigma','low','high')]
    center,best,sigma=initial.copy(),initial.copy(),scale.copy()
    path=folder/'training.json'
    log=read(path) if path.exists() else []
    for i,row in enumerate(log,1):
        assert row['iteration']==i and row['seed']==manifest['seed']+i
        p=folder/row.get('directory',f'iteration_{i:03d}')/'scores.npz'
        expected=population(rng,manifest['arms'],base,initial,center,best,sigma,lo,hi)
        parameters=distribution(manifest['poses'],rng)
        with np.load(p) as rec:
            assert np.array_equal(rec['params'],parameters),('sampling mismatch',i)
            assert np.array_equal(rec['candidates'],expected),('population mismatch',i)
            assert np.array_equal(rec['merit'],row['merit']),('fitness mismatch',i)
            center,sigma,best=update(expected,rec['merit'],center,sigma,scale,lo,hi)
            assert np.array_equal(center,row['center']),('center mismatch',i)
    return log,center,sigma,best
