"""All checkpoints run on identical draws. Selection is based on 15 s natural resets."""
from pathlib import Path
import torch
import numpy as np
from robust12 import read,sha,load
from .policy import build
from robust12_compare import select
from .spec import dev_batch
from .resume import commit
from .training import admission
from .evaluation import evaluate
from .runtime import Simulation
B=Path(__file__).resolve().parents[1]

def validate(*args):
    out=args[0]
    stage,index=out.name.split('Eval')[1].rsplit('_',1)
    if index=='3':
        from .probe import execute
        return execute(*args)
    root=out.parent/('confirmRobustTrain'+stage)
    rec=read(root/'manifest.json')
    version=admission(out.parent)
    assert version==rec['simulation']
    minutes=read(root/'done.json')['checkpoints']
    table={'base':rec['baseline']}
    checks={}
    for i in minutes:
        path=root/f'minute_{i:02d}.pt'
        ck=load(path)
        assert ck['simulation']==version and ck['minute']==i
        assert ck['policy_code']==sha(B/'robust12_policy.py')
        assert ck['response_code']==sha(B/'robust12_id.py')
        table[f'minute_{i:02d}']=ck['policy']
        checks[f'minute_{i:02d}']=sha(path)
    seed=rec['seed']+2000+int(index)
    n=486 if len(table)<=4 else 270
    p=dev_batch(n,seed)
    def factory(env):
        weights=env.history.new_tensor(list(table.values()))[env.ids%len(table)]
        return build(args[1].second,args[8],env,ck,weights)
    commit(out/'checkpoints.json',dict(hashes=checks,settings=table))
    sim=Simulation(*args[2:8])
    with torch.inference_mode():
        evaluate(out,sim,factory,seed=seed,count=n,labels=list(table),params=np.repeat(p,len(table),0),hashes=checks)
    if index=='2':
        batches=[out.with_name(out.name[:-1]+str(i)) for i in (1,2)]
        select(root,batches)
