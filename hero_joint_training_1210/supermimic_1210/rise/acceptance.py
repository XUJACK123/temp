"""Two precommitted, sealed simulation batches for one verified policy."""
import secrets
from pathlib import Path
import numpy as np
from .spec import SPEC,mixed
from .assessment import audit,digest,verdict
from .resume import read,commit

def plan(root,name,version):
    source=root/('confirmRobustTrain'+name)
    review=read(source/'verified_selection.json')
    if review['simulation']!=version or review['selected']=='base':
        raise ValueError('No independently selected candidate')
    if review['result']['conditions']['mixed']['candidate']['rate5']<.80:
        raise ValueError('Develop on a separate set before spending blind episodes')
    path=source/(review['selected']+'.pt')
    checksum=digest(path)
    if checksum!=review['source'][review['selected']]:raise ValueError('Checkpoint changed')
    path_plan=source/'blind_plan.json'
    if path_plan.exists():
        record=read(path_plan)
        if record['sha256']!=checksum or record['simulation']!=version:raise ValueError('Sealed manifest changed')
        return record
    seen=set()
    for m in root.glob('*/manifest.json'):
        seed=read(m).get('seed')
        if isinstance(seed,int):seen.add(seed)
    for m in root.glob('*/blind_plan.json'):
        seen.update(read(m)['seeds'])
    seeds=[]
    while len(seeds)<2:
        seed=10_000_000+secrets.randbelow(900_000_000)
        if seed not in seen:
            seeds.append(seed)
            seen.add(seed)
    record=dict(stage=name,simulation=version,checkpoint=path.name,sha256=checksum,seeds=seeds,
                labels=[f'Blind{name}_{j}' for j in (1,2)],batch=SPEC.batch,required=SPEC.required)
    commit(path_plan,record)
    return record

def execute(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,base):
    import torch
    from .runtime import Simulation
    from .evaluation import evaluate
    from .training import admission
    from robust12 import load
    from .policy import build
    name,idx=out.name.removeprefix('confirmRobustBlind').rsplit('_',1)
    root=out.parent/('confirmRobustTrain'+name)
    seal=read(root/'blind_plan.json')
    path=root/seal['checkpoint']
    if seal['simulation']!=admission(out.parent) or digest(path)!=seal['sha256']:
        raise ValueError('Changed policy or physics')
    if out.name!='confirmRobust'+seal['labels'][int(idx)-1]:raise ValueError('Incorrect batch')
    seed=seal['seeds'][int(idx)-1]
    p=mixed(SPEC.batch,np.random.default_rng(seed))
    sim=Simulation(factory,ref,config,teacher,env_type,arm)
    with torch.inference_mode():
        evaluate(out,sim,lambda env:build(actor.second,model,env,load(path)),seed=seed,
                 count=SPEC.batch,labels=['frozen'],params=p,hashes={'frozen':seal['sha256']})

def run_blind(name,version):
    import fcntl
    from .job import R,launch
    from .workflow import stage_path
    from robust12_compare import stratify
    source=stage_path(name)
    with (R/'.gpu_job.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        seal=plan(R,name,version)
        reports=[]
        for label,seed in zip(seal['labels'],seal['seeds'],strict=True):
            folder=R/('confirmRobust'+label)
            if not (folder/'scores.json').exists():launch(label)
            report=audit(folder,randomized=True)
            if report['seed']!=seed or read(folder/'manifest.json')['policy_hashes']['frozen']!=seal['sha256']:
                raise ValueError('Blind provenance mismatch')
            report['breakdown']=stratify(folder)
            reports.append(report)
        result=dict(**verdict(reports),batches=reports,plan=seal)
        commit(source/'acceptance.json',result)
        return result
