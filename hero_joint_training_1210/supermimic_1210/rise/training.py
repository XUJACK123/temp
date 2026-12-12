"""Population optimization. Rollout and validation code live outside the optimizer."""
from pathlib import Path
import time
import numpy as np
import torch
from robust12 import read,save_json,sha,load
from recovery12_fit import persist
from robust12_policy import settings
from .policy import build,extend,reference,FIELDS
from robust12_eval import archive
from robust12_freeze import freeze
from .curriculum import distribution
from .fitness import train_scores
from .runtime import Simulation
from .resume import restore,commit,iteration_path,update,population
from .rollout import rollout
B=Path(__file__).resolve().parents[1]

def admission(root):
    report=read(root/'confirmRobustReward1/reward.json')
    for name in ('Single02','Single12','Mix1'):
        group=report['confirmRobust'+name]
        assert group['5s'][1]>group['fail'][1]
    controls=report['controls']
    assert controls['5s']>controls['3s']>controls['1s']>controls['near']>controls['low']>controls['abort']
    assert not read(root/'confirmRobustReal1/motor_timing_1ms.json')['needs_gpu_confirmation']
    return freeze()

def paths(out):
    return out.parent/'confirmRobustIdSample1/identification.pt'

@torch.inference_mode()
def train(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,base):
    if (out/'done.json').exists(): raise FileExistsError(out)
    version=admission(out.parent)
    record=archive(out,config)
    response=load(paths(out))['regressors']
    stage=out.name.split('Train')[1].rstrip('0123456789')
    plan,baseline,center,scale,low,high=settings(out,record)
    if (out/'directions.json').exists(): assert read(out/'directions.json')==plan
    else: commit(out/'directions.json',plan)
    if not scale.any():raise RuntimeError('No repeatable effect. Do not fit an unsupported direction.')
    tracking={}
    if stage!='Focus':
        request=read(out.parent/(out.name+'_input.json'))
        source=(out.parent/request['path']).resolve()
        if not source.is_relative_to(out.parent.resolve()) or sha(source)!=request['sha256']:
            raise ValueError('Changed or invalid parent checkpoint')
        prior=load(source)
        assert prior['simulation']==version
        baseline=np.array(prior['policy'])
        baseline,scale,low,high=extend(baseline,scale,low,high,stage)
        tracking=dict(tracking=prior.get('tracking') or reference(out.parent),fields=list(FIELDS),
                      tracking_code=sha(B/'rise/policy.py'),parent=request['sha256'])
        center=baseline.copy()
    seed0=710000+sum((j+1)*ord(k) for j,k in enumerate(out.name))*10
    rng=np.random.default_rng(seed0)
    total=30 if stage=='Full' else 15
    params=dict(format='rise_tracking_v2' if tracking else 'robust12_board_v1',record=record,regressors=response,simulation=version,**tracking,
                reference=sha(out.parent/'confirmRobustPack1/rise206.pt'),
                policy_code=sha(B/'robust12_policy.py'),
                response_code=sha(B/'robust12_id.py'),optimizer=sha(Path(__file__)),
                training_seed=seed0,stage=stage)
    n,m=108,18
    best=center.copy();initial=center.copy();sigma=scale.copy()
    manifest=dict(simulation=version,baseline=baseline.tolist(),center=initial.tolist(),
        sigma=sigma.tolist(),low=low.tolist(),high=high.tolist(),seed=seed0,minutes=total,poses=n,arms=m,
        method='CEM, full prefix replay, weighted failure and success continuations, imitation and stable tail',
        limits='No WM gradients, 420 tick screen interleaved with 820 tick 5s hold checks. Final decisions require 1500 steps.')
    if (out/'manifest.json').exists(): assert read(out/'manifest.json')==manifest
    else:commit(out/'manifest.json',manifest)
    sim=Simulation(factory,ref,config,teacher,env_type,arm)
    log,center,sigma,best=restore(out,manifest,lambda n,rng:distribution(stage,n,rng),rng)
    prior=len(log)
    elapsed_before=log[-1]['seconds'] if log else 0.
    due=5
    while due<=total and (out/f'minute_{due:02d}.pt').exists():
        snapshot=load(out/f'minute_{due:02d}.pt')
        assert snapshot['simulation']==version and snapshot['training_seed']==seed0
        assert snapshot['policy_code']==params['policy_code'] and snapshot['response_code']==params['response_code']
        assert snapshot['policy']==log[snapshot['updates']-1]['center']
        elapsed_before=max(elapsed_before,snapshot['seconds'])
        due+=5
    commit(out/f'resume_{prior:03d}.json',dict(verified=prior,seed=seed0,next_minute=due,seconds=elapsed_before,
           optimizer=sha(Path(__file__)),runtime=sha(Path(__file__).with_name('runtime.py'))))
    start=time.monotonic()-elapsed_before
    def clock(i,t):
        nonlocal due
        elapsed=time.monotonic()-start
        if t%50==0 or elapsed>=due*60:
            save_json(out/'progress.json',dict(iteration=i,tick=t,seconds=elapsed,updates=len(log),next_minute=due))
        while due<=total and elapsed>=due*60:
            assert log
            persist(out/f'minute_{due:02d}.pt',dict(**params,policy=center.tolist(),minute=due,updates=len(log),seconds=elapsed))
            due+=5
        return elapsed>=total*60
    for i in range(prior+1,prior+4):
        if due>total: break
        seed=seed0+i
        horizon=820 if i%3==0 else 420
        candidates=population(rng,m,baseline,initial,center,best,sigma,low,high)
        pars=distribution(stage,n,rng)
        with sim.open(out,seed,n,m,np.repeat(pars,m,axis=0),fit=True) as episode:
            env=episode.env
            x=env.history.new_tensor
            policy=build(actor.second,model,env,params,x(candidates)[env.ids%m])
            directory=iteration_path(out,i)
            record_out=rollout(episode,teacher,policy,directory,steps=horizon,stop=lambda t: clock(i,t))
            if record_out is None:break
            s=record_out.samples
            if (s[:,:,2].astype(int)&128).any():raise ArithmeticError('Nonfinite simulator output')
            merit,detail=train_scores(s,record_out.xy,record_out.commands,record_out.hubs,n,m,stage=='Focus')
            over=record_out.pressure.reshape(n,m).sum(0)
            if over[0]>0: raise ValueError('Reference range check failed')
            merit[over>0]=-1.e3
            rank=np.argsort(-merit,kind='stable')
            elite=rank[:4]
            if np.any(over[elite]): raise ValueError('Too few safe elite candidates')
            center,sigma,best=update(candidates,merit,center,sigma,scale,low,high)
            np.savez(directory/'scores.npz',params=pars,candidates=candidates,over=over,**detail)
            row=dict(iteration=i,seconds=time.monotonic()-start,seed=seed,horizon=horizon,center=center.tolist(),
                     s1=detail['success'].tolist(),s5=detail['standing5'].tolist() if horizon>=800 else None,
                     guard=detail['guard'].sum(0).tolist(),best=int(rank[0]),merit=merit.tolist())
            row['directory']=directory.name
            log.append(row)
            commit(out/'training.json',log)
            print(i,row['s1'][:4],row['s5'] and row['s5'][:4],flush=True)
        if clock(i,horizon): break
    if due>total:
        commit(out/'done.json',dict(updates=len(log),seconds=time.monotonic()-start,checkpoints=list(range(5,total+1,5))))
