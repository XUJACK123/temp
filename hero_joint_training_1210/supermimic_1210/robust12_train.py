"""Bounded CEM with independent seated validation. No simulator data is a policy input."""
from pathlib import Path
import time
import numpy as np
import torch
from robust12 import read,save_json,sha,load
from recovery12_fit import persist
from robust12_policy import Rising,original,settings
from robust12_trials import trial,prepare,mixed,DEFAULT
from robust12_eval import archive,substep
from robust12_reward import evaluate
from robust12_freeze import freeze
from robust12_compare import select
from rise.runtime import Simulation
from rise.resume import restore,commit,iteration_path,update,population

def distribution(mode,n,rng):
    p=np.tile(DEFAULT,(n,1))
    u=rng.permutation(n)
    if mode=='Focus':
        # 70% standard plus equally weighted gain, delay and tyre stresses.
        k=round(.10*n)
        p[u[:k],3]+=rng.choice([-1,1],k)*rng.uniform(.025,.05,k)
        p[u[k:2*k],4]=2.
        p[u[2*k:3*k],1]+=rng.choice([-1,1],k)*rng.uniform(.075,.15,k)
    elif mode=='Light':
        k=round(.30*n)
        p[u[:k],:2]+=rng.uniform(-.05,.05,(k,2))
        p[u[:k],5]=rng.uniform(0,.5,k)
    elif mode in ('Gain','Delay','Tyre','Joint','Full'):
        k=round((.20 if mode=='Full' else .50)*n)
        a=u[:k]
        for i,j in enumerate(a):
            key=rng.choice(['Gain','Delay','Tyre','Joint']) if mode=='Full' else mode
            dim,extent=dict(Gain=(3,.05),Delay=(4,2.),Tyre=(1,.15),Joint=(2,.10))[key]
            p[j,dim]+=extent*(1 if key=='Delay' else rng.uniform(-1,1))
        l=round((.60 if mode=='Full' else .10)*n)
        p[u[k:k+l]]=mixed(n,rng)[:l]
    else: raise ValueError(mode)
    return p

def admission(root):
    report=read(root/'confirmRobustReward1/reward.json')
    for name in ('Single02','Single12','Mix1'):
        group=report['confirmRobust'+name]
        assert group['5s'][1]>group['fail'][1]
    controls=report['controls']
    assert controls['5s']>controls['3s']>controls['1s']>controls['near']>controls['low']>controls['abort']
    assert not read(root/'confirmRobustReal1/motor_timing_1ms.json')['needs_gpu_confirmation']
    return freeze()

def train_scores(s,pos,cmd,hubs,n,m,focus):
    val,span,terms=evaluate(s,pos,cmd,hubs)
    if not np.isfinite(val).all(): raise ArithmeticError('invalid fitness')
    score=val.reshape(n,m)
    span=span.reshape(n,m)
    guard=(s[:,:,2]>0).any(1).reshape(n,m)
    ok=(span>=100)&~guard
    # Score real counterfactual continuations from the matching full prefixes.
    # Every branch runs from frame zero to retain all estimator, driver and command state.
    fail=~ok[:,0];good=~fail
    weights=np.full(n,.50 if focus else .70)
    weights+=fail*(.25 if focus else .20)/max(fail.mean(),1/n)
    weights+=good*(.15 if focus else 0)/max(good.mean(),1/n)
    # Anchor stable trajectories by preserving the commanded action after t=3s.
    act=cmd.reshape(n,m,*cmd.shape[1:])
    imitation=np.minimum(1.,np.mean(abs(act[:,:,0:145]-act[:,0:1,0:145]),axis=(2,3))/.10)
    steady=np.minimum(1.,np.mean(abs(act[:,:,300:]-act[:,0:1,300:]),axis=(2,3))/.08)
    advantage=score-score[:,0:1]
    quality=advantage*weights[:,None]-.15*imitation*good[:,None]
    quality+=.10*(advantage-steady)*good[:,None]/max(good.mean(),1/n)
    families=np.stack([quality[j::3].mean(0) for j in range(3)])
    merit=.80*families.mean(0)+.20*families.min(0)
    return merit,dict(returns=score,span=span,guard=guard,merit=merit,weights=weights,
          success=ok.sum(0),standing5=((span>=500)&~guard).sum(0),**terms)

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
    if stage!='Focus':
        request=read(out.parent/(out.name+'_input.json'))
        prior=load(out.parent/request['path'])
        assert prior['simulation']==version
        baseline=np.array(prior['policy'])
        center=baseline.copy()
    seed0=710000+sum((j+1)*ord(k) for j,k in enumerate(out.name))*10
    rng=np.random.default_rng(seed0)
    total=30 if stage=='Full' else 15
    params=dict(format='robust12_board_v1',record=record,regressors=response,simulation=version,
                reference=sha(out.parent/'confirmRobustPack1/rise206.pt'),
                policy_code=sha(Path(__file__).with_name('robust12_policy.py')),
                response_code=sha(Path(__file__).with_name('robust12_id.py')),optimizer=sha(Path(__file__)),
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
           optimizer=sha(Path(__file__)),runtime=sha(Path(__file__).parent/'rise/runtime.py')))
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
            policy=Rising(actor.second,model,record,env,x(candidates)[env.ids%m],response)
            tr=teacher.SupportTrace(iteration_path(out,i))
            tr.begin(env)
            pos=[];acts=[];hubs=[];pres=env.done.clone()
            e=env.e
            with episode.physics():
                for t in range(horizon+1):
                    if clock(i,t):break
                    live=(e.phase>0)&~env.done
                    tr.sample(env,live)
                    pos.append(e.qpos[:,:2].clone())
                    if t==horizon:break
                    cmd=policy.step(env.history)
                    if t<350:
                        acts.append(cmd.clone())
                        hubs.append(e.wheel_plant.geom_pos[:,e.wheel_plant.wheels].clone())
                    episode.advance(cmd)
                    pres|=e.pressure_limited&live
            if due>total: break
            cpu=lambda values:torch.stack(values,1).cpu().numpy()
            s=cpu(tr.samples)
            assert not (s[:,:,2].astype(int)&128).any()
            merit,detail=train_scores(s,cpu(pos),cpu(acts),cpu(hubs),n,m,stage=='Focus')
            over=pres.cpu().numpy().reshape(n,m).sum(0)
            if over[0]>0: raise ValueError('Reference range check failed')
            merit[over>0]=-1.e3
            rank=np.argsort(-merit,kind='stable')
            elite=rank[:4]
            if np.any(over[elite]): raise ValueError('Too few safe elite candidates')
            center,sigma,best=update(candidates,merit,center,sigma,scale,low,high)
            np.savez(tr.directory/'scores.npz',params=pars,candidates=candidates,over=over,**detail)
            row=dict(iteration=i,seconds=time.monotonic()-start,seed=seed,horizon=horizon,center=center.tolist(),
                     s1=detail['success'].tolist(),s5=detail['standing5'].tolist() if horizon>=800 else None,
                     guard=detail['guard'].sum(0).tolist(),best=int(rank[0]),merit=merit.tolist())
            row['directory']=tr.directory.name
            log.append(row)
            commit(out/'training.json',log)
            print(i,row['s1'][:4],row['s5'] and row['s5'][:4],flush=True)
        if clock(i,horizon): break
    if due>total:
        commit(out/'done.json',dict(updates=len(log),seconds=time.monotonic()-start,checkpoints=list(range(5,total+1,5))))

def start(*args):
    if 'Train' in args[0].name: return train(*args)
    return validate(*args)

def validate(*args):
    out=args[0]
    stage,index=out.name.split('Eval')[1].rsplit('_',1)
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
        assert ck['policy_code']==sha(Path(__file__).with_name('robust12_policy.py'))
        assert ck['response_code']==sha(Path(__file__).with_name('robust12_id.py'))
        table[f'minute_{i:02d}']=ck['policy']
        checks[f'minute_{i:02d}']=sha(path)
    seed=rec['seed']+2000+int(index)
    n=486 if len(table)<=4 else 270
    rng=np.random.default_rng(seed)
    p=mixed(n,rng)
    # Two thirds randomised, one third nominal. Identical conditions for every checkpoint.
    p[np.arange(n)%9<3]=DEFAULT
    def factory(observer,head,record,env):
        weights=env.history.new_tensor(list(table.values()))[env.ids%len(table)]
        return Rising(observer,head,ck['record'],env,weights,ck['regressors'])
    save_json(out/'checkpoints.json',dict(hashes=checks,settings=table))
    trial(*args,seed=seed,n=n,labels=list(table),params=np.repeat(p,len(table),0),controller=factory)
    if index=='2':
        batches=[out.with_name(out.name[:-1]+str(i)) for i in (1,2)]
        select(root,batches)
