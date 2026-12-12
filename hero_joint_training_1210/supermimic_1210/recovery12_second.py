"""Second round: shared three-family feedback with a stable command reference."""
import json, time
from pathlib import Path
import torch
import numpy as np
from recovery12 import reset, fork, AscentResidual, RolloutHead, save_json
from recovery12_fit import persist, sha, rewards
from recovery12_shape import Shaped, load, variants
from recovery12_substep import substep


def score_rollouts(s,xy):
    score,span,terms=rewards(s,xy)
    # No extra support reward during the longest hold. Cap the training proxy at 1 second.
    terms['contact']=np.maximum(0.,terms['contact']-.0006*span)
    terms['hold']=.01*np.minimum(span,100)
    return sum(terms.values()),span,terms


@torch.inference_mode()
def train(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,parent):
    if (out/'progress.json').exists(): raise FileExistsError(out)
    ck,curve,origin=load(out,model,parent,config)
    setup=json.loads((out.parent/'round_2_setup.json').read_text())
    a=out.parent/setup['test']
    prior=json.loads((a/'report.json').read_text())
    assert setup['fixed'] in prior and setup['early']==json.loads((a/'policy.json').read_text())['early']
    assert prior[setup['fixed']]['s1']>=prior['base']['s1']
    with np.load(a/'motion.npz') as data:
        score,span,_=score_rollouts(data['s'],data['xy'])
    assert np.array_equal(10*span,[r['ms'] for r in json.loads((a/'rows.json').read_text())])
    assert np.isfinite(score).all() and score[span>=100].min()>score[span==0].max()
    save_json(out/'return_check.json',dict(trajectories=len(span),mismatch=0,
              min_stable=float(score[span>=100].min()),max_failure=float(score[span==0].max())))
    rng=np.random.default_rng(587723)
    poses=126; groups=16; horizon=382
    baseline=np.array(variants()['base'])
    fixed=np.array(variants()[setup['fixed']])
    center=np.array(setup['center'])
    low=np.array(setup['low'])
    high=np.array(setup['high'])
    std=np.array(setup['std'])
    scale=std.copy(); best=fixed.copy()
    assert (low<=center).all() and (center<=high).all() and low[0]>=66 and high[1]<=134
    params=dict(physics=config['physics'],base=parent,substep=sha(Path(__file__).with_name('recovery12_substep.py')),
                algorithm=sha(Path(__file__)),pulse_hash=origin,control_hash=sha(Path(__file__).with_name('recovery12_shape.py')),
                setup=setup,period_ms=1.,method='CEM-shared',command_reference=curve.tolist(),
                poses_per_update=poses,groups=groups,steps=horizon,first_seed=587724,cut=65)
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
        seed=587723+i
        torch.manual_seed(seed)
        noise=rng.standard_normal((6,len(center)))
        candidates=np.vstack([baseline,fixed,center,best,center+scale*noise,center-scale*noise])
        candidates[4:]=np.clip(candidates[4:],low,high)
        env=env_type(factory,poses*groups,seed,ref)
        try:
            teacher.configure(env,config)
            reset(env,arm,seed,poses,groups,False,True)
            order=np.stack([rng.permutation(groups) for _ in range(poses)])
            index=np.argsort(order,1)+groups*np.arange(poses)[:,None]
            gid=env.ids.new_tensor(order.ravel())
            origin_ids=env.ids.new_tensor(index[:,0])[env.ids//groups]
            actor.reset_episode()
            control=AscentResidual(actor,RolloutHead(model,False),gate)
            pulse=Shaped(ck,curve,candidates,setup['early'])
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
                    if t==65:
                        fork(env,actor,control,origin_ids)
                        for seq in (xy,trace.samples,pressure):
                            for j in range(len(seq)):
                                seq[j]=seq[j][origin_ids]
                    live=(env.e.phase>0)&~env.done
                    trace.sample(env,live)
                    xy.append(env.e.qpos[:,:2].clone())
                    if t==horizon: break
                    h=env.history.flatten(1)
                    action=control(h,actor.actor(h)[0].tanh(),t,live)
                    action=pulse.act(actor,env,h,action,t,live)
                    if t==65 and (action-action[origin_ids]).abs().max().item()>1.e-5:
                        raise RuntimeError('Action mismatch at common state')
                    env.step(action,1501)
                    pressure.append(live&env.e.pressure_limited)
            if finish: break
            s=torch.stack(trace.samples,1).cpu().numpy()
            pos=torch.stack(xy,1).cpu().numpy()
            over=torch.stack(pressure,1).cpu().numpy()
            score,span,terms=score_rollouts(s,pos)
            if not np.isfinite(score).all() or np.any(s[...,2].astype(int)&128):
                raise RuntimeError('Nonfinite rollout')
            lost=((s[...,6:8]>8)&(s[...,8:10]<.06)).any(-1)&(s[...,1]>0)
            eligible=~lost[index[:,0],:66].any(1)
            pre=np.maximum.accumulate(lost,axis=1)
            before=over&~pre[:,:-1]
            if before[:,65:135].any():
                save_json(out/'range_stop.json',dict(iteration=i,events=np.argwhere(before[:,65:135]).tolist()))
                raise RuntimeError('Range violation inside intervention window')
            score[over.any(1)]=np.minimum(score[over.any(1)],-.5)
            seats=np.arange(poses)%3
            valid=[eligible&(seats==k) for k in range(3)]
            if min(m.sum() for m in valid)<16: raise RuntimeError('Too few eligible states')
            byseat=np.stack([score[index][m].mean(0) for m in valid])
            merit=.75*byseat.mean(0)+.25*byseat.min(0)
            solves=span[index]>=100
            seat_counts=np.stack([solves[seats==k].sum(0) for k in range(3)])
            cnt=solves.sum(0)
            guards=(s[index,-1,2]>0).sum(0)
            raised=solves&~solves[:,0:1]
            dropped=~solves&solves[:,0:1]
            np.savez(trace.directory/'rollout.npz',candidates=candidates,order=order,score=score,span=span,
                     eligible=eligible,guard=s[:,-1,2],over=over.any(1),**terms)
            rank=np.argsort(-merit,kind='stable')
            elite=rank[:4]
            best=candidates[elite[0]].copy()
            center=np.clip(.30*center+.70*candidates[elite].mean(0),low,high)
            scale=np.clip(.60*scale+.40*candidates[elite].std(0),.28*std,1.15*std)
            row=dict(update=i,seconds=round(time.monotonic()-start,1),seed=seed,eligible=int(eligible.sum()),
                     baseline=int(cnt[0]),fixed=int(cnt[1]),center=int(cnt[2]),top=int(cnt[elite[0]]),
                     added=int(raised[:,2].sum()),lost=int(dropped[:,2].sum()),guard=guards[:3].tolist(),
                     by_family=seat_counts[:,:3].T.tolist(),
                     mean=round(float(cnt.mean()),2),merit=merit.tolist(),next_policy=center.tolist(),
                     range_events=int(over.any(1).sum()),range_before_loss=int(before.any(1).sum()))
            log.append(row)
            save_json(out/'training.json',log)
            print(json.dumps(row),flush=True)
        finally:
            env.e.close()
        if clock(i,horizon): break
    save_json(out/'done.json',dict(updates=len(log),seconds=time.monotonic()-start,checkpoints=[5,10,15],status='complete'))
