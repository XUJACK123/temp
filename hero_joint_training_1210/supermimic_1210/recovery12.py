"""Matched snapshots and natural reset tests of the frozen m110 controller."""
from pathlib import Path
import time,hashlib,json
import numpy as np
import torch
from review_ascent_long import reset,AscentResidual,SeatedFamilyGate,RolloutHead,setup,metrics,save_json


def load(out,actor,config):
    root=out.parent.parent/'case7_ascent_3h_1212'
    path=root/'minute_110.pt'
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha=='2bc38d7a16447ad393fe1060af27a1fac5a01ae58f5f32bdd8bc81ed18f75d7e'
    model,digest=setup(root,actor,config)
    s=torch.load(path,map_location='cpu',weights_only=True)
    assert s['physics']==config['physics'] and s['case7_sha256']==digest
    model.load_state_dict(s['head'])
    model.eval().requires_grad_(False)
    g=s['seat_gate']
    device=next(model.parameters()).device
    gate=SeatedFamilyGate(torch.tensor(g['centers'],device=device),torch.tensor(g['scale'],device=device),g['margin'])
    return model,gate,sha


def fork(env,actor,control,origin):
    ids=env.ids
    src,pick=origin.unique(return_inverse=True)
    snap=env.capture(src)
    env.restore(ids,snap,pick)
    for name in ('elapsed','seat','done','reason','duration','longest','was_loaded','past_belly','lifted','recontact'):
        v=getattr(env,name)
        v.copy_(v[origin])
    actor.copy_episode_lanes(origin,ids)
    for owner in (actor.second.original,actor.first.late):
        if getattr(owner,'hidden',None) is not None:
            owner.hidden.copy_(owner.hidden[:,origin])
    control.allowed.copy_(control.allowed[origin])
    for owner in (getattr(actor.second,'fold_correction',None),getattr(actor,'standing_correction',None)):
        for key in ('apply_on_episode','age','consecutive'):
            if hasattr(owner,key):
                value=getattr(owner,key)
                value.copy_(value[origin])
    check=env.capture(ids)
    bad=[k for k in snap if not torch.equal(check[k],snap[k][pick])]
    if bad:
        raise RuntimeError(f'State restore mismatch {bad}')
    return list(snap)


def options():
    actions={'base':(999,0,0,0),'repeat':(999,0,0,0),'no_rec':(999,0,0,0),'rec108':(999,0,0,0)}
    for t in (90,98,106,114):
        for i,(hip,knee,wheel) in enumerate(((.035,0,0),(0,.035,0),(0,0,.055))):
            for sign in (-1,1):
                actions[f'{t}_{("hip","knee","wheel")[i]}_{sign:+d}']=t,sign*hip,sign*knee,sign*wheel
    for t in (90,98):
        for sign in (-1,1):
            actions[f'{t}_mix_{sign:+d}']=t,0,sign*.035,sign*.055
    return actions


def report(rows,labels):
    by=[[r for r in rows if r['arm']==k] for k in labels]
    stat={}
    for k,group in zip(labels,by):
        good=np.array([r['ms']>=1000 for r in group])
        if k==labels[0]:
            base=good
        stat[k]=dict(n=len(group),s1=int(good.sum()),s3=sum(r['ms']>=3000 for r in group),
                     s10=sum(r['ms']>=10000 for r in group),guard=sum(bool(r['guard']) for r in group),
                     added=int((good&~base).sum()),lost=int((base&~good).sum()),
                     pressure=sum(r['pressure']>=0 for r in group),belly=sum(r['belly'] for r in group))
    return stat


@torch.inference_mode()
def run(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,sha,actions,poses,seed,cut=90,
        horizon=425,screen=True,custom=None,extra_target_poses=0,period_ms=None):
    start=time.monotonic()
    labels=list(actions)
    arms=len(labels)
    n=poses*arms
    torch.manual_seed(seed)
    env=env_type(factory,n,seed,ref)
    integration=None
    try:
        teacher.configure(env,config)
        pose_test=hasattr(custom,'reset')
        initial=(custom.reset(env,arm,seed,poses,arms) if pose_test else
                 reset(env,arm,seed,poses,arms,screen,True,extra_target_poses=extra_target_poses))
        rng=np.random.default_rng(seed)
        order=(np.tile(np.arange(arms),(poses,1)) if pose_test else
               np.stack([rng.permutation(arms) for _ in range(poses)]))
        if out.name.startswith(('step','prefix','verify','routes','confirm')):
            from recovery12_substep import substep
            if period_ms is None:
                period_ms=1. if out.name in ('prefix2','step2','verify1') else .5
            freq=(np.asarray([period_ms[k] for k in labels])[order.ravel()]
                  if isinstance(period_ms,dict) else period_ms)
            integration=substep(env,freq)
            integration.__enter__()
        gid=env.ids.new_tensor(order.ravel())
        source=env.ids.new_tensor(order.argmin(1)+np.arange(poses)*arms)
        origin=source[env.ids//arms]
        actor.reset_episode()
        control=AscentResidual(actor,RolloutHead(model,False),gate)
        trace=teacher.SupportTrace(out/'trace')
        trace.begin(env)
        settings=actor.second.settings
        actor.second.settings=settings.expand(n,-1).clone()
        if 'no_rec' in labels:
            actor.second.settings[gid==labels.index('no_rec'),1]=9999
            actor.second.settings[gid==labels.index('rec108'),1]=108
        params=env.history.new_tensor(list(actions.values()))[gid]
        begin,hip,knee,wheel=params.T
        delta=torch.stack([hip,knee,wheel,-hip,-knee,wheel],1)
        xy=[]; pres=[]; states=[]; commands=[]; rec=[]; goals=[]; knees=[]
        save_json(out/'manifest.json',dict(poses=poses,arms=actions,seed=seed,cut=cut,horizon=horizon,
            extra_target_poses=extra_target_poses,period_ms=period_ms,
            physics=config['physics'],base=sha,settings=settings.tolist(),screen=screen,
            substep_sha=hashlib.sha256(Path(__file__).with_name('recovery12_substep.py').read_bytes()).hexdigest() if integration else None,
            script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
        if custom:
            custom.prepare(actor,env,gid,control)
        for t in range(horizon+1):
            if t==cut:
                restored=fork(env,actor,control,origin)
                if custom and hasattr(custom,'initial'):
                    custom.initial.copy_(custom.initial[origin])
                for seq in [xy,pres,trace.samples,states,commands,rec,goals,knees]:
                    for i,x in enumerate(seq):
                        seq[i]=x[origin]
                save_json(out/'restored.json',dict(keys=restored,tick=t))
            live=(env.e.phase>0)&~env.done
            trace.sample(env,live)
            xy.append(env.e.qpos[:,:2].clone())
            if t%50==0:
                save_json(out/'progress.json',dict(tick=t,live=int(live.sum()),seconds=time.monotonic()-start))
            if t==horizon: break
            h=env.history.flatten(1)
            orig=actor.actor(h)[0].tanh()
            action=control(h,orig,t,live)
            if t==cut:
                err=(action-action[origin]).abs().max().item()
                save_json(out/'parity.json',dict(peak=err))
                assert err<1e-5,err
            if 70<=t<=130:
                envlp=torch.minimum((t-begin+1)/3,(begin+11-t)/3).clamp(0,1)
                action=(action+envlp[:,None]*delta).clamp(-1,1)
            if custom:
                action=custom.act(actor,env,h,action,t,live)
            if (0 if out.name.startswith('prefix') else 65)<=t<180:
                states.append(h[:,-32:].clone())
                commands.append(action.clone())
                knees.append(env.e._reported_positions(env.e.qpos[:,7:])[:,[1,4]].clone())
            if 70<=t<180:
                rec.append(actor.second.reanchored.clone())
                goals.append(actor.second.capture.previous_goal.clone())
            env.step(action,1501)
            pres.append(live&env.e.pressure_limited)
        cpu=lambda seq: torch.stack(seq,1).cpu().numpy()
        s=cpu(trace.samples); pos=cpu(xy); p=cpu(pres)
        initial['initial_history']=initial.pop('history')
        np.savez(out/'motion.npz',s=s,xy=pos,pressure=p,history=cpu(states),cmd=cpu(commands),
                 rec=cpu(rec),goal=cpu(goals),knees=cpu(knees),order=order,**initial)
        seats=env.seat.tolist(); routes=actor.route.tolist()
        rows=[]
        for i,g in enumerate(order.ravel()):
            m=metrics(s[i],pos[i])
            rows.append(dict(arm=labels[g],pose=i//arms,lane=i,seat=seats[i],route=routes[i],
                guard=m['guard'],guard_at=m['first_guard_ms'],ms=m['bounded_ms'],stage=m['stage'],
                first=m['first_ms'],excursion=m['max_excursion_m'],pressure=int(p[i].argmax()) if p[i].any() else -1,
                belly=bool(np.any((s[i,90:151,4]>0)&(s[i,90:151,1]>0)))))
        save_json(out/'rows.json',rows)
        stats=report(rows,labels)
        save_json(out/'report.json',stats)
        if custom and hasattr(custom,'finish'):
            custom.finish()
        print(json.dumps(stats),flush=True)
    finally:
        if integration:
            integration.__exit__(None,None,None)
        actor.second.settings=settings
        env.e.close()


def experiment(out,actor,factory,ref,config,teacher,env_type,arm):
    model,gate,sha=load(out,actor,config)
    args=(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,sha)
    if out.name.startswith("confirmRobust"):
        if out.name.startswith(("confirmRobustTrain","confirmRobustEval","confirmRobustBlind")):
            if out.name.startswith('confirmRobustTrain'):
                from rise.training import train as start
            elif out.name.startswith('confirmRobustEval'):
                from rise.validation import validate as start
            else:
                from rise.acceptance import execute as start
            folder=out.with_name(out.name.split('_worker')[0])
            folder.mkdir(exist_ok=True)
            return start(folder,*args[1:])
        from robust12 import dispatch
        return dispatch(*args)
    if out.name.startswith('learnShared'):
        from recovery12_second import train
        return train(*args)
    if out.name.startswith('learn'):
        from recovery12_fit import train
        return train(*args)
    if out.name.startswith('verifyShared'):
        from recovery12_shared_eval import evaluate
        return evaluate(*args)
    if out.name.startswith('verify'):
        from recovery12_eval import evaluate
        return evaluate(*args)
    if out.name.startswith('routes'):
        from recovery12_routes import measure
        return measure(*args,minute=int(out.name[6:]),seed=585109)
    if out.name.startswith('confirmCommon'):
        from recovery12_unified import measure
        return measure(*args)
    if out.name.startswith('confirmEarly'):
        from recovery12_prefix_eval import measure
        return measure(*args)
    if out.name.startswith('confirmTrack'):
        from recovery12_track import measure
        return measure(*args)
    if out.name.startswith('confirmRef'):
        from recovery12_reference import measure
        return measure(*args)
    if out.name.startswith('confirmShape'):
        from recovery12_shape import measure
        return measure(*args)
    if out.name.startswith('confirmCatch'):
        from recovery12_catch import measure
        return measure(*args)
    if out.name.startswith('confirmPitch'):
        from recovery12_pitch import measure
        return measure(*args)
    if out.name.startswith('confirmProof'):
        from recovery12_proof import measure
        return measure(*args)
    if out.name.startswith('confirmPoses'):
        from recovery12_poses import measure
        return measure(*args)
    if out.name.startswith('confirmPre'):
        from recovery12_pre import measure
        return measure(*args)
    if out.name.startswith('bundle'):
        from recovery12_bundle import parity
        return parity(*args)
    if out.name in ('fork1','fork2'):
        return run(*args,options(),64,578921)
    if out.name=='obs1':
        from recovery12_observe import Truth
        trial=Truth(out,teacher)
        return run(*args,dict.fromkeys(trial.groups,(999,0,0,0)),128,578937,cut=83,custom=trial)
    if out.name in ('front1','front2'):
        actions=dict.fromkeys(('base','repeat'),(999,0,0,0))
        for start in (77,82,86,88,90,92,94):
            for sign in (-1,1):
                actions[f'mix{start}_{sign:+d}']=(start,0,sign*.035,sign*.055)
        return run(*args,actions,128,578991 if out.name=='front1' else 579119,cut=76,horizon=380)
    if out.name=='timing':
        actions=dict(base=(999,0,0,0),repeat=(999,0,0,0),mix90=(90,0,-.035,-.055),
                     mix94=(94,0,.035,.055),knee94=(94,0,.035,0),wheel94=(94,0,0,.055),
                     mix95=(95,0,.035,.055),mix96=(96,0,.035,.055))
        return run(*args,actions,256,580091,cut=89,horizon=420)
    if out.name in ('step1','step2'):
        actions=dict(base=(999,0,0,0),repeat=(999,0,0,0),mix90=(90,0,-.035,-.055),
                     mix94=(94,0,.035,.055),knee94=(94,0,.035,0),wheel94=(94,0,0,.055),
                     mix95=(95,0,.035,.055),mix96=(96,0,.035,.055),
                     hip94p=(94,.035,0,0),hip94m=(94,-.035,0,0),knee2=(94,0,.070,0),
                     wheel2=(94,0,0,.110),mix2=(94,0,.070,.110),mix93=(93,0,.035,.055),
                     knee93=(93,0,.035,0),knee95=(95,0,.035,0))
        return run(*args,actions,128,580275 if out.name=='step1' else 580371,cut=89,horizon=400)
    if out.name.startswith('damping'):
        from recovery12_damping import Damping
        trial=Damping(out)
        if out.name=='damping2':
            variants=('base','repeat','ms1','ms05')
            actions=dict.fromkeys(variants,(999,0,0,0))
            actions.update(dict.fromkeys(['mix_'+k for k in variants],(94,0,.035,.055)))
            return run(*args,actions,224,580203,cut=-1,horizon=400,custom=trial)
        return run(*args,dict.fromkeys(('base','repeat','ms1','ms05'),(999,0,0,0)),128,580115,cut=-1,horizon=400,custom=trial)
    if out.name in ('prefix1','prefix2'):
        from recovery12_early import Early
        trial=Early(out.parent/'learn1'/'minute_10.pt' if out.name=='prefix2' else None,sha)
        save_json(out/'prefix.json',dict(actions=trial.variants,learned_pulse=trial.pulse is not None))
        return run(*args,dict.fromkeys(trial.variants,(999,0,0,0)),96,580143,cut=-1,horizon=400,custom=trial)
    raise ValueError(out)
