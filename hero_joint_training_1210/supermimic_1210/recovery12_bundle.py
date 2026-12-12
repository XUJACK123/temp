"""Reproducible simulation checkpoint. Requires the project's observer policy factory."""
from pathlib import Path
import hashlib
import torch
from recovery12_fit import sha,persist
from recovery12 import save_json

def archive(out,actor,model,base,config,minute):
    shared=out.parent/'learnShared1'/f'minute_{minute:02d}.pt'
    early=out.parent/'learn1'/'minute_10.pt'
    pulse=torch.load(early,map_location='cpu',weights_only=True)
    controller=torch.load(shared,map_location='cpu',weights_only=True)
    assert controller['pulse_hash']==sha(early) and pulse['base']==controller['base']==base
    assert controller['physics']==config['physics']==pulse['physics']
    assert controller['setup']['early']=='right'
    assert controller['substep']==sha(Path(__file__).with_name('recovery12_substep.py'))
    desc=dict(base=base,physics=config['physics'],first=sha(early),second=sha(shared),
              checkpoint_minute=minute,substep=controller['substep'],damping_refresh_ms=1.,
              history_frames=5,frame_dim=32,action_period_ms=10,training_stage='simulation_only')
    p=out/f'shared_rise_{minute:02d}.pt'
    # Store all learned weights and both references; no logged simulator states are queried by inference.
    persist(p,dict(meta=desc,observer_branch=actor.second.state_dict(),settings=actor.second.settings,
                   poses=actor.second.poses,ascent_head=model.state_dict(),feedback=pulse['policy'],
                   rate_reference=pulse['reference'],blend=controller['policy'],
                   command_reference=controller['command_reference'],right_knee=[.016,.032,.032,.016]))
    result=torch.load(p,map_location='cpu',weights_only=True)
    for key,source in [('observer_branch',actor.second),('ascent_head',model)]:
        actual=result[key]
        assert set(actual)==set(source.state_dict())
        assert all(torch.equal(v.cpu(),actual[k]) for k,v in source.state_dict().items())
    save_json(out/'archive.json',dict(**desc,file=p.name,sha256=sha(p),weights_verified=True))
    return result


class SharedInference:
    """Use a freshly constructed matching ObserverPolicy and six-output ascent head."""
    def __init__(self,observer,head,record):
        self.policy=observer.eval()
        self.head=head.eval()
        self.policy.load_state_dict(record['observer_branch'])
        self.head.load_state_dict(record['ascent_head'])
        x=next(head.parameters())
        self.policy.settings=record['settings'].to(x)
        self.policy.poses=record['poses']
        self.ref=x.new_tensor(record['command_reference'])
        self.rates=x.new_tensor(record['rate_reference'])
        self.cfg=x.new_tensor(record['blend'])
        self.feedback=x.new_tensor(record['feedback'])
        self.prefix=record['right_knee']
        self.reset()

    def reset(self):
        self.policy.reset_episode()
        for net in [self.policy.original,self.policy.prefix]:
            if hasattr(net,'reset_episode'): net.reset_episode()
        self.t=0

    @torch.inference_mode()
    def step(self,history):
        h=history.flatten(1)
        assert h.shape[1]==160
        t=self.t
        self.t+=1
        a=self.policy.actor(h)[0].tanh()
        if 85<t<151:
            amp=.08*max(0.,min(1.,(t-85)/6.,(151-t)/8.))
            a=(a+amp*self.head.location(h).tanh()).clamp(-1,1)
        if 5<=t<=8:
            a=a.clone()
            a[:,1]=(a[:,1]+self.prefix[t-5]).clamp(-1,1)
        if 90<=t<=116:
            start,length,k,w,p,ak,ap,rg,wg,kg=self.feedback
            d=(4*h[:,-32:-30]-self.rates[t-90]).clamp(-1,1)
            ak=ak+rg*d[:,0]
            k=k+kg*d[:,1]
            w=w+wg*d[:,1]
            delta=torch.stack([(p+ap).expand(len(h)).clamp(-.06,.06),(k+ak).clamp(-.105,.105),w.clamp(-.14,.14),
                               (-p+ap).expand(len(h)).clamp(-.06,.06),(-k+ak).clamp(-.105,.105),w.clamp(-.14,.14)],1)
            a=(a+torch.minimum((t-start+1.)/3,(start+length-t)/3).clamp(0,1)*delta).clamp(-1,1)
        if 66<=t<=134:
            s,e=self.cfg[:2]
            w=torch.minimum((t-s+1)/self.cfg[8],(e-t+1)/self.cfg[9]).clamp(0,1)
            limit=self.cfg[5:8].repeat(2)
            corr=((self.ref[t-65]-a)*self.cfg[2:5].repeat(2)).clamp(-limit,limit)
            a=(a+w*corr).clamp(-1,1)
        return a

@torch.inference_mode()
def parity(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,base):
    from recovery12_shape import Shaped
    from recovery12 import reset,AscentResidual,RolloutHead
    from recovery12_substep import substep
    import numpy as np
    import copy
    minute=int(out.name[-2:])
    record=archive(out,actor,model,base,config,minute)
    # Test without copying modules that own Warp state. Two separate passes share only the recorded h.
    n=96; seed=589877
    torch.manual_seed(seed)
    env=env_type(factory,n,seed,ref)
    try:
        teacher.configure(env,config)
        reset(env,arm,seed,n,1,False,True)
        actor.reset_episode()
        control=AscentResidual(actor,RolloutHead(model,False),gate)
        ck=torch.load(out.parent/'learn1'/'minute_10.pt',map_location='cpu',weights_only=True)
        candidate=Shaped(ck,np.array(record['command_reference']),np.asarray([record['blend']]),'right')
        candidate.prepare(actor,env,torch.zeros_like(env.ids),control)
        history=[]; actions=[]; live=[]
        with substep(env,1.):
            for t in range(325):
                h=env.history.flatten(1).clone()
                current=(env.e.phase>0)&~env.done
                a=control(h,actor.actor(h)[0].tanh(),t,current)
                cmd=candidate.act(actor,env,h,a,t,current)
                history.append(h); actions.append(cmd.clone()); live.append(current)
                env.step(cmd,1501)
        test=SharedInference(actor.second,model,record)
        for attempt in range(2):
            test.reset()
            e=torch.stack([(test.step(h)-a).abs() for h,a in zip(history,actions)],1)
            mask=torch.stack(live,1)
            delta=e[mask].amax(0)
            peak=float(delta.max())
            per=(e*mask[:,:,None]).amax((0,2))
            save_json(out/f'parity_{attempt}.json',dict(frames=int(mask.sum()),starts=n,
                      peak=peak,channels=delta.tolist(),worst_tick=int(per.argmax()),passed=peak<1.e-5))
            assert peak<1.e-5,peak
    finally:
        env.e.close()
