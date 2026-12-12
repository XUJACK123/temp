"""Versioned full-sequence policy and repeatability checks, simulation only."""
from pathlib import Path
import json
import numpy as np
import torch
from recovery12_bundle import SharedInference
from recovery12_fit import sha, persist
from recovery12 import save_json, reset, AscentResidual, RolloutHead
from recovery12_pitch import Recovery
from recovery12_substep import substep

class Controller(SharedInference):
    def __init__(self,observer,head,record):
        super().__init__(observer,head,record)
        self.targets=self.ref.new_tensor(record['pitch_reference'])
        self.p=self.ref.new_tensor(record['pitch_control'])
    @torch.inference_mode()
    def step(self,history):
        t=self.t
        h=history.flatten(1)
        a=super().step(h)
        if 87<=t<=140:
            start,duration,lead,width,hip,knee,wheel,pos=self.p
            r=self.targets[t-65]
            e=((h[:,-29]-r[1])+lead*(h[:,-31]-r[0])*4.)/width
            amp=torch.minimum((t-start+1)/3,(start+duration-t)/4).clamp(0,1)
            gain=amp*torch.where(pos>0,e.clamp(0,1),e.clamp(-1,1))
            a=(a+gain[:,None]*torch.stack([hip,knee,wheel,-hip,-knee,wheel])).clamp(-1,1)
        return a

def read(p): return json.loads(p.read_text())
def load(p): return torch.load(p,map_location='cpu',weights_only=True)

@torch.inference_mode()
def package(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,base):
    root=out.parent
    f=root/'bundle10/shared_rise_10.pt'
    source=root/'confirmProof1/policy.json'
    spec=read(source)
    rec=load(f)
    assert sha(f)==read(f.parent/'archive.json')['sha256']
    assert rec['meta']['physics']==config['physics'] and rec['meta']['base']==base
    assert rec['meta']['substep']==sha(Path(__file__).with_name('recovery12_substep.py'))
    assert rec['meta']['second']==spec['checkpoint'] and rec['meta']['first']==spec['origin']
    assert read(source.parent/'evaluation.json')['balanced_mix']['primary']['s10']==206
    rec.update(pitch_reference=spec['template'],pitch_control=spec['actions']['primary'])
    rec['meta'].update(pitch_source=sha(source),shared=sha(f),schema='board5x32_pitch_v1')
    dest=out/'rise206.pt'
    persist(dest,rec)
    record=load(dest)
    pulse=load(root/'learn1/minute_10.pt')
    from recovery12_shape import load as legacy
    _,curve,_=legacy(out,model,base,config)
    legacy_policy=Recovery(pulse,curve,np.array([rec['blend']]),'right')
    legacy_policy.grid=np.array([spec['actions']['primary']])
    legacy_policy.rates_np=np.array(spec['template'])
    n=96
    seed=618332
    torch.manual_seed(seed)
    env=env_type(factory,n,seed,ref)
    try:
        teacher.configure(env,config)
        reset(env,arm,seed,n,1,False,True)
        actor.reset_episode()
        control=AscentResidual(actor,RolloutHead(model,False),gate)
        legacy_policy.prepare(actor,env,torch.zeros_like(env.ids),control)
        history=[]; actions=[]; live=[]
        tr=teacher.SupportTrace(out/'trace')
        tr.begin(env)
        xy=[]
        with substep(env,1.):
            for t in range(1501):
                h=env.history.flatten(1).clone()
                current=(env.e.phase>0)&~env.done
                tr.sample(env,current)
                xy.append(env.e.qpos[:,:2].clone())
                if t%100==0: save_json(out/'progress.json',dict(tick=t,live=int(current.sum())))
                if t==1500: break
                a=control(h,actor.actor(h)[0].tanh(),t,current)
                cmd=legacy_policy.act(actor,env,h,a,t,current)
                history.append(h); actions.append(cmd.clone()); live.append(current)
                env.step(cmd,1501)
        cpu=lambda x:torch.stack(x,1).cpu().numpy()
        np.savez(out/'replay.npz',s=cpu(tr.samples),xy=cpu(xy),cmd=cpu(actions),history=cpu(history),live=cpu(live))
        test=Controller(actor.second,model,record)
        mask=torch.stack(live,1)
        checks=[]
        for i in range(2):
            test.reset()
            err=torch.stack([(test.step(h)-a).abs() for h,a in zip(history,actions)],1)
            check=dict(peak=float(err[mask].max()),per_channel=err[mask].amax(0).tolist(),
                       pitch_peak=float(err[:,98:114][mask[:,98:114]].max()),frames=int(mask.sum()))
            checks.append(check)
            save_json(out/'parity.json',checks)
            assert check['peak']<1e-5 and mask[:,-1].any(),check
        save_json(out/'archive.json',dict(**rec['meta'],file=dest.name,sha256=sha(dest),checks=checks,starts=n,seed=seed))
    finally:
        env.e.close()

def dispatch(*args):
    if args[0].name.startswith('confirmRobustPack'):
        return package(*args)
    from robust12_eval import evaluate
    return evaluate(*args)
