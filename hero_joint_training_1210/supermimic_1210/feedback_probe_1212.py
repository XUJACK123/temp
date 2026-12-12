"""Frozen, seated, shared-gyro pilot for the timing of pitch-rate corrections. No optimizer."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from review_ascent_long import run, count
from standing_case24_screen import save_json
from standing_case24_train import RolloutHead
from standing_case7_ascent_train import AscentResidual, SeatedFamilyGate, setup

def read(p):
    return json.loads(p.read_text())

def reference(root):
    traces=[]
    for batch,seed in (('paired',564787),('video',564809)):
        f=root/f'{batch}_{seed}'
        ids=[row['lane'] for row in read(f/'rows.json') if row['arm']=='m110' and row['bounded_ms']>=10000]
        with np.load(f/'trace'/f'seed_{seed}.npz') as sf:
            traces.extend(sf['samples'][ids,:191])
    if len(traces)!=28:
        raise ValueError('incomplete reference')
    # Offline median of prior successes only. Runtime observations use the board IMU.
    return np.median(np.stack(traces)[:,:,[11,13]],axis=0)

def variants():
    v={'base':[0,0,0,0,0],'repeat':[0,0,0,0,0]}
    for label,start,stop in [('early',94,130),('late',130,190)]:
        for channel,gain in [('wheel',.08),('hip',.04),('knee',.035)]:
            for sign in (-1,1):
                v[f'{label}_{channel}_{sign:+d}']=[start,stop,*[gain*sign if c==channel else 0. for c in ('wheel','hip','knee')]]
    v['early_wheel_small_pos']=[94,130,.035,0,0]
    v['early_wheel_small_neg']=[94,130,-.035,0,0]
    return v

class Pilot(AscentResidual):
    def __init__(self,actor,model,gate,indices,ref,variants):
        super().__init__(actor,RolloutHead(model,False),gate)
        self.ref=ref
        table=ref.new_zeros((indices.numel(),5))
        table[indices]=ref.new_tensor(list(variants.values()))[:,None,:]
        self.start,self.stop,self.wheel,self.hip,self.knee=table.unbind(1)

    def __call__(self,h,a,tick,live):
        out=super().__call__(h,a,tick,live)
        if not 94<tick<190:
            return out
        eligible=live & self.allowed & (self.actor.route==1)
        window=torch.minimum((tick-self.start)/4.,(self.stop-tick)/6.).clamp(0,1)
        pitch=torch.asin(h[:,-29].clamp(-1,1))
        rate=4*h[:,-31]
        desired_pitch,desired_rate=self.ref[tick]
        steer=torch.tanh(((pitch-desired_pitch)+.09*(rate-desired_rate))/.12)*window*eligible
        delta=torch.stack((self.hip,self.knee,self.wheel,-self.hip,-self.knee,self.wheel),dim=1)
        return (out+steer[:,None]*delta).clamp(-1,1)

def summary(rows):
    cases={r['pose']:r for r in rows if r['arm']=='base'}
    stats={}
    for label in dict.fromkeys(r['arm'] for r in rows):
        group=[r for r in rows if r['arm']==label]
        stats[label]=dict(**count(group),
            gained=sum(r['bounded_ms']>=10000>cases[r['pose']]['bounded_ms'] for r in group),
            lost=sum(r['bounded_ms']<10000<=cases[r['pose']]['bounded_ms'] for r in group))
    return stats

@torch.inference_mode()
def check(campaign,actor,factory,ref,config,teacher,env_type,arm):
    root=campaign/'case7_ascent_3h_1212'
    path=root/'minute_110.pt'
    out=campaign/'feedback_probe_1212'
    review=root/'physical_review'
    model,digest=setup(root,actor,config)
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    state=torch.load(path,map_location='cpu',weights_only=True)
    prev=read(review/'report.json')
    if (sha!=prev['hashes']['m110'] or state['physics']!=config['physics'] or
        state['case7_sha256']!=digest or state['seat_gate']!=prev['gate']):
        raise ValueError('incompatible pilot')
    model.load_state_dict(state['head'])
    model.eval().requires_grad_(False)
    device=next(model.parameters()).device
    g=state['seat_gate']
    gate=SeatedFamilyGate(torch.tensor(g['centers'],device=device),torch.tensor(g['scale'],device=device),g['margin'])
    template=torch.tensor(reference(review),device=device)
    variants_table=variants()
    seed=565101
    identity=dict(physics=config['physics'],base_sha256=sha,paired_gyro=True,variants=variants_table,
                  template_sha256=hashlib.sha256(template.cpu().numpy().tobytes()).hexdigest(),
                  script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),training=False)
    save_json(out/'template.json',dict(sources=[564787,564809],n=28,pitch_and_rate=template.tolist()))
    def create(actor,gate,indices):
        return Pilot(actor,model,gate,indices,template,variants_table)
    rows=run(out/'pilot',actor,factory,ref,config,teacher,env_type,arm,gate,dict.fromkeys(variants_table,model),
             identity,seed,128,True,diagnostic=create)
    save_json(out/'result.json',dict(**identity,seed=seed,whole=summary(rows),
             halves=[summary([r for r in rows if r['pose']//64==k]) for k in [0,1]]))
