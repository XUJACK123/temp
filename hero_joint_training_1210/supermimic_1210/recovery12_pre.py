"""One-sided pre-catch perturbations, paired at 0.87 s. Onboard phase signals only."""
import json
from pathlib import Path
import torch
import numpy as np
from recovery12 import run,save_json
from recovery12_shape import load
from recovery12_fit import sha
from recovery12_catch import reference
from recovery12_pitch import Recovery,rules


def options():
    table=dict(base=[0,0,0],repeat=[0,0,0])
    for amp in (.025,.055):
        for i,name in enumerate(('hip','knee','wheel')):
            for sign in [-1,1]:
                v=[0,0,0]
                v[i]=sign*amp*(1.75 if i==2 else 1.)
                table[f'{name}_{amp}_{sign}']=v
    table['mix_plus']=[-.04,.04,0]
    table['mix_minus']=[.04,-.04,0]
    return table


class EarlyCatch(Recovery):
    def prepare(self,actor,env,gid,control):
        super().prepare(actor,env,gid,control)
        table=env.history.new_tensor(list(options().values()))[gid]
        hip,knee,wheel=table.T
        self.bump=torch.stack((hip,knee,wheel,-hip,-knee,wheel),1)
    def act(self,actor,env,h,a,t,live):
        a=super().act(actor,env,h,a,t,live)
        if t==self.at:
            if self.at==85:
                self.risk=h[:,-29]+.03*4*h[:,-31]
                self.burst=((self.risk-.116)/.006).clamp(0,1)
            else:
                self.risk=h[:,-29].clone() if self.at==87 else h[:,-31]*4.
                self.burst=(self.risk>=(.155 if self.at==87 else -3.2))
        if self.at<t<=self.at+11:
            w=min((t-self.at)/3,(self.at+12-t)/3,1.)
            a=(a+self.burst[:,None]*w*self.bump).clamp(-1,1)
        return a
    def finish(self):
        np.savez(self.out/'risk.npz',measure=self.risk.cpu().numpy(),high=(self.burst>0).cpu().numpy())


def measure(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,base):
    ck,curve,origin=load(out,model,base,config)
    src=out.parent/'learnShared1'/'minute_10.pt'
    state=torch.load(src,weights_only=True,map_location='cpu')
    assert state['pulse_hash']==origin and state['control_hash']==sha(Path(__file__).with_name('recovery12_shape.py'))
    setup=json.loads((out.parent/'pitch_setup.json').read_text())
    primary=rules()[setup['primary']]
    table=options()
    trial=EarlyCatch(ck,curve,np.tile(state['policy'],(len(table),1)),state['setup']['early'])
    trial.out=out
    trial.at=int(out.name[-2:])
    trial.grid=np.tile(primary,(len(table),1))
    trial.rates_np=reference(out,'minute_10')
    save_json(out/'policy.json',dict(origin=origin,checkpoint=sha(src),primary=primary,actions=table,
                implementation=sha(Path(__file__)),period_ms=1.))
    run(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,base,dict.fromkeys(table,(999,0,0,0)),
        126,591530+trial.at,cut=trial.at,horizon=385,screen=False,custom=trial,period_ms=1.)
    rows=json.loads((out/'rows.json').read_text())
    flags=np.load(out/'risk.npz')['high']
    order=np.load(out/'motion.npz')['order']
    idx=np.argsort(order,1)+len(table)*np.arange(len(order))[:,None]
    assert (flags[idx]==flags[idx[:,:1]]).all()
    ok=np.array([r['ms']>=1000 for r in rows])[idx]
    high=flags[idx[:,0]]
    stats={}
    for j,k in enumerate(table):
        stats[k]=dict(n=int(high.sum()),s1=int((ok[:,j]&high).sum()),
                      added=int((ok[:,j]&~ok[:,0]&high).sum()),lost=int((~ok[:,j]&ok[:,0]&high).sum()))
    save_json(out/'risk_stats.json',stats)
