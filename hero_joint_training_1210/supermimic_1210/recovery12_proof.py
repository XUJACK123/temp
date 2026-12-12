"""Matched initial conditions across integration choices; conditioning on board only."""
from pathlib import Path
import json
import numpy as np
import torch
from recovery12 import run,save_json
from recovery12_fit import sha
from recovery12_shape import load
from recovery12_eval import stats
from recovery12_diagnose import analyze
from recovery12_catch import reference
from recovery12_pitch import Recovery, rules


class Recorded(Recovery):
    def act(self,actor,env,h,a,t,live):
        if t==0: self.samples=[]
        cmd=super().act(actor,env,h,a,t,live)
        if 66<=t<=140:
            self.samples.append(torch.cat((a,cmd,live[:,None]),1))
        return cmd

    def finish(self):
        sample=torch.stack(self.samples,1).cpu().numpy()
        np.savez(self.out/'actuation.npz',pre=sample[:,:,:6],post=sample[:,:,6:12],live=sample[:,:,12]>0,
                 allowed=self.control.allowed.cpu().numpy(),early=self.early_mask.cpu().numpy())


def measure(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,base):
    ck,curve,origin=load(out,model,base,config)
    src=out.parent/'learnShared1'/'minute_10.pt'
    state=torch.load(src,weights_only=True,map_location='cpu')
    assert state['pulse_hash']==origin and state['control_hash']==sha(Path(__file__).with_name('recovery12_shape.py'))
    setup=json.loads((out.parent/'pitch_setup.json').read_text())
    seed={'confirmProof1':590153,'confirmProof2':590303}[out.name]
    primary=rules()[setup['primary']]
    other=rules()[setup['other']]
    table=dict(base=rules()['base'],repeat=rules()['base'],primary=primary,other=other,
               half_base=rules()['base'],half_primary=primary)
    periods={k:(.5 if k.startswith('half_') else 1.) for k in table}
    trial=Recorded(ck,curve,np.tile(state['policy'],(len(table),1)),state['setup']['early'])
    trial.out=out
    trial.grid=np.array(list(table.values()))
    trial.rates_np=reference(out,'minute_10')
    save_json(out/'policy.json',dict(origin=origin,checkpoint=sha(src),actions=table,template=trial.rates_np.tolist(),
                implementation=sha(Path(__file__)),period_ms=periods))
    run(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,base,dict.fromkeys(table,(999,0,0,0)),
        324,seed,cut=-1,horizon=1500,screen=False,custom=trial,period_ms=periods)
    rows=json.loads((out/'rows.json').read_text())
    labels=list(table)
    report={'seat_'+str(i):stats([r for r in rows if r['seat']==i],labels) for i in range(3)}
    report['balanced_mix']=stats(rows,labels)
    report['half_comparison']=stats(rows,['half_base','half_primary'])
    report['direct_ref']=stats(rows,['primary','half_primary'])
    save_json(out/'evaluation.json',report)
    analyze(out)
