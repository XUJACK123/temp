"""Natural complete seated evaluation of the shared CEM arm with two fixed references."""
import json
from pathlib import Path
import numpy as np
import torch
from recovery12 import run,save_json
from recovery12_fit import sha
from recovery12_eval import stats
from recovery12_shape import Shaped,load,variants
from recovery12_diagnose import analyze


class LoggedShaped(Shaped):
    def act(self,actor,env,h,a,t,live):
        if t==0: self.log=[]
        cmd=super().act(actor,env,h,a,t,live)
        if 66<=t<=134:
            self.log.append(torch.cat((a,cmd,live[:,None]),1))
        return cmd

    def finish(self):
        sample=torch.stack(self.log,1).cpu().numpy()
        np.savez(self.out/'actuation.npz',pre=sample[:,:,:6],post=sample[:,:,6:12],live=sample[:,:,12]>0,
                 allowed=self.control.allowed.cpu().numpy(),early=self.early_mask.cpu().numpy())


def evaluate(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,base):
    ck,curve,origin=load(out,model,base,config)
    seed,period={'verifyShared1':(589041,1.),'verifySharedHalf':(589103,.5),
                 'verifyShared2':(589307,1.)}[out.name]
    root=out.parent/'learnShared1'
    assert json.loads((root/'done.json').read_text())['status']=='complete'
    params=json.loads((root/'manifest.json').read_text())
    cfg=params['setup']
    options=variants()
    labels=['base','repeat','fixed']
    table=[options['base'],options['base'],options[cfg['fixed']]]
    weights={}
    for t in (5,10,15):
        k=f'minute_{t:02d}'
        p=root/(k+'.pt')
        record=torch.load(p,map_location='cpu',weights_only=True)
        assert record['pulse_hash']==origin and record['base']==base
        assert record['algorithm']==sha(Path(__file__).with_name('recovery12_second.py'))
        assert record['control_hash']==sha(Path(__file__).with_name('recovery12_shape.py'))
        assert record['substep']==sha(Path(__file__).with_name('recovery12_substep.py'))
        assert np.array_equal(curve,np.array(record['command_reference']))
        labels.append(k); table.append(record['policy'])
        weights[k]=dict(hash=sha(p),updates=record['updates'])
    trial=LoggedShaped(ck,curve,np.array(table),cfg['early'])
    trial.out=out
    save_json(out/'policy.json',dict(origin=origin,weights=weights,reference='confirmCommon1',
                                     arms=dict(zip(labels,table)),early=cfg['early'],period_ms=period))
    run(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,base,dict.fromkeys(labels,(999,0,0,0)),
        324,seed,cut=-1,horizon=1500,screen=False,custom=trial,period_ms=period)
    rows=json.loads((out/'rows.json').read_text())
    report={'seat_'+str(i):stats([r for r in rows if r['seat']==i],labels) for i in range(3)}
    report['balanced_mix']=stats(rows,labels)
    save_json(out/'evaluation.json',report)
    analyze(out)
