"""Independent confirmation and range check for the pitch-conditioned recovery."""
from pathlib import Path
import json
import numpy as np
import torch
from recovery12 import run,save_json
from recovery12_fit import sha
from recovery12_shape import Shaped,load
from recovery12_eval import stats
from recovery12_diagnose import analyze
from recovery12_catch import reference


def rules():
    # start, length, pitch lead in s, inverse error scale, hip, knee, wheel, positive only
    arms=dict.fromkeys(['base','repeat'],[98,16,.055,.066,0,0,0,0])
    for gain in [.07,.11,.15]:
        for hip in [0.,-.045,-.09]:
            for only in [0,1]:
                arms[f'k{gain}_h{hip}_{only}']=[98,16,.055,.066,hip,gain,0,only]
    arms['slow']=[98,22,.055,.066,0,.11,0,0]
    arms['early']=[94,19,.055,.066,0,.11,0,0]
    arms['angle']=[98,16,0,.04,0,.11,0,0]
    arms['more_rate']=[98,16,.105,.08,0,.11,0,0]
    return arms


class Recovery(Shaped):
    def prepare(self,actor,env,gid,control):
        super().prepare(actor,env,gid,control)
        self.targets=env.history.new_tensor(self.rates_np)
        self.recovery=env.history.new_tensor(self.grid)[gid]
    def act(self,actor,env,h,a,t,live):
        a=super().act(actor,env,h,a,t,live)
        if 87<=t<=140:
            begin,length,lead,width,hip,knee,wheel,only=self.recovery.T
            ref=self.targets[t-65]
            err=(h[:,-29]-ref[1])+lead*(h[:,-31]-ref[0])*4.
            direction=(err/width).clamp(-1,1)
            amp=torch.minimum((t-begin+1)/3,(begin+length-t)/4).clamp(0,1)
            amp*=torch.where(only>0,direction.clamp_min(0),direction)
            d=torch.stack([hip,knee,wheel,-hip,-knee,wheel],1)
            a=(a+amp[:,None]*d).clamp(-1,1)
        return a


def measure(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,base):
    ck,curve,origin=load(out,model,base,config)
    src=out.parent/'learnShared1'/'minute_10.pt'
    state=torch.load(src,weights_only=True,map_location='cpu')
    assert state['pulse_hash']==origin and state['control_hash']==sha(Path(__file__).with_name('recovery12_shape.py'))
    options=rules()
    trial=Recovery(ck,curve,np.tile(state['policy'],(len(options),1)),state['setup']['early'])
    trial.grid=np.array(list(options.values()))
    trial.rates_np=reference(out,'minute_10')
    save_json(out/'policy.json',dict(origin=origin,checkpoint=sha(src),actions=options,template=trial.rates_np.tolist(),
                implementation=sha(Path(__file__)),period_ms=1.))
    run(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,base,dict.fromkeys(options,(999,0,0,0)),
        84,589817,cut=93,horizon=390,screen=False,custom=trial,period_ms=1.)
