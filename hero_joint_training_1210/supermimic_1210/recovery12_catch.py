"""Post-blend catch tests. The only runtime inputs are the onboard history and time."""
from pathlib import Path
import json
import numpy as np
import torch
from recovery12 import run,save_json
from recovery12_fit import sha
from recovery12_shape import Shaped,load


def options():
    # Filtered pitch/rate deviation, direction on each control axis.
    table=dict.fromkeys(['base','repeat'],[999,0,0,0,0,0])
    for t in (98,104,110):
        for sign in (-1,1):
            for axis in range(3):
                row=[t,16,0,0,0,0]
                row[2+axis]=sign*(.070,.070,.115)[axis]
                table[f'{t}_'+('hip','knee','wheel')[axis]+f'_{sign:+d}']=row
    for sign in (-1,1):
        table[f'hip_only_late_{sign:+d}']=[103,17,.085*sign,0,0,1]
        table[f'wheel_only_late_{sign:+d}']=[103,17,0,0,.135*sign,1]
    return table


def reference(out,selected):
    p=out.parent/'verifyShared1'
    motion=np.load(p/'motion.npz')
    rows=json.loads((p/'rows.json').read_text())
    mask=np.array([x['arm']==selected and x['ms']>=10000 for x in rows])
    assert mask.sum()>40
    return np.median(motion['history'][mask,:,:][:,:,[1,3]],0)


class Catch(Shaped):
    def prepare(self,actor,env,gid,control):
        super().prepare(actor,env,gid,control)
        self.action=env.history.new_tensor(list(options().values()))[gid]
        self.phase=env.history.new_tensor(self.ref_np)
    def act(self,actor,env,h,a,t,live):
        a=super().act(actor,env,h,a,t,live)
        if 98<=t<=128:
            start,len_,hip,knee,wheel,oneside=self.action.T
            ref=self.phase[t-65]
            err=(h[:,-29]-ref[1])+.055*(h[:,-31]-ref[0])*4
            direction=(err/.066).clamp(-1,1)
            amp=torch.minimum((t-start+1.)/3,(start+len_-t)/4).clamp(0,1)
            amp*=torch.where(oneside>0,direction.clamp_min(0),direction)
            d=torch.stack([hip,knee,wheel,-hip,-knee,wheel],1)
            return (a+amp[:,None]*d).clamp(-1,1)
        return a


def measure(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,base):
    ck,curve,origin=load(out,model,base,config)
    minute=int(out.name[-2:])
    selected=f'minute_{minute:02d}'
    src=out.parent/'learnShared1'/(selected+'.pt')
    state=torch.load(src,weights_only=True,map_location='cpu')
    assert state['pulse_hash']==origin and state['control_hash']==sha(Path(__file__).with_name('recovery12_shape.py'))
    trial=Catch(ck,curve,np.tile(state['policy'],(len(options()),1)),state['setup']['early'])
    trial.ref_np=reference(out,selected)
    save_json(out/'policy.json',dict(origin=origin,checkpoint=sha(src),actions=options(),template=trial.ref_np.tolist(),
                implementation=sha(Path(__file__)),period_ms=1.))
    run(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,base,dict.fromkeys(options(),(999,0,0,0)),
        84,589709,cut=97,horizon=390,screen=False,custom=trial,period_ms=1.)
