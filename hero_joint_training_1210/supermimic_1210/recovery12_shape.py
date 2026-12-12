"""Feedback shaping around the observed successful command path."""
from pathlib import Path
import json
import numpy as np
import torch
from recovery12 import run,save_json
from recovery12_fit import Pulse,sha
from recovery12_track import template


def variants():
    # start, end, hip, knee, wheel attraction, per-axis maximum change,
    # transition in, transition out (in policy ticks)
    baseline=[82,105,.9,.9,.9,.11,.11,.11,3,4]
    opts={'base':baseline,'repeat':baseline}
    for lo,hi in [(70,105),(75,105),(82,100),(82,110),(82,115),(82,125),(70,115)]:
        opts[f'time{lo}_{hi}']=[lo,hi,*baseline[2:]]
    for cap in [.05,.17,.24,.35,.60]:
        opts[f'cap{cap}']=[*baseline[:5],cap,cap,cap,3,4]
    for k,axis in enumerate(['hip','knee','wheel']):
        for amp in [0.,.5]:
            x=baseline.copy()
            x[2+k]=amp
            opts[f'{axis}{amp}']=x
        x=baseline.copy()
        x[5+k]=.30
        opts[f'{axis}cap']=x
    opts['full']=[82,105,1.,1.,1.,.11,.11,.11,3,4]
    return opts


class Shaped(Pulse):
    def __init__(self,ck,curve,table,early):
        super().__init__(np.tile(ck['policy'],(len(table),1)),ck['reference'])
        self.curve=curve
        self.table=table
        self.early=early
    def prepare(self,actor,env,gid,control):
        super().prepare(actor,env,gid,control)
        self.ref=env.history.new_tensor(self.curve)
        self.cfg=env.history.new_tensor(self.table)[gid]
        self.gid=gid
        actor.route_override=lambda pose,route: torch.ones_like(route)
        self.scale=self.cfg[:,2:5].repeat(1,2)
        self.bound=self.cfg[:,5:8].repeat(1,2)
    def act(self,actor,env,h,a,t,live):
        if t==0:
            self.early_mask=self.control.allowed.clone() if self.early=='gated_right' else torch.full_like(
                                self.control.allowed,self.early=='right')
            self.control.allowed.fill_(True)
        if 5<=t<=8:
            a=a.clone()
            a[:,1]=(a[:,1]+.032*min((t-4)*.5,(9-t)*.5,1.)*self.early_mask).clamp(-1,1)
        a=super().act(actor,env,h,a,t,live)
        if 66<=t<=134:
            start,end,rise,fall=self.cfg[:,[0,1,8,9]].T
            amp=torch.minimum((t-start+1)/rise,(end-t+1)/fall).clamp(0,1)
            corr=((self.ref[t-65]-a)*self.scale).clamp(-self.bound,self.bound)
            return (a+amp[:,None]*corr).clamp(-1,1)
        return a


def load(out,model,base,config):
    src=out.parent/'learn1'/'minute_10.pt'
    ck=torch.load(src,weights_only=True,map_location='cpu')
    assert ck['base']==base and ck['physics']==config['physics']
    ref=template(out.parent/'confirmCommon1')[:,32:]
    return ck,ref,sha(src)


def measure(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,base):
    ck,curve,origin=load(out,model,base,config)
    early={'confirmShape1':'none','confirmShape2':'gated_right','confirmShape3':'right'}[out.name]
    options=variants()
    trial=Shaped(ck,curve,np.asarray(list(options.values())),early)
    save_json(out/'policy.json',dict(origin=origin,reference='confirmCommon1',arms=options,early=early,
                                     implementation=sha(Path(__file__)),period_ms=1.))
    run(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,base,dict.fromkeys(options,(999,0,0,0)),
        84,587011,cut=68,horizon=385,screen=False,custom=trial,period_ms=1.)
