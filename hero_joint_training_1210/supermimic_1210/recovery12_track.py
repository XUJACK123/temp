"""Matched diagnostic experiments on the shared rise policy, board signals only."""
import json
from pathlib import Path
import numpy as np
import torch
from recovery12 import run,save_json
from recovery12_eval import RecordedPulse,sha


def template(root):
    rows=json.loads((root/'rows.json').read_text())
    a=np.load(root/'motion.npz')
    use=np.array([r['arm'] in ('single','single_repeat') and r['ms']>=10000 for r in rows])
    assert use.sum()>=60
    return np.median(np.concatenate((a['history'][use],a['cmd'][use]),axis=-1),0)


class Feedback(RecordedPulse):
    @staticmethod
    def options():
        # [start, end, pull to successful command, hip position, knee position,
        #  hip velocity, knee velocity, wheel rate compensation, pitch error compensation]
        opts=dict.fromkeys(('base','repeat'),[0]*9)
        for start,end in [(82,105),(90,111)]:
            for k in [.25,.55,.90]:
                opts[f'ref_{start}_{k}']=[start,end,k,0,0,0,0,0,0]
        for j,name in enumerate(('hip_q','knee_q','hip_v','knee_v','wheel','pitch')):
            for sign in [-1,1]:
                x=[84,107,0]+[0]*6
                x[3+j]=sign*[1.4,1.4,.026,.026,.020,.035][j]
                opts[f'{name}_{sign:+d}']=x
        for sign in [-1,1]:
            opts[f'pd_{sign:+d}']=[85,109,0,sign,sign,.018*sign,.018*sign,0,0]
            opts[f'blend_pd_{sign:+d}']=[85,109,.45,sign,sign,.018*sign,.018*sign,.012*sign,0]
        return opts
    def prepare(self,actor,env,gid,control):
        super().prepare(actor,env,gid,control)
        self.cfg=env.history.new_tensor(list(self.options().values()))[gid]
        self.curve=env.history.new_tensor(template(self.out.parent/'confirmCommon1'))
        actor.route_override=lambda pose,route:torch.ones_like(route)
        self.gid=gid
        self.scale=env.coordination_target_scale
    def act(self,actor,env,h,a,t,live):
        if t==0: self.control.allowed.fill_(True)
        a=super().act(actor,env,h,a,t,live)
        if 82<=t<=111:
            start,end,alpha,hip,knee,hvel,kvel,wheel,gain=self.cfg.T
            w=torch.minimum((t-start+1)/3,(end-t+1)/4).clamp(0,1)
            ref=self.curve[t-65]
            f=h[:,-32:]
            qerr=ref[9:13]-f[:,9:13]
            vel=(ref[13:19]-f[:,13:19])*20.
            corr=(ref[32:]-a)*alpha[:,None]
            legs=[0,1,3,4]
            corr[:,legs]+=(torch.stack([hip,knee,hip,knee],1)*qerr+
                torch.stack([hvel,kvel,hvel,kvel],1)*vel[:,legs])/self.scale[...,legs]
            pitch=(ref[1]-f[:,1])*4.+(ref[3]-f[:,3])*3.
            corr[:,[2,5]]+=vel[:,[2,5]]*wheel[:,None]+(gain*pitch)[:,None]
            return (a+w[:,None]*corr.clamp(-.11,.11)).clamp(-1,1)
        return a


def measure(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,base):
    src=out.parent/'learn1'/'minute_10.pt'
    ck=torch.load(src,weights_only=True,map_location='cpu')
    assert ck['base']==base and ck['physics']==config['physics']
    options=Feedback.options()
    trial=Feedback(out,np.tile(ck['policy'],(len(options),1)),ck['reference'])
    save_json(out/'policy.json',dict(sha=sha(src),arms=options,template_source='confirmCommon1',period_ms=1.))
    run(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,base,dict.fromkeys(options,(999,0,0,0)),
        84,586301,cut=81,horizon=390,screen=False,custom=trial,period_ms=1.)
