"""Small prefix-only timing trials. No use of contact truth or privileged pose."""
import torch
class Early:
    def __init__(self,checkpoint=None,parent=None):
        self.pulse=None
        if checkpoint:
            from recovery12_fit import Pulse
            import numpy as np
            rec=torch.load(checkpoint,map_location='cpu',weights_only=True)
            assert rec['base']==parent and rec['period_ms']==1.
            self.pulse=Pulse(np.asarray([rec['policy']]),rec['reference'])
        self.variants={'base':(0,0,0,0),'repeat':(0,0,0,0)}
        for start in [1,3,5]:
            for side in ('right','pair','left'):
                for sign in [-1,1]:
                    self.variants[f'{side}_{start}_{sign:+d}']=(start,1 if side!='left' else 0,
                            1 if side!='right' else 0,sign*.032)
    def prepare(self,actor,env,gid,control):
        self.control=control
        if self.pulse:
            self.pulse.prepare(actor,env,torch.zeros_like(gid),control)
        self.cfg=env.history.new_tensor(list(self.variants.values()))[gid]
    def act(self,actor,env,h,a,t,live):
        if t<=9:
            start,right,left,magnitude=self.cfg.T
            scale=torch.minimum((t-start+1)*.5,(start+4-t)*.5).clamp(0,1)
            d=magnitude*scale*self.control.allowed*(actor.route==1)
            a[:,1]+=right*d
            a[:,4]-=left*d
            return a.clamp(-1,1)
        return self.pulse.act(actor,env,h,a,t,live) if self.pulse else a
