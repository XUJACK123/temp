"""Simulation state substitutions for causal diagnosis ONLY. Never deployed."""
import torch
import numpy as np

class Truth:
    groups={'base':[], 'repeat':[], 'height':[4,21], 'loads':list(range(22,28)),
            'attitude':[5,6,8,9], 'translation':[0,1,2,3,4,7,10], 'legs':[11,12,13,14,15,16,17,18],
            'wheels':[19,20], 'motion':list(range(21)), 'all':list(range(28)),
            'rates':[2,3,4,8,9,10,15,16,17,18,19,20], 'support':[4]+list(range(21,28)),
            'angular':[8,9], 'position':[5,6,11,12,13,14], 'linear_vel':[2,3], 'joints_vel':[15,16,17,18]}
    def __init__(self,out,teacher):
        self.out,self.teacher=out,teacher
        self.data=[]
    def prepare(self,actor,env,gid,control):
        mask=env.history.new_zeros((len(self.groups),28))
        for i,columns in enumerate(self.groups.values()):
            mask[i,columns]=1
        self.mask=mask[gid].bool()
        self.ids=env.ids[gid==0]
        def hook(net,inputs,y):
            t=actor.second.tick-1
            if t>=191: return y
            z,w,g,_,_,_,_,_,off,loaded=self.teacher.frame_metrics(env)
            true=torch.cat([self.teacher.balance_state(env),z[:,None],w,g,off[:,None],loaded[:,None]],1)
            if t==70:
                self.initial=true[:,(0,1,7)].clone()
            true[:,(0,1,7)]-=self.initial
            self.data.append(torch.cat([y[self.ids],true[self.ids]],1))
            if t<85: return y
            a=max(0.,min(1.,(191-t)/20.))
            return torch.where(self.mask,torch.lerp(y,true,a),y)
        self.handle=actor.second.observer.register_forward_hook(hook)
    def act(self,actor,env,h,action,t,live):
        if t==191:
            self.handle.remove()
            np.savez(self.out/'substitution.npz',y=torch.stack(self.data,1).cpu().numpy(),ids=self.ids.cpu().numpy())
        return action
