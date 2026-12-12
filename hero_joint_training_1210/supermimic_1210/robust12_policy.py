"""Deployable simulation candidate. Only board history and its own command history are dynamic inputs."""
import torch
import numpy as np
from robust12_id import Adaptive
from robust12 import read,load,sha
from recovery12_bundle import SharedInference
from robust12_eval import archive

class Rising(Adaptive):
    def __init__(self,observer,head,record,env,params,regressors):
        super().__init__(observer,head,record,env,params,regressors)
        self.law=params[:,3:11]
        self.delta=params[:,11:14]
        self.extra=params[:,14:]
        self.old=self.p.clone()
        self.gate=None

    def reset(self):
        super().reset()
        if hasattr(self,'pred'):
            self.pred.zero_()
            self.frames.clear()
            self.previous_request=None
            self.factor.fill_(1.)
            self.lag.zero_()
            self.gate=None

    @torch.inference_mode()
    def step(self,history):
        t=self.t
        h=history.flatten(1)
        self.adapt(history)
        if t>=max(self.keys) and self.extra.shape[1]>=4:
            db,gain_late,lead_late,wheel=self.extra[:,:4].T
            z=self.pred[:,1]
            correction=z.sign()*(z.abs()-db).clamp_min(0)/(1-db)
            g=self.scale+gain_late if t>=70 else self.scale
            lag=self.lead+lead_late if t>=70 else self.lead
            legs=(1.+.05*correction*g).reciprocal()
            wheels=(1.+.05*correction*(g+wheel)).reciprocal()
            self.factor=torch.stack([legs,legs,wheels,legs,legs,wheels],1)
            self.lag=(lag*(self.pred[:,0]>.5))[:,None]
        a=SharedInference.step(self,h)
        if t==85:
            self.gate=((h[:,-29]+.12*h[:,-31]-.116)/.006).clamp(0,1)
            self.applied=torch.where((self.gate>0)[:,None],self.old,self.law)
        if 85<t<97:
            hip,knee,wheel=self.delta.T
            level=min((t-85)/3,(97-t)/3,1.)
            change=torch.stack([hip,knee,wheel,-hip,-knee,wheel],1)
            a=(a+level*self.gate[:,None]*change).clamp(-1,1)
        if 87<=t<=140:
            start,length,lead,width,hip,knee,wheel,pos=self.applied.T
            r=self.targets[t-65]
            e=((h[:,-29]-r[1])+lead*(h[:,-31]-r[0])*4.)/width
            amp=torch.minimum((t-start+1)/3,(start+length-t)/4).clamp(0,1)
            gain=amp*torch.where(pos>0,e.clamp(0,1),e.clamp(-1,1))
            d=torch.stack([hip,knee,wheel,-hip,-knee,wheel],1)
            a=(a+gain[:,None]*d).clamp(-1,1)
        return a

def original(rec):
    return np.array([0.,0.,4.,*rec['pitch_control'],0.,0.,0.,0.,0.,0.,0.])

def load_policy(p,observer,head,env):
    ck=load(p)
    assert ck['format']=='robust12_board_v1'
    params=env.history.new_tensor(ck['policy']).expand(env.n,-1)
    return Rising(observer,head,ck['record'],env,params,ck['regressors'])

def screen_table(root,tag):
    reports=[]
    for j in [1,2]:
        path=root/f'confirmRobust{tag}{j}'
        if tag.startswith('Short'):
            a=read(path/'paired.json')
        else:
            a=read(path/'scores.json')
        reports.append(a)
    result={}
    for name in reports[0]:
        gain=[v[name]['s1']-v['base']['s1'] for v in reports]
        delta=[v[name]['guard']-v['base']['guard'] for v in reports]
        result[name]=dict(gain=gain,guards=delta,net=sum(gain),min=min(gain),max=max(gain))
    repeat=result['repeat']
    valid=[k for k,v in result.items() if k not in ('base','repeat') and v['min']>=0 and
           v['net']>=max(2,1+repeat['net']) and sum(v['guards'])<=0]
    winner=max(valid,key=lambda k:(result[k]['net'],result[k]['min'],-sum(result[k]['guards'])),default='base')
    return dict(winner=winner,scores=result,values=read(path/'candidates.json'))

def settings(out,rec):
    root=out.parent
    screens={tag:screen_table(root,tag) for tag in ['ShortA','ShortB','IdScreen']}
    base=original(rec)
    center=base.copy()
    # Prioritise the measured actuator effect. Keep nominal, delay and gain responses independent.
    scales=np.zeros_like(center)
    low=base.copy();high=base.copy()
    for key,r in screens.items():
        best=r['winner']
        if best=='base': continue
        values=r['values'][best]
        if key=='IdScreen':
            center[:3]=values
            if center[0]!=0:
                scales[[0,14,15,17]]=[.22,.10,.22,.23]
                low[[0,14,15,17]]=[0.,0.,-.45,-.5]
                high[[0,14,15,17]]=[1.55,.45,.45,.5]
            if center[1]!=0:
                scales[[1,16]]=[.18,.17]
                low[[1,16]]=[0.,-.30]
                high[[1,16]]=[1.05,.30]
            high[2]=low[2]=center[2]
        elif key=='ShortA':
            center[11:14]=values[8:]
            for i in range(11,14):
                if center[i]:
                    scales[i]=.016
                    low[i]=min(center[i]*1.5,0)
                    high[i]=max(center[i]*1.5,0)
        else:
            center[3:11]=values[:8]
            low[3:11]=[93.,10.,.005,.035,-.15,.06,-.14,1.]
            high[3:11]=[103.,29.,.13,.105,-.025,.23,.14,1.]
            scales[3:11]=[1.25,2.2,.017,.013,.023,.026,.038,0.]
    return screens,base,center,scales,low,high
