"""Candidate action generation only. Reference contains board observations, never physical ground truth."""
from pathlib import Path
import numpy as np
import torch
from robust12 import load,sha
from robust12_policy import Rising
from .assessment import bounded

FIELDS=('hip_tracking','knee_tracking','wheel_tracking','early_pitch_hip','early_pitch_knee','early_pitch_wheel',
        'catch_pitch_hip','catch_pitch_knee','catch_pitch_wheel','catch_offset_hip','catch_offset_knee','catch_offset_wheel')
LIMIT=np.array([.60,.60,.1,.05,.05,.07,.07,.08,.12,.045,.045,.08])
BASE_SIZE=18

def reference(root):
    path=root/'confirmRobustPack1/replay.npz'
    with np.load(path) as f:
        valid=np.array([bounded(s,xy) for s,xy in zip(f['s'],f['xy'])])
        ok=(valid[:,0]>=500)&(valid[:,1]==0)
        history=f['history'][ok,:141,-32:]
    if ok.sum()!=67 or not np.isfinite(history).all():raise ValueError('Missing validated positive examples')
    return dict(target=torch.from_numpy(np.median(history,axis=0)),episodes=int(ok.sum()),sha256=sha(path))

def extend(baseline,scale,low,high,stage):
    if len(baseline)==BASE_SIZE:
        baseline=np.r_[baseline,np.zeros(len(FIELDS))]
    if len(baseline)!=BASE_SIZE+len(FIELDS):raise ValueError('Unknown policy layout')
    if stage=='Light':
        # Preserve the previous actuator adaptation. Adjust the approach to weight transfer.
        scale=np.zeros_like(scale)
        low=baseline[:BASE_SIZE].copy()
        high=low.copy()
        allowed=np.arange(6,12)
    else:
        allowed=np.arange(0,9)
    sigma=np.zeros(len(FIELDS))
    sigma[allowed]=.35*LIMIT[allowed]
    lo=baseline[BASE_SIZE:].copy(); hi=lo.copy()
    lo[allowed]=-LIMIT[allowed];hi[allowed]=LIMIT[allowed]
    return baseline,np.r_[scale,sigma],np.r_[low,lo],np.r_[high,hi]

class Tracking(Rising):
    def __init__(self,observer,head,record,env,table,regressors,ref):
        super().__init__(observer,head,record,env,table[:,:BASE_SIZE],regressors)
        self.feedback_table=table[:,BASE_SIZE:]
        self.board_target=ref['target'].to(self.ref)
        if self.feedback_table.shape[1]!=len(FIELDS):raise ValueError('Invalid tracking dimension')

    @torch.inference_mode()
    def step(self,history):
        t=self.t
        a=super().step(history)
        if not 5<=t<110:return a
        h=history[:,-1]
        error=h-self.board_target[t]
        k=self.feedback_table
        # Reflection across the body changes the command signs of leg joints only.
        def bilateral(v):
            hip,knee,wheel=v.T
            return torch.stack((hip,knee,wheel,-hip,-knee,wheel),1)
        if t<83:
            ramp=min(1.,(t-4)/4.,(83-t)/6.)
            q=error[:,[9,10,15,11,12,18]].clamp(-.12,.12)
            pitch=((error[:,3]+.08*error[:,1])/.06).clamp(-1,1)
            delta=-q*k[:,:3].repeat(1,2)+bilateral(k[:,3:6])*pitch[:,None]
            a=(a+ramp*delta.clamp(-.09,.09)).clamp(-1,1)
        if t>=80:
            ramp=min(1.,(t-79)/5.,(110-t)/6.)
            # Deviations from measured successful rollouts; 30 ms pitch-rate lead.
            pitch=((error[:,3]+.12*error[:,1])/.035).clamp(-1,1)
            v=k[:,6:9]*pitch[:,None]+k[:,9:12]*max(0.,min(1.,(t-84)/3.,(98-t)/3.))
            a=(a+ramp*bilateral(v).clamp(-.14,.14)).clamp(-1,1)
        return a

def build(observer,head,env,ck,table=None):
    if table is None:table=env.history.new_tensor(ck['policy']).expand(env.n,-1)
    args=(observer,head,ck['record'],env,table,ck['regressors'])
    if ck['format']=='robust12_board_v1':return Rising(*args)
    if ck['format']!='rise_tracking_v2' or ck['tracking_code']!=sha(Path(__file__)):
        raise ValueError('Checkpoint requires another policy implementation')
    return Tracking(*args,ck['tracking'])
