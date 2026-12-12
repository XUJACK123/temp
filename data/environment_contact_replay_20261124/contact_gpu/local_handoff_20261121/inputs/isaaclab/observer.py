"""Batched observer copied from the archived wheel-leg runtime."""
import math
import torch

def rotation(quat):
    w,x,y,z=quat.unbind(-1)
    return torch.stack((1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),
                        2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),
                        2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)),-1).reshape(-1,3,3)

def angles(quat):
    w,x,y,z=quat.unbind(-1)
    return torch.stack((torch.atan2(2*(w*x+y*z),1-2*(x*x+y*y)),
                        torch.asin((2*(w*y-z*x)).clamp(-1,1)),
                        torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))),-1)

def wrap(value):
    return torch.atan2(torch.sin(value),torch.cos(value))

class QualifiedObserver:
    """Float32 batched port of state_estimator.c under fresh ideal feedback."""
    def __init__(self,num_envs,device,radius):
        self.radius=radius
        self.xy=torch.zeros((num_envs,2),device=device)
        self.velocity=torch.zeros((num_envs,3),device=device)
        self.predicted=torch.zeros_like(self.velocity)
        self.qd=torch.zeros((num_envs,6),device=device)
        self.last_q=torch.zeros_like(self.qd)
        self.confidence=torch.ones(num_envs,device=device)
        self.residual=torch.zeros(num_envs,device=device)
        self.degraded=torch.zeros(num_envs,device=device)
        self.realign=torch.zeros(num_envs,dtype=torch.bool,device=device)
        self.valid=torch.ones(num_envs,dtype=torch.bool,device=device)

    def update(self,q,qd,quat,omega,acceleration_world):
        dt=.005
        delta=q-self.last_q
        delta=torch.stack((wrap(delta[:,0]),delta[:,1],delta[:,2],wrap(delta[:,3]),delta[:,4],delta[:,5]),-1)
        self.qd.copy_(delta/dt);self.last_q.copy_(q)
        r=rotation(quat);axle=r[:,:,1]
        norm=torch.sqrt((1-axle[:,2].square()).clamp(min=1e-12))
        contact=self.radius*torch.stack((axle[:,2]*axle[:,0],axle[:,2]*axle[:,1],-(1-axle[:,2].square())),-1)/norm[:,None]
        wheels=[]
        for h,k,sign,lateral in ((0,1,1,-.260797767),(3,4,-1,.268202233)):
            a=sign*q[:,h];b=sign*(q[:,h]+q[:,k])+math.pi/2
            ad=sign*qd[:,h];bd=sign*(qd[:,h]+qd[:,k])
            zero=torch.zeros_like(a)
            point=torch.stack((.21*torch.cos(a)+.25*torch.cos(b),zero+lateral,-.21*torch.sin(a)-.25*torch.sin(b)),-1)
            pd=torch.stack((-.21*torch.sin(a)*ad-.25*torch.sin(b)*bd,zero,-.21*torch.cos(a)*ad-.25*torch.cos(b)*bd),-1)
            relative=torch.cross(omega,point,dim=-1)+pd
            relative_world=torch.bmm(r,relative[:,:,None]).squeeze(-1)
            spin=omega+torch.stack((zero,bd+qd[:,h+2],zero),-1)
            spin_world=torch.bmm(r,spin[:,:,None]).squeeze(-1)
            wheels.append(-torch.cross(spin_world,contact,dim=-1)-relative_world)
        first,second=wheels
        average=(first+second)/2
        predicted=self.predicted+acceleration_world.clamp(-10,10)*dt
        self.residual.copy_(torch.linalg.vector_norm(first-second,dim=-1))
        weight0=1/(1+(first-predicted).square().sum(-1)/.3**2)
        weight1=1/(1+(second-predicted).square().sum(-1)/.3**2)
        total=weight0+weight1
        confidence=torch.where(self.residual<=.3,total.clamp(max=1),.5*torch.maximum(weight0,weight1))
        trusted=(confidence>=.25)&(total>.001)
        self.realign.copy_(self.realign | (trusted & (self.degraded>0)))
        self.degraded.copy_(torch.where(trusted,0,self.degraded+5))
        velocity=torch.where(trusted[:,None],(weight0[:,None]*first+weight1[:,None]*second)/total[:,None].clamp(min=1e-12),
                             torch.where((self.degraded<=100)[:,None],predicted,0))
        self.xy.add_(torch.where(trusted[:,None],velocity[:,:2]*dt,0))
        self.predicted.copy_(velocity);self.velocity.copy_(torch.bmm(r.transpose(1,2),velocity[:,:,None]).squeeze(-1))
        self.confidence.copy_(confidence)
        self.valid.copy_((norm>.5)&torch.isfinite(average).all(-1)&(average.abs().amax(-1)<=5))
