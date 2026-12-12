"""Identify response from the first few board frames. No lane physics is supplied at inference."""
from pathlib import Path
import numpy as np
import torch
from robust12 import Controller,read,save_json,load,sha
from recovery12_fit import persist
from robust12_eval import archive,substep
from robust12_trials import prepare,mixed,trial,DEFAULT
from robust12_reward import evaluate
from robust12_compare import sensitivity,stratify

def frame(h):
    # Gyro, gravity projection, joint angles and encoder velocities only.
    return torch.cat((h[...,:6],h[...,9:19]),-1)

def fit(X,Y):
    # Regularised two-stage fit. First classify one motor tick of delay, then infer
    # the common gain and contact nuisance scales separately for each class.
    x=X.double()
    y=Y.double()
    def linear(z,t):
        mu=z.mean(0)
        sig=z.std(0).clamp(min=1e-5)
        z=((z-mu)/sig).clamp(-5,5)
        z=torch.cat((z,torch.ones_like(z[:,:1])),1)
        wt=torch.linalg.solve(z.T@z+torch.eye(z.shape[1],device=z.device)*.8,z.T@t)
        return [u.cpu().float() for u in (mu,sig,wt)]
    branches=[]
    for ix in (y[:,0]==0,y[:,0]>0):
        branches.append(linear(x[ix],y[ix,1:]))
    return [linear(x,y[:,:1]),*branches]

def infer(record,x):
    def call(w):
        mu,sig,A=w
        return ((x-mu)/sig).clamp(-5,5)@A[:-1]+A[-1]
    prob=call(record[0])
    return torch.cat([prob.clamp(0,1),torch.where(prob>.5,call(record[2]),call(record[1])).clamp(-1,1)],1)

@torch.inference_mode()
def collect(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,base):
    root=out.parent
    report=read(root/'confirmRobustReward1/reward.json')
    for k in ('Single02','Single12','Mix1'):
        groups=report['confirmRobust'+k]
        assert groups['5s'][1]>groups['fail'][1]
    sensitivity(out,[root/'confirmRobustSingle02',root/'confirmRobustSingle12'])
    stratify(root/'confirmRobustMix1')
    frozen=archive(out,config)
    for j in range(2):
        seed=691351+j
        rng=np.random.default_rng(seed)
        n=2025
        params=mixed(n,rng)
        if j==0:
            # Fit on independent generated episodes. Include nominal actuator cases.
            params[::5,:]=DEFAULT
            params[1::5,3]=1.
        torch.manual_seed(seed)
        env=env_type(factory,n,seed,ref)
        try:
            teacher.configure(env,config)
            setup,offset,_=prepare(out,env,arm,seed,n,1,params,fit=(j==0))
            policy=Controller(actor.second,model,frozen)
            samples=[]
            with substep(env,1.):
                for t in range(13):
                    samples.append(frame(env.history[:,-1]).clone())
                    a=policy.step(env.history)
                    env.step(a,1501)
                    env.history[:,-1,:3]+=offset
            x=torch.stack(samples,1).cpu()
            y=torch.tensor((params[:,[4,3,1,2]]-[0,1,1,1])/[2,.05,.15,.1],dtype=torch.float32)
            np.savez(out/f'frames_{j}.npz',x=x.numpy(),y=y.numpy(),**setup)
            if j==0: X,Y=x,y
        finally: env.e.close()
    results={}
    candidates={}
    for tt in (1,2,3,4,5,6,8,10,12):
        reg=fit(X[:,:tt+1].flatten(1),Y)
        candidates[str(tt)]=reg
        pred=infer(reg,x[:,:tt+1].flatten(1))
        error=(pred-y).abs()
        results[str(tt)]=dict(delay_acc=float(((pred[:,0]>.5)==(y[:,0]>.5)).float().mean()),
                            gain_mae_pct=float(error[:,1].mean()*5),gain_p90_pct=float(error[:,1].quantile(.90)*5),
                            tyre_mae_pct=float(error[:,2].mean()*15),joint_mae_pct=float(error[:,3].mean()*10))
    save_json(out/'diagnostic.json',results)
    persist(out/'identification.pt',dict(regressors=candidates,source=sha(Path(__file__)),train=691351,check=691352))
    print(results,flush=True)

def groups():
    # multipliers for request scaling, lead compensation and the last identification tick
    return dict(base=[0,0,4],repeat=[0,0,4],gain2=[1.,0,2],gain4=[1.,0,4],
             gain6=[1.,0,6],gain10=[1.,0,10],gain12=[1.,0,12],half=[.55,0,6],
             stronger=[1.4,0,6],lead20=[0.,.2,4],lead50=[0.,.5,4],lead85=[0.,.85,4],
             both25=[1.,.25,4],both50=[1.,.5,4],both75=[1.,.75,4],both100=[1.,1.,4])

class Adaptive(Controller):
    def __init__(self,observer,head,rec,env,params,regressors):
        super().__init__(observer,head,rec)
        self.ident={int(k):[[a.to(self.ref) for a in group] for group in v] for k,v in regressors.items()}
        self.scale,self.lead,self.at=params.T[:3]
        self.keys=sorted({int(a) for a in self.at.tolist()})
        self.pred=self.ref.new_zeros((len(self.at),4))
        self.frames=[]
        self.previous_request=None
        self.factor=self.ref.new_ones((len(self.at),1))
        self.lag=torch.zeros_like(self.factor)
        # This adapter operates on the same pre-limit motor request as the legacy controller.
        # No contact truth, randomization fields or actual driver response are accessed.
        inner=env.inner
        original=inner.request
        def command(q,qd,direct):
            u=original(q,qd,direct)
            old=u if self.previous_request is None else self.previous_request
            self.previous_request=u
            return (u+self.lag*(u-old))*self.factor
        inner.request=command
    def adapt(self,history):
        if self.t<=max(self.keys):
            self.frames.append(frame(history[:,-1]).clone())
        if self.t in self.keys:
            prediction=infer(self.ident[self.t],torch.cat(self.frames,1))
            self.pred=torch.where((self.at==self.t)[:,None],prediction,self.pred)
            self.factor=(1.+.05*self.pred[:,1:2]*self.scale[:,None]).reciprocal()
            self.lag=self.lead[:,None]*(self.pred[:,:1]>.5)
    def step(self,history):
        self.adapt(history)
        return super().step(history)

def screen(*args):
    out=args[0]
    table=groups()
    reg=load(out.parent/'confirmRobustIdSample1/identification.pt')['regressors']
    seed=693525+int(out.name[-1])
    n=108
    # Matched natural resets under a held-out combination of physical parameters.
    par=mixed(n,np.random.default_rng(seed))
    def factory(observer,head,record,env):
        choices=env.history.new_tensor(list(table.values()))[env.ids%len(table)]
        return Adaptive(observer,head,record,env,choices,reg)
    save_json(out/'candidates.json',table)
    trial(*args,seed=seed,n=n,labels=list(table),params=np.repeat(par,len(table),0),
          controller=factory,horizon=415)
