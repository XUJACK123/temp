"""Causal paired action sweeps before policy fitting. All local features are board observations."""
import numpy as np
import torch
from recovery12 import run,save_json
from recovery12_fit import sha
from recovery12_pitch import Recovery
from robust12_eval import archive,read
from recovery12_pre import options

def sweep_options(stage,primary):
    if stage=='A':
        return {k:[*primary,*v] for k,v in options().items()}
    table=dict(base=primary.copy(),repeat=primary.copy())
    # One change per candidate; the existing recovery remains active on flagged starts.
    for name,i,grid in [('lead',2,[.015,.035,.08,.12]),('hip',4,[-.135,-.045]),
                        ('knee',5,[.10,.20]),('wheel',6,[-.10,-.05,.05,.10]),
                        ('end',1,[11,20,24,28]),('begin',0,[94,96,100,102])]:
        for val in grid:
            p=primary.copy();p[i]=val
            if i==0: p[1]+=primary[0]-val
            table[name+str(val)]=p
    return {k:[*v,0.,0.,0.] for k,v in table.items()}

class Check(Recovery):
    def prepare(self,actor,env,gid,control):
        super().prepare(actor,env,gid,control)
        self.unchanged=self.recovery[gid==0][0].clone()
        hip,knee,wheel=env.history.new_tensor(self.correction)[gid].T
        self.burst=torch.stack([hip,knee,wheel,-hip,-knee,wheel],1)
    def act(self,actor,env,h,a,t,live):
        if t==85:
            self.err=h[:,-29]+.12*h[:,-31]
            self.risk=((self.err-.116)/.006).clamp(0,1)
            self.recovery=torch.where((self.risk>0)[:,None],self.unchanged,self.recovery)
        a=super().act(actor,env,h,a,t,live)
        if 85<t<97:
            level=min((t-85)/3,(97-t)/3,1.)
            a=(a+level*self.risk[:,None]*self.burst).clamp(-1,1)
        return a

def short(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,base):
    stage=out.name[-2]
    rec=archive(out,config)
    opts=sweep_options(stage,rec['pitch_control'])
    ck=dict(policy=rec['feedback'],reference=rec['rate_reference'])
    trial=Check(ck,np.array(rec['command_reference']),np.tile(rec['blend'],(len(opts),1)),'right')
    table=np.array(list(opts.values()))
    trial.grid=table[:,:8]
    trial.correction=table[:,8:]
    trial.rates_np=np.array(rec['pitch_reference'])
    seed=683070+int(out.name[-1])
    n=(2048//len(opts)//3)*3
    save_json(out/'candidates.json',opts)
    run(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,base,
        dict.fromkeys(opts,(999,0,0,0)),n,seed,cut=85,horizon=400,screen=False,custom=trial,period_ms=1.)
    rows=read(out/'rows.json')
    risk=trial.risk.cpu().numpy()
    f=np.load(out/'motion.npz')
    ids=np.argsort(f['order'],1)+len(opts)*np.arange(n)[:,None]
    assert (risk[ids]==risk[ids[:,:1]]).all()
    mask=(risk[ids[:,0]]>0)==(stage=='A')
    ok=np.array([r['ms']>=1000 and not r['guard'] for r in rows])[ids]
    flags=np.array([r['guard']!=0 for r in rows])[ids]
    b=np.array([r['belly'] for r in rows])[ids]
    result={}
    for j,k in enumerate(opts):
        result[k]=dict(n=int(mask.sum()),s1=int((ok[:,j]&mask).sum()),total=int(ok[:,j].sum()),
                    rescued=int((ok[:,j]&~ok[:,0]&mask).sum()),lost=int((~ok[:,j]&ok[:,0]&mask).sum()),
                    guard=int((flags[:,j]&mask).sum()),belly=int((b[:,j]&mask).sum()))
    save_json(out/'paired.json',result)
    np.savez(out/'risk.npz',risk=risk,ids=ids,mask=mask)

def experiment(*args):
    if 'Short' in args[0].name: return short(*args)
    if 'IdSample' in args[0].name:
        from robust12_id import collect
        return collect(*args)
    if 'IdScreen' in args[0].name:
        from robust12_id import screen
        return screen(*args)
    from robust12_train import start
    return start(*args)
