"""Diagnostic decomposition of routed control. All forced branches are excluded from acceptance."""
import numpy as np
import torch
from recovery12 import run, save_json
from recovery12_eval import RecordedPulse, ZERO, sha

class Compare(RecordedPulse):
    def prepare(self,actor,env,gid,control):
        super().prepare(actor,env,gid,control)
        self.gid=gid
        assert getattr(actor,'route_override',None) is None
        def override(_,route):
            return torch.where(gid==7,0,torch.where((gid>=3)&(gid<=6),1,route))
        actor.route_override=override
    def act(self,actor,env,h,cmd,t,live):
        if t==0:
            self.control.allowed |= (self.gid>=2)&(self.gid<=5)
            self.control.allowed &= self.gid!=6
        if t==39:
            fold=actor.second.fold_correction.apply_on_episode
            fold[self.gid==4]=0.
            fold[self.gid==5]=1.
        return super().act(actor,env,h,cmd,t,live)


def measure(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,base,*,minute,seed):
    weights=out.parent/'learn1'/f'minute_{minute:02d}.pt'
    ck=torch.load(weights,weights_only=True,map_location='cpu')
    assert ck['base']==base and ck['physics']==config['physics']
    labels=['base','repeat','allow_all','route1','route1_fold_off','route1_fold_on','route1_no_ascent','route0']
    table=[ZERO,ZERO,*([np.array(ck['policy'])]*4),ZERO,ZERO]
    action=Compare(out,np.stack(table),ck['reference'])
    save_json(out/'policy.json',dict(hash=sha(weights),minute=minute,diagnostics_only=True))
    run(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,base,dict.fromkeys(labels,(999,0,0,0)),
        252,seed,cut=-1,horizon=420,screen=False,custom=action,period_ms=1.)
    from recovery12_diagnose import analyze
    analyze(out)
