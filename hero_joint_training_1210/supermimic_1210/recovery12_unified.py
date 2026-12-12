"""Compare a single observable-feedback policy against the original router from complete starts."""
from pathlib import Path
import numpy as np
import torch
from recovery12 import run,save_json
from recovery12_eval import RecordedPulse, ZERO, sha, stats
from recovery12_diagnose import analyze


class SharedRise(RecordedPulse):
    """Policy selection by evaluation arm only. No simulator seat or privileged data enter actions."""
    def prepare(self,actor,env,gid,control):
        super().prepare(actor,env,gid,control)
        self.single=(gid>=3)
        self.gid=gid
        assert getattr(actor,'route_override',None) is None
        # On single-policy lanes always use second.actor, regardless of the initial pose.
        actor.route_override=lambda pose,old: torch.where(self.single,1,old)
    def act(self,actor,env,h,cmd,t,live):
        if t==0:
            # The m110 branch has zero amplitude until tick 86.
            self.control.allowed |= self.single
        if t==39:
            # At tick 39 the latched correction is still zero. It acts from 40 on.
            actor.second.fold_correction.apply_on_episode[self.gid==5]=0.
        return super().act(actor,env,h,cmd,t,live)


def measure(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,base):
    src=out.parent/'learn1'/'minute_10.pt'
    ck=torch.load(src,weights_only=True,map_location='cpu')
    assert ck['base']==base and ck['physics']==config['physics']
    labels=['base','repeat','ten_native','single','single_repeat','single_no_fold']
    policy=np.array(ck['policy'])
    table=[ZERO,ZERO,policy,policy,policy,policy]
    seed,period={'confirmCommon1':(585187,1.),'confirmCommon2':(585371,1.),'confirmCommonHalf':(585517,.5)}[out.name]
    pulse=SharedRise(out,np.stack(table),ck['reference'])
    save_json(out/'policy.json',dict(source=sha(src),minute=10,seed=seed,arms=labels,period_ms=period,
                                     implementation=sha(Path(__file__))))
    run(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,base,dict.fromkeys(labels,(999,0,0,0)),
        324,seed,cut=-1,horizon=1500,screen=False,custom=pulse,period_ms=period)
    import json
    rows=json.loads((out/'rows.json').read_text())
    report={'seat_'+str(i):stats([r for r in rows if r['seat']==i],labels,matching_route=False) for i in range(3)}
    report['balanced_mix']=stats(rows,labels,matching_route=False)
    save_json(out/'evaluation.json',report)
    analyze(out)
