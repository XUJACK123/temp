"""Transfer the pre-selected 50-80 ms prefix to fresh natural seated starts."""
import json
from pathlib import Path
import numpy as np
import torch
from recovery12 import run, save_json
from recovery12_eval import RecordedPulse, sha, stats
from recovery12_diagnose import analyze


class PrefixComparison(RecordedPulse):
    def prepare(self,actor,env,gid,control):
        super().prepare(actor,env,gid,control)
        self.gid=gid
        assert getattr(actor,'route_override',None) is None
        actor.route_override=lambda pose,route: torch.ones_like(route)

    def act(self,actor,env,h,a,t,live):
        if t==0:
            self.control.allowed.fill_(True)
        if 5<=t<=8:
            params=self.prefix[self.gid]
            scale=min((t-4)*.5,(9-t)*.5,1.)
            a=a.clone()
            a[:,1]+=params[:,0]*scale
            a[:,4]-=params[:,1]*scale
            a.clamp_(-1,1)
        return super().act(actor,env,h,a,t,live)


def measure(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,base):
    ckpath=out.parent/'learn1'/'minute_10.pt'
    ck=torch.load(ckpath,weights_only=True,map_location='cpu')
    assert ck['base']==base and ck['physics']==config['physics']
    # Freeze the four-sample profile and all late controller parameters.
    table=dict(base=(0,0),repeat=(0,0),right=(.032,0),right_repeat=(.032,0),pair=(.032,.032),small=(.016,0))
    labels=list(table)
    seed,period={'confirmEarly1':(585613,1.),'confirmEarly2':(585811,1.),'confirmEarlyHalf':(585913,.5)}[out.name]
    pulse=PrefixComparison(out,np.tile(ck['policy'],(len(table),1)),ck['reference'])
    pulse.prefix=next(model.parameters()).new_tensor(list(table.values()))
    save_json(out/'policy.json',dict(source=sha(ckpath),minute=10,seed=seed,arms=table,period_ms=period,
                                     primary='right',implementation=sha(Path(__file__))))
    run(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,base,dict.fromkeys(labels,(999,0,0,0)),
        324,seed,cut=-1,horizon=1500,screen=False,custom=pulse,period_ms=period)
    rows=json.loads((out/'rows.json').read_text())
    report={'seat_'+str(i):stats([r for r in rows if r['seat']==i],labels) for i in range(3)}
    report['balanced_mix']=stats(rows,labels)
    save_json(out/'evaluation.json',report)
    analyze(out)
