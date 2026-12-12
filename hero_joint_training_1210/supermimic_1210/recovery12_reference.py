"""Frozen median-command blend. Evaluate every arm from the complete seated start."""
import json
from pathlib import Path
import numpy as np
import torch
from recovery12 import run,save_json
from recovery12_eval import RecordedPulse,sha,stats
from recovery12_diagnose import analyze
from recovery12_track import template


class Reference(RecordedPulse):
    def prepare(self,actor,env,gid,control):
        super().prepare(actor,env,gid,control)
        self.gid=gid
        self.ref=env.history.new_tensor(template(self.out.parent/'confirmCommon1')[:,32:])
        actor.route_override=lambda pose,route: torch.ones_like(route)
    def act(self,actor,env,h,a,t,live):
        if t==0:
            self.apply_early=(self.gid==4)|((self.gid==5)&self.control.allowed)
            self.control.allowed.fill_(True)
        if 5<=t<=8:
            a=a.clone()
            a[:,1]=(a[:,1]+.032*min((t-4)*.5,(9-t)*.5,1.)*self.apply_early).clamp(-1,1)
        a=super().act(actor,env,h,a,t,live)
        if 82<=t<=105:
            w=min(1.,(t-81)/3,(106-t)/4)
            corr=(.90*(self.ref[t-65]-a)).clamp(-.11,.11)
            a=(a+w*corr*(self.gid>=2)[:,None]).clamp(-1,1)
        return a
    def finish(self):
        super().finish()
        np.savez(self.out/'conditional.npz',early=self.apply_early.cpu().numpy(),ref=self.ref.cpu().numpy())


def measure(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,base):
    src=out.parent/'learn1'/'minute_10.pt'
    ck=torch.load(src,weights_only=True,map_location='cpu')
    assert ck['base']==base and ck['physics']==config['physics']
    labels=['base','repeat','reference','reference_repeat','right','gated_right']
    seed,period={'confirmRef1':(586437,1.),'confirmRef2':(586703,1.),'confirmRefHalf':(586919,.5)}[out.name]
    trial=Reference(out,np.tile(ck['policy'],(len(labels),1)),ck['reference'])
    save_json(out/'policy.json',dict(weights=sha(src),reference='confirmCommon1',arms=labels,seed=seed,
                                     implementation=sha(Path(__file__)),period_ms=period,primary='reference'))
    run(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,base,dict.fromkeys(labels,(999,0,0,0)),
        324,seed,cut=-1,horizon=1500,screen=False,custom=trial,period_ms=period)
    rows=json.loads((out/'rows.json').read_text())
    report={'seat_'+str(i):stats([r for r in rows if r['seat']==i],labels) for i in range(3)}
    report['balanced_mix']=stats(rows,labels)
    save_json(out/'evaluation.json',report)
    analyze(out)
