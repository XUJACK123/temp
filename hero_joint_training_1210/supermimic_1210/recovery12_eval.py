"""Full seated, 15 s physics evaluation. All policies see board frames only."""
from pathlib import Path
import json
import numpy as np
import torch
from recovery12 import run, save_json
from recovery12_fit import Pulse, ZERO, FIXED, sha


class RecordedPulse(Pulse):
    def __init__(self, out, candidates, template):
        super().__init__(candidates, template)
        self.out=out
        self.samples=[]

    def act(self,actor,env,h,a,t,live):
        cmd=super().act(actor,env,h,a,t,live)
        if 90<=t<=116:
            self.samples.append(torch.cat((a,cmd,live[:,None]),1))
        return cmd

    def finish(self):
        sample=torch.stack(self.samples,1).cpu().numpy()
        np.savez(self.out/'actuation.npz',pre=sample[:,:,:6],post=sample[:,:,6:12],
                 live=sample[:,:,12]>0,allowed=self.control.allowed.cpu().numpy())


def stats(rows,labels,*,matching_route=True):
    out={}
    base=[r for r in rows if r['arm']==labels[0]]
    for k in labels:
        arm=[r for r in rows if r['arm']==k]
        assert all((a['pose'],a['seat'])==(b['pose'],b['seat']) and
                   (not matching_route or a['route']==b['route']) for a,b in zip(arm,base,strict=True))
        standing=np.array([r['ms']>=10000 for r in arm])
        old=np.array([r['ms']>=10000 for r in base])
        entered=[r['first'] for r in arm if r['ms']>=10000]
        gains=int((standing&~old).sum())
        drops=int((old&~standing).sum())
        d=standing.astype(float)-old
        rng=np.random.default_rng(9951)
        quant=np.quantile(d[rng.integers(len(d),size=(4000,len(d)))].mean(1),[.025,.975])
        out[k]=dict(n=len(arm),s1=sum(r['ms']>=1000 for r in arm),s3=sum(r['ms']>=3000 for r in arm),
            s10=int(standing.sum()),added10=gains,lost10=drops,paired_difference_CI=quant.tolist(),
            guard=sum(bool(r['guard']) for r in arm),pressure=sum(r['pressure']>=0 for r in arm),
            guard_after_hold=sum(bool(r['guard']) and r['ms']>=10000 for r in arm),
            first_entry_of_long_standers_median_ms=float(np.median(entered)) if entered else None,
            max_interval_excursion_m=max((r['excursion'] for r in arm if r['ms']>=10000),default=None),
            stages={v:sum(r['stage']==v for r in arm) for v in set(r['stage'] for r in arm)})
    return out


def post(out,labels,extra):
    rows=json.loads((out/'rows.json').read_text())
    report={'seat_'+str(k):stats([r for r in rows if r['seat']==k],labels) for k in range(3)}
    report['balanced_mix']=stats([r for r in rows if r['pose']>=extra],labels)
    report['extra_target']=stats([r for r in rows if r['pose']<extra],labels)
    save_json(out/'evaluation.json',report)
    return report


def evaluate(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,parent):
    # These are development sets. Reserve unseen seeds for candidate confirmation.
    setup={'verify1':('learn1',584411,1.),'verify2':('learn1',584473,.5)}
    name,seed,period=setup[out.name]
    source=out.parent/name
    done=json.loads((source/'done.json').read_text())
    assert done['status']=='complete'
    params=[ZERO,ZERO,FIXED]
    labels=['base','repeat','fixed94']
    records={}
    template=None
    for minute in (5,10,15):
        k=f'minute_{minute:02d}'
        path=source/(k+'.pt')
        rec=torch.load(path,map_location='cpu',weights_only=True)
        assert rec['base']==parent and rec['physics']==config['physics']
        assert rec['algorithm']==sha(Path(__file__).with_name('recovery12_fit.py'))
        assert rec['substep']==sha(Path(__file__).with_name('recovery12_substep.py'))
        if template is not None: assert template==rec['reference']
        template=rec['reference']
        labels.append(k); params.append(np.array(rec['policy']))
        records[k]=dict(hash=sha(path),updates=rec['updates'],policy=rec['policy'])
    save_json(out/'policies.json',dict(period_ms=period,source=name,records=records,seed=seed,
                                      checkpoints=labels,reference=template))
    pulse=RecordedPulse(out,np.stack(params),template)
    extra=216
    # No restored states at any time. Additional target starts reported separately.
    run(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,parent,
        dict.fromkeys(labels,(999,0,0,0)),extra+3*36,seed,cut=-1,horizon=1500,screen=False,
        custom=pulse,extra_target_poses=extra,period_ms=period)
    post(out,labels,extra)
    from recovery12_diagnose import analyze
    analyze(out)
