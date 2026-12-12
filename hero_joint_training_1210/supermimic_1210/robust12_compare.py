"""Report all failures and paired policy effects. Never promote a checkpoint on snapshot scores."""
from pathlib import Path
from collections import Counter
import json
import numpy as np
from robust12_trials import summary
from robust12 import read,save_json

def passed(r,ms=5000):
    return int(not r['guard'] and r['ms']>=ms)
def compare(a,b):
    assert len(a)==len(b) and all((x['seat'],x['pair'],x['case'])==(y['seat'],y['pair'],y['case']) for x,y in zip(a,b))
    diff=np.array([passed(y)-passed(x) for x,y in zip(a,b)],float)
    guard=np.array([bool(y['guard'])*1-bool(x['guard'])*1 for x,y in zip(a,b)])
    seat=np.array([x['seat'] for x in a])
    sd=diff.std(ddof=1)/np.sqrt(len(diff))
    return dict(n=len(a),added=int((diff>0).sum()),lost=int((diff<0).sum()),gain=float(diff.mean()),
                ci95=[float(diff.mean()-1.96*sd),float(diff.mean()+1.96*sd)],
                guard_delta=int(guard.sum()),seat_gain=[float(diff[seat==i].mean()) for i in range(3)],
                long_delta=sum(passed(y,10000)-passed(x,10000) for x,y in zip(a,b)),
                standing_lost=sum(passed(y,1000)-passed(y) for y in b)-sum(passed(x,1000)-passed(x) for x in a))

def select(out,batches):
    assert len(batches)==2
    manifests=[read(p/'manifest.json') for p in batches]
    assert manifests[0]['seed']!=manifests[1]['seed']
    assert all(v['steps']==1500 for v in manifests)
    assert manifests[0]['labels']==manifests[1]['labels']
    rows=[read(p/'rows.json') for p in batches]
    groups=[]
    for d,manifest in zip(batches,manifests):
        n=manifest['n']
        m=len(manifest['labels'])
        with np.load(d/'setup.npz') as f:
            for key in ('initial','params','gyro_bias','mu','gain','velocity'):
                value=f[key].reshape(n,m,-1)
                assert (value==value[:,:1]).all(),key
            params=f['params'].reshape(n,m,-1)[:,0]
            groups.append((params[:,6]==1))
    assert all(0<x.sum()<len(x) for x in groups)
    reports={}
    for name in manifests[0]['labels']:
        def extract(label):
            return [[r for r in s if r['arm']==label] for s in rows]
        baseline=extract('base');trial=extract(name)
        tests=[compare(a,b) for a,b in zip(baseline,trial)]
        overall=compare(sum(baseline,[]),sum(trial,[]))
        conditional={}
        for label,keep in [('nominal',False),('mixed',True)]:
            def part(samples):
                return [r for batch,mask in zip(samples,groups) for r,flag in zip(batch,mask) if flag==keep]
            x,y=part(baseline),part(trial)
            conditional[label]=dict(paired=compare(x,y),baseline=summary(x),candidate=summary(y))
        # Require positive gains on both fresh batches and no aggregate protection regression.
        eligible=(min(r['gain'] for r in tests)>0 and overall['gain']>=.03 and overall['ci95'][0]>0
                   and min(overall['seat_gain'])>=-.05 and overall['guard_delta']<=0
                   and overall['long_delta']>=-.02*overall['n'] and overall['standing_lost']<=.02*overall['n']
                   and conditional['mixed']['paired']['gain']>0 and conditional['nominal']['paired']['gain']>=-.05
                   and not any(r['pressure'] for b in trial for r in b))
        reports[name]=dict(eligible=eligible,paired=tests,combined=overall,conditions=conditional,
                           by_batch=[summary(t) for t in trial])
    promote=max((k for k,v in reports.items() if v['eligible']),key=lambda k:reports[k]['combined']['gain'],default='base')
    save_json(out/'selection.json',dict(promote=promote,results=reports,batches=[p.name for p in batches]))
    return promote

def stratify(folder):
    rows=read(folder/'rows.json')
    assert len(rows)==540
    p=np.load(folder/'setup.npz')['params']
    assert len(p)==len(rows) and np.all(p[:,7]==0)
    group=np.floor((p[:,:2]-.85)/.1).astype(int)
    assert np.all((group>=0)&(group<3))
    def by(mask):
        return summary([r for r,ok in zip(rows,mask) if ok])
    seat=np.array([r['seat'] for r in rows])
    cells={f's{i}_floor{j}_tyre{k}':by((seat==i)&(group[:,0]==j)&(group[:,1]==k))
           for i in range(3) for j in range(3) for k in range(3)}
    assert all(v['n']==20 for v in cells.values())
    report=dict(full=summary(rows),seats=[by(seat==i) for i in range(3)],floor=[by(group[:,0]==i) for i in range(3)],
                tyre=[by(group[:,1]==i) for i in range(3)],delay={str(d):by(p[:,4]==d) for d in [0,2]},
                worst=min(cells,key=lambda k:cells[k]['s5']),cells=cells)
    save_json(folder/'strata.json',report)
    return report

def sensitivity(out,folders):
    combined=[]
    for folder in folders:
        rows=read(folder/'rows.json')
        manifest=read(folder/'manifest.json')
        assert len(rows)==len(manifest['labels'])*108
        for name in manifest['labels']:
            group=[r for r in rows if r['arm']==name]
            assert sorted(Counter(r['seat'] for r in group).values())==[36]*3
            if name=='base': base=group
            delta=compare(base,group)
            failures=[]
            for r in group:
                if passed(r):continue
                onset=min(x for x in (r['guard_ms'],r['loss_ms'],15000) if x is not None)
                failures.append('before_850' if onset<850 else '850_1250' if onset<1250 else
                                '1250_1500' if onset<1500 else '1500_2000' if onset<2000 else 'later')
            combined.append(dict(name=name,folder=folder.name,score=summary(group),paired=delta,
                                 first_failure=dict(Counter(failures))))
    save_json(out/'sensitivity.json',combined)
    return combined
