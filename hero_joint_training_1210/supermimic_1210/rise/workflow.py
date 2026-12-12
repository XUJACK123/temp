"""Shared entry points for recorded simulator checks, training and paired evaluation."""
from pathlib import Path
import argparse
import re
import subprocess
import sys
import numpy as np
from .assessment import audit,digest
from .resume import commit,read
from .spec import dev_batch,SPEC
from .job import B,R,run

def stage_path(name,kind='Train'):
    if not re.fullmatch(r'(Focus|Light|Gain|Delay|Tyre|Joint|Full)[1-9][0-9]*',name):
        raise ValueError('Unknown stage')
    return R/f'confirmRobust{kind}{name}'

def verify_plant():
    d=R/'confirmRobustReal1'
    first=read(d/'frozen_simulation.json')
    cfg=read(d/'frozen_simulation_chunked.json')
    for key in first.keys()-{'source'}:
        if first[key]!=cfg[key]: raise ValueError('Simulation contract changed '+key)
    for name,h in cfg['source'].items():
        local=B/Path(name).name if Path(name).parent.name=='supermimic_1210' else Path(name)
        if digest(local)!=h:raise ValueError('Frozen component changed '+name)
    for k,h in cfg['evidence'].items():
        paths=[d/k,R/'confirmRobustProbe1'/k,B/'repeatability_1211/balance_tail_audit_1212/segment_check'/k]
        if not any(path.exists() and digest(path)==h for path in paths):
            raise ValueError('Missing calibration evidence '+k)
    if digest(R/'confirmRobustPack1/rise206.pt')!=cfg['controller']:raise ValueError('Base policy changed')
    if read(d/'motor_timing_1ms.json')['needs_gpu_confirmation']:raise ValueError('Pending plant review')
    return digest(d/'frozen_simulation_chunked.json')

def audit_stage(name):
    root=stage_path(name)
    version=verify_plant()
    meta=read(root/'manifest.json')
    done=read(root/'done.json')
    if meta['simulation']!=version or done['seconds']<meta['minutes']*60:raise ValueError('Incomplete run or wrong physics')
    if done['updates']!=len(read(root/'training.json')):raise ValueError('Update count mismatch')
    hashes={f'minute_{m:02d}':digest(root/f'minute_{m:02d}.pt') for m in range(5,meta['minutes']+1,5)}
    checks=[]
    allrows=[]
    for j in (1,2):
        path=stage_path(name,'Eval').with_name(f'confirmRobustEval{name}_{j}')
        if read(path/'checkpoints.json')['hashes']!=hashes:raise ValueError('Checkpoint mismatch')
        result=audit(path)
        with np.load(path/'setup.npz') as values:
            expected=dev_batch(read(path/'manifest.json')['n'],result['seed'])
            m=len(hashes)+1
            if not np.array_equal(np.repeat(expected,m,axis=0),values['params']):
                raise ValueError('Unexpected comparison distribution')
        commit(path/'independent_audit.json',result)
        checks.append(result)
        allrows.append(read(path/'rows.json'))
    if checks[0]['seed']==checks[1]['seed']:raise ValueError('Repeated seed')
    selected=read(root/'selection.json')
    eligible={}
    for k in ['base',*hashes]:
        pairs=[]
        for rows in allrows:
            left=[r for r in rows if r['arm']=='base']
            right=[r for r in rows if r['arm']==k]
            for a,b in zip(left,right,strict=True):
                if (a['pair'],a['seat'],a['case'])!=(b['pair'],b['seat'],b['case']):
                    raise ValueError('Pairing mismatch')
                pairs.append(int(not b['guard'] and b['ms']>=5000)-int(not a['guard'] and a['ms']>=5000))
        score=selected['results'][k]
        gain=float(np.mean(pairs))
        if gain!=score['combined']['gain']:raise ValueError('Paired gain mismatch')
        if score['eligible']:
            if gain<.03 or score['combined']['ci95'][0]<=0 or score['combined']['guard_delta']>0:
                raise ValueError('Invalid promotion')
            eligible[k]=gain
    winner=max(eligible,key=eligible.get,default='base')
    if selected['promote']!=winner:raise ValueError('Selection mismatch')
    record=dict(stage=name,simulation=version,source=hashes,selected=winner,
                result=selected['results'][winner],audits=[c['files'] for c in checks])
    commit(root/'verified_selection.json',record)
    return record

def setup(name,parent):
    root=stage_path(name)
    version=verify_plant()
    if not name.startswith('Focus'):
        if not parent:raise ValueError('A checked parent experiment is required')
        src=stage_path(parent)
        prior=read(src/'verified_selection.json')
        k=prior['selected']
        if k=='base' or prior['simulation']!=version:raise ValueError('No validated improvement in parent')
        source=src/(k+'.pt')
        parent_hash=digest(source)
        if parent_hash!=prior['source'][k]:raise ValueError('Parent modified')
        value=dict(path=str(source.relative_to(R)),sha256=parent_hash,stage=parent,simulation=version)
        dest=R/(root.name+'_input.json')
        if dest.exists():
            if read(dest)!=value:raise ValueError('Stage already attached to another checkpoint')
        else:commit(dest,value)
    elif parent:raise ValueError('Initial focus uses the original frozen model')

def main():
    parser=argparse.ArgumentParser(description='Hero seated-to-stand simulation experiments')
    tasks=parser.add_subparsers(dest='task',required=True)
    tasks.add_parser('check')
    tasks.add_parser('simulation')
    train=tasks.add_parser('train')
    train.add_argument('name')
    train.add_argument('--parent')
    review=tasks.add_parser('audit')
    review.add_argument('name')
    tasks.add_parser('probe').add_argument('name')
    blind=tasks.add_parser('blind')
    blind.add_argument('name')
    a=parser.parse_args()
    if a.task=='check':
        print(verify_plant())
        subprocess.run([sys.executable,'-B',str(B/'check_rise_framework.py')],check=True)
    elif a.task=='simulation':
        print(verify_plant())
        subprocess.run(['bash',str(B/'robust12_round1.sh')],check=True)
    elif a.task=='probe':
        from .probe import run_probe
        verify_plant()
        run_probe(stage_path(a.name))
    elif a.task=='blind':
        from .acceptance import run_blind
        outcome=run_blind(a.name,verify_plant())
        print('Blind trials',outcome['totals'],'passed',outcome['passed'])
    else:
        if a.task=='train':
            setup(a.name,a.parent)
            run(a.name)
        result=audit_stage(a.name)
        print(a.name,result['selected'],result['result']['combined'],flush=True)
