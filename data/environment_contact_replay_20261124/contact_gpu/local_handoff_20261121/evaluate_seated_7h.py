"""Compare initial and saved seven-hour-run actors on identical frozen rollouts."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime
HERE=Path(__file__).resolve().parent
run=HERE/'runs/field_rear_7h_20261122'
output=run/'frozen_eval_20261123'
start=HERE/'runs/remote_robust_1h_archive_20261122/runs/remote_robust_1h/train_guarded_196608_x16/policy.pt'
last=run/'segment_002_2048_mixed/policy.pt'
seed=97615047
worlds=96
results={}
for profile in ['field-rear','field-rest']:
    for label,ckpt in [('initial',start),('saved',last)]:
        key=profile+'_'+label
        out=output/key
        output.mkdir(exist_ok=True)
        command=[sys.executable,'-u','run_local_torque.py','--observation-mode','board','--environment',profile,
            '--record-cases','--num-envs',str(worlds),'--randomization-profile','mixed','--anchored',
            '--seed',str(seed),'--initial',str(ckpt),'--out',str(out)]
        with (output/(key+'.log')).open('x') as f:
            subprocess.run(command,cwd=HERE,stdout=f,stderr=subprocess.STDOUT,check=True)
        res=json.loads((out/'status.json').read_bytes())
        assert res['checkpoint_sha256']==hashlib.sha256(ckpt.read_bytes()).hexdigest()
        assert res['envs']==worlds and res['seed']==seed and res['environment_profile']==profile and res['state']=='complete'
        results[key]={k:res[k] for k in ('checkpoint_sha256','environment_profile','seed','envs','tick','supported_50ms','handoffs','completed_stand_10s','finished')}
        print(key,results[key],flush=True)
        (output/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
