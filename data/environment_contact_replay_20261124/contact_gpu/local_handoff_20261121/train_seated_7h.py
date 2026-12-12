"""Seven wall-clock hours of seated PPO with checkpointed operator and thermal switches."""
from pathlib import Path
import fcntl
import hashlib
import json
import math
import os
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE/'runs/field_rear_7h_20261122'
ACTOR=HERE/'runs/remote_robust_1h_archive_20261122/runs/remote_robust_1h/train_guarded_196608_x16/policy.pt'
ACTOR_SHA='95c1ecb34113f00d4c4e6849625d826428289cf9b94c770b801780ad7e230c35'
BUNDLE_SHA='7040f8acdc2727a7f101f3e40834a49cdbbd123e22b892908d7ceb7f7741d736'
BUDGET=7*3600
CTRL=ROOT/'controller.json'
REQUEST=ROOT/'request.json'
TOTALS=('update','samples','finish','passed','handoffs')
def read(path):
    # On WSL's Windows filesystem, an atomic replacement can briefly race an open.
    for attempt in range(4):
        try:
            return json.loads(path.read_text(encoding='utf-8-sig'))
        except FileNotFoundError:
            if attempt < 3:
                time.sleep(.02)
    return {}

def write(path,value):
    tmp=path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def temperature():
    cmd=['nvidia-smi','-i','0','--query-gpu=temperature.gpu','--format=csv,noheader,nounits']
    t=float(subprocess.check_output(cmd,text=True,timeout=4).strip())
    if not 0<t<130:raise ValueError('Invalid GPU temperature')
    return t

def report(s,state=None):
    if state:s['state']=state
    s['updated_unix']=time.time()
    write(CTRL,s)

def values(status):
    ep=status.get('episodes',{}).get('getup',{})
    return {k:status.get(k,ep.get(k,0)) for k in TOTALS}

def sample(s):
    try:
        t=temperature()
        s.update(temp_c=t,hot_samples=s['hot_samples']+1 if t>=85 else 0,missing_samples=0)
    except (OSError,ValueError,subprocess.SubprocessError):
        s.update(temp_c=None,hot_samples=0,missing_samples=s.get('missing_samples',0)+1)

def switch_request(s):
    r=read(REQUEST)
    if not r or r['id']==s.get('request_id'):return
    mode=r['mode']
    if mode=='fast' and not s['thermal_latched']:s['wanted_envs']=5096
    if mode=='cool':s['wanted_envs']=2048
    if mode in ('uniform','mixed'):s['wanted_profile']=mode
    s.update(request_id=r['id'],last_request=mode)

def run():
    ROOT.mkdir(parents=True,exist_ok=True)
    lock=(ROOT/'owner.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if CTRL.exists():raise RuntimeError(f'Existing job status at {CTRL}; refusing duplicate launch')
    if digest(ACTOR)!=ACTOR_SHA:raise RuntimeError('Initial checkpoint fingerprint mismatch')
    start=time.time();s=dict(state='starting',started_unix=start,deadline_unix=start+BUDGET,
        wanted_envs=5096,wanted_profile='mixed',thermal_latched=False,hot_samples=0,missing_samples=0,
        limit_c=85,limit_samples=3,sample_seconds=5,segments=[],previous_totals={k:0 for k in TOTALS},
        initial_sha=ACTOR_SHA,environment='field-rear',bundle_sha=BUNDLE_SHA,supervisor_pid=os.getpid())
    report(s)
    checkpoint=ACTOR;manifest=None;job=None
    try:
        while time.time()<s['deadline_unix']:
            seq=len(s['segments'])+1; n=s['wanted_envs'];profile=s['wanted_profile']
            folder=ROOT/f'segment_{seq:03d}_{n}_{profile}';stop=ROOT/f'save_{seq:03d}.request'
            seed=22112673+seq
            argv=[sys.executable,'-u','run_local_torque.py','--environment','field-rear','--observation-mode','board',
                '--randomization-profile',profile,'--anchored','--seed',str(seed),'--num-envs',str(n),
                '--field-training-seconds',str(max(1,math.ceil(s['deadline_unix']-time.time()))),
                '--local-deadline-unix',str(s['deadline_unix']),'--local-stop-file',str(stop),'--out',str(folder),
                '--initial',str(checkpoint)]
            if manifest:argv.extend(['--resume-status',str(manifest)])
            reason=None;log=folder.with_suffix('.log')
            with log.open('x') as out:
                job=subprocess.Popen(argv,stdout=out,stderr=subprocess.STDOUT,cwd=HERE)
                s.update(segment=folder.name,envs=n,profile=profile,worker_pid=job.pid,stop_reason=None)
                s['segments'].append(folder.name);report(s,'initializing')
                while job.poll() is None:
                    sample(s);switch_request(s)
                    if s['hot_samples']>=3:
                        s['thermal_latched']=True;s['wanted_envs']=2048
                        reason='thermal'
                    elif s['missing_samples']>=3:
                        reason='sensor_unavailable'
                    elif not reason and (s['wanted_envs']!=n or s['wanted_profile']!=profile):reason='operator_switch'
                    if reason:
                        stop.touch(exist_ok=True);s['stop_reason']=reason
                    st=read(folder/'status.json')
                    report(s,'saving' if reason else st.get('state','initializing'))
                    try:job.wait(timeout=5)
                    except subprocess.TimeoutExpired:pass
                code=job.returncode
            st=read(folder/'status.json')
            if code or st.get('state') not in ('paused','complete'):
                raise RuntimeError(st.get('message') or f'worker exit {code}; see {log.name}')
            if st['bundle_sha256']!=BUNDLE_SHA or st['envs']!=n or st.get('update',0)<1:
                raise RuntimeError('Unexpected checkpoint provenance or no completed PPO update')
            checkpoint=folder/'policy.pt';manifest=folder/'resume.json'
            write(manifest,dict(kind='saved_torque_ppo',sha256=digest(checkpoint),environment_profile='field-rear',
                bundle_sha256=BUNDLE_SHA,update=st['update'],seed=seed))
            previous=s['previous_totals']
            for k,v in values(st).items():previous[k]+=v
            s.update(checkpoint=str(checkpoint.relative_to(ROOT)),segment=None,worker_pid=None)
            report(s,'saved')
            if st['state']=='complete' or time.time()>=s['deadline_unix']:break
            if reason in ('thermal','sensor_unavailable'):
                while time.time()<s['deadline_unix']:
                    sample(s);switch_request(s);report(s,'cooling')
                    if s['temp_c'] is not None and s['temp_c']<=80:break
                    time.sleep(5)
            s['hot_samples']=0
        report(s,'finished')
    except BaseException as exc:
        if job and job.poll() is None:
            # Preserve the worker's optimizer before exiting the supervisor.
            stop.touch(exist_ok=True)
            job.wait()
        s['error']=repr(exc);report(s,'error');raise
if __name__=='__main__':run()
