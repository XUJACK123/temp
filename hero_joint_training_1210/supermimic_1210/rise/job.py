"""Stage runner. Each child gets a fresh GPU context. On failure preserve the failed child's log."""
import argparse,fcntl,json,os,re,subprocess,sys
from pathlib import Path
B=Path(__file__).resolve().parents[1]
R=B/'whole_seated_prefix_audit_cuda/standing_campaign/recovery12'
sys.path.insert(0,str(B))
from rise.resume import read,commit

def launch(label):
    i=1
    while (R/f'confirmRobust{label}_worker{i:02d}').exists(): i+=1
    mode=f'recovery12_confirmRobust{label}_worker{i:02d}'
    print('Starting',mode,flush=True)
    subprocess.run(['bash','run_repeatability.sh',mode],cwd=B,check=True,env={**os.environ,'PYTHONUNBUFFERED':'1'})

def count(path):
    return len(read(path/'training.json')) if (path/'training.json').exists() else 0

def run(name):
    if not re.fullmatch(r'(Focus|Light|Gain|Delay|Tyre|Joint|Full)[0-9]+',name):
        raise ValueError(name)
    train=R/('confirmRobustTrain'+name)
    train.mkdir(exist_ok=True)
    with (R/'.gpu_job.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not (train/'done.json').exists():
            old=count(train)
            launch('Train'+name)
            if count(train)<=old and not (train/'done.json').exists():
                raise RuntimeError('Training process returned without a committed update')
        for j in (1,2):
            label=f'Eval{name}_{j}'
            d=R/('confirmRobust'+label)
            if not (d/'scores.json').is_file():
                launch(label)
            scores=read(d/'scores.json')
            assert all(x['n']==read(d/'manifest.json')['n'] for x in scores.values())
        print('Selected',read(train/'selection.json')['promote'],flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage')
    run(parser.parse_args().stage)
