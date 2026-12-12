"""Finalize a complete physical recording after the GPU worker exits."""
import numpy as np
from .resume import read,commit
from .rollout import Recorder
from .assessment import digest
from .spec import SPEC

def collect(out,directory,*,legacy=False):
    from robust12_trials import analyze
    spec=read(out/'manifest.json')
    labels=spec['labels']
    n=spec['n']*len(labels)
    if spec['steps']!=SPEC.steps or digest(out/'setup.npz')!=spec['setup']:raise ValueError('Invalid setup')
    if not legacy:
        seal=read(directory/'sealed.json')
        if seal['manifest']!=digest(out/'manifest.json'):raise ValueError('Different recording')
    files=[directory/f'part_{i:04d}.npz' for i in [*range(99,1500,100),1500]]
    if sorted(directory.glob('part_*.npz'))!=files:raise ValueError('Incomplete segments')
    with np.load(directory/'terminal.npz') as f:
        end=dict(f)
    if not all(end[k].shape==(n,) for k in ['folded','deep_folded','pressure']):raise ValueError('Bad flags')
    with np.load(out/'setup.npz') as f:setup=dict(f)
    rec=Recorder.__new__(Recorder)
    rec.retained=files
    rec.save=True
    arrays={}
    for key,shape in dict(s=(1501,15),xy=(1501,2),cmd=(1500,6),history=(1500,32),hubs=(350,2,3)).items():
        a=rec.merge(key)
        if a.shape!=(n,*shape) or not np.isfinite(a).all():raise ValueError((key,a.shape))
        arrays[key]=a
    np.savez(out/'motion.npz',**arrays,**end)
    commit(out/'recording.json',dict(source=directory.name,terminal_friction_check=not legacy,
          manifest=digest(out/'manifest.json'),parts=[digest(p) for p in files]))
    commit(out/'fold.json',{label:dict(n=spec['n'],under255=int(end['folded'][i::len(labels)].sum()),
                  under200=int(end['deep_folded'][i::len(labels)].sum())) for i,label in enumerate(labels)})
    return analyze(out,arrays['s'],arrays['xy'],end['deep_folded'],end['pressure'],setup,labels)

if __name__=='__main__':
    from .job import R
    from robust12_compare import select
    path=R/'confirmRobustEvalFocus2_2'
    if (path/'scores.json').exists():raise FileExistsError(path)
    collect(path,path/'trace_attempt2',legacy=True)
    select(R/'confirmRobustTrainFocus2',[R/'confirmRobustEvalFocus2_1',path])
