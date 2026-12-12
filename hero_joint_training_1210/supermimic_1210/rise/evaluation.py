"""Single simulation implementation for normal comparison and final independent evaluation."""
import time
import numpy as np
from .resume import commit
from .assessment import digest
from .rollout import rollout
from .spec import SPEC

def evaluate(out,sim,policy_factory,*,seed,count,labels,params,hashes):
    from robust12_eval import contact
    from robust12_trials import analyze,NAMES
    from pathlib import Path
    if len(set(labels))!=len(labels) or params.shape!=(count*len(labels),len(NAMES)):
        raise ValueError('Bad comparison dimensions')
    start=time.monotonic()
    with sim.open(out,seed,count,len(labels),params,fit=False) as batch:
        env=batch.env
        np.savez(out/'setup.npz',**batch.setup)
        commit(out/'manifest.json',dict(plant=batch.nominal,labels=labels,columns=NAMES,n=count,seed=seed,
              steps=SPEC.steps,physics=sim.config['physics'],damping_ms=SPEC.damping_ms,
              setup=digest(out/'setup.npz'),policy_hashes=hashes,
              runtime={name:digest(Path(__file__).with_name(name)) for name in
                       ('spec.py','runtime.py','rollout.py','evaluation.py')}))
        policy=policy_factory(env)
        def tick(i):
            if i%100==0:commit(out/'progress.json',dict(tick=i,seconds=time.monotonic()-start))
            return False
        directory=out/'trace'
        attempt=1
        while directory.exists():
            directory=out/f'trace_attempt{attempt}'
            attempt+=1
        record=rollout(batch,sim.teacher,policy,directory,save=True,stop=tick)
        if not np.allclose(batch.setup['mu'],contact(env).cpu().numpy()):
            raise RuntimeError('Friction changed during rollout')
        # Expose both depth thresholds, retaining the deep-fold field in the historical table.
        commit(out/'fold.json',{label:dict(n=count,under255=int(record.folded[i::len(labels)].sum()),
                  under200=int(record.deep_folded[i::len(labels)].sum())) for i,label in enumerate(labels)})
        return analyze(out,record.samples,record.xy,record.deep_folded,record.pressure,batch.setup,labels)
