"""One time integration loop for optimization, development and blind evaluation."""
from dataclasses import dataclass
from typing import Callable
import numpy as np
from .spec import SPEC
from .resume import commit

@dataclass(frozen=True)
class Trace:
    samples:np.ndarray
    xy:np.ndarray
    commands:np.ndarray
    hubs:np.ndarray
    pressure:np.ndarray
    folded:np.ndarray
    deep_folded:np.ndarray

class Recorder:
    """Flush in small pieces. An unfinished tail can never masquerade as a scored episode."""
    def __init__(self,episode,teacher,directory,save):
        self.env=episode.env
        self.trace=teacher.SupportTrace(directory)
        self.trace.begin(self.env)
        self.directory=directory
        self.save=save
        self.retained=[]
        self.channels=dict(s=self.trace.samples,xy=[],cmd=[],hubs=[],history=[])
        self.pressure=self.env.done.clone()

    def observe(self,live):
        self.trace.sample(self.env,live)
        self.channels['xy'].append(self.env.e.qpos[:,:2].clone())

    def control(self,tick,cmd):
        if tick<350 or self.save:
            self.channels['cmd'].append(cmd.clone())
        if tick<350:
            p=self.env.e.wheel_plant
            self.channels['hubs'].append(p.geom_pos[:,p.wheels].clone())
        if self.save:
            self.channels['history'].append(self.env.history[:,-1].clone())

    def flush(self,t):
        import torch
        data={}
        for key,values in self.channels.items():
            if values:
                data[key]=torch.stack(values,1).cpu().numpy()
                values.clear()
        if self.save:
            path=self.directory/f'part_{t:04d}.npz'
            np.savez(path,**data)
            self.retained.append(path)
        else:
            self.retained.append(data)

    def merge(self,key):
        # Avoid holding two copies of the full board history in WSL.
        pieces=[]
        if self.save:
            sizes=[]
            for part in self.retained:
                with np.load(part) as d:
                    if key in d:
                        a=d[key]
                        sizes.append((part,a.shape[1]))
            if not sizes:raise ValueError(key)
            result=np.empty((a.shape[0],sum(n for _,n in sizes),*a.shape[2:]),dtype=a.dtype)
            start=0
            for part,n in sizes:
                with np.load(part) as d:
                    result[:,start:start+n]=d[key]
                start+=n
            return result
        for part in self.retained:
            if isinstance(part,dict):
                if key in part:pieces.append(part[key])
            else:
                with np.load(part) as d:
                    if key in d:pieces.append(d[key])
        return np.concatenate(pieces,axis=1)

    def finish(self,steps):
        if self.save:
            np.savez(self.directory/'terminal.npz',pressure=self.pressure.cpu().numpy(),
                     folded=self.env.folded.cpu().numpy(),deep_folded=self.env.deep_folded.cpu().numpy())
        s=self.merge('s')
        xy=self.merge('xy')
        if s.shape!=(self.env.n,steps+1,15) or xy.shape!=(self.env.n,steps+1,2):
            raise ValueError('Incomplete or malformed trace')
        if not np.isfinite(s).all() or not np.isfinite(xy).all():raise ArithmeticError('Nonfinite rollout')
        trace=Trace(s,xy,self.merge('cmd'),self.merge('hubs'),self.pressure.cpu().numpy(),
                    self.env.folded.cpu().numpy(),self.env.deep_folded.cpu().numpy())
        if self.save:
            np.savez(self.directory.parent/'motion.npz',s=s,xy=xy,cmd=trace.commands,
                     hubs=trace.hubs,history=self.merge('history'),pressure=trace.pressure,
                     folded=trace.folded,deep_folded=trace.deep_folded)
        return trace

def rollout(episode,teacher,policy,path,*,steps=SPEC.steps,save=False,stop:Callable=None):
    """The controller sees only the five board frames. Endpoints are included for scoring."""
    if steps<1 or steps>SPEC.steps:raise ValueError('Unsupported rollout length')
    env=episode.env
    recorder=Recorder(episode,teacher,path,save)
    with episode.physics():
        for t in range(steps+1):
            if stop is not None and stop(t):return None
            live=(env.e.phase>0)&~env.done
            recorder.observe(live)
            if t==steps:
                recorder.flush(t)
                break
            cmd=policy.step(env.history)
            recorder.control(t,cmd)
            episode.advance(cmd)
            recorder.pressure|=live&env.e.pressure_limited
            if t%100==99:recorder.flush(t)
    return recorder.finish(steps)
