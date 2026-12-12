"""Temporary FoldEnv hook for physical evaluation only. Imports no simulator or GPU runtime.

    with measure_damping(env, refresh_ms=2.) as probe:    # original forces unchanged
        for ...:
            env.step(action, horizon)
    work = probe.read()  # call once for short diagnostic windows

refresh_ms can be 2., 1. or .5, or a vector with one value per lane. Put
identical states/parameters, policies and gyro noise in corresponding lanes.
The eager contact callback is slower than the usual batched Warp graphs.
Do not wrap the Python evaluation loop itself in a CUDA graph.
"""
from contextlib import contextmanager
from unittest.mock import patch
import torch


class DampingProbe:
    graph_compatible=False
    fields=("q_before","q_after","v_before","v_after","damping_Nm","work_J")

    def __init__(self,env,refresh_ms):
        e=env.e
        if e._advance.__name__!="advance_captured" or abs(e.mj.opt.timestep-.0005)>1.e-9:
            raise ValueError("Requires full_env.advance_captured, 0.5 ms physics and 2 ms drive")
        if e.qpos.shape[1]!=13 or e.qvel.shape[1]!=12 or e.qfrc.shape!=e.qvel.shape:
            raise ValueError("Unexpected joint layout")
        self.env=env
        self.previous=getattr(e,"observe_contact_step",None)
        self.apply=e._apply_action
        self.cushion=e.wheel_plant.hero_port().cushion
        refresh=torch.as_tensor(refresh_ms,dtype=torch.float32,device="cpu").expand(len(e.qpos))
        if not ((refresh==2.)|(refresh==1.)|(refresh==.5)).all():
            raise ValueError("Expected scalar or per-lane refresh_ms in [0.5,1,2]")
        # Only non-motor boundaries need explicit action. A null mask is pure observation.
        self.masks=[]
        for sub in range(4):
            mask=((sub%(2*refresh))==0)&(refresh!=2.)
            self.masks.append(mask[:,None].to(e.qpos.device) if sub and mask.any() else None)
        self.q=e.qpos[:,8::3]
        self.v=e.qvel[:,7::3]
        self.tau=e.qfrc[:,7::3]
        self.frames=[]
        self.live=[]
        self.ticks=0

    def damping(self):
        # Same operation order as HeroDynamics.effort, both sides [right,left].
        onset,width,maximum=self.cushion.T
        x=((self.q.abs()[:,:,None]-onset)/width).clamp(0,1)
        return -(maximum*x.square()*(3-2*x)).sum(2)*self.v

    def action(self):
        self.apply()  # Keep all sensor, driver, contact and control timing as-is.
        i=(self.env.e._sim_step_counter-1)%20
        if i%4==0:
            if len(self.frames)%20!=i:
                raise RuntimeError("Missing a physics substep in the diagnostic path")
            self.ticks+=1
            self.held=self.damping()
            self.rest=self.tau-self.held
            self.q0=self.q.clone()
            self.v0=self.v.clone()
            self.active=(self.env.e.phase>0)&~self.env.done

    def __call__(self,i):
        # full_env invokes this exactly once after each physical step in eager mode.
        if i!=len(self.frames)%20:
            raise RuntimeError("Unexpected Warp callback index")
        if self.previous is not None:
            self.previous(i)
        self.frames.append(torch.stack((self.q0,self.q,self.v0,self.v,
            self.held,self.held*(self.q-self.q0)),dim=-1))
        self.live.append(self.active)
        next_tick=(i+1)%4
        mask=self.masks[next_tick]
        if mask is not None:
            self.held=torch.where(mask,self.damping(),self.held)
            # Replace only the held damping part. Never recompute the motor or spring here.
            self.tau.copy_(torch.where(mask,self.rest+self.held,self.tau))
        if next_tick:
            self.q0=self.q.clone()
            self.v0=self.v.clone()

    def read(self):
        if not self.frames or len(self.frames)%20 or len(self.frames)!=4*self.ticks:
            raise RuntimeError("Expected exactly 20 physics steps and 5 motor updates per policy action")
        frames=torch.stack(self.frames)
        active=torch.stack(self.live)
        work=frames[...,5].masked_fill(~active[...,None],0.)
        # Non-overlapping 4 ms windows, aligned to the first motor tick. Drop partial ends.
        n=(len(work)//8)*8
        valid=active[:n].reshape(-1,8,active.shape[1]).all(1)
        net=work[:n].reshape(-1,8,*work.shape[1:]).sum((1,3))
        return dict(frames=frames,active=active,fields=self.fields,work_J=work,
                    net4_J=net,valid4=valid,motor_ticks=self.ticks)


@contextmanager
def measure_damping(env,refresh_ms=2.):
    """Use around env.step calls only. Automatically restores the observer and callback."""
    probe=DampingProbe(env,refresh_ms)
    e=env.e
    # A non-graph-compatible observer forces the native per-physics-step branch.
    with patch.object(e,"_apply_action",probe.action),patch.object(e,"observe_contact_step",probe,create=True):
        yield probe
