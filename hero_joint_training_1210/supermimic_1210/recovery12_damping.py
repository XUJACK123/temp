"""Measure passive damping every physics step. Retain sensor and motor timing."""
from contextlib import ExitStack
import sys
from pathlib import Path
from unittest.mock import patch
import torch
import numpy as np
import warp as wp
import mujoco_warp as mjw
sys.path.insert(0,str(Path(__file__).resolve().parent/'repeatability_1211/balance_tail_audit_1212/segment_check'))
from fold_damping import measure_damping

class Damping:
    def __init__(self,out):
        self.out=out
        self.stack=ExitStack()
    def prepare(self,actor,env,gid,control):
        e=env.e
        assert getattr(e,'observe_contact_step',None) is None
        periods=torch.tensor([2.,2.,1.,.5])[gid.cpu()%4]
        probe=self.stack.enter_context(measure_damping(env,periods))
        self.probe=probe
        plant=e.wheel_plant
        phase=plant.estimator_phase_steps
        feedback=phase-plant.feedback_age_steps
        edges=sorted(set(range(0,21,4))|{phase,phase+10,feedback,feedback+10}
                     |set(getattr(plant,'actor_encoder_sample_indices',())))
        assert edges[0]==0 and edges[-1]==20
        # Same _advance as full_env, but replay only a single physics step per graph
        # to collect damping energy at 0.5 ms. No extra action or sensor updates.
        with wp.ScopedStream(e.stream):
            with wp.ScopedCapture(stream=e.stream) as capture:
                mjw.step(e.wmodel,e.data)
        def advance():
            with wp.ScopedStream(e.stream):
                for idx,end in zip(edges,edges[1:]):
                    e._sim_step_counter=idx+1
                    e._apply_action()
                    for j in range(idx,end):
                        wp.capture_launch(capture.graph,stream=e.stream)
                        probe(j)
                e._sim_step_counter=20
            e.contacts.update()
        self.stack.enter_context(patch.object(e,'_advance',advance))
        self.edges=edges
    def finish(self):
        self.stack.close()
        r=self.probe.read()
        assert r['motor_ticks']==len(r['frames'])//4
        table=dict(frames=r['frames'].cpu().numpy(),active=r['active'].cpu().numpy()) if self.out.name=='damping1' else {}
        np.savez(self.out/'energy.npz',**table,
                 fields=r['fields'],edges=self.edges,motor_ticks=r['motor_ticks'],
                 net4=r['net4_J'].cpu().numpy(),valid4=r['valid4'].cpu().numpy())
    def act(self,actor,env,h,action,t,live):
        return action
