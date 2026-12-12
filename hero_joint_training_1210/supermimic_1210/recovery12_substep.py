"""Optional integration variant. Refresh only held end-of-travel knee damping."""
from contextlib import contextmanager
from unittest.mock import patch
import torch
import mujoco_warp as mjw
import warp as wp


@contextmanager
def substep(env,periods=.5):
    e=env.e
    assert e._advance.__name__=='advance_captured' and not getattr(e,'observe_contact_step',None)
    assert abs(e.mj.opt.timestep-.0005)<1.e-9
    plant=e.wheel_plant
    phase=plant.estimator_phase_steps
    feedback=phase-plant.feedback_age_steps
    edges=sorted(set(range(0,21,4))|{phase,phase+10,feedback,feedback+10}
                 |set(getattr(plant,'actor_encoder_sample_indices',())))
    assert edges[0]==0 and edges[-1]==20
    q=e.qpos[:,8::3]; v=e.qvel[:,7::3]; tau=e.qfrc[:,7::3]
    onset,width,maximum=plant.hero_port().cushion.T
    def term():
        x=((q.abs()[:,:,None]-onset)/width).clamp(0,1)
        return -(maximum*x.square()*(3-2*x)).sum(2)*v
    periods=torch.as_tensor(periods,dtype=torch.float32,device=q.device).expand(env.n)
    assert ((periods==.5)|(periods==1)|(periods==2)).all()
    masks=[((i%(2*periods))==0)[:,None] for i in range(4)]
    with wp.ScopedStream(e.stream):
        with wp.ScopedCapture(stream=e.stream) as capture:
            mjw.step(e.wmodel,e.data)
    def advance():
        with wp.ScopedStream(e.stream):
            for idx,end in zip(edges,edges[1:]):
                e._sim_step_counter=idx+1
                e._apply_action()
                if not idx%4:
                    rest=tau-term()
                for j in range(idx,end):
                    wp.capture_launch(capture.graph,stream=e.stream)
                    if (j+1)%4:
                        tau.copy_(torch.where(masks[(j+1)%4],rest+term(),tau))
            e._sim_step_counter=20
        e.contacts.update()
    with patch.object(e,'_advance',advance):
        yield env
