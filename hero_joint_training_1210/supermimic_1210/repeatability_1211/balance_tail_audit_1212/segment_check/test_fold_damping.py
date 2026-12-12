"""Single-thread CPU fixture for the measurement callback. Does not import Warp or start training."""
import os
os.environ["CUDA_VISIBLE_DEVICES"]=""
from types import SimpleNamespace as Obj
from fold_damping import measure_damping,torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def mock():
    knee=torch.tensor([[3.4,.18,4.],[3.7,.16,28.]])
    e=Obj(qpos=torch.zeros((3,13)),qvel=torch.zeros((3,12)),qfrc=torch.zeros((3,12)),
          phase=torch.ones(3),wheel_plant=Obj(hero_port=lambda:Obj(cushion=knee)),
          mj=Obj(opt=Obj(timestep=.0005)),steps=0,events=[])
    e.qpos[:,8::3]=torch.tensor([-3.9,3.9])
    e.qvel[:,7::3]=torch.tensor([-2.,2.])
    def tick():
        if (e._sim_step_counter-1)%4==0:
            e.steps+=1
            e.qfrc[:,7::3]=torch.tensor([-3.,3.])-32.*e.qvel[:,7::3]
    e._apply_action=tick
    e.observe_contact_step=e.events.append
    def advance_captured():
        for j in range(20):
            e._sim_step_counter=j+1
            if j%4==0 or j in (2,10,14):
                e._apply_action()
            e.qvel[:,7::3]+=e.qfrc[:,7::3]*.0125
            e.qpos[:,8::3]+=e.qvel[:,7::3]*.0005
            e.observe_contact_step(j)
    e._advance=advance_captured
    return Obj(e=e,done=torch.tensor([False,False,False]))


def run():
    baseline=mock()
    baseline.e._advance()
    env=mock()
    env.e._advance_before=env.e._advance
    callback=env.e.observe_contact_step
    origin=env.e._apply_action
    with measure_damping(env,torch.tensor([2.,1.,.5])) as probe:
        env.e._advance()
    r=probe.read()
    assert env.e.observe_contact_step==callback and env.e._apply_action==origin and env.e._advance==env.e._advance_before
    assert torch.equal(env.e.qpos[0],baseline.e.qpos[0]) and torch.equal(env.e.qvel[0],baseline.e.qvel[0])
    assert torch.equal(env.e.qfrc[0],baseline.e.qfrc[0])
    assert r["frames"].shape==(20,3,2,6) and r["motor_ticks"]==env.e.steps==5
    assert r["valid4"].shape==(2,3) and env.e.events==list(range(20))
    for lane,k in enumerate((4,2,1)):
        frames=r["frames"][:,lane]
        expected=-32*frames[::k,:,2].repeat_interleave(k,dim=0)
        torch.testing.assert_close(frames[...,4],expected)
        torch.testing.assert_close(frames[...,5],expected*(frames[...,1]-frames[...,0]))
        torch.testing.assert_close(frames[...,3]-frames[...,2],.0125*(expected+torch.tensor([-3.,3.])))
    env=mock()
    del env.e.observe_contact_step
    with measure_damping(env) as probe:
        env.e._advance()
    assert not hasattr(env.e,"observe_contact_step") and probe.read()["motor_ticks"]==5
    assert torch.equal(env.e.qpos,baseline.e.qpos) and torch.equal(env.e.qvel,baseline.e.qvel)
    print("CPU fixture OK. Baseline bitwise unchanged, 20 callbacks, 5 motor updates, 3 damping periods. No GPU validation.")

if __name__=="__main__":
    run()
