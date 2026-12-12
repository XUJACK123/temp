"""Matched closed-loop stress experiments for the frozen Hero 1ms profile."""
from pathlib import Path
import time,json
import mujoco
import torch
import numpy as np
import warp as wp
from robust12 import load, read, sha, save_json, Controller, reset, substep
from recovery12_poses import seated_angles
from standing_baseline import metrics

def history_data(out):
    p=out.parent/'confirmRobustReal1/audit.json'
    data=read(p)['records']
    angles=[]
    for r in data:
        a,b,c=r['adjusted']
        q=np.empty(4)
        mujoco.mju_euler2Quat(q,np.array([a,-b,-c]),'xyz')
        R=np.empty(9)
        mujoco.mju_quat2Mat(R,q)
        # Remove heading by rotation about WORLD Z, keeping the gravity direction in body axes.
        roll=np.arctan2(R[7],R[8])
        pitch=np.arcsin(-R[6])
        angles.append([roll,pitch,*r['angles'][2:]])
    return np.asarray(angles),data

def init_pose(env,target):
    e=env.e
    roll,pitch=target[:,:2].T*.5
    cr,sr,cp,sp=roll.cos(),roll.sin(),pitch.cos(),pitch.sin()
    quat=torch.stack([cr*cp,sr*cp,cr*sp,-sr*sp],1)
    e.qpos[:,3:7]=quat
    q=e.qpos[:,[7,8,10,11]]
    delta=target[:,2:]-q
    e.qpos[:,[7,8,10,11]]=q+torch.atan2(delta.sin(),delta.cos())
    e.qpos[:,2]=e.terrain_z-e._belly_floor_offset(env.rotation(quat)[:,2])
    e.observer.last_q.copy_(e.wheel_plant.board_view(e.qpos[:,7:]))
    env.anchor[:,2]=env.angles(quat)[:,2]
    env.forward()
    env.past_belly.copy_(e._contact_values()[1])
    env.history[:]=env.frame()[:,None]
    env.init_geometry()

def contact(env):
    e=env.e
    f=wp.to_torch(e.wmodel.geom_friction)
    return f[:,[int(e.contacts.floor),*e.wheel_plant.wheels],0]

def perturb(env,par):
    e=env.e
    # Hero bypasses the legacy motor response and slip adjustment.
    hero=e.wheel_plant.hero_port()
    driver=hero.driver
    floor,tyre,joint,motor,delay=par[:,:5].T
    f=wp.to_torch(e.wmodel.geom_friction)
    f[:,e.contacts.floor,0]*=floor
    f[:,e.wheel_plant.wheels,0]*=tyre[:,None]
    e.plant.friction[:,[0,1,3,4]]*=joint[:,None]
    wp.to_torch(e.wmodel.dof_frictionloss)[:,[6,7,9,10]]*=joint[:,None]
    hero.gain=hero.gain.reshape(1,6)*motor[:,None]
    assert int(driver.delay.max())==0
    assert delay.min()>=0 and delay.max()<=2
    last=driver.buffer[driver.cursor].clone()
    original=driver.update
    # Positive delays of 0,1,2 ms use linear interpolation at the 2ms motor tick.
    def updated(command):
        delayed=torch.lerp(command,last,delay[:,None]*.5)
        last.copy_(command)
        return original(delayed)
    driver.update=updated
    env.forward()
    return last

def describe(env):
    e=env.e
    model=e.mj
    ids=[int(e.contacts.floor),*e.wheel_plant.wheels]
    hero=e.wheel_plant.hero_port()
    return dict(ids=ids,mu=contact(env)[0].tolist(),priority=model.geom_priority[ids].tolist(),
                joint=e.plant.friction[0].tolist(),dof=wp.to_torch(e.wmodel.dof_frictionloss)[0].tolist(),
                gain=hero.gain.tolist(),delay=hero.driver.delay.tolist(),
                wheel_reference=env.inner.reference.reshape(-1,6)[0].tolist(),
                scale=env.inner.scale.reshape(-1,6)[0].tolist())

def archive(out,config):
    path=out.parent/'confirmRobustPack1/rise206.pt'
    info=read(path.parent/'archive.json')
    assert sha(path)==info['sha256'] and info['physics']==config['physics']
    assert len(info['checks'])==2 and max(c['peak'] for c in info['checks'])<1e-5
    return load(path)

@torch.inference_mode()
def probe(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,base):
    angles,data=history_data(out)
    rec=archive(out,config)
    seed=670550
    factors=['base','floor','tyre','joint','gain','delay','velocity','legacy']
    m=len(factors)
    n=m*13
    torch.manual_seed(seed)
    env=env_type(factory,n,seed,ref)
    try:
        teacher.configure(env,config)
        reset(env,arm,seed,13,m,False,True)
        e=env.e
        x=env.history.new_tensor
        report=describe(env)
        save_json(out/'plant.json',report)
        cases=env.ids//m
        group=env.ids%m
        new=x(angles)[cases]
        old=x([d['angles'] for d in data])[cases]
        init_pose(env,torch.where((group==7)[:,None],old,new))
        report.update(gaps_mm=(env.wheel_ground_gap()[::m]*1000).tolist(),
                      old_mm=(env.wheel_ground_gap()[7::m]*1000).tolist())
        pars=x([[1.,1.,1.,1.,0.]]).repeat(n,1)
        for i,v in enumerate((.85,.85,.90,.95,2.)): pars[group==i+1,i]=v
        perturb(env,pars)
        report['mu_after']=contact(env)[:m].tolist()
        save_json(out/'plant.json',report)
        servo(env,group==6)
        policy=Controller(actor.second,model,rec)
        signals=[]
        with substep(env,1.):
            for t in range(160):
                a=policy.step(env.history)
                env.step(a,1501)
                signals.append(torch.cat([e.qpos,e.qvel,e.wheel_plant.hero_port().driver.value,
                                          e._contact_values()[0],contact(env)],1).clone())
        z=torch.stack(signals,1).cpu().numpy().reshape(13,m,160,-1)
        np.savez(out/'sensitivity.npz',z=z)
        report.update(factors=factors,mu_end=contact(env)[:m].tolist(),diff={})
        for i,k in enumerate(factors):
            diff=abs(z[:,i]-z[:,0])
            report['diff'][k]=dict(peak_q=float(diff[:,:45,:13].max()),driver=float(diff[:,:5,25:31].max()),
                                    wheel_speed=float(diff[:,:45,[21,24]].max()),load=float(diff[:,:45,31:33].max()))
        save_json(out/'plant.json',report)
    finally: env.e.close()

def servo(env,velocity):
    inner=env.inner
    default=inner.request
    def request(q,qd,direct):
        corrected=q.clone()
        corrected[:,2::3]=torch.where(velocity[:,None],qd[:,2::3]+inner.reference.reshape(-1,6)[:,2::3],q[:,2::3])
        return default(corrected,qd,direct)
    inner.request=request

def evaluate(*args):
    if args[0].name.startswith('confirmRobustProbe'): return probe(*args)
    from robust12_trials import entry
    return entry(*args)
