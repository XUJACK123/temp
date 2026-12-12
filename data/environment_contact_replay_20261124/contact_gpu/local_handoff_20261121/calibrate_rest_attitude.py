"""Identify a seated support surface using fitted physical contacts and held-out field poses."""
from calibrate_seated_field import BASE, HERE, FIELD, build_model, dataset, seated, gaps, simulate, read, sha, Plant
from validate_settled_field import trial
from copy import deepcopy
import json
import numpy as np
import mujoco
import torch
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import product
OUT=HERE/'runs/field_calibration_20261122'
PARENT=BASE.with_name('wheelleg-field-seat-20261122.json')
BUNDLE=read(PARENT)
assert sha(PARENT)=='470cbd71ab48e965b45cfd3b9ec0eb0100849fd38af31cc8e2a752d4deb2bae5'
PLAIN=BUNDLE['models']['nominal']
LOADED=trial(read(OUT/'settled_contact_search.json')[0]['par'])
POSE={k:dataset(k)[0] for k in ('152130','152653')}
for k in ('195423','200319'):
    POSE[k]=read(FIELD/('supported_getup_field_20261119_'+k)/'episode.json')['samples'][0]
def angles(quat):
    w,x,y,z=quat
    return np.degrees([np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y)),np.arcsin(np.clip(2*(w*y-x*z),-1,1))])
def surface(spec,roll,pitch,depth=0.):
    # Rotation of the belly contact profile about its geometric centre only.
    out=deepcopy(spec)
    rails=out['bodies'][0]['geoms']
    center=np.mean([r['pos'] for r in rails[:2]],axis=0)
    quat=np.empty(4);mat=np.empty(9)
    mujoco.mju_euler2Quat(quat,np.radians([roll,pitch,0.]),'xyz')
    mujoco.mju_quat2Mat(mat,quat)
    for r in rails:
        pos=mat.reshape(3,3)@(np.array(r['pos'])-center)+center
        pos[2]+=depth
        rot=np.empty(4);mujoco.mju_mulQuat(rot,quat,np.array(r['quat']))
        r['pos'],r['quat']=pos.tolist(),rot.tolist()
    return out
def rest(spec,pose,seconds=1.02):
    m=build_model(spec);d=seated(m,pose)
    start=gaps(m,d)*1000
    for j in (0,3):m.dof_frictionloss[6+j]=spec.get('hip_breakaway_nm',0.)
    for j in (1,4):m.dof_frictionloss[6+j]=spec.get('knee_breakaway_nm',0.)
    p=Plant(spec,BUNDLE['calibration'],'cpu');z=torch.zeros((1,6))
    for i in range(round(seconds/.002)):
        q=torch.as_tensor(d.qpos[7:],dtype=torch.float32)[None,:]
        qd=torch.as_tensor(d.qvel[6:],dtype=torch.float32)[None,:]
        f,_=p.effort(q,qd,z)
        d.qfrc_applied[6:]=f[0].numpy()
        mujoco.mj_step(m,d,nstep=4)
    gap=gaps(m,d)*1000; loads={}
    for i in range(d.ncon):
        c=d.contact[i];ids=[c.geom1,c.geom2]
        if c.efc_address<0 or m.geom('floor').id not in ids:continue
        vec=np.zeros(6);mujoco.mj_contactForce(m,d,i,vec)
        force=(np.array(c.frame).reshape(3,3).T@vec[:3])[2]
        other=ids[1] if ids[0]==m.geom('floor').id else ids[0]
        name=m.body(m.geom_bodyid[other]).name
        loads[name]=loads.get(name,0.)+float(force if other==ids[1] else -force)
    return dict(angles=angles(d.qpos[3:7]).tolist(), target=angles(pose['quaternion_wxyz']).tolist(),
        q_drift_deg=np.degrees(d.qpos[7:]-pose['q_rad']).tolist(),gaps_mm=gap.tolist(),start_gaps_mm=start.tolist(),
        loads_n=loads,omega_rad_s=d.qvel[3:6].tolist())
def scan(cfg):
    name,roll,pitch=cfg
    m=surface(PLAIN if name=='plain' else LOADED,roll,pitch)
    a=rest(m,POSE['152653'])
    return (name,roll,pitch,a)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        r=list(pool.map(scan,product(('plain','loaded'),(0.,2.),(-8.,-6.,-4.,-2.,0.,2.))))
    print('target',angles(POSE['152653']['quaternion_wxyz']))
    for name,roll,pitch,a in r:
        print(name,roll,pitch,np.round(a['angles'],2),np.round(a['gaps_mm'],1),np.round(a['q_drift_deg'],1)[[0,1,3,4]])
    (OUT/'settled_attitude_sweep.json').write_text(json.dumps(r,indent=2,allow_nan=False))
