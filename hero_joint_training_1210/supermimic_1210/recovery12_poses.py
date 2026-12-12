"""Replay historical seated pose tuples as initial conditions; not physical stand tests."""
from pathlib import Path
from unittest.mock import patch
import json
import numpy as np
import torch
from recovery12 import run, save_json
from recovery12_fit import sha
from recovery12_shape import load
from recovery12_proof import Recorded
from recovery12_pitch import rules
from recovery12_catch import reference
from train_fudan_recover import apply_seated_offsets


def seated_angles(env):
    q=env.e.qpos
    return torch.cat([env.angles(q[:,3:7])[:,:2],q[:,[7,8,10,11]]],1)


class History(Recorded):
    def reset(self,env,arm,seed,poses,arms):
        e=env.e
        ids=env.ids
        # Compute the closest frozen pose, respecting the two revolute hip wraps.
        env.seat.copy_(ids%3)
        env.reset(ids)
        centers=seated_angles(env)[:3].clone()
        measured=centers.new_tensor(self.measured)
        wrap=lambda x: torch.atan2(x.sin(),x.cos())
        dist=wrap(measured[:,None]-centers[None]).norm(dim=2)
        ix=dist.argmin(1)
        group=(ids//arms)%len(measured)
        env.seat.copy_(ix[group])
        e.paired_gyro_sources=(ids//arms)*arms
        env.reset(ids)
        for key in ('motor_effectiveness','spring_force_scale','encoder_deflection_scale'):
            arr=getattr(e,key)
            arr.copy_(arr[e.paired_gyro_sources])
        # Identical pose tuple across repeats of a given historical capture.
        # Ordinary independent gyro sequences across repeats. No additional +/-0.15 degree jitter.
        start=seated_angles(env)
        delta=wrap(measured[group]-start)
        weights=delta.new_tensor([0.,0.,.5,.5,1.,1.])[ids%arms]
        goal=start+delta*weights[:,None]
        def offsets(target,_seed,_second):
            apply_seated_offsets(target,ids,goal-start)
            return goal-start
        with patch('train_hero_fold_1207.vary_seated_starts',offsets):
            arm(env,seed)
        err=wrap(seated_angles(env)-goal)
        if err.abs().max().item()>.0001:
            raise ValueError(f'Pose mapping mismatch: {err.abs().max()}')
        for value in (e.qpos,e.qvel,env.history):
            m=value.reshape(-1,2,*value.shape[1:])
            if not torch.equal(m[:,0],m[:,1]): raise ValueError('Mismatch in policy pairs')
        save_json(self.out/'mapping.json',dict(centers=centers.tolist(),nearest=ix.tolist(),distance_rad=dist.tolist(),
                  max_error_rad=float(err.abs().max()),captures=self.cases))
        cpu=lambda x:x.cpu().numpy().copy()
        return dict(initial_qpos=cpu(e.qpos),initial_velocity=cpu(e.qvel),history=cpu(env.history),
                    initial_clearance_mm=cpu(e._clearance()*1000),initial_wheel_gap_mm=cpu(env.wheel_ground_gap()*1000),
                    initial_load=cpu(e._contact_values()[0]),nearest=cpu(env.seat),record=cpu(group),fraction=cpu(weights))


def measure(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,base):
    ck,curve,origin=load(out,model,base,config)
    src=out.parent/'learnShared1'/'minute_10.pt'
    state=torch.load(src,weights_only=True,map_location='cpu')
    assert state['pulse_hash']==origin and state['control_hash']==sha(Path(__file__).with_name('recovery12_shape.py'))
    source=Path(__file__).parent/'repeatability_1211/real_replay/matched_input_audit.json'
    raw=json.loads(source.read_text())
    primary=rules()[json.loads((out.parent/'pitch_setup.json').read_text())['primary']]
    table=dict(nominal=rules()['base'],nominal_new=primary,half=rules()['base'],half_new=primary,
               measured=rules()['base'],measured_new=primary)
    trial=History(ck,curve,np.tile(state['policy'],(len(table),1)),state['setup']['early'])
    trial.out=out
    trial.cases=[dict(case=row['case'],split=row['split']) for row in raw]
    trial.measured=[row['initial_roll_pitch_joints_rad'] for row in raw]
    trial.grid=np.array(list(table.values()))
    trial.rates_np=reference(out,'minute_10')
    save_json(out/'policy.json',dict(origin=origin,checkpoint=sha(src),actions=table,source=sha(source),
                implementation=sha(Path(__file__)),period_ms=1.,repeats=24))
    run(out,actor,factory,ref,config,teacher,env_type,arm,model,gate,base,dict.fromkeys(table,(999,0,0,0)),
        len(raw)*24,591341,cut=-1,horizon=400,screen=False,custom=trial,period_ms=1.)
    rows=json.loads((out/'rows.json').read_text())
    a=np.load(out/'motion.npz')
    s=a['s']
    report={}
    for j,label in enumerate(table):
        stats=[]
        for i,row in enumerate(raw):
            group=[r for r in rows if r['pose']%len(raw)==i and r['arm']==label]
            ids=[r['lane'] for r in group]
            assert len(group)==24
            z=s[ids,:90]
            early=(((z[:,:,6:8]>8)&(z[:,:,8:10]<.06)).any(2)&(z[:,:,1]>0)).any(1)
            stats.append(dict(case=row['case'],split=row['split'],s1=sum(r['ms']>=1000 for r in group),
                       guard=sum(r['guard']!=0 for r in group),hard_loss=int(early.sum()),
                       start_gap_mm=a['initial_wheel_gap_mm'][ids[0]].tolist()))
        report[label]=stats
    save_json(out/'poses.json',report)
