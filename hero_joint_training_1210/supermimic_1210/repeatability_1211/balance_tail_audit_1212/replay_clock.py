"""Compare nominal and recorded phase clocks on the SAME frozen native replay.
No change to calibration, simulator or policy. Hardware TX clock anchored to first leg command.
"""
import hashlib
import os
import sys
from copy import deepcopy
from unittest.mock import patch
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
SOURCE=Path('/mnt/c/Users/xuyue/zhongzhuang-local/seated_v2_review')
DATA=Path('/mnt/d/robomaster_material/electric_contol/zhongzhuang')
BACK=DATA/'server_training_20261124/environment_contact_replay_20261124/contact_gpu/local_handoff_20261121'
sys.path[:0]=[str(SOURCE),str(Path.home()/'zhongzhuang-wsl-gpu/runs/fudan_server_migration_1204/fudan_tail_first_20261204'),str(BACK),str(BACK/'inputs/isaaclab')]
from replay_hero_motor_candidate_1208 import (full_env,apply_wheel_geometry,Model,read,corrected,actuator_rows,DT,TUNE,HELD,VIDEOS)
from replay_hero_fold_1207 import archived_case,write
from prepare_hero_fold_1207 import rows,matrix,DIRECTION,UNITS

root=SOURCE/'results/hero_fold_1207'
cfgpath=root/'motor_envelope_1208/candidate_frozen/wheel_plant.json'
digest=hashlib.sha256(cfgpath.read_bytes()).hexdigest()
assert digest=='b7f088e1a57667cf579439b192f1cc4c9412806b418817f8f07ae87109d355bc'
cfg=read(cfgpath)
stock=read(full_env.BUNDLE)
spec=apply_wheel_geometry(deepcopy(stock['models']['nominal']),cfg)
model=Model(spec,stock['calibration'],cfg['field_mechanics'].get('chassis_torsional_friction_m'))
profile=cfg['hero_fold_profile']
model.end_damping=profile['cushion']
for knee in model.ids[:,1]:
    model.model.jnt_solref[knee]=(.004,1.)
driver=actuator_rows([dict(tau_ms=tau*1000,delay_steps=d,gain=g,speed_slope=s,speed_onset=o) for tau,d,g,s,o in
    zip(profile['hero_time_constants_s'],profile['hero_delay_steps'],profile['hero_driver_gain'],
        profile['motor_speed_slope'],profile['motor_speed_onset'],strict=True)])

def replay(folder,i,raw):
    control=rows(folder/'control_imu_legs.csv')
    motors=rows(folder/'six_motor_can.csv')
    assert len(motors)==6*len(control)
    assert all(row['sequence']==control[j//6]['sequence'] for j,row in enumerate(motors))
    vals=matrix(motors,("tx_can_value","controller_feedback_torque_Nm","axis_angle_rad","tx_sof_aligned_us","rx_sof_aligned_us")).reshape(-1,6,5)
    cmd=vals[:,:,0]*DIRECTION*UNITS
    start=np.flatnonzero(np.abs(cmd[:,:4]).max(1)>.25)[0]
    balance=next(k for k,r in enumerate(control) if k>=start and r['startup_stage']=='balance')
    anchor=vals[start,0,3]
    clocks=matrix(control,('t_ms','control_us'))
    dt=clocks-clocks[start]
    nominal=dt[:,0]
    actual=dt[:,1]/1000.
    assert actual[-1]>actual[balance]+200
    leg=matrix(control,('left_leg_length','right_leg_length'))
    th=np.unwrap(matrix(control,('left_leg_angle','right_leg_angle')),axis=0)
    local=np.stack((-leg*np.sin(th),-leg*np.cos(th)),axis=-1)
    imu=matrix(control,('roll_rad','pitch_rad','yaw_rad','roll_rate_rad_s','pitch_rate_rad_s','yaw_rate_rad_s'))
    token=dict(time=actual,cmd=cmd,local=local,imu=imu,axis=np.unwrap(vals[:,:,2],axis=0),tx_us=vals[:,:,3]-anchor,
               rx_us=vals[:,:,4]-anchor,current_torque=vals[:,:,1])
    for key,arr in token.items():
        old=raw[f'run{i:02d}_{key}']
        np.testing.assert_allclose((nominal if key=='time' else arr)[:len(old)],old,atol=1e-7)
    def align(clock):
        token['time']=clock
        return archived_case({'run00_'+key:arr for key,arr in token.items()},0,actual[balance]+200)
    t,real=align(actual)
    _,prev=align(nominal)
    assert np.array_equal(real['command'],prev['command'])
    q=model.inverse(real['hub'])
    q[:,(2,5)]=-(real['axis'][:,(5,4)]-real['axis'][0,(5,4)])
    v=np.gradient(q,DT,axis=0)
    v[0]=0
    shift=corrected(model,real,q,[0.,0.])
    real['rpy'][:,:3]+=shift
    prev['rpy'][:,:3]+=shift
    problem=None
    original_t=t.copy()
    flags=[]
    original_effort=model.plant.effort
    def recorded(*args,**kwargs):
        result=original_effort(*args,**kwargs)
        flags.append(bool(result[1].item()))
        return result
    first_attempt=None
    for cutoff in [actual[balance]+200,actual[balance]+60,actual[balance],nominal[balance]]:
        n=int((original_t<=cutoff+.01).sum())
        t=original_t[:n]
        try:
            flags.clear()
            with patch.object(model.plant,'effort',recorded):
                pred,_,bad=model.forward({k:value[:n] for k,value in real.items()},q[:n],v[:n],t,'can_hero_response',driver,online_geometry=True)
            if first_attempt is None:
                first_attempt=flags.copy()
            break
        except ArithmeticError as error:
            if first_attempt is None:
                first_attempt=flags.copy()
            problem=problem or str(error)
    else:
        raise RuntimeError(f'Could not reproduce even nominal duration: {i}')
    sim=pred[:,:4].reshape(-1,2,2)
    def window(target,mask):
        if not mask.any():
            return None
        delta=1000*(sim-target['hub'][:n])[mask]
        error=np.linalg.norm(delta,axis=-1)
        pitch=np.rad2deg((pred[:,4]+target['rpy'][:n,1])[mask])
        return dict(axle_rmse_mm=np.sqrt(np.mean(error**2,0)).tolist(),pitch_rmse_deg=float(np.sqrt(np.mean(pitch**2))),
                    n=int(mask.sum()))
    def contraction(target):
        mov=1000*(np.linalg.norm(sim,axis=2)-np.linalg.norm(target['hub'][:n],axis=2))
        return {str(ms):(mov[0]-mov[ms//2]).tolist() for ms in [40,70,100,150]}
    b=actual[balance]
    bad_times=original_t[np.flatnonzero(first_attempt)]
    first_bad_ms=float(bad_times[0]) if len(bad_times) else None
    return dict(id=i,nominal_balance_ms=float(nominal[balance]),cpu_balance_ms=float(b),spring_invalid=int(bad),problem=problem,cutoff_ms=float(cutoff),
                first_spring_flag_ms=first_bad_ms,first_spring_flag_from_balance_ms=None if first_bad_ms is None else first_bad_ms-float(b),
                old=window(prev,t<=nominal[balance]),cpu_same_duration=window(real,t<=nominal[balance]),
                cpu_to_balance=window(real,t<=b) if cutoff>=b else None,cpu_balance_next_200=window(real,(t>=b)&(t<=b+200)) if not problem else None,
                cpu_balance_0_60=window(real,(t>=b)&(t<=b+60)) if cutoff>=b+60 else None,cpu_balance_140_200=window(real,(t>=b+140)&(t<=b+200)) if not problem else None,
                old_excess_mm=contraction(prev),cpu_excess_mm=contraction(real))

def main():
    substeps=int(sys.argv[1]) if len(sys.argv)>1 else 1
    assert substeps in (1,2)
    model.model.opt.timestep/=substeps
    model.steps*=substeps
    header=read(root/'calibration/measured_prefix.json')
    paths=[Path(r['path']) for r in header['train']+header['held']+[header['left_video_case']]]
    with np.load(root/'calibration/measured_prefix.npz') as raw:
        cases=[replay(p,i,raw) for i,p in enumerate(paths)]
    def summary(ids):
        out={}
        for k in ('old','cpu_same_duration','cpu_to_balance','cpu_balance_next_200','cpu_balance_0_60','cpu_balance_140_200'):
            valid=[i for i in ids if cases[i][k] is not None]
            if not valid:
                out[k]=None
                continue
            err=np.array([cases[i][k]['axle_rmse_mm'] for i in valid])
            pitch=np.array([cases[i][k]['pitch_rmse_deg'] for i in valid])
            out[k]=dict(n=len(valid),mean_axle_rmse_mm=float(err.mean()),mean_by_side_mm=err.mean(0).tolist(),
                        worst_case_mean_axle_mm=float(err.mean(1).max()),mean_pitch_rmse_deg=float(pitch.mean()))
        out['improved_on_same_duration']=sum(1 for i in ids if np.mean(cases[i]['old']['axle_rmse_mm'])>np.mean(cases[i]['cpu_same_duration']['axle_rmse_mm']))
        for k in ('old_excess_mm','cpu_excess_mm'):
            out[k]={str(t):np.median([cases[i][k][str(t)] for i in ids],0).tolist() for t in (40,70,100,150)}
        return out
    data=dict(physics=digest,side_order=['right','left'],command='Recorded CAN TX held at fixed 2 ms native steps, no parameter change',
              comparison='Motion interpolated by elapsed control_us vs t_ms, anchored separately at the same first nonzero control row. Cross-device absolute offset unresolved. Open-loop prefix plus tail, not a reset at balance.',
              held6=summary(HELD),held8=summary((*HELD,*VIDEOS)),tune5=summary(TUNE),cases=cases)
    baseline=read(HERE.parent/'real_replay/timing_trial.json')['motion']['baseline']['summary']['mean_axle_rmse_mm']
    data['old_reproduction_error_mm']=float(data['held8']['old']['mean_axle_rmse_mm']-baseline)
    data['integration_dt_s']=model.model.opt.timestep
    data['unstable_cases']=[r['id'] for r in cases if r['problem']]
    write(HERE/('clock_replay.json' if substeps==1 else 'clock_replay_halfstep.json'),data)
    print(data['held8'],data['held6']['cpu_excess_mm'],data['old_reproduction_error_mm'],flush=True)

if __name__=='__main__':
    main()
