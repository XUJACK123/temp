"""Freeze the tested simulation variant and evaluation distribution before optimization."""
from pathlib import Path
from hashlib import sha256
import json
B=Path(__file__).resolve().parent
R=B/'whole_seated_prefix_audit_cuda/standing_campaign/recovery12'
S=B/'repeatability_1211/balance_tail_audit_1212/segment_check'
D=Path('/mnt/c/Users/xuyue/zhongzhuang-local/seated_v2_review')
def read(p):return json.loads(p.read_text())
def digest(p):return sha256(p.read_bytes()).hexdigest()
def freeze():
    out=R/'confirmRobustReal1'
    pkg=read(R/'confirmRobustPack1/archive.json')
    hist=read(out/'audit.json')
    warp=read(out/'warp.json')
    gpu=read(R/'confirmRobustProbe1/plant.json')
    old=read(S/'prefix400.json')
    damping=read(S/'damping1_audit.json')['paired_common']['0_1500']
    native=read(S/'work.json')['all13']
    frozen=D/'results/hero_fold_1207/motor_envelope_1208/candidate_frozen/wheel_plant.json'
    assert digest(frozen)==hist['physics']==warp['physics']==pkg['physics']==old['frozen_sha256']
    assert digest(R/'confirmRobustPack1/rise206.pt')==pkg['sha256']
    assert len(hist['records'])==len(warp['rows'])==len(gpu['gaps_mm'])==13
    assert not any(x['bad'] for x in warp['rows'])
    assert not any(x['original']['bad'] for x in hist['records'])
    assert max(abs(x) for y in gpu['gaps_mm'] for x in y)<.001
    assert abs(gpu['old_mm'][8][0]-11.75)<.01 and abs(gpu['old_mm'][8][1]+8.74)<.01
    assert not any(any(abs(x)>0 for x in v) for r in hist['records'] for v in r['speed'])
    baseline=old['held8']['ms2']['windows']['0_400']['axle_mm']
    for err in [hist['original'],dict(mean=warp['held8']['measured_mm'],worst=max(r['measured_mm'] for r in warp['rows']))]:
        assert err['mean']<=1.05*baseline['mean'] and err['worst']<=1.1*baseline['max']
    assert native['hold1']['first_4_ms']['net_positive']==0 and damping['ms1']['above_0_01_J_n']==0
    assert native['hold2']['first_4_ms']['net_positive']==13 and damping['base']['above_0_01_J_n']>0
    for k in ['tyre','floor','joint','gain','delay','velocity']:
        assert gpu['diff'][k]['wheel_speed']>0
    for i,mu in enumerate(gpu['mu_after']):
        assert gpu['mu_end'][i]==mu
    assert gpu['mu_after'][1][0]<gpu['mu'][0] and gpu['mu_after'][1][1:]==gpu['mu'][1:]
    assert gpu['mu_after'][2][0]==gpu['mu'][0] and gpu['mu_after'][2][1]<gpu['mu'][1]
    src=[D/k for k in ['board_field_env.py','train_hero_fold_1207.py','hero_fold_plant.py','wheel_brake_closed_loop.py',
         'coordination_target_control.py']]+[B/k for k in ['recovery12_substep.py','robust12.py','robust12_eval.py',
         'robust12_trials.py','standing_baseline.py','robust12_real.py','robust12_warp.py','whole_seated_observer.py']]
    spec=dict(physics=hist['physics'],controller=pkg['sha256'],source={str((Path('/mnt/c/Users/xuyue/OneDrive/文件/ChatGPT/zhongzhuang/hero_joint_training_1210/supermimic_1210')/p.name) if p.parent==B else p):digest(p) for p in src},
         evidence={p.name:digest(p) for p in (out/'audit.json',out/'warp.json',R/'confirmRobustProbe1/plant.json',S/'work.json',
                                             S/'damping1_audit.json',S/'prefix400.json')},
         ms=dict(physics=.5,damping=1.,motor=2.,board=10.,episode=15000),
         phase='seated_contraction only, measured CAN replay 0..400ms; later motion not validated on hardware',
         profile='retain 2ms baseline separately, no refit of physical parameters',
         axle_rmse_mm=dict(legacy=baseline['mean'],native=hist['original']['mean'],warp=warp['held8']['measured_mm'],
                           native_vs_warp=warp['held8']['cpu_gpu_mm']),
         pose='Equal weights of the 3 seat templates with original jitter, interpolate to one of 13 headings-corrected initial tuples, fraction U[0,1]',
         randomization=dict(floor=[.85,1.15],tyre=[.85,1.15],joint_dry_loss_and_plant=[.90,1.10],
             driver_gain=[.95,1.05],delay_discrete_ms=[0,2],initial_wheel_rad_s=[0,0],
             gyro='independent simulator noise plus empirical pre-enable 100ms mean, sampled per episode'),
         wheel_controller='legacy FoldTargets position feedback, explicitly not a speed command. Evaluate rate servo separately.',
         acceptance='2 new batches, 20 per seat x floor tertile x tyre tertile. At least 432/540 per batch. Full reset, no guard, 500 consecutive 10ms intervals satisfying standing_baseline.metrics.',
         limitations=['Engineering stress ranges, not estimates of field frequencies.',
                      'Known contact and numerical uncertainty. Historical cases are regression checks only.'])
    first=read(out/'frozen_simulation.json')
    assert all(first[k]==v for k,v in spec.items() if k!='source')
    assert [Path(k).name for k,v in spec['source'].items() if first['source'][k]!=v]==['robust12_trials.py']
    dest=out/'frozen_simulation_chunked.json'
    payload=json.dumps(spec,indent=2,sort_keys=True)+'\n'
    if dest.exists(): assert dest.read_text()==payload
    else: dest.write_text(payload)
    print(digest(dest))
    return digest(dest)
if __name__=='__main__': freeze()
