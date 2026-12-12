"""Check the handoff in place without running an optimization or touching the live outputs."""
from pathlib import Path
import sys, os, json, hashlib, tempfile, unittest
root=Path(__file__).resolve().parent
B=root/'hero_joint_training_1210/supermimic_1210'
D=root/'seated_v2_review'
R=B/'whole_seated_prefix_audit_cuda/standing_campaign/recovery12'
os.environ['WHEELLEG_DATA_ROOT']=str(root/'data')
os.environ['HERO_SOURCE']=str(D)
sys.path[:0]=[str(p) for p in [B,D,root/'runtime/runs/fudan_server_migration_1204/fudan_tail_first_20261204',root/'runtime/ref_document/fifty_mujoco/src']]
from rise.assessment import digest,audit
from rise.resume import read
from rise import test_framework,test_rollout,test_policy
import torch
def verify():
    f=R/'confirmRobustTrainFocus2'
    result=read(f/'verified_selection.json')
    frozen=R/'confirmRobustReal1/frozen_simulation_chunked.json'
    assert digest(frozen)==result['simulation']
    cfg=read(frozen)
    for name,h in cfg['source'].items():
        p=Path(name)
        actual=(B if p.parent.name==B.name else D)/p.name
        assert digest(actual)==h,actual
    assert digest(D/'results/hero_fold_1207/motor_envelope_1208/candidate_frozen/wheel_plant.json')==cfg['physics']
    for name,h in cfg['evidence'].items():
        assert any(p.is_file() and digest(p)==h for p in [frozen.parent/name,R/'confirmRobustProbe1'/name,B/'repeatability_1211/balance_tail_audit_1212/segment_check'/name]),name
    for k,h in result['source'].items():assert digest(f/(k+'.pt'))==h
    assert result['selected']=='minute_10'
    model=root/'models/Focus2_best_10min.pt'
    assert digest(model)==result['source'][result['selected']]
    for p in sorted((root/'models').glob('*.pt')):
        ck=torch.load(p,map_location='cpu',weights_only=True)
        print(p.name,len(ck),'keys')
        if p==model:
            assert ck['simulation']==result['simulation'] and ck['minute']==10
            assert ck['policy_code']==digest(B/'robust12_policy.py')
            assert ck['response_code']==digest(B/'robust12_id.py')
            assert ck['reference']==digest(root/'models/rise206.pt')==cfg['controller']
            print(ck['format'],len(ck['policy']),'feedback parameters')
    from board_field_env import setup
    import full_env
    assert full_env.BACK.is_relative_to(root)
    with tempfile.TemporaryDirectory() as tmp:
        setup(D/'results/hero_fold_1207/motor_envelope_1208/candidate_frozen',Path(tmp))
        print('Simulation factory initialized')
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m) for m in (test_framework,test_rollout,test_policy))
    if not unittest.TextTestRunner().run(suite).wasSuccessful():raise SystemExit(1)
    for name in ('Single02','Single12','Mix1','EvalFocus2_1','EvalFocus2_2'):
        out=R/('confirmRobust'+name)
        check=audit(out,randomized=name=='Mix1')
        print(name,check['episodes'],{k:v['s5'] for k,v in check['counts'].items()} if name.startswith('Eval') else '')
        if name.startswith('Eval'):
            assert check['files']==result['audits'][int(name[-1])-1]
    print('PASS | offline checks only')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O')
    verify()
