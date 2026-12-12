"""CPU-only regression tests and independent archived trajectory audit."""
from pathlib import Path
import unittest
from rise import test_framework,test_rollout,test_policy
from rise.assessment import audit
from rise.resume import commit
root=Path(__file__).resolve().parent/'whole_seated_prefix_audit_cuda/standing_campaign/recovery12'
suite=unittest.defaultTestLoader.loadTestsFromModule(test_framework)
suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(test_rollout))
suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(test_policy))
result=unittest.TextTestRunner(verbosity=2).run(suite)
if not result.wasSuccessful():raise SystemExit(1)
for key in ('Single02','Single12','Mix1'):
    path=root/('confirmRobust'+key)
    report=audit(path,randomized=(key=='Mix1'))
    commit(path/'independent_audit.json',report)
    print(key,report['episodes'],flush=True)
