"""Interface tests with deterministic board frames, plus real saved-batch invariants."""
from types import SimpleNamespace
from pathlib import Path
from contextlib import nullcontext
from tempfile import TemporaryDirectory
import unittest
import torch
import numpy as np
from .rollout import rollout
from .spec import mixed
from .fitness import train_scores

class Fixture:
    def __init__(self):
        self.n=3
        self.history=torch.zeros((3,5,32))
        self.done=torch.zeros(3,dtype=torch.bool)
        self.folded=torch.ones_like(self.done)
        self.deep_folded=self.done.clone()
        self.e=SimpleNamespace(qpos=torch.zeros(3,13),phase=torch.ones(3),pressure_limited=self.done,
                                wheel_plant=SimpleNamespace(geom_pos=torch.zeros((3,2,3)),wheels=[0,1]))
        self.t=0
    def physics(self):return nullcontext()
    def advance(self,action):
        assert action.shape==(3,6)
        self.t+=1
        self.history[:,-1,0]=self.t
    @property
    def env(self):return self
    class SupportTrace:
        def __init__(self,path):
            path.mkdir()
            self.samples=[]
        def begin(self,env):pass
        def sample(self,env,live):
            z=torch.zeros(3,15)
            z[:,0]=env.t*10
            z[:,1]=live
            z[:,3]=150
            z[:,8:10]=.40
            z[:,14]=1
            self.samples.append(z)
    def step(self,h):
        assert h.shape==(3,5,32)
        assert torch.all(h[:,-1,0]==self.t)
        return torch.zeros(3,6)

class Runtime(unittest.TestCase):
    def test_probe_only_varies_listed_factors(self):
        from .probe import design
        from .spec import DEFAULT,check_grid
        labels,p=design(12345)
        self.assertEqual(p.shape,(1944,8))
        x=p.reshape(216,len(labels),8)
        for j,axes in enumerate([[],[0,1,5],[1],[3],[4],[2],[5],[6]]):
            self.assertEqual(np.flatnonzero((x[:,j]!=DEFAULT).any(0)).tolist(),axes)
        check_grid(x[:,-1],np.arange(216)%3)

    def test_evaluation_and_training_same_integration(self):
        with TemporaryDirectory() as tmp:
            a,b=Fixture(),Fixture()
            x=rollout(a,a,a,Path(tmp)/'a',steps=500)
            y=rollout(b,b,b,Path(tmp)/'b',steps=500,save=True)
            np.testing.assert_array_equal(x.samples,y.samples)
            np.testing.assert_array_equal(x.commands,y.commands[:,:350])
            self.assertEqual(x.samples.shape,(3,501,15))
            self.assertEqual(y.commands.shape,(3,500,6))
            _,detail=train_scores(x.samples,x.xy,x.commands,x.hubs,3,1,True)
            self.assertEqual(int(detail['standing5'][0]),3)
    def test_budget_stop_produces_no_result(self):
        with TemporaryDirectory() as tmp:
            a=Fixture()
            self.assertIsNone(rollout(a,a,a,Path(tmp)/'a',steps=501,stop=lambda t:t==10))
            self.assertEqual(a.t,10)
            self.assertFalse((Path(tmp)/'motion.npz').exists())
    def test_heldout_mixed_draws_unchanged(self):
        root=Path(__file__).resolve().parents[1]/'whole_seated_prefix_audit_cuda/standing_campaign/recovery12'
        with np.load(root/'confirmRobustMix1/setup.npz') as f:
            np.testing.assert_array_equal(f['params'],mixed(540,np.random.default_rng(674572)))
