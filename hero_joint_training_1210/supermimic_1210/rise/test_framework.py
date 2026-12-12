"""Run from supermimic_1210 with python -B -m unittest rise.test_framework."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from .assessment import bounded,verdict
from .spec import mixed,check_grid,dev_batch
from .resume import update,population,restore,commit

class Scoring(unittest.TestCase):
    def setUp(self):
        self.z=np.zeros((501,15))
        self.z[:,0]=np.arange(501)*10
        self.z[:,[1,14]]=1
        self.z[:,3]=150
        self.z[:,8:10]=.40
        self.xy=np.zeros((501,2))
    def test_intervals(self):
        self.assertEqual(bounded(self.z,self.xy),(500,False))
        self.assertEqual(bounded(self.z[:-1],self.xy[:-1]),(499,False))
        self.z[100,0]+=1
        with self.assertRaises(ValueError):bounded(self.z,self.xy)
    def test_break(self):
        for ix,value in ((4,1),(5,1),(3,79),(8,.11),(11,.15),(12,.51),(14,0)):
            z=self.z.copy()
            z[250,ix]=value
            self.assertEqual(bounded(z,self.xy),(249,False))
        self.xy[200:,0]=.301
        self.assertEqual(bounded(self.z,self.xy),(199,False))
    def test_hard_loss_and_guard(self):
        self.z[0,[6,8]]=[9,.01]
        self.assertEqual(bounded(self.z,self.xy),(0,False))
        self.z[-1,2]=1
        self.assertTrue(bounded(self.z,self.xy)[1])
    def test_verdict(self):
        def item(seed,s5):return dict(seed=seed,counts={'frozen':dict(n=540,s5=s5)})
        self.assertTrue(verdict([item(1,432),item(2,432)])['passed'])
        self.assertFalse(verdict([item(1,500),item(2,431)])['passed'])
        with self.assertRaises(ValueError): verdict([item(1,520),item(1,520)])

class Scenario(unittest.TestCase):
    def test_grid(self):
        seat=np.arange(540)%3
        p=mixed(540,np.random.default_rng(101))
        self.assertTrue(np.all(np.bincount(check_grid(p,seat))==20))
        self.assertFalse(np.array_equal(p,mixed(540,np.random.default_rng(102))))
        p[:,1]=1
        with self.assertRaises(ValueError):check_grid(p,seat)
        with self.assertRaises(ValueError):check_grid(dev_batch(540,101),seat)
        with self.assertRaises(ValueError):mixed(1081,np.random.default_rng(0))
    def test_resume_detects_corruption(self):
        with TemporaryDirectory() as work:
            folder=Path(work)
            initial=np.array([0.,0.,0.])
            lo,hi=initial-1.,initial+1.
            sigma=np.array([.1,.2,.3])
            manifest=dict(center=initial,baseline=initial,sigma=sigma,low=lo,high=hi,seed=4,arms=8,poses=27)
            gen=np.random.default_rng(4)
            a=population(gen,8,initial,initial,initial,initial,sigma,lo,hi)
            p=mixed(27,gen)
            fitness=np.arange(8,dtype=float)
            center,scale,best=update(a,fitness,initial,sigma,sigma,lo,hi)
            d=folder/'iteration_001';d.mkdir()
            np.savez(d/'scores.npz',merit=fitness,candidates=a,params=p)
            row=dict(iteration=1,seed=5,merit=fitness.tolist(),center=center.tolist())
            commit(folder/'training.json',[row])
            g=np.random.default_rng(4)
            log,C,S,B=restore(folder,manifest,mixed,g)
            for x,y in zip((C,S,B),(center,scale,best)): np.testing.assert_array_equal(x,y)
            self.assertEqual(g.random(),gen.random())
            row['center'][0]+=.01
            commit(folder/'training.json',[row])
            with self.assertRaises(AssertionError):restore(folder,manifest,mixed,np.random.default_rng(4))
