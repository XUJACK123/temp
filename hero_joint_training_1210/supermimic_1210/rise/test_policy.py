"""Simulation-independent compatibility checks of the extended board policy."""
import unittest
from unittest.mock import patch
from pathlib import Path
import torch
import numpy as np
from .policy import Tracking,Rising,reference,extend
from .spec import DEFAULT
from .curriculum import distribution

class Policy(unittest.TestCase):
    def test_legacy_is_exact_zero_correction(self):
        # Check the action map at every affected tick and both boundaries.
        obj=Tracking.__new__(Tracking)
        rng=torch.Generator().manual_seed(760154)
        obj.feedback_table=torch.zeros(8,12)
        obj.board_target=torch.rand((141,32),generator=rng)
        h=torch.rand((8,5,32),generator=rng)
        a=torch.rand((8,6),generator=rng)*2-1
        with patch.object(Rising,'step',return_value=a):
            for t in range(142):
                obj.t=t
                self.assertTrue(torch.equal(obj.step(h),a))
    def test_only_board_signals_and_saturation(self):
        obj=Tracking.__new__(Tracking)
        obj.feedback_table=torch.ones(3,12)
        obj.board_target=torch.zeros(141,32)
        h=torch.ones(3,5,32)
        with patch.object(Rising,'step',return_value=torch.full((3,6),.99)):
            for tick in range(141):
                obj.t=tick
                self.assertLessEqual(float(obj.step(h).abs().max()),1.)
    def test_reference_and_curriculum(self):
        root=Path(__file__).resolve().parents[1]/'whole_seated_prefix_audit_cuda/standing_campaign/recovery12'
        ref=reference(root)
        self.assertEqual(ref['episodes'],67)
        self.assertEqual(tuple(ref['target'].shape),(141,32))
        seed=11075
        p=distribution('Light',108,np.random.default_rng(seed))
        self.assertEqual(int((p==DEFAULT).all(1).sum()),76)
        self.assertTrue((np.abs(p[:,:2]-1)<=.05).all())
        base=np.zeros(18)
        a,std,lo,hi=extend(base,base.copy(),base.copy(),base.copy(),'Light')
        self.assertEqual(a.size,30)
        self.assertTrue((std[:24]==0).all())
        self.assertTrue((std[24:]>0).all())
        self.assertTrue((lo<=a).all() and (hi>=a).all())
