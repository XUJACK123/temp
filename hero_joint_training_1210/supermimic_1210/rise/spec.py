"""One source for episode limits and randomisation. Independent of Torch, Warp and policy code."""
from dataclasses import dataclass
from enum import IntEnum
import numpy as np

class Axis(IntEnum):
    FLOOR=0
    TYRE=1
    JOINT=2
    GAIN=3
    DELAY_MS=4
    POSE=5
    IMU=6
    WHEEL_RATE_SERVO=7

@dataclass(frozen=True)
class Contract:
    duration_ms:int=15000
    control_ms:int=10
    steps_per_hold:int=500
    batch:int=540
    required:int=432
    damping_ms:float=1.
    @property
    def steps(self):
        return self.duration_ms//self.control_ms
    def accepts(self,totals):
        return len(totals)==2 and all(n==self.batch and self.required<=k<=n for n,k in totals)

SPEC=Contract()
DEFAULT=np.array([1.,1.,1.,1.,0.,0.,0.,0.])
WIDTH=np.array([.15,.15,.10,.05,2.,1.,1.,1.])
DEFAULT.flags.writeable=False
WIDTH.flags.writeable=False

def mixed(n,rng):
    if n<=0 or n%27:raise ValueError('Need an equal number of resets in each of 27 cells')
    u=rng.random((n,len(Axis)))
    cells=np.repeat(np.arange(9),n//27)
    for seat in range(3):
        ix=rng.permutation(cells)
        u[seat::3,Axis.FLOOR]=(ix//3+u[seat::3,Axis.FLOOR])/3
        u[seat::3,Axis.TYRE]=(ix%3+u[seat::3,Axis.TYRE])/3
    u[:,:4]=2*u[:,:4]-1
    u[:,Axis.DELAY_MS]=rng.choice([0.,1.],n)
    u[:,Axis.IMU]=1
    u[:,Axis.WHEEL_RATE_SERVO]=0
    return DEFAULT+WIDTH*u

def check_grid(par,seat):
    n=len(par)
    if par.shape!=(n,len(Axis)) or n<=0 or n%27 or not np.isfinite(par).all():
        raise ValueError('Invalid grid')
    if not np.array_equal(seat,np.arange(n)%3):
        raise ValueError('Seat order changed')
    v=(par-DEFAULT)/WIDTH
    if np.any(abs(v[:,:4])>1.0000001) or np.any((v[:,5]<0)|(v[:,5]>1)):
        raise ValueError('Out of domain')
    if not (np.isin(par[:,4],[0,2]).all() and (par[:,6]==1).all() and (par[:,7]==0).all()):
        raise ValueError('Incorrect delay, IMU or wheel interface')
    bins=np.floor((par[:,:2]-.85)/.1).astype(int)
    if not ((bins>=0)&(bins<3)).all():raise ValueError('Friction bin overflow')
    cells=9*seat+3*bins[:,0]+bins[:,1]
    if not (np.bincount(cells,minlength=27)==n//27).all():
        raise ValueError('Unbalanced seats or friction')
    return cells

def dev_batch(n,seed):
    p=mixed(n,np.random.default_rng(seed))
    p[np.arange(n)%9<3]=DEFAULT
    return p
