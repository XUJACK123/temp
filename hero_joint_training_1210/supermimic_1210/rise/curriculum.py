"""Parameter sampling for each physical training stage."""
import numpy as np
from .spec import mixed,DEFAULT

def distribution(mode,n,rng):
    p=np.tile(DEFAULT,(n,1))
    u=rng.permutation(n)
    if mode=='Focus':
        # 70% standard plus equally weighted gain, delay and tyre stresses.
        k=round(.10*n)
        p[u[:k],3]+=rng.choice([-1,1],k)*rng.uniform(.025,.05,k)
        p[u[k:2*k],4]=2.
        p[u[2*k:3*k],1]+=rng.choice([-1,1],k)*rng.uniform(.075,.15,k)
    elif mode=='Light':
        k=round(.30*n)
        p[u[:k],:2]+=rng.uniform(-.05,.05,(k,2))
        p[u[:k],5]=rng.uniform(0,.5,k)
    elif mode in ('Gain','Delay','Tyre','Joint','Full'):
        k=round((.20 if mode=='Full' else .50)*n)
        a=u[:k]
        for i,j in enumerate(a):
            key=rng.choice(['Gain','Delay','Tyre','Joint']) if mode=='Full' else mode
            dim,extent=dict(Gain=(3,.05),Delay=(4,2.),Tyre=(1,.15),Joint=(2,.10))[key]
            p[j,dim]+=extent*(1 if key=='Delay' else rng.uniform(-1,1))
        l=round((.60 if mode=='Full' else .10)*n)
        p[u[k:k+l]]=mixed(n,rng)[:l]
    else: raise ValueError(mode)
    return p
