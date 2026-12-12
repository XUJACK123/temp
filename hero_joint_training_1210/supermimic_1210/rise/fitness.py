"""Objective functions do not mutate policy weights or simulator state."""
import numpy as np
from robust12_reward import evaluate

def train_scores(s,pos,cmd,hubs,n,m,focus):
    val,span,terms=evaluate(s,pos,cmd,hubs)
    if not np.isfinite(val).all(): raise ArithmeticError('invalid fitness')
    score=val.reshape(n,m)
    span=span.reshape(n,m)
    guard=(s[:,:,2]>0).any(1).reshape(n,m)
    ok=(span>=100)&~guard
    # Score real counterfactual continuations from the matching full prefixes.
    # Every branch runs from frame zero to retain all estimator, driver and command state.
    fail=~ok[:,0];good=~fail
    weights=np.full(n,.50 if focus else .70)
    weights+=fail*(.25 if focus else .20)/max(fail.mean(),1/n)
    weights+=good*(.15 if focus else 0)/max(good.mean(),1/n)
    # Anchor stable trajectories by preserving the commanded action after t=3s.
    act=cmd.reshape(n,m,*cmd.shape[1:])
    imitation=np.minimum(1.,np.mean(abs(act[:,:,0:145]-act[:,0:1,0:145]),axis=(2,3))/.10)
    steady=np.minimum(1.,np.mean(abs(act[:,:,300:]-act[:,0:1,300:]),axis=(2,3))/.08)
    advantage=score-score[:,0:1]
    quality=advantage*weights[:,None]-.15*imitation*good[:,None]
    quality+=.10*(advantage-steady)*good[:,None]/max(good.mean(),1/n)
    families=np.stack([quality[j::3].mean(0) for j in range(3)])
    merit=.80*families.mean(0)+.20*families.min(0)
    return merit,dict(returns=score,span=span,guard=guard,merit=merit,weights=weights,
          success=ok.sum(0),standing5=((span>=500)&~guard).sum(0),**terms)
