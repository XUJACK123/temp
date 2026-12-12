"""Separate local knee resistance from its cross-body effects, strictly in replay."""
import itertools
import json
import multiprocessing
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

import calibrate_knee_release_1128 as barrier
import verify_release_and_wheels_1128 as validate
from calibrate_supported_knee import audit,load_dense,replay
from contact_replay import Plant
from fit_guide_and_spring_1128 import BENCH_DIR
from fit_wheel_response_1128 import candidate
from register_support_camera_1128 import OUT
from screen_wheel_support_1128 import compare,until


@contextmanager
def plant(par):
    amp,side_mode,left_fraction,mu,rotor,gain=par
    b=candidate(BASE,mu,rotor)
    b["nominal_nm_per_feedback_amp"]=(np.asarray(b["nominal_nm_per_feedback_amp"])*[1,1,gain,1,1,gain]).tolist()
    centres=ANCHORS+np.radians([1.,-3.])
    active=np.array([("R" in side_mode),("L" in side_mode)])
    peaks=amp*np.array([1.,left_fraction])*active
    sigma=np.radians(2.5)
    spec=b["models"]["nominal"]
    bench_threshold=Q0-(TORQUE+peaks*np.exp(-.5*((-Q0-centres)/sigma)**2))/STIFF
    # For a side without modification retain its original V2 stop.
    spec["knee_contact"]["signed_threshold_rad"]=np.where(active,bench_threshold,
        spec["knee_contact"]["signed_threshold_rad"]).tolist()
    original=Plant.effort
    def effort(self,q,v,motor,**kw):
        tau,bad=original(self,q,v,motor,**kw)
        bell=torch.exp(-.5*((-self.sign*q[:,self.knees]-q.new_tensor(centres))/sigma)**2)
        tau[:,self.knees]+=self.sign*q.new_tensor(peaks)*bell
        return tau,bad
    with patch.object(Plant,"effort",effort):
        yield b


def trial(p):
    with plant(p) as b:
        r=compare(FIRST,replay(b,FIRST,feedback=True))
    v=np.array(r["rms"])/SCALE
    return dict(params=p,score=float(max(r["knee_abs_error"])/5+.5*v.mean()+max(0.,v[4]-1.)+max(0.,v[5]-1.)),**r)


def main():
    global BASE,ANCHORS,Q0,TORQUE,STIFF,FIRST,SCALE
    BASE=barrier.BASE=json.loads(audit.MODEL.read_bytes())
    _,ANCHORS=barrier.old_anchors()
    bench=json.loads((OUT/"bilateral_bench_generalization.json").read_bytes())["bench_fit"]
    Q0=np.array(bench["signed_q0_rad"]);TORQUE=np.array(bench["known_net_in_extension_nm"]);STIFF=bench["stiffness"]
    FIRST=until(load_dense("222642"),524)
    SCALE=np.maximum(np.asarray(compare(FIRST,replay(BASE,FIRST,feedback=True))["rms"]),1.)
    wheels=list(itertools.product((.5,.75,1.),(.002,.0045,.008),(.65,1.,1.25)))
    params=[(p,side,l,*wh) for wh in wheels for p in (12.,16.,22.) for side,l in (("R",1),("L",1),("RL",1),("RL",.75))]
    params.extend((0.,"",1,*wh) for wh in wheels)
    with multiprocessing.get_context("fork").Pool(6) as pool:
        fits=pool.map(trial,params)
    winners={}
    for side,l in (("R",1),("L",1),("RL",1),("RL",.75),("",1)):
        ok=[r for r in fits if r["params"][1:3]==(side,l) and not r["spring_excursions"]]
        winners[f"screen_{side or 'none'}_{l}"]=min(ok,key=lambda r:r["score"])["params"]
    # Factorial paired comparison on identical wheel parameters.
    for side in ("R","L","RL",""):
        winners["factor_"+(side or "none")]=(16.,side,1.,.75,.002,.65)
    validate.HISTORY=json.loads((OUT/"cross_date_seated_windows.json").read_bytes())["cases"]
    raw=json.loads((BENCH_DIR/"trial.json").read_bytes())["samples"]
    validate.T0=next(r["tick"] for r in raw if r["mode"]==3)
    validate.BENCH=[r for r in raw if validate.T0-100<=r["tick"]<=validate.T0+600]
    unique=sorted(set(winners.values()))
    with patch.object(validate,"plant",plant):
        with multiprocessing.get_context("fork").Pool(5) as pool:
            checked=dict(zip(unique,pool.map(validate.validation,unique)))
    result={k:checked[p] for k,p in winners.items()}
    for k,r in result.items():
        print(k,r["params"],"524/598/744",np.round(r["knee"],1),*[np.round(np.array(r["travel"][t])[[1,4]],1) for t in (598,744)],flush=True)
    (OUT/"two_side_release_ablation.json").write_text(json.dumps(dict(fit_sha=FIRST["trace_sha"],fit=fits,check=result),allow_nan=False)+"\n")


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.inference_mode(): main()
