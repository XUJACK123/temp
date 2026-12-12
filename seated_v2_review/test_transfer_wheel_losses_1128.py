"""Check a shared passive wheel transmission across the 22 and 27 November episodes."""
import itertools
import json
import multiprocessing
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

import isolate_bilateral_release_1128 as iso
from calibrate_supported_knee import audit,digest,load_dense,replay
from check_support_transfer_1128 import configure
from contact_replay import Plant
from register_support_camera_1128 import OUT
from screen_wheel_support_1128 import until
from test_transfer_geometry_1128 import environment
from validate_transfer_inertia_1128 import coherent_old, components, measurements


@contextmanager
def passive(eta):
    original=Plant.effort
    def effort(self,q,qd,motor,**kwargs):
        torque,bad=original(self,q,qd,motor,**kwargs)
        current=motor[:,[2,5]]
        speed=qd[:,[2,5]]
        # A current-proportional loss always opposes wheel motion. Full-load motoring and
        # backdriving have reciprocal efficiencies. At rest the smooth friction term is zero.
        direction=torch.tanh(speed/.5)
        mode=.5+.5*torch.tanh(current*speed/.15)
        factor=(1-eta)*mode+(1/eta-1)*(1-mode)
        torque[:,[2,5]]-=factor*current.abs()*direction
        return torque,bad
    with patch.object(Plant,"effort",effort):yield


@contextmanager
def plant(case):
    x,j,arm,g,eta=case
    with iso.plant((16.,"R",1.,.75,arm,g)) as b, passive(eta):
        yield environment(b,(x,j,0,.05,False,0))


def select_measurement(hw,sim):
    row=measurements(hw,sim)
    return row


def evaluate(case):
    with plant(case) as b:
        rows=[select_measurement(hw,replay(b,hw,feedback=True)) for hw in FIT]
    ratios=np.array([components(r) for r in rows])/SCALE
    return dict(case=case,fit=rows,eligible=not any(r["spring_invalid"] for r in rows),
                score=float(.5*ratios.mean()+.5*ratios.max()))


def main():
    global FIT,SCALE
    base=configure()
    old=coherent_old()
    FIT=[until(load_dense("222642"),524),until(old,598)]
    long=load_dense("223449")
    controls=json.loads((OUT/"cross_date_transfer_selection.json").read_bytes())
    SCALE=np.array(controls["scale"])
    dataset={}
    gains=np.array(base["nominal_nm_per_feedback_amp"])
    for h in [*FIT,long]:
        work=h["current"][:,[2,5]]*gains[[2,5]]*np.gradient(h["q"][:,[2,5]],.002,axis=0)
        hist={}
        for a,z in ((200,398),(398,524),(524,598),(598,744)):
            if z>h["ms"][-1]:continue
            mask=(h["ms"]>=a)&(h["ms"]<z)
            p=work[mask]
            hist[f"{a}-{z}"]=dict(positive_J=(p.clip(min=0).sum(axis=0)*.002).tolist(),
                                   negative_J=(p.clip(max=0).sum(axis=0)*.002).tolist())
        dataset[h["trace_sha"]]=hist
    # Mass/COM pairs include the separate first-trial and cross-date choices as anchors.
    cases=[(*body,arm,gain,eta) for body,arm,gain,eta in itertools.product(
        ((0,1.),(10,1.35),(10,1.75),(20,1.35),(20,1.75),(30,1.75)),
        (.002,.0035),(.65,.82,1.),(.65,.8,.9,1.))]
    with multiprocessing.get_context("fork").Pool(5) as pool:
        rows=pool.map(evaluate,cases)
    eligible=[r for r in rows if r["eligible"]]
    best=min(eligible,key=lambda r:r["score"])
    unity=min((r for r in eligible if r["case"][-1]==1.),key=lambda r:r["score"])
    fixedbody=min((r for r in eligible if r["case"][:2]==(20,1.75)),key=lambda r:r["score"])
    arms=dict(best=best,matched_no_loss=unity,best_at_first_trial_body=fixedbody)
    checks={}
    for name,choice in arms.items():
        with plant(choice["case"]) as b:
            s=replay(b,long,feedback=True)
        checks[name]=dict(metrics=measurements(long,s),delta_744=np.degrees(s["q"][372]-s["q"][199]).tolist())
        print(name,choice["case"],round(choice["score"],3),np.round(checks[name]["metrics"]["rms_deg"],1),
              "knees",np.round(np.array(checks[name]["delta_744"])[[1,4]],1),flush=True)
    # This equality tests both wheel axes and verifies that the loss-only wrapper restores the parent.
    reference=next(r for r in controls["all"] if r["case"]==list(unity["case"][:-1]))
    for a,b in zip(reference["fit"],unity["fit"]):
        np.testing.assert_allclose(components(a),components(b),rtol=1e-5,atol=.001)
    out=dict(model_sha=digest(audit.MODEL),parameters=["com_dx_mm","body_inertia_scale","armature","feedback_gain","efficiency"],
             measured_power_integrals=dataset,choices=arms,all=rows,long_validation=checks,fit_hash=[h["trace_sha"] for h in FIT])
    (OUT/"quadrant_wheel_loss_transfer.json").write_text(json.dumps(out,allow_nan=False)+"\n")


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():main()
