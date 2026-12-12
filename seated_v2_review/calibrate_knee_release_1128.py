"""Test a local passive knee resistance around the extension posture observed in older runs."""
import hashlib
import json
import multiprocessing
from contextlib import contextmanager
from copy import deepcopy
from itertools import product
from unittest.mock import patch

import mujoco
import numpy as np
import torch

from calibrate_supported_knee import audit, load_dense, replay
from calibrate_unloaded_both_knees_1128 import fixture
from contact_replay import Plant, as_tensor
from fit_guide_and_spring_1128 import BENCH_DIR, older_cases
from fit_wheel_response_1128 import video_windows
from register_support_camera_1128 import OUT
from screen_wheel_support_1128 import compare, until


def old_anchors():
    """Motor-side angle minus modeled encoder compliance, during older held near-extension poses."""
    from calibrate_supported_knee import RUNS
    rows=[]
    for directory in sorted(RUNS.glob("history_getup*")):
        path=directory/"episode.json"
        if not path.is_file():
            continue
        samples=[r for r in json.loads(path.read_bytes())["samples"] if r["mode"]==3 and r["submitted_mask"]]
        if not samples:
            continue
        origin=samples[0]["tick_ms"]
        w=[r for r in samples if r["tick_ms"]-origin in (398,598)]
        if len(w)!=2:
            continue
        data=np.array([r["q_rad"] for r in w])
        if np.max(abs(data[1,[1,4]]-data[0,[1,4]]))>np.radians(2):
            continue
        m=np.array([r["feedback_drive_a"] for r in w])*BASE["nominal_nm_per_feedback_amp"]
        side=np.array([1.,-1.])
        delta=m*BASE["models"]["nominal"]["encoder_deflection_rad_per_nm"]
        beta=data[:,[1,4]]*side+np.pi/2
        psi=np.arctan2(np.sin(beta),.84+np.cos(beta))-.5*(delta[:,[1,4]]-delta[:,[0,3]])
        angle=-(psi+np.arcsin(.84*np.sin(psi))-np.pi/2)
        rows.append(dict(tag=directory.name,endpoints=angle.tolist(),mean=angle.mean(0).tolist()))
    assert len(rows)>=3
    return rows,np.median([r["mean"] for r in rows],axis=0)


def config(base,anchor,params):
    kind,peak,width,shift,common=params
    spec=base["models"]["nominal"]
    middle=np.full(2,np.mean(anchor)) if common else np.array(anchor)
    centre=middle+np.radians(shift)
    sigma=np.radians(width)
    b=deepcopy(base)
    eq=json.loads((OUT/"bilateral_bench_generalization.json").read_bytes())["bench_fit"]
    base_q=np.asarray(eq["signed_q0_rad"])
    soft_torque=np.asarray(eq["known_net_in_extension_nm"])
    if kind=="elastic":
        soft_torque=soft_torque+peak*np.exp(-.5*((-base_q-centre)/sigma)**2)
    b["models"]["nominal"]["knee_contact"]["signed_threshold_rad"]=(base_q-soft_torque/eq["stiffness"]).tolist()
    return b,centre,sigma


@contextmanager
def release(centre,sigma,kind,peak):
    if peak==0.:
        yield
        return
    if kind=="elastic":
        original=Plant.effort
        def effort(self,q,v,motor,**kwargs):
            tau,ex=original(self,q,v,motor,**kwargs)
            depth=-self.sign*q[:,self.knees]
            bell=torch.exp(-.5*((depth-q.new_tensor(centre))/sigma)**2)
            tau[:,self.knees]+=self.sign*peak*bell
            return tau,ex
        with patch.object(Plant,"effort",effort):
            yield
        return
    assert kind=="friction"
    step=mujoco.mj_step
    saved_model=ids=indices=None
    def advance(m,d,nstep=1):
        nonlocal saved_model,ids,indices
        if saved_model is not m:
            saved_model=m
            joints=[m.joint(k).id for k in ("rf1_Joint","lf1_Joint")]
            ids=m.jnt_dofadr[joints]
            indices=m.jnt_qposadr[joints]
        for _ in range(nstep):
            depth=d.qpos[indices]*np.array([-1.,1.])
            m.dof_frictionloss[ids]=3.5+peak*np.exp(-.5*((depth-centre)/sigma)**2)
            step(m,d)
    with patch.object(mujoco,"mj_step",advance):
        yield


def trial(params):
    b,c,sigma=config(BASE,ANCHOR,params)
    with release(c,sigma,*params[:2]):
        s=replay(b,FIRST,feedback=True)
    r=compare(FIRST,s)
    v=np.r_[r["rms"],r["knee_abs_error"]]/SCALE
    # A 3-degree absolute tolerance prevents near-zero baseline arm motion from dominating.
    # Scale left/right window targets equally instead of normalizing the large baseline right error away.
    field_deg=np.degrees(FIRST["q"][262,[1,4]]-FIRST["q"][199,[1,4]])
    target=np.mean(np.array(r["knee_abs_error"])/np.maximum(abs(field_deg)*.15,3.))
    total=(v[:4].mean()+v[4:7].mean()+target)/3.
    return dict(params=params,score=float(total),**r)


def main():
    global BASE,ANCHOR,FIRST,SCALE
    BASE=json.loads(audit.MODEL.read_bytes())
    anchors,ANCHOR=old_anchors()
    FIRST=until(load_dense("222642"),524)
    ref=compare(FIRST,replay(BASE,FIRST,feedback=True))
    SCALE=np.maximum(np.r_[ref["rms"],ref["knee_abs_error"]],[1.]*7+[3.,3.])
    zero=("elastic",0.,2.,0.,False)
    grid=[zero]+list(product(("elastic","friction"),(4.,8.,12.,16.,24.),(.7,2.,5.),(-1.5,0.,1.5),(False,True)))
    with multiprocessing.get_context("fork").Pool(6) as pool:
        fit=pool.map(trial,grid)
    eligible=[r for r in fit if not r["spring_excursions"]]
    selected={kind:min((r for r in eligible if r["params"][0]==kind and r["params"][1]),key=lambda r:r["score"])["params"]
              for kind in ("elastic","friction")}
    selected["bench_reference"]=zero
    hw=load_dense("223449")
    records=json.loads((BENCH_DIR/"trial.json").read_bytes())["samples"]
    origin=next(r["tick"] for r in records if r["mode"]==3)
    bench=[r for r in records if origin-100<=r["tick"]<=origin+600]
    check={}
    for label,par in selected.items():
        b,c,sigma=config(BASE,ANCHOR,par)
        with release(c,sigma,*par[:2]):
            s=replay(b,hw,feedback=True,contact=True)
            r=compare(until(hw,524),{**s,"q":s["q"][:263],"pitch":s["pitch"][:263]})
            r["video"]=video_windows(b,hw,s)
            r["fixture"]=fixture(b,bench,origin)["600"]
            r["old"]={}
            for tag,h in older_cases():
                ss=replay(b,h)
                err=np.degrees((ss["q"]-ss["q"][0])-(h["q"]-h["q"][0]))
                cols=np.c_[err[:,[0,1,3,4]],ss["pitch"]-h["pitch"],err[:,[2,5]]]
                r["old"][tag]=np.sqrt(np.mean(cols**2,axis=0)).tolist()
        check[label]=r
        print(label,par,"second",np.round(r["knee"],1),"pitch,wheel",np.round(r["rms"][4:6],1),flush=True)
    out=dict(older_anchors=anchors,centre_rad=ANCHOR.tolist(),fit=fit,selected=selected,check=check,
             fit_hash=FIRST["trace_sha"],check_hash=hw["trace_sha"],model_sha=hashlib.sha256(audit.MODEL.read_bytes()).hexdigest())
    (OUT/"knee_release_band.json").write_text(json.dumps(out,allow_nan=False)+"\n")


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        main()
