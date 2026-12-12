"""Fit cross-date current replays without using the long November 27 trial for selection."""
import itertools
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch

import isolate_bilateral_release_1128 as iso
from calibrate_supported_knee import RUNS, audit, digest, hardware, load_dense, replay
from check_support_transfer_1128 import configure
from fit_guide_and_spring_1128 import older_cases
from register_support_camera_1128 import OUT
from screen_wheel_support_1128 import until
from test_transfer_geometry_1128 import environment


def coherent_old():
    directory=next(RUNS.glob("*1122_152653"))
    hw=hardware(str(directory))
    path=directory/"coherent_trace/result.json"
    rows=[r for r in json.loads(path.read_bytes())["samples"] if r["mode"]==3]
    ms=np.array([r["tick"]-hw["origin"] for r in rows])
    np.testing.assert_array_equal(ms,2*np.arange(len(ms)))
    q=np.array([r["q"] for r in rows])
    feedback=np.array([r["feedback"] for r in rows])
    np.testing.assert_allclose(feedback[:200],hw["current"][:200],atol=1.e-5)
    np.testing.assert_allclose(q[:200],hw["q"][:200],atol=1.e-5)
    gravity=np.array([r["gravity"] for r in rows])
    pitch=np.degrees(np.arcsin(np.clip(gravity[:,0]/np.linalg.norm(gravity,axis=1),-1,1)))
    np.testing.assert_allclose(pitch[:200],hw["pitch"][:200],atol=.001)
    torque=np.array([r["torque"] for r in rows])
    np.testing.assert_allclose(torque[:200],hw["torque"][:200],atol=1.e-5)
    return dict(hw,ms=ms,q=q,current=feedback,pitch=pitch,torque=torque,trace_sha=digest(path))


def measurements(hw,sim):
    joint=np.degrees((sim["q"]-sim["q"][0])-(hw["q"]-hw["q"][0]))
    pitch=sim["pitch"]-hw["pitch"]
    rms=np.sqrt(np.mean(np.column_stack((joint,pitch))**2,axis=0))
    late=hw["ms"]>=398
    knee=np.max(abs((joint[late]-joint[199])[:,[1,4]]),axis=0)
    wheel=(joint[-1]-joint[199])[[2,5]]
    return dict(rms_deg=rms.tolist(),peak_knee_from398_deg=knee.tolist(),
                end_wheel_error_from398_deg=wheel.tolist(),spring_invalid=int(sim["spring_invalid_steps"]))


def components(row):
    return np.r_[row["rms_deg"],row["peak_knee_from398_deg"],np.abs(row["end_wheel_error_from398_deg"])]


def inspect(case,hw):
    x,j,armature,gain=case
    with iso.plant((16., "R", 1., .75, armature,gain)) as parent:
        model=environment(parent,(x,j,0,.05,False,0))
        return measurements(hw,replay(model,hw,feedback=True))


def train(case):
    rows=[inspect(case,h) for h in FIT]
    ratio=np.stack([components(r) for r in rows])/SCALE
    loss=.5*np.mean(ratio)+.5*np.max(ratio)
    return dict(case=case,fit=rows,loss=float(loss),eligible=not any(r["spring_invalid"] for r in rows))


def validate(name,case,hw_extra):
    from contextlib import nullcontext
    if case is None:
        ctx=nullcontext(BASE)
    else:
        x,j,rotor,gain=case
        ctx=iso.plant((16., "R", 1., .75, rotor,gain))
    result={}
    with ctx as parent:
        b=parent if case is None else environment(parent,(x,j,0,.05,False,0))
        for key,hw in hw_extra.items():
            sim=replay(b,hw,feedback=True)
            if len(hw["ms"])>200:
                m=measurements(hw,sim)
                for t in (524,598,650,744):
                    if t<=hw["ms"][-1]:
                        m[f"travel_from398_at{t}"]=np.degrees(sim["q"][t//2]-sim["q"][199]).tolist()
            else:
                resid=np.degrees((sim["q"]-sim["q"][0])-(hw["q"]-hw["q"][0]))
                m={"rms_deg":np.sqrt(np.mean(np.column_stack((resid,sim["pitch"]-hw["pitch"]))**2,axis=0)).tolist(),
                   "spring_invalid":int(sim["spring_invalid_steps"])}
            result[key]=m
    return name,result


def main():
    global BASE,FIT,SCALE
    BASE=configure()
    FIT=[until(load_dense("222642"),524),until(coherent_old(),598)]
    previous=(0,1.,.002,.65)
    first_trial=(20,1.75,.002,.65)
    # Degrees of error. Floors avoid magnifying subdegree changes in the stationary 22 Nov trial.
    floors=[3,2,10,3,3,10,2,2,3,10,10]
    SCALE=np.maximum(np.stack([components(inspect(previous,h)) for h in FIT]),floors)
    cases=list(itertools.product((0,10,20,30,40),(1.,1.35,1.75,2.10),(.002,.0035,.0045),(.65,.82,1.)))
    with multiprocessing.get_context("fork").Pool(6) as pool:
        rows=pool.map(train,cases)
    primary=min((r for r in rows if r["eligible"]),key=lambda r:r["loss"])
    print("frozen selection",primary["case"],primary["loss"],flush=True)
    # Compare against the V2 plant and prior diagnostic, as well as the candidate selected on 22:26 alone.
    arms=dict(v2=None,previous=previous,first_trial=first_trial,cross_date=primary["case"])
    extra=dict(older_cases())
    extra["222642_fit"]=FIT[0]
    extra["152653_fit"]=FIT[1]
    extra["223449_long"]=load_dense("223449")
    val=dict(validate(label,case,extra) for label,case in arms.items())
    description=dict(axes=["RH","RK","RW","LH","LK","LW","pitch"],fit_sha=[h["trace_sha"] for h in FIT],
        model_sha=digest(audit.MODEL),cases=len(cases),parameter_order=["com_x_delta_mm","trunk_inertia_scale",
        "wheel_armature_kg_m2","wheel_feedback_gain_scale"],scale=SCALE.tolist(),all=rows,arms=arms,validation=val,
        check_intervals={tag:[int(h["ms"][0]),int(h["ms"][-1])] for tag,h in extra.items()},
        long_field_travel={t:np.degrees(extra["223449_long"]["q"][t//2]-extra["223449_long"]["q"][199]).tolist()
                           for t in (524,598,650,744)})
    (OUT/"cross_date_transfer_selection.json").write_text(json.dumps(description,allow_nan=False)+"\n")
    for name in arms:
        d=val[name]["223449_long"]
        print(name,"long rms",np.round(d["rms_deg"],1),"knees",np.round(np.array(d["travel_from398_at744"])[[1,4]],1),
              "old wheels at598",np.round(np.array(val[name]["152653_fit"]["travel_from398_at598"])[[2,5]],1),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():main()
