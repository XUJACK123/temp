"""Test whether the right-only correction has a full-window operating point; reserve a sparse field repetition."""
import itertools
import json
import multiprocessing
from unittest.mock import patch

import numpy as np
import torch

import calibrate_knee_release_1128 as barrier
import isolate_bilateral_release_1128 as isolate
import verify_release_and_wheels_1128 as compare_wheels
from calibrate_supported_knee import audit,load_dense,replay
from fit_guide_and_spring_1128 import BENCH_DIR
from register_support_camera_1128 import OUT
from screen_wheel_support_1128 import compare,until


def stats(sim,h,lo=398):
    obs=np.degrees(h["q"]-h["q"][lo//2])
    predicted=np.degrees(sim["q"]-sim["q"][lo//2])
    err=predicted-obs
    mask=h["ms"]>=lo
    return dict(right_knee_abs_max_deg=float(abs(err[mask,1]).max()),
                left_knee_abs_max_deg=float(abs(err[mask,4]).max()),
                rms_full=np.sqrt(np.mean((np.degrees((sim["q"]-sim["q"][0])-(h["q"]-h["q"][0])))**2,axis=0)).tolist(),
                late_rms=np.sqrt(np.mean(err[mask]**2,axis=0)).tolist(),
                late_pitch_rms=float(np.sqrt(np.mean((sim["pitch"][mask]-h["pitch"][mask])**2))),
                delta_744=predicted[372].tolist(),delta_598=predicted[299].tolist())


def screen(p):
    with isolate.plant(p) as b:
        sim=replay(b,TRAIN,feedback=True)
        m=compare(TRAIN,sim)
    return dict(params=p,**m)


def later(row):
    p=row["params"]
    with isolate.plant(p) as b:
        early=compare_wheels.historic_current(b,HISTORY[AUX],AUX)
        obs=np.array(HISTORY[AUX]["late"]["travel_deg"])[[1,4]]
        e=max(np.max(np.abs(np.asarray(v)[[1,4]]-obs)) for v in early.values())
        price=float(max(row["knee_abs_error"])/5+e/10+
            .6*np.array(row["rms"])[[4,5]]@np.reciprocal(BASE_RMS[[4,5]]))
        s=replay(b,SECOND,feedback=True)
    return dict(params=p,selection_cost=price,auxiliary_reference=obs.tolist(),auxiliary=early,
                validation=stats(s,SECOND),spring_bad=s["spring_invalid_steps"])


def main():
    global TRAIN,SECOND,BASE_RMS,HISTORY,AUX
    base=barrier.BASE=isolate.BASE=json.loads(audit.MODEL.read_bytes())
    _,isolate.ANCHORS=barrier.old_anchors()
    eq=json.loads((OUT/"bilateral_bench_generalization.json").read_bytes())["bench_fit"]
    isolate.Q0=np.array(eq["signed_q0_rad"]);isolate.TORQUE=np.array(eq["known_net_in_extension_nm"]);isolate.STIFF=eq["stiffness"]
    TRAIN=until(load_dense("222642"),524)
    SECOND=load_dense("223449")
    BASE_RMS=np.maximum(np.array(compare(TRAIN,replay(base,TRAIN,feedback=True))["rms"]),1.)
    HISTORY=compare_wheels.HISTORY=json.loads((OUT/"cross_date_seated_windows.json").read_bytes())["cases"]
    AUX=next(k for k in HISTORY if k.endswith("214145"))
    # Extend the shared wheel gain only between previously screened values. Encoder directions stay fixed.
    conditions=list(itertools.product((12.,16.,20.),["R"],[1.],(.55,.75,.95),(.002,.0045,.008),(.65,.80,.90,1.)))
    with multiprocessing.get_context("fork").Pool(6) as pool:
        rows=pool.map(screen,conditions)
        ok=[r for r in rows if not r["spring_excursions"]]
        # Preserve diverse early fits, one per drive gain and inertia, selected on 22:26 only.
        short=[]
        for j,g in itertools.product((.002,.0045,.008),(.65,.80,.90,1.)):
            batch=[r for r in ok if r["params"][-2:]==(j,g)]
            short+=sorted(batch,key=lambda r:max(r["knee_abs_error"])/5+.5*np.mean(np.array(r["rms"])/BASE_RMS))[:3]
        validation=pool.map(later,short)
    frozen=min(validation,key=lambda r:r["selection_cost"])
    # Descriptive ceiling on a repeatedly inspected trial. Explicitly do not use this as independent evidence.
    ref=stats(replay(base,SECOND,feedback=True),SECOND)
    def posterior(r):
        v=r["validation"]
        return max(v["right_knee_abs_max_deg"]/5,v["left_knee_abs_max_deg"]/10,
                   v["rms_full"][2]/max(1,ref["rms_full"][2]),v["late_pitch_rms"]/max(1,ref["late_pitch_rms"]))
    ceiling=min(validation,key=posterior)
    raw=json.loads((BENCH_DIR/"trial.json").read_bytes())["samples"]
    compare_wheels.T0=next(r["tick"] for r in raw if r["mode"]==3)
    compare_wheels.BENCH=[r for r in raw if compare_wheels.T0-100<=r["tick"]<=compare_wheels.T0+600]
    with patch.object(compare_wheels,"plant",isolate.plant):
        detail={name:compare_wheels.validation(r["params"]) for name,r in (("frozen",frozen),("descriptive_only",ceiling))}
    out=dict(train_hash=TRAIN["trace_sha"],second_hash=SECOND["trace_sha"],early_score_trial=AUX,
             check_only_repeat=next(k for k in HISTORY if k.endswith("214945")),
             early=rows,second=validation,frozen=frozen,descriptive_only=ceiling,
             descriptive_max_normalized_error=posterior(ceiling),detail=detail,v2=ref)
    (OUT/"full_window_right_release.json").write_text(json.dumps(out,allow_nan=False)+"\n")
    for n,r in (("selected without 223449",frozen),("best retrospectively",ceiling)):
        v=r["validation"]
        print(n,r["params"],"worst RK/LK",np.round([v["right_knee_abs_max_deg"],v["left_knee_abs_max_deg"]],2),
              "end",np.round(np.array(v["delta_744"])[[1,4]],1),"RW rms",round(v["rms_full"][2],1),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.inference_mode(): main()
