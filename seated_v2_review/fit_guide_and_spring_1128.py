"""Free, measured-input replay. Select on one log, then check video, bench and older runs."""
from copy import deepcopy
from itertools import product
import hashlib
import json
import multiprocessing

import numpy as np
import torch

from calibrate_supported_knee import audit, load_dense, replay, hardware, RUNS
from fit_wheel_response_1128 import video_windows
from register_support_camera_1128 import OUT
from replay_leg_polarity import LEG
from screen_wheel_support_1128 import compare, until
from replay_paired_bench import board_q, fixture_model, replay as bench_replay
from contact_replay import Plant


BENCH_DIR = audit.HERE / "results/paired_unloaded_trial_1128_03"


def configure(base,equilibrium,params):
    b = deepcopy(base)
    spec = b["models"]["nominal"]
    dz, dx, rotor, elastic, anchored = params
    front = [g for g in spec["bodies"][0]["geoms"] if g["name"].startswith("outer_guide") and g["pos"][0]>0]
    assert len(front)==2
    for g in front:
        g["pos"][2] += dz / 1000
        g["pos"][0] += dx / 1000
    for j in (2,5):
        spec["joints"][j]["armature"] = rotor
    curve = b["calibration"]["spring"]["curve"]
    curve["force_n"] = [v*elastic for v in curve["force_n"]]
    if anchored:
        # Required right contact equilibrium at zero current and speed with the current spring.
        torque = equilibrium["unbalanced_before_constraints_Nm"][1] + (elastic-1)*equilibrium["spring_Nm"][1]
        spec["knee_contact"]["signed_threshold_rad"][0] = equilibrium["angles_rad"][1]-torque/equilibrium["contact_stiffness_Nm_per_rad"]
    return b


def features(row):
    return np.array([*row["rms"],*row["knee_abs_error"]])


def fit_one(params):
    with torch.inference_mode():
        b = configure(BASE,EQ,params)
        try:
            row = compare(FIT,replay(b,FIT,feedback=True))
        except ArithmeticError as error:
            return dict(params=params,warning=str(error))
        return dict(params=params,**row,score=float((features(row)/SCALE).mean()))


def older_cases():
    old = json.loads((audit.HERE/"runs/field_policy_audit_1127/field_replay.json").read_bytes())
    for tag,r in old["runs"].items():
        if "joints_rh_rk_lh_lk_deg" not in r:
            continue
        path = (RUNS/tag if tag!="baseline_seated_trial" else
                audit.HERE/"runs/posture_balance_local_1125/field_candidate_1125"/tag)
        hw = hardware(str(path))
        assert hw["command_sha256"] == r["commands_sha"]
        yield tag,hw


def validate(b,hw):
    sim = replay(b,hw,feedback=True,contact=True)
    short = compare(until(hw,524),{**sim,"q":sim["q"][:263],"pitch":sim["pitch"][:263]})
    windows = video_windows(b,hw,sim)
    old = {}
    for tag,trial in older_cases():
        s = replay(b,trial)
        err = np.degrees(np.unwrap(s["q"]-s["q"][0],axis=0)-np.unwrap(trial["q"]-trial["q"][0],axis=0))
        errors = np.column_stack([err[:,LEG],s["h723_pitch_deg"]-trial["pitch"],err[:,[2,5]]])
        old[tag] = np.sqrt((errors**2).mean(axis=0)).tolist()
    records = json.loads((BENCH_DIR/"trial.json").read_bytes())["samples"]
    first = next(r for r in records if r["mode"]==3)
    t0 = first["tick"]
    spec = b["models"]["nominal"]
    model = fixture_model(spec,first["gravity"])
    plant = Plant(spec,b["calibration"],"cpu")
    bench = {}
    for mode,lo,hi,on in (("idle",-100,0,False),("ramp",0,600,True)):
        selected = [r for r in records if t0+lo<=r["tick"]<=t0+hi]
        bench[mode] = bench_replay(model,plant,selected,np.array(b["nominal_nm_per_feedback_amp"]),on)
    return dict(short=short,video=windows,older=old,older_mean=np.mean(list(old.values()),axis=0).tolist(),
                bench=bench,table_excursions_entire_746ms=sim["spring_invalid_steps"])


def main():
    global BASE,EQ,FIT,SCALE
    OUT.mkdir(parents=True,exist_ok=True)
    BASE = json.loads(audit.MODEL.read_bytes())
    EQ = json.loads((BENCH_DIR/"equilibrium_check.json").read_bytes())
    FIT = until(load_dense("222642"),524)
    nominal = (0,0,.0045,1.,False)
    ref = compare(FIT,replay(BASE,FIT,feedback=True))
    SCALE = np.maximum(features(ref),[1.]*7+[3.]*2)
    guide = set(product((-8,0,8,16,24),(-12,0,12),(.0045,), (1.,),(False,)))
    coupled = set(product((0,8,16,24),(0,),(.0045,.008,.012),(.85,1.,1.15,1.30,1.50),(False,True)))
    with multiprocessing.get_context("fork").Pool(4) as workers:
        rows = list(workers.imap_unordered(fit_one,sorted(guide|coupled)))
    rows.sort(key=lambda r:r["params"])
    good = [r for r in rows if "score" in r and not r["spring_excursions"]]
    control = next(r for r in good if r["params"]==nominal)
    np.testing.assert_allclose(features(control),features(ref),atol=1.e-6)
    arms = dict(reference=nominal,
                guide_only=min((r for r in good if r["params"] in guide),key=lambda r:r["score"])["params"],
                best_overall=min(good,key=lambda r:r["score"])["params"],
                best_bench_anchored=min((r for r in good if r["params"][-1]),key=lambda r:r["score"])["params"])
    out = dict(model_sha=hashlib.sha256(audit.MODEL.read_bytes()).hexdigest(),fit_source=FIT["trace_sha"],
               parameters=["front_z_mm","front_x_mm","bilateral_wheel_armature","bilateral_spring_force_scale","bench_equilibrium"],
               fit=rows,chosen_before_validation=arms)
    (OUT/"guide_selection.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print("selected from",len(rows),"cases",arms,flush=True)
    hw = load_dense("223449")
    by_params = {}
    validation = {}
    for name,p in arms.items():
        if p not in by_params:
            by_params[p] = validate(configure(BASE,EQ,p),hw)
        v = validation[name] = by_params[p]
        print(name,"knees",np.round(v["short"]["knee"],2),"rms",np.round(v["short"]["rms"],2),
              "older",np.round(v["older_mean"],2),"video",
              [round(v["video"][k]["hub_radii"],2) for k in ("40_46","46_52")],flush=True)
    (OUT/"guide_validation.json").write_text(json.dumps(dict(check_source=hw["trace_sha"],cases=validation),
                                                       indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        main()
