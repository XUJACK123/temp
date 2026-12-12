"""Identify the supported seated response from measured CAN; no device access."""
import csv
import hashlib
import json
import math
import sys
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
import torch

import diagnose_update21_closed_loop as audit

sys.path.insert(0, str(audit.REPLAY))
from contact_replay import hardware, simulate


RUNS = audit.FIRMWARE / "real_data_collection"
OUT = audit.HERE / "results/supported_knee_calibration_1127"
FIT = "222642"
CHECK = "223449"
AXES = ("right_hip", "right_knee", "right_wheel", "left_hip", "left_knee", "left_wheel")


def write(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_dense(tag):
    folder = next(RUNS.glob("*1127_" + tag))
    trial = hardware(str(folder))
    path = folder / "synchronized_prefix.csv"
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if int(r["mode"]) == 3]
    ms = np.array([int(r["since_first_command_ms"]) for r in rows])
    assert np.array_equal(ms, 2*np.arange(len(rows)))
    assert int(rows[0]["tick_ms"]) == trial["origin"]
    assert int(trial["stop"]) == ms[-1]+2
    trial.update(ms=ms, pitch=np.array([float(r["pitch_deg"]) for r in rows]),
                 gyro=np.array([float(r["pitch_rate_rad_s"]) for r in rows]), trace_sha=digest(path))
    for name, prefix in (("q","q"), ("current","feedback"), ("torque","torque"), ("vel","qd")):
        trial[name] = np.array([[float(r[prefix+"_"+axis]) for axis in AXES] for r in rows])
    trial["wheel"] = trial["vel"][:, [2,5]]
    np.testing.assert_allclose(trial["q"][0], trial["first"]["q_rad"], atol=2e-6)
    return trial


def apply(base, params):
    """Use existing model fields so the generated profile also builds in the training backend."""
    bundle = deepcopy(base)
    spec = bundle["models"]["nominal"]
    knee = spec["joints"][1]
    assert knee["name"] == "rf1_Joint"
    if "right_flex_stop_rad" in params:
        knee["range"][0] = params["right_flex_stop_rad"]
    if "right_static_nm" in params:
        knee["static_friction_nm"] = params["right_static_nm"]
    if "right_viscous_nm_s_rad" in params:
        knee["damping"] = params["right_viscous_nm_s_rad"]
    if "right_tyre_radius_delta_m" in params:
        wheel = next(b for b in spec["bodies"] if b["name"] == "right_wheel")
        wheel["geoms"][0]["size"][0] += params["right_tyre_radius_delta_m"]
    if "left_viscous_nm_s_rad" in params:
        spec["joints"][4]["damping"] = params["left_viscous_nm_s_rad"]
    return bundle


def replay(bundle, trial, **kwargs):
    # MuJoCo sometimes resets the trajectory after a numerical warning and returns finite samples.
    warnings = []
    previous = mujoco.get_mju_user_warning()
    mujoco.set_mju_user_warning(warnings.append)
    try:
        result = simulate(bundle,trial,**kwargs)
    finally:
        mujoco.set_mju_user_warning(previous)
    if warnings:
        raise ArithmeticError("; ".join(warnings))
    return result


def errors(trial, sim):
    ms = trial["ms"]
    angular = np.rad2deg(sim["q"][:, [1,4]] - trial["q"][:, [1,4]])
    diffs = np.column_stack((angular, sim["pitch"]-trial["pitch"],
                             sim["h723_pitch_deg"]-trial["pitch"],
                             sim["h723_gyro_y_rad_s"]-trial["gyro"],
                             np.rad2deg(sim["q"][:, [0,3]]-trial["q"][:, [0,3]]),
                             sim["wheel_observed"]-trial["wheel"]))
    if not np.isfinite(diffs).all():
        raise ValueError("nonfinite replay")
    def rms(rows):
        return np.sqrt((rows**2).mean(axis=0)).tolist()
    result = {"full":rms(diffs), "spring_table_outside":int(sim["spring_invalid_steps"]),
              "initial_gaps_mm":sim["start_gaps_mm"].tolist(), "checkpoints":{}}
    for name, lo, hi in (("early",0,398), ("divergence",398,526), ("late",526,750)):
        mask = (ms>=lo) & (ms<hi)
        if mask.any():
            result[name] = rms(diffs[mask])
    for t in [300,398,450,500,598,698,746,int(ms[-1])]:
        if t <= ms[-1]:
            result["checkpoints"][t] = diffs[t//2, :4].tolist()
    return result


def score(e):
    # Equal weight per channel, in degrees, and per temporal phase; prevents fitting one final frame.
    return float(np.mean([np.mean(np.array(e[phase])[[0,1,2]]) for phase in ("early","divergence")]))


def export_comparison(trial, base, candidate):
    field = np.column_stack((np.rad2deg(trial["q"][:,[1,4]]),trial["pitch"]))
    traces = [field]
    for model in (base,candidate):
        sim = replay(model,trial)
        traces.append(np.column_stack((np.rad2deg(sim["q"][:,[1,4]]),sim["pitch"])))
    labels = ("field","v2","candidate")
    header = ["ms"]+[key+"_"+axis+"_deg" for key in labels for axis in ("right_knee","left_knee","body_pitch")]
    np.savetxt(OUT/"right_camera_replay.csv",np.column_stack((trial["ms"],*traces)),delimiter=",",
               header=",".join(header),comments="",fmt="%.6f")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig,axes = plt.subplots(3,1,sharex=True,figsize=(8,6.4),constrained_layout=True)
    for j,(ax,caption) in enumerate(zip(axes,["Right knee (deg)","Left knee (deg)","Body pitch (deg)"])):
        for data,label,color in zip(traces,("H723","Original V2","Seated diagnostic candidate"),("#172733","#bb6464","#137c80")):
            ax.plot(trial["ms"],data[:,j],label=label,color=color,linewidth=1.8)
        ax.axvspan(398,450,color="gray",alpha=.12)
        ax.grid(axis="y",alpha=.18)
        ax.set_ylabel(caption)
    axes[0].legend(loc="best",fontsize=8)
    axes[-1].set_xlabel("Time since first submitted motor command (ms)")
    fig.savefig(OUT/"right_camera_replay.png",dpi=155)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    base = json.loads(audit.MODEL.read_bytes())
    train = load_dense(FIT)
    grid = {"baseline":[{}],
            "stop":[{"right_flex_stop_rad":q} for q in (-2.61,-2.63,-2.65,-2.67,-2.70,-2.74)],
            "friction":[{"right_static_nm":v} for v in (6.,10.,15.,20.,25.,30.)],
            "damping":[{"right_viscous_nm_s_rad":v} for v in (.5,2.,5.,12.,30.)],
            "tyre":[{"right_tyre_radius_delta_m":v} for v in (-.002,-.001,.001,.002)]}
    report = dict(model_sha=digest(audit.MODEL), fit_id=FIT, dense_holdout_id=CHECK,
                  errors_columns=["right_knee_deg","left_knee_deg","body_pitch_deg","h723_pitch_deg",
                                  "h723_pitch_rate_rad_s","right_hip_deg","left_hip_deg",
                                  "right_wheel_rad_s","left_wheel_rad_s"], screen={}, validation={})
    winners = {}
    for family, choices in grid.items():
        table = []
        for params in choices:
            try:
                sim = replay(apply(base,params),train)
            except ArithmeticError as exc:
                table.append(dict(params=params, rejected=str(exc)))
                continue
            errors_fit = errors(train,sim)
            if not params:
                old = np.load(audit.HERE/f"results/field_dense_replay_20261127_{FIT}/command.npy")
                np.testing.assert_allclose(sim["q"][:, [1,4]], old[:, [2,5]],atol=2e-5,rtol=0)
                np.testing.assert_allclose(sim["pitch"],old[:,7],atol=.001,rtol=0)
            table.append(dict(params=params, fit_score=score(errors_fit), errors=errors_fit))
        best = min((r for r in table if "fit_score" in r),key=lambda r:r["fit_score"])
        report["screen"][family] = table
        winners[family] = best["params"]
        print("fit",family,best["params"],round(best["fit_score"],3), flush=True)
    # Second-stage fit still uses only the 526 ms trial. Test whether slowing the left knee
    # improves the opposite leg and pitch as well as the near-stationary right knee.
    for family in ("friction","stop","damping"):
        choices = [dict(winners[family],left_viscous_nm_s_rad=v) for v in (.2,.5,1.,2.)]
        table = []
        for params in choices:
            err = errors(train,replay(apply(base,params),train))
            table.append(dict(params=params,fit_score=score(err),errors=err))
        label = family+"_left_damping"
        report["screen"][label] = table
        winners[label] = min(table,key=lambda r:r["fit_score"])["params"]
    selected = min(winners,key=lambda fam:min(x["fit_score"] for x in report["screen"][fam] if "fit_score" in x))
    report["selected_before_holdout"] = selected
    report["frozen_parameters"] = winners
    write("fit_decision.json",{k:v for k,v in report.items() if k!="validation"})
    # No candidate or parameter is selected using these reports.
    for tag in [CHECK, "214145","214945"]:
        trial = load_dense(tag) if tag==CHECK else hardware(str(next(RUNS.glob("*1127_"+tag))))
        report["validation"][tag] = {}
        for fam, params in winners.items():
            stats = errors(trial,replay(apply(base,params),trial))
            report["validation"][tag][fam] = stats
            print("check",tag,fam,np.round(stats["full"][:4],2).tolist(),flush=True)
        if tag == CHECK:
            for fam in ("baseline",selected):
                report["validation"][tag][fam+"_current"] = errors(trial,replay(apply(base,winners[fam]),trial,feedback=True))
    candidate = apply(base,winners[selected])
    candidate["diagnostic_scope_1127"] = {
        "use":"Supported seated command replay only. Full standing model and physical joint travel unverified.",
        "fit_record":FIT, "check_record":CHECK, "patch":winners[selected],
        "source_model_sha256":report["model_sha"]}
    write("supported_seated_candidate.json",candidate)
    export_comparison(load_dense(CHECK),base,candidate)
    historical = {}
    dirs = sorted(RUNS.glob("history_getup_*"))+sorted(RUNS.glob("supported_getup_field_*"))
    dirs += [audit.HERE/"runs/posture_balance_local_1125/field_candidate_1125/baseline_seated_trial"]
    for folder in dirs:
        if not (folder/"episode.json").exists():
            continue
        rows = json.loads((folder/"episode.json").read_bytes())["samples"]
        if not any(r["mode"]==3 and r["submitted_mask"]==3 for r in rows):
            continue
        if any(k not in rows[0] for k in ("qd_rad_s","omega_rad_s","imu_tick")):
            historical[folder.name] = {"excluded":"missing angular-velocity or IMU timestamps in this log format"}
            continue
        trial = hardware(str(folder))
        hist = {"until_ms":int(trial["ms"][-1])}
        for label,bundle in (("baseline",base),("candidate",candidate)):
            hist[label] = errors(trial,replay(bundle,trial))["full"]
        historical[folder.name] = hist
    report["historical"] = historical
    report["dense_csv_sha256"] = {FIT:train["trace_sha"], CHECK:load_dense(CHECK)["trace_sha"]}
    write("report.json",report)
    print("selected",selected,winners[selected],flush=True)
    # Closed-loop test with the real C actor/guards, no field reference input after reset.
    from contact_replay import build_model
    with TemporaryDirectory() as tmp:
        dll = audit.c_controller(Path(tmp))
        cases = {}
        for family in dict.fromkeys(["baseline","stop","friction","damping",selected]):
            bundle = apply(base,winners[family])
            model = build_model(bundle["models"]["nominal"])
            cases[family] = {}
            for tag in ["214145","214945",FIT,CHECK]:
                hw = hardware(str(next(RUNS.glob("*1127_"+tag))))
                stats, _ = audit.run(model,bundle,hw["first"],dll,family,0,
                                     audit.TRIALS.get(tag,3.79),13000)
                cases[family][tag] = stats
            print("closed",family,[(k,r["stop"] and (r["stop"]["ms"],r["stop"]["reason"]),r["latch_ms"]) for k,r in cases[family].items()],flush=True)
        write("closed_loop.json",cases)
    print("complete",len([h for h in historical.values() if "candidate" in h]),"historical replays",flush=True)


def wheel_load_test():
    """A contact-dependent alternative leaves the knee free during a suspended-leg test."""
    from contact_replay import build_model
    base = json.loads(audit.MODEL.read_bytes())
    fit, validation = load_dense(FIT), load_dense(CHECK)
    def evaluate(dll,trial,bundle,arm):
        model = build_model(bundle["models"]["nominal"])
        warnings = []
        previous = mujoco.get_mju_user_warning()
        mujoco.set_mju_user_warning(warnings.append)
        try:
            _, rows = audit.run(model,bundle,trial["first"],dll,"wheel_load",0,3.79,
                                    int(trial["ms"][-1]),(trial["ms"],trial["torque"]),"hold",
                                    right_load_friction_arm_m=arm)
        finally:
            mujoco.set_mju_user_warning(previous)
        if warnings:
            return {"rejected":warnings}
        v = np.array(rows)
        d = np.column_stack([np.rad2deg(v[:,[2,5]]-trial["q"][:,[1,4]]),
                             v[:,7]-trial["pitch"]])
        stats = {}
        for name, mask in (("early",v[:,0]<398),("divergence",(v[:,0]>=398)&(v[:,0]<526)),
                           ("full",v[:,0]>=0)):
            stats[name] = np.sqrt(np.mean(d[mask]**2,axis=0)).tolist()
        stats["fit_score"] = sum(np.mean(stats[k]) for k in ("early","divergence"))/2
        stats["critical_window_simulated"] = [[int(r[0]),float(r[24]),float(r[25]),bool(r[26])]
                                              for r in v if r[0] in (350,398,420,450,500,598)]
        stats["command_sha"] = hashlib.sha256(trial["torque"].tobytes()).hexdigest()
        return stats
    report = dict(fit_id=FIT,validation_id=CHECK,
                  columns=["right_knee_rmse_deg","left_knee_rmse_deg","body_pitch_rmse_deg"],
                  contact_columns=["ms","right_wheel_load_over_weight","left_wheel_load_over_weight","belly_contact"],
                  fit=[])
    with TemporaryDirectory() as tmp:
        dll = audit.c_controller(Path(tmp))
        for arm in (0.,.02,.05,.10,.20,.40):
            for left in (.05,.5):
                b = apply(base,{"left_viscous_nm_s_rad":left})
                row = evaluate(dll,fit,b,arm)
                row.update(arm_m=arm,left_damping=left)
                report["fit"].append(row)
        best = min((r for r in report["fit"] if "fit_score" in r),key=lambda r:r["fit_score"])
        report["frozen_before_validation"] = [best["arm_m"],best["left_damping"]]
        report["validation"] = evaluate(dll,validation,apply(base,{"left_viscous_nm_s_rad":best["left_damping"]}),best["arm_m"])
        report["validation_baseline"] = evaluate(dll,validation,base,0.)
        closed = {}
        b = apply(base,{"left_viscous_nm_s_rad":best["left_damping"]})
        for tag in ["214145","214945",FIT,CHECK]:
            h = hardware(str(next(RUNS.glob("*1127_"+tag))))
            model = build_model(b["models"]["nominal"])
            closed[tag], _ = audit.run(model,b,h["first"],dll,"wheel_load",0,audit.TRIALS.get(tag,3.79),
                                       13000,right_load_friction_arm_m=best["arm_m"])
        report["closed_loop"] = closed
        # Descriptive geometry only: inferred pin lengths use the CAD curve and motor-side angle.
        spec = base["models"]["nominal"]
        assumed_spring = base["calibration"]["spring"] | spec.get("spring_overrides",{})
        report["pin_geometry"] = {}
        for axis,table in zip((1,4),spec["springs"]):
            q = validation["q"][:,axis]
            knots = table["q_min"]+np.arange(len(table["geometry"]))*table["q_step"]
            valid = (q>=knots[0]) & (q<=knots[-1])
            if not valid.any():
                continue
            distance = np.interp(q[valid],knots,np.array(table["geometry"])[:,0])
            report["pin_geometry"][AXES[axis]] = {
                "count_in_table":int(valid.sum()),"total":len(q),
                "modeled_pin_mm_range":(1000*np.array([min(distance),max(distance)])).tolist(),
                "model_full_compression_pin_mm":1000*(assumed_spring["free_pin_distance_m"]-assumed_spring["stroke_m"])}
    write("wheel_load_test.json",report)
    print("wheel load",report["frozen_before_validation"],report["validation"].get("full"),flush=True)


def hero_right_evidence():
    # The J block consists of sequential SWD reads of four motor records in CAN ID order.
    # Use within-channel unwrap and separately record HERO's own computed leg length.
    sys.path.insert(0,str(audit.HERE/"hero_left_knee_1126"))
    from check_travel import reference,unpack
    folder = audit.PROJECT/"Balancing_2026_hero(2)/Balancing_2026_hero/diagnostics/stand_capture_20261126"
    header = (audit.FIRMWARE/"user/robot_config.h").read_text()
    ref = reference(header,"ROBOT_ENCODER_REFERENCE_RAD")[:2]
    offset = reference(header,"ROBOT_ARM_REFERENCE_RAD")[:2]
    assert reference(header,"ROBOT_ENCODER_SIGNS")[:2] == [-1,-1]
    rows = []
    with (folder/"decoded.csv").open(encoding="utf-8-sig") as f:
        decoded = {int(r["sample"]):r for r in csv.DictReader(f)}
    last_abs = np.array(ref)
    for line in (folder/"openocd_raw.log").read_text(errors="replace").splitlines():
        if not line.startswith("S "):
            continue
        w = line.split()
        sample = int(w[1])
        tq = w.index("Q")+1
        assert [int(w[tq+i],16) for i in (33,34,46,47)] == [0xffffffff,4,0xffffffff,3]
        raw = unpack(w,"J","W")
        absolute = np.array([raw[15],raw[10]]) * math.tau/8192
        last_abs += np.array([math.remainder(x,math.tau) for x in absolute-last_abs])
        hip,knee = offset-(last_abs-ref)
        half = (knee-hip)/2
        q = half+math.asin(.84*math.sin(half))-math.pi/2
        row = decoded[sample]
        assert int(w[w.index("T")+1],16) == int(row["tick"])
        rows.append(dict(sample=sample,enabled=int(row["disabled"])==0,
                         right_encoder_rad=q,hero_right_length_mm=1000*float(row["right_leg_length"])))
    write("hero_right.json",dict(raw_sha=digest(folder/"openocd_raw.log"),rows=rows,
          scope="H723 reference applied to raw motor counts; motor-side, load deflection and reading skew present."))


if __name__ == "__main__":
    with torch.inference_mode():
        if sys.argv[1:] == ["--wheel-load-test"]:
            wheel_load_test()
            hero_right_evidence()
        elif sys.argv[1:]:
            raise SystemExit("Expected no arguments or --wheel-load-test")
        else:
            main()
