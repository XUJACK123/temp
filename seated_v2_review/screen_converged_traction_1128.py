"""Check phase errors for bench-compatible wheel and tyre models at a converged solve."""

import argparse
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import torch

from calibrate_supported_knee import digest
from check_tyre_load_transfer_1128 import previous_field, without_tangential_support
from check_warp_wheel_replay_1128 import compare, converged_model, slip_at_native_pose, warp_replay
import contact_replay
from replay_m3508_direct_1128 import W, load_profile
from replay_measured_wheels_1128 import TRACE, input_data, native_inputs, read, write
from replay_tyre_recontact_1128 import native_mix
from replay_unloaded_calibrated_wheels_1128 import (
    CALIBRATION, FIELD_PROFILE, bench_rollout, normalized, with_bench_parameters,
)


WINDOWS = ((0, 200), (200, 400), (340, 440), (400, 520), (540, 620))
# The two lower armatures are alternatives consistent with the measured unloaded
# acceleration/current ratio. They do not have individually measured torque constants.
ARMS = {
    "reference": (.002, .75, .08, .25),
    "constant": (.002, .75, .75, 0.),
    "rapid_release": (.002, .75, .08, .07),
    "moderate_grip": (.002, .45, .08, .25),
    "weak_grip": (.002, .20, .08, .25),
    "constant_weak": (.002, .20, .20, 0.),
    "weak_and_fast": (.002, .20, .08, .07),
    "lower_armature": (.00045, .75, .08, .25),
    "lower_armature_rapid_release": (.00045, .75, .08, .07),
    "lower_armature_weak_grip": (.00045, .20, .08, .25),
}


def configured(profile, bench, params):
    armature, peak, sliding, transition = params
    candidate = with_bench_parameters(profile,bench,armature)
    spec = candidate["model"]["models"]["nominal"]
    for body in spec["bodies"]:
        if body["name"] in ("right_wheel","left_wheel"):
            body["geoms"][0]["friction"][0] = peak
    static = np.array(candidate["wheel_bench_response_1128"]["breakaway_nm"])
    return candidate, static, (sliding,transition)


def phase_metrics(field, sim, axes):
    result = compare(sim,field,axes)
    windows = {}
    for lo, hi in WINDOWS:
        if hi > field["ms"][-1]:
            continue
        a,b = lo//2,hi//2
        observed = np.degrees((field["q"][b,W]-field["q"][a,W])*axes)
        predicted = np.degrees((sim["q"][b,W]-sim["q"][a,W])*axes)
        selected = (sim["t_force"]>=lo) & (sim["t_force"]<hi)
        windows[f"{lo}_{hi}"] = dict(field_deg=observed.tolist(),sim_deg=predicted.tolist(),
            error_deg=(predicted-observed).tolist(),normal_load_n=sim["fz"][selected,3:5].mean(0).tolist(),
            mean_belly_load_n=float(sim["fz"][selected,:3].sum(1).mean()),
            field_wheel_speed_start_end_rad_s=(field["vel"][[a,b]][:,W]*axes).tolist(),
            sim_wheel_speed_start_end_rad_s=(sim["wheel"][[a,b]]*axes).tolist())
    return result | dict(windows=windows,spring_invalid_steps=int(sim["spring_invalid_steps"]))


def screen(task):
    name, params, profile, bench, fields, axes = task
    candidate, static, traction = configured(profile,bench,params)
    run = bench_rollout(static,traction)
    with load_profile(candidate) as bundle, patch.object(contact_replay,"build_model",converged_model):
        results = {tag:phase_metrics(f,run(bundle,f,feedback=True,contact=True),axes) for tag,f in fields.items()}
    return name, results


def measure_score(rows, refs):
    result = {}
    for window in ("0_200","200_400","540_620"):
        # Report phases independently so cancelling early and late errors cannot improve a score.
        errors = [np.abs(row["windows"][window]["error_deg"]) for row in rows.values() if window in row["windows"]]
        result[window] = float(np.mean(errors))
    result["left_knee_rmse_deg"] = float(np.mean([r["knee_rmse_deg"][1] for r in rows.values()]))
    result["pitch_rmse_deg"] = float(np.mean([r["pitch_rmse_deg"] for r in rows.values()]))
    if refs is not None:
        result["normalized_phase_loss"] = float(np.mean([result[k]/max(refs[k],5.) for k in ("0_200","200_400","540_620")]))
    return result


def contact_boundary(profile, bench, fields, axes):
    rows = {}
    for armature in (.00045,.002):
        candidate,static,traction = configured(profile,bench,(armature,.20,.20,0.))
        reference = bench_rollout(static,traction)
        with load_profile(candidate) as bundle, patch.object(contact_replay,"build_model",converged_model):
            rows[str(armature)] = branch = {}
            for label, interval in (("baseline",None),("during_return",(340,621)),("from_support_transfer",(200,621)),
                                    ("throughout",(0,621))):
                run = reference if interval is None else without_tangential_support(reference,interval)
                branch[label] = {}
                for tag,field in fields.items():
                    sim = run(bundle,field,feedback=True,contact=True)
                    row = phase_metrics(field,sim,axes)
                    branch[label][tag] = row
                    print(armature,label,tag,
                          "late",np.round(row["windows"]["540_620"]["sim_deg"],1).tolist(),
                          "left knee/pitch",round(row["knee_rmse_deg"][1],1),
                          round(row["pitch_rmse_deg"],1),flush=True)
    return rows


def grip_after_unloading(rollout, high, low, sliding, *, regrip_at_load=False, peak=.20,
                         braking_utilization=None):
    """Retain a low-grip state from unloading until loaded rolling resumes."""
    def run(bundle, field, *, feedback, contact):
        native_step = mujoco.mj_step
        wheel_ids = None
        load = np.zeros(2)
        force = np.empty(6)
        filtered = np.zeros(2)
        carried = np.zeros(2,dtype=bool)
        sliding_now = carried.copy()
        transitions = [[],[]]

        def step(model, data, nstep=1):
            nonlocal wheel_ids
            if wheel_ids is None:
                wheel_ids = [model.geom(f"{side}_wheel_0").id for side in ("right","left")]
                assert model.geom("floor").id == 0 and np.all(model.geom_priority[wheel_ids]>model.geom_priority[0])
            for _ in range(nstep):
                alpha = -np.expm1(-model.opt.timestep/.008)
                filtered[:] += alpha*(load-filtered)
                carried[:] |= filtered>=high
                released = carried & (filtered<=low)
                if braking_utilization is not None:
                    torque, speed = data.qfrc_applied[[8,11]],data.qvel[[8,11]]
                    capacity = peak*filtered*model.geom_size[wheel_ids,0]
                    released &= (torque*speed<0.) & (abs(torque)>=braking_utilization*capacity)
                previously_sliding = sliding_now.copy()
                sliding_now[:] |= released
                loaded_again = sliding_now & (filtered>=high)
                if np.any(loaded_again):
                    if not regrip_at_load:
                        speed = np.array(slip_at_native_pose(model,data,wheel_ids,data.qpos,data.qvel))
                        loaded_again &= speed<.12
                    sliding_now[:] &= ~loaded_again
                for i in np.flatnonzero(sliding_now!=previously_sliding):
                    transitions[i].append([round(data.time*1000,3),bool(sliding_now[i])])
                model.geom_friction[wheel_ids,0] = np.where(sliding_now,sliding,peak)
                native_step(model,data)
                load.fill(0.)
                for k,c in enumerate(data.contact):
                    if c.efc_address>=0 and c.geom1==0 and c.geom2 in wheel_ids:
                        mujoco.mj_contactForce(model,data,k,force)
                        load[wheel_ids.index(c.geom2)] += force[0]

        with patch.object(mujoco,"mj_step",step):
            sim = rollout(bundle,field,feedback=feedback,contact=contact)
        sim["traction_transitions_ms"] = transitions
        return sim
    return run


def wheel_priority_model(spec):
    model = converged_model(spec)
    floor = model.geom("floor").id
    for name, parameters in native_mix(model).items():
        wheel = model.geom(name).id
        model.geom_priority[wheel] = model.geom_priority[floor]+1
        model.geom_friction[wheel] = parameters["friction"]
        model.geom_solimp[wheel] = parameters["solimp"]
        model.geom_solref[wheel] = parameters["solref"]
    return model


def unload_screen(profile, bench, fields, axes, *, regrip_at_load=False, braking=False):
    results = {}
    peak = .75 if braking else .20
    candidate,static,_ = configured(profile,bench,(.002,peak,peak,0.))
    control = bench_rollout(static)
    if braking:
        treatment = ((40.,35.,.02,.25),(50.,45.,.02,.25),(50.,45.,.02,.50),(50.,45.,.05,.25))
    else:
        loads = (((45.,30.,.02),(50.,40.,.02),(55.,47.,.02),(55.,47.,.05)) if regrip_at_load
                 else ((35.,15.,.02),(35.,20.,.05),(45.,25.,.02),(45.,30.,.05)))
        treatment = tuple(p+(None,) for p in loads)
    with load_profile(candidate) as bundle, patch.object(contact_replay,"build_model",wheel_priority_model):
        for high,low,sliding,demand in ((None,None,None,None),*treatment):
            run = (control if high is None else
                   grip_after_unloading(control,high,low,sliding,regrip_at_load=regrip_at_load,
                                        peak=peak,braking_utilization=demand))
            name = "baseline" if high is None else f"{high:g}_{low:g}_{sliding:g}"
            if demand is not None:
                name += f"_{demand:g}"
            results[name] = rows = {}
            for tag,field in fields.items():
                sim = run(bundle,field,feedback=True,contact=True)
                row = phase_metrics(field,sim,axes)
                row["grip_transitions_ms"] = sim.get("traction_transitions_ms",[])
                rows[tag] = row
                late = row["windows"].get("540_620",{}).get("sim_deg",[])
                print(name,tag,np.round(late,1).tolist(),
                      "left knee/pitch",round(row["knee_rmse_deg"][1],1),round(row["pitch_rmse_deg"],1),
                      "first unload",[x[0][0] if x else None for x in row["grip_transitions_ms"]],flush=True)
    return results


def transient_screen(profile, bench, fields, axes):
    candidate,static,_ = configured(profile,bench,(.002,.20,.20,0.))
    control = bench_rollout(static)
    results = {}
    with load_profile(candidate) as bundle, patch.object(contact_replay,"build_model",converged_model):
        for limits in ((300,400),(320,450),(340,440),(340,500)):
            run = without_tangential_support(control,limits)
            name = f"{limits[0]}_{limits[1]}"
            rows = {tag:phase_metrics(field,run(bundle,field,feedback=True,contact=True),axes)
                    for tag,field in fields.items()}
            results[name] = rows
            for tag,row in rows.items():
                print(name,tag,"transfer",np.round(row["windows"]["340_440"]["sim_deg"],1).tolist(),
                      "late",np.round(row["windows"].get("540_620",{}).get("sim_deg",[]),1).tolist(),
                      "left knee/pitch",round(row["knee_rmse_deg"][1],1),round(row["pitch_rmse_deg"],1),flush=True)
    return results


def main(capture, jobs, probe):
    profile = read(FIELD_PROFILE)
    obs = profile["field_wheel_observation_1128"]
    scales, axes = (np.asarray(obs[name]) for name in ("signed_can_revs_per_wheel_rev","native_axis_vs_physical_forward"))
    trace = capture/"high_frequency/result.json"
    cases = {"left_view":input_data(scales,trace,capture/"episode/episode.json"), "right_view":input_data(scales)}
    hashes = {"left_view":digest(trace),"right_view":digest(TRACE)}
    for tag in ("222642","223449"):
        cases[tag], provenance = previous_field(tag,scales)
        hashes[tag] = provenance["raw_sha256"]
    fields = {tag:native_inputs(f,axes) for tag,f in cases.items()}
    bench = normalized(read(CALIBRATION))
    if probe=="boundary":
        controls = contact_boundary(profile,bench,{k:f for k,f in fields.items() if k.endswith("_view")},axes)
        write(capture/"converged_return_contact_boundary.json",dict(trace_sha256=hashes,cases=controls,
              scope="Remove the two wheel tangential constraints in a named window; retain wheel normal "
                    "contact and all other floor contacts. This is an offline counterfactual, not a tyre model."))
        return
    if probe in ("unload","regrip","braking"):
        loaded = probe=="regrip"
        rows = unload_screen(profile,bench,fields,axes,regrip_at_load=loaded,braking=probe=="braking")
        filename = {"regrip":"converged_regrip.json","unload":"converged_unload_grip.json",
                    "braking":"converged_braking_slip.json"}[probe]
        write(capture/filename,dict(trace_sha256=hashes,cases=rows,
              scope="Wheel load determines unloading after established support. Regrip requires renewed "
                    "load. The braking comparison additionally requires negative shaft power and "
                    "a braking torque relative to nominal grip capacity."))
        return
    if probe=="transient":
        rows = transient_screen(profile,bench,fields,axes)
        write(capture/"converged_transient_grip.json",dict(trace_sha256=hashes,cases=rows,
              scope="Time-limited tangential-force intervention, restoring nominal tyre friction when "
                    "the specified window ends. Normal tyre support persists throughout."))
        return
    tasks = ((name,params,profile,bench,fields,axes) for name,params in ARMS.items())
    with get_context("fork").Pool(jobs) as pool:
        rows = dict(pool.imap(screen,tasks))
    refs = measure_score(rows["reference"],None)
    aggregate = {name:measure_score(arm,refs) for name,arm in rows.items()}
    for name, summary in aggregate.items():
        left_early = rows[name]["left_view"]["windows"]["0_200"]["sim_deg"][1]
        right_late = rows[name]["right_view"]["windows"]["540_620"]["sim_deg"]
        print(name, "phase errors", [round(summary[k],1) for k in ("0_200","200_400","540_620")],
              "left early", round(left_early,1), "right-view late", np.round(right_late,1).tolist(),flush=True)
    best = min(aggregate,key=lambda name:aggregate[name]["normalized_phase_loss"])
    candidate,static,traction = configured(profile,bench,ARMS[best])
    with load_profile(candidate) as bundle:
        run = bench_rollout(static,traction)
        with patch.object(contact_replay,"build_model",converged_model):
            native = [run(bundle,f,feedback=True,contact=True) for f in fields.values()]
        gpu, slip_error = warp_replay(bundle,list(fields.values()),native,static,traction,0.,
                                     compatible_contacts=True,extended_solver=True)
    confirm = {tag:dict(warp_field=compare(w,f,axes),warp_native=compare(w,n,axes))
               for (tag,f),n,w in zip(fields.items(),native,gpu,strict=True)}
    write(capture/"converged_traction_screen.json",dict(trace_sha256=hashes,parameters=ARMS,aggregate=aggregate,
          candidates=rows,best_diagnostic=best,warp_confirmation=confirm,same_pose_slip_error=slip_error,
          scope="Diagnostic sensitivity only. Both solver backends use the corrected contact semantics and "
                "48 iterations. Four hardware traces all contribute to the comparison, with no held-out tuning claim."))
    print("Diagnostic best",best, "parity", {k:np.round(v["warp_native"]["wheel_rmse_deg"],1).tolist()
                                         for k,v in confirm.items()},flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture",type=Path)
    parser.add_argument("--jobs",type=int,default=4)
    probes = parser.add_mutually_exclusive_group()
    probes.add_argument("--boundary-only",dest="probe",action="store_const",const="boundary",
                        help="isolate return-phase tangential traction")
    probes.add_argument("--unloading-grip",dest="probe",action="store_const",const="unload",
                        help="test reduced traction after previously supported tyres unload")
    probes.add_argument("--load-regrip",dest="probe",action="store_const",const="regrip",
                        help="restore grip when wheel load recovers, including at high slip")
    probes.add_argument("--transient-grip",dest="probe",action="store_const",const="transient",
                        help="compare short intervals of absent tangential tyre force")
    probes.add_argument("--braking-slip",dest="probe",action="store_const",const="braking",
                        help="test transient slip during braking and unloading")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with torch.inference_mode():
        main(args.capture,args.jobs,args.probe)
