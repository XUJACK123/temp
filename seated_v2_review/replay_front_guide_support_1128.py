"""Pair guide-support hypotheses against stock V2 and direct-wheel replay, using two fixed captures."""
import json
from copy import deepcopy
from itertools import product

import mujoco
import numpy as np
import torch

from calibrate_supported_knee import audit, digest, replay
from compare_direct_wheel_support_1128 import first_sustained, wheel_bottoms
from contact_replay import FloorContacts, Plant, build_model
from diagnose_leg_swing_drives_1128 import HubGeometry, rms
from localize_loaded_response_1128 import causal_rate, integrate, surfaces
from probe_loaded_shaft_1128 import observed_state
from register_support_camera_1128 import OUT, link_angles
from replay_m3508_direct_1128 import CHECK, DEFAULT, FIT, W, build_profile, load_profile, prepare, read_capture


GUIDE_NAMES = ("outer_guide_right_291", "outer_guide_left_291")
ARMS = {
    "direct_reference": (0., None),
    "guide_4mm": (4., None),
    "guide_8mm": (8., None),
    "guide_stiffer": (0., .020),
    "guide_4mm_stiffer": (4., .020),
    "guide_8mm_stiffer": (8., .020),
}


def guides(spec):
    return [g for g in spec["bodies"][0]["geoms"] if g["name"] in GUIDE_NAMES]


def change_front_guides(profile, drop_mm, contact_time_s):
    candidate = deepcopy(profile)
    spec = candidate["model"]["models"]["nominal"]
    parts = guides(spec)
    assert len(parts) == 2
    for g in parts:
        g["pos"][2] -= drop_mm / 1000.
        if contact_time_s is not None:
            g["contact_solref"][0] = contact_time_s
    return candidate


def motion(t, x, hip, knee):
    windows = {}
    for start, end in ((200,350),(350,450),(398,450),(450,500),(620,670),(450,int(t[-1]))):
        a, b = np.searchsorted(t,[start,end])
        if a>=b or b==len(t):
            continue
        windows[f"{start}_{end}"] = dict(delta_mm=(x[b]-x[a]).tolist(),
            hip_mm=hip[a:b].sum(0).tolist(),knee_mm=knee[a:b].sum(0).tolist())
    speed = (x[10:]-x[:-10])/.020
    mid = t[5:-5]
    out = []
    for side in range(2):
        forward = first_sustained(mid,(mid>=150)&(speed[:,side]>50.),20)
        reverse = first_sustained(mid,(mid>=450)&(speed[:,side]<-50.),10)
        peak = np.flatnonzero(t>=350)
        i = peak[np.argmax(x[peak,side])]
        out.append(dict(forward_onset_ms=forward, first_reverse_after_450_ms=reverse,
            forward_peak_after_350_ms=int(t[i]), rise_from_350_mm=float(x[i,side]-x[350//2,side]),
            peak_precedes_end=bool(i<len(t)-1)))
    return dict(windows=windows, events_RL=out)


def support(t, normal, guide, left_gap, dt_ms):
    # Positive clearance and low load are independent conditions.
    joint = (guide>=5.) & (normal[:,1]<.1) & (left_gap>1.)
    result = {}
    for start, stop in ((350,398),(398,450),(450,500),(620,670)):
        ix = (t>=start)&(t<stop)
        if not ix.any():
            continue
        interval = np.diff(np.flatnonzero(np.diff(np.r_[False,joint[ix],False])))
        longest = float(max(interval[::2],default=0)*dt_ms)
        result[f"{start}_{stop}"] = dict(front_guide_load_mean_n=float(guide[ix].mean()),
            tyre_load_mean_n_RL=normal[ix].mean(0).tolist(),
            guide_loaded_left_air_ms=float(joint[ix].sum()*dt_ms),
            longest_continuous_ms=longest, left_gap_min_mm=float(left_gap[ix].min()))
    return result


def full(bundle, hw, canonical, geom, field_x):
    spec = bundle["models"]["nominal"]
    m = build_model(spec)
    sim = replay(bundle, hw, feedback=True, contact=True)
    t = hw["ms"]
    # Score all joint angles in one common CAD frame to isolate the effect of dynamics.
    x, hip, knee = geom.decompose(sim["link_qpos"][:,7:])
    times = sim["t_force"]
    gaps = wheel_bottoms(m,sim)[:,1]
    active = t >= 450
    guide = sim["part_fz"][:,5]
    record = motion(t,x,hip,knee) | dict(hub_rmse_mm_RL=rms(x-field_x).tolist(),
        late_hub_rmse_mm_RL=rms((x-field_x)[active]).tolist(),
        knee_rmse_deg_RL=np.degrees(rms((sim["q"]-canonical["q"])[:,[1,4]])).tolist(),
        pitch_rmse_deg=float(rms(sim["h723_pitch_deg"]-canonical["pitch"])),
        spring_invalid_steps=int(sim["spring_invalid_steps"]),
        support=support(times,sim["fz"][:,3:5],guide,np.interp(times,t,gaps),times[1]-times[0]))
    return record, x, sim["q"], sim["h723_pitch_deg"]


def restarts(bundle, hw, pos, rate, geom, windows):
    spec = bundle["models"]["nominal"]
    m = build_model(spec)
    plant = Plant(spec,bundle["calibration"],"cpu")
    currents = hw["current"]*bundle["nominal_nm_per_feedback_amp"]
    ground = FloorContacts(m,spec)
    ground.fixed_lateral = np.array([0.,1.,0.])
    nominal_height = surfaces(m,spec,pos)
    results = {}
    for start,stop in windows:
        k,e = start//2,stop//2
        cases = []
        for vx, history in product((-.2,0.,.2),(7,13)):
            p = pos[k].copy()
            p[2] = nominal_height[k][0]
            v = np.r_[vx,0.,causal_rate(pos[:,2],k,history),rate[k],
                      causal_rate(pos[:,7:],k,history)]
            loads, poses = [], []
            def observe(data, velocity):
                normal,_,_,part,*_ = ground.read(m,data,velocity)
                loads.append([normal[3],normal[4],part[5]])
            pred = integrate(m,plant,p,v,currents[k:e],currents[k-1],link_poses=poses,step_observer=observe)
            if pred is None:
                continue
            x,hip,knee = geom.decompose(np.asarray(poses)[:,7:])
            gap = wheel_bottoms(m,dict(link_qpos=poses))[:,1]
            forces = np.asarray(loads)
            step = m.opt.timestep*1000
            t = start + step*np.arange(len(forces))
            metrics = support(t,forces[:,:2],forces[:,2],np.interp(t,hw["ms"][k:e+1],gap),step)
            cases.append(dict(vx=vx,history=history,delta_mm=(x[-1]-x[0]).tolist(),hip_mm=hip.sum(0).tolist(),
                knee_mm=knee.sum(0).tolist(),initial_lowest=nominal_height[k][1],initial_gap_mm_RL=nominal_height[k][2].tolist(),
                support=metrics[f"{start}_{stop}"]))
        results[f"{start}_{stop}"] = dict(valid=len(cases), cases=cases,
            median_delta_mm_RL=np.median([c["delta_mm"] for c in cases],axis=0).tolist() if cases else None,
            median_simultaneous_support_ms=float(np.median([c["support"]["guide_loaded_left_air_ms"] for c in cases])) if cases else None)
    return results


def parameters(model):
    spec = model["models"]["nominal"]
    keys = ("range","armature","damping","friction_loss","static_friction_nm")
    joints = {j["name"]:{k:j.get(k) for k in keys} for j in spec["joints"]}
    spring = model["calibration"]["spring"]
    return dict(joints=joints, guide_geometries=guides(spec),
        body_contact_geom_count=len(spec["bodies"][0]["geoms"]),
        spring={k:spring.get(k) for k in ("seal_friction_n","viscous_damping_ns_m","free_pin_distance_m","curve")},
        hip_knee_encoder_deflection_rad_per_nm=spec["encoder_deflection_rad_per_nm"],
        nominal_nm_per_feedback_amp=model["nominal_nm_per_feedback_amp"],
        wheel_actuator_delay_steps=[model["motor_response"]["delay_steps"][i] for i in W],
        wheel_actuator_time_constant_s=[model["motor_response"]["time_constant_s"][i] for i in W])


def wheel_factor_controls(stock, direct, hw, geom, field):
    # Retain the chassis and independently change motor conversion, armature,
    # wheel drag and radius. Command filters are bypassed by measured current.
    records = {}
    for gain, inertia, drag, radius in product((False,True), repeat=4):
        bundle = deepcopy(stock)
        joints = bundle["models"]["nominal"]["joints"]
        direct_joints = direct["models"]["nominal"]["joints"]
        passive = bundle["calibration"]["passive_drive"]
        if radius:
            radius_m = direct["calibration"]["wheel_radius_m"]
            bundle["calibration"]["wheel_radius_m"] = radius_m
            for body in bundle["models"]["nominal"]["bodies"]:
                if body["name"] in ("right_wheel","left_wheel"):
                    body["geoms"][0]["size"][0] = radius_m
        for i in W:
            if gain:
                bundle["nominal_nm_per_feedback_amp"][i] = direct["nominal_nm_per_feedback_amp"][i]
            if inertia:
                joints[i]["armature"] = direct_joints[i]["armature"]
            if drag:
                for joint_key, calibration_key in (("damping","damping_nms_rad"),("friction_loss","frictionloss_nm")):
                    joints[i][joint_key] = direct_joints[i][joint_key]
                    passive[calibration_key][i] = direct_joints[i][joint_key]
        name = "".join(str(int(x)) for x in (gain,inertia,drag,radius))
        records[name], *_ = full(bundle,hw,hw,geom,field)
    return records


def main():
    stock = json.loads(audit.MODEL.read_bytes())
    source = json.loads(DEFAULT.read_bytes())
    cfg_path = OUT/"m3508_direct_profile.json"
    cfg = json.loads(cfg_path.read_bytes())
    proof = json.loads((OUT/"m3508_visible_slow_arcs.json").read_bytes())
    assert cfg["parent_sha256"]==digest(DEFAULT) and source["source_v2_sha256"]==digest(audit.MODEL)
    direct = build_profile(source,cfg)
    nominal = direct["model"]
    stock_parent = dict(source, model=stock, knee_peaks_nm=[0.,0.])
    stock_direct = build_profile(stock_parent,cfg)
    geom = HubGeometry(build_model(nominal["models"]["nominal"]))
    params = dict(stock_v2=parameters(stock),direct_reference=parameters(nominal),guide_variants=ARMS,
                  transfer_parent_case=source["active_case"],transfer_knee_centres_rad=source["knee_centres_rad"],
                  transfer_knee_width_rad=source["knee_width_rad"],transfer_knee_peaks_nm=source["knee_peaks_nm"],
                  direct_profile=cfg,archive_rim_divisor=proof["archive_angle_divisor"])
    result = dict(source_sha256=dict(stock=digest(audit.MODEL),parent=digest(DEFAULT),direct=digest(cfg_path)),
                  tested_parameters=params,trials={},position="Forward wheel hub relative to ipsilateral hip in the trunk frame",
                  support_definition="Front guides >=5 N total, left tyre <0.1 N and floor clearance >1 mm",
                  protocol="Same measured current; all collisions enabled. Whole capture plus free restarts from reconstructed measured state.")
    charts = {}
    for tag in (FIT,CHECK):
        capture = read_capture(tag)
        assert capture[4]["raw_sha256"]==proof["trials"][tag]["trace_sha256"]
        hw = prepare(capture,cfg["shaft_kt_nm_per_a"],archive_angle_divisor=proof["archive_angle_divisor"])
        field, hip, knee = geom.decompose(link_angles(hw,nominal))
        pos, omega = observed_state(hw,nominal)
        wins = [(398,450),(450,500)] + ([(620,670)] if tag==CHECK else [])
        t = hw["ms"]
        data = dict(dense_sha256=hw["trace_sha"],field=motion(t,field,hip,knee),arms={})
        traces = {"field": field}
        data["arms"]["stock_v2"],traces["stock_v2"],*_=full(stock,hw,hw,geom,field)
        with load_profile(stock_direct) as bundle:
            data["arms"]["stock_with_direct_wheels"],traces["stock_with_direct_wheels"],*_=full(bundle,hw,hw,geom,field)
            for drop in (4.,8.):
                name = f"stock_direct_guide_{int(drop)}mm"
                changed = change_front_guides(stock_direct,drop,None)
                data["arms"][name],traces[name],*_=full(changed["model"],hw,hw,geom,field)
        for name,(drop,time) in ARMS.items():
            with load_profile(change_front_guides(direct,drop,time)) as bundle:
                data["arms"][name],traces[name],*_=full(bundle,hw,hw,geom,field)
                data["arms"][name]["restart"] = restarts(bundle,hw,pos,omega,geom,wins)
            row=data["arms"][name]
            print(tag,name,"late hub RMS",np.round(row["late_hub_rmse_mm_RL"],1),
                  "guide + lifted L ms",round(row["support"]["398_450"]["guide_loaded_left_air_ms"],1),
                  "restart",[(k,np.round(v["median_delta_mm_RL"],1).tolist(),v["median_simultaneous_support_ms"])
                             for k,v in row["restart"].items()],flush=True)
        factors = wheel_factor_controls(stock,stock_direct["model"],hw,geom,field)
        data["wheel_factor_controls_gain_inertia_drag_radius"] = factors
        for archive_key, arm in (("0000","stock_v2"),("1111","stock_with_direct_wheels")):
            np.testing.assert_allclose(
                factors[archive_key]["knee_rmse_deg_RL"],
                data["arms"][arm]["knee_rmse_deg_RL"],atol=1e-7,rtol=0.)
        result["trials"][tag]=data
        charts[tag]=(t,traces)
    (OUT/"m3508_front_guide_pair.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    np.savez_compressed(OUT/"m3508_front_guide_pair_traces.npz",**{
        f"{tag}_{channel}":v for tag,(t,x) in charts.items() for channel,v in ({"t_ms":t}|x).items()})
    plot(charts)


def plot(charts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig,axes = plt.subplots(2,1,figsize=(8.2,5.9),layout="constrained")
    choices = (
        ("field","Hardware encoder + CAD","#182934","-"),
        ("stock_v2","Original V2","#767f92","--"),
        ("stock_with_direct_wheels","V2 with 1:1 wheels only","#7b4d98",":"),
        ("direct_reference","1:1 replay reference","#177b83","-"),
        ("guide_8mm_stiffer","1:1 + front guides, 8 mm / 20 ms","#c45c36","--"),
    )
    for ax,(tag,(t,traces)) in zip(axes,charts.items()):
        ax.axvspan(398,450,alpha=.10,color="#849eaa")
        for name,label,color,linestyle in choices:
            x = traces[name][:,1]
            ax.plot(t,x-x[175],label=label,color=color,linestyle=linestyle,linewidth=1.7)
        ax.set(xlim=(280,t[-1]),ylabel="Left hub travel (mm)",
               title=f"27 Nov | {tag[:2]}:{tag[2:4]}:{tag[4:]}  | relative to hip at 350 ms")
        ax.grid(axis="y",alpha=.2)
    axes[0].legend(ncol=2,fontsize=8,loc="upper left")
    axes[-1].set_xlabel("Time since first motor command (ms)")
    fig.savefig(OUT/"m3508_front_guide_pair.png",dpi=165)


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        main()
