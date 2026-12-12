"""Check whether progressive tyre loading delays the left knee's early return."""

import argparse
import json
from itertools import product
from unittest.mock import patch
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import torch

from calibrate_supported_knee import digest, replay
from check_swing_contact_impulse_1128 import flat_axis, momentum
from diagnose_leg_swing_drives_1128 import HubGeometry, rms
from localize_loaded_response_1128 import causal_rate, integrate
from native_model import build_model, model_tree, numbers
from probe_loaded_shaft_1128 import observed_state
from register_support_camera_1128 import OUT, link_angles
from replay_front_guide_support_1128 import motion
from replay_m3508_direct_1128 import (
    CHECK, DEFAULT, FIT, W, archive_scale, build_profile, load_profile, prepare, read_capture,
)

import contact_replay


WINDOWS = ((350, 400), (400, 450), (450, 500), (500, 550), (550, 600), (600, 650), (650, 700))
ARMS = {
    "reference": (None, False),
    "matched_priority": (None, False),
    "progressive_3mm": ((.65, .98, .003, .5, 2.), False),
    "progressive_6mm": ((.40, .98, .006, .5, 2.), False),
    "progressive_9mm": ((.25, .98, .009, .5, 2.), False),
    "rounded": (None, True),
    "rounded_progressive_3mm": ((.65, .98, .003, .5, 2.), True),
    "rounded_progressive_6mm": ((.40, .98, .006, .5, 2.), True),
}
IMPACT_ARMS = {
    # Time constant times damping ratio determines positive-format normal stiffness.
    # These are sensitivity cases for the same tyre footprint, not measured stiffnesses.
    "reference": None,
    "matched_priority": None,
    "tyre_8ms": (.008, 1., None),
    "tyre_8ms_low_damping": (.008/.55, .55, None),
    "tyre_4ms": (.004, 1., None),
    "tyre_4ms_low_damping": (.004/.55, .55, None),
    "tyre_2ms": (.002, 1., None),
    "tyre_low_grip": (.014, 1., .35),
    "tyre_high_grip": (.014, 1., 1.10),
}


def native_mix(m):
    """Read actual mixed wheel/floor contact parameters from the reference."""
    d = mujoco.MjData(m)
    d.qpos[2] = -1.
    mujoco.mj_kinematics(m,d)
    mujoco.mj_collision(m,d)
    floor = m.geom("floor").id
    params = {}
    for side in ("right", "left"):
        name = f"{side}_wheel_0"
        gid = m.geom(name).id
        c = next(c for c in d.contact if {int(c.geom1),int(c.geom2)}=={floor,gid})
        assert c.dim==3 and abs(c.friction[0]-c.friction[1])<1e-9
        params[name] = dict(solref=c.solref.copy(), solimp=c.solimp.copy(),
                           friction=c.friction[[0,2,3]].copy())
    return params


def variant(spec, arm, mix, impact_mode=False):
    if arm=="reference":
        return build_model(spec)
    preference, rounded = (None, False) if impact_mode else ARMS[arm]
    impact = IMPACT_ARMS[arm] if impact_mode else None
    tree = model_tree(spec)
    for name,contact in mix.items():
        elem = tree.find(f".//geom[@name='{name}']")
        assert elem is not None
        elem.set("priority","1")
        solref = contact["solref"] if impact is None else impact[:2]
        friction = contact["friction"].copy()
        if impact is not None and impact[2] is not None:
            friction[0] = impact[2]
        elem.set("solref",numbers(solref))
        elem.set("solimp",numbers(preference if preference is not None else contact["solimp"]))
        elem.set("friction",numbers(friction))
        if rounded:
            r,w = map(float,elem.get("size").split())
            elem.set("type","ellipsoid")
            elem.set("size",numbers((r,r,w)))
    return mujoco.MjModel.from_xml_string(ET.tostring(tree,encoding="unicode"))


def intervals(ms, mask, minimum_ms):
    sample = float(np.median(np.diff(ms)))
    change = np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int))).reshape(-1,2)
    return [[float(ms[i]),float(ms[j-1]+sample)] for i,j in change if (j-i)*sample>=minimum_ms]


def left_gap_mm(model, poses):
    state = mujoco.MjData(model)
    floor = model.geom("floor").id
    wheel = model.geom("left_wheel_0").id
    distances = []
    for pose in poses:
        state.qpos[:] = pose
        mujoco.mj_kinematics(model,state)
        distances.append(mujoco.mj_geomDistance(model,state,floor,wheel,1.,None))
    return 1000.*np.asarray(distances)


def measure(b,h,geo,observed,arm,mix,impact_mode=False):
    build = lambda s: variant(s,arm,mix,impact_mode)
    with patch.object(contact_replay,"build_model",build):
        sim = replay(b,h,feedback=True,contact=True)
    model = build(b["models"]["nominal"])
    force_time = sim["t_force"]
    left_load = sim["fz"][:,4]
    guides = sim["part_fz"][:,5]
    wheel_gap = left_gap_mm(model,sim["link_qpos"])
    dt = float(np.median(np.diff(force_time)))
    near = force_time>=330.
    legs = sim["link_qpos"][:,7:]
    hub,hip,knee = geo.decompose(legs)
    time = h["ms"]
    left_speed = (legs[10:,4]-legs[:-10,4])/.020
    windows = {}
    for a,z in WINDOWS:
        use = (force_time>=a)&(force_time<z)
        if z<=time[-1]:
            windows[f"{a}_{z}"] = dict(left_wheel_impulse_ns=float(.001*dt*left_load[use].sum()),
                left_wheel_load_peak_n=float(left_load[use].max()),
                guide_impulse_ns=float(.001*dt*guides[use].sum()),
                left_knee_replay_delta_deg=float(np.rad2deg(sim["q"][z//2,4]-sim["q"][a//2,4])),
                left_knee_field_delta_deg=float(np.rad2deg(h["q"][z//2,4]-h["q"][a//2,4])))
    knee_error = np.rad2deg(sim["q"][:,[1,4]]-h["q"][:,[1,4]])
    return motion(time,hub,hip,knee)|dict(
        late_hub_rmse_mm_RL=rms((hub-observed)[time>=450]).tolist(),
        knee_rmse_deg_RL=rms(knee_error).tolist(),
        rim_rmse_deg_RL=np.rad2deg(rms((sim["q"]-sim["q"][0]-h["q"]+h["q"][0])[:,W])).tolist(),
        pitch_rmse_deg=float(rms(sim["h723_pitch_deg"]-h["pitch"])),
        left_wheel_loaded_ge5n_ms=intervals(force_time,near&(left_load>=5.),6.),
        front_guide_loaded_ge5n_ms=intervals(force_time,near&(guides>=5.),6.),
        left_knee_extension_ms=intervals(time[5:-5],(time[5:-5]>=330.)&(left_speed<-.25),10.),
        left_knee_underpredicts_by_5deg_ms=intervals(time,(time>=330.)&(knee_error[:,1]<-5.),16.),
        loaded_windows=windows,lowest_left_wheel_gap_mm=float(np.min(wheel_gap[time>=330])),
        spring_invalid_steps=int(sim["spring_invalid_steps"]))


def impact_windows(bundle, hw, model, measured, gyro, windows):
    gains = np.asarray(bundle["nominal_nm_per_feedback_amp"])
    cap = np.full(6, 20.)
    cap[W] *= np.abs(gains[W])
    motor = np.clip(hw["current"] * gains,-cap,cap)
    plant = contact_replay.Plant(bundle["models"]["nominal"],bundle["calibration"],"cpu")
    geom = HubGeometry(model)
    rows = {}
    for start, end in windows:
        a, e = start//2, end//2
        trials = []
        for dz,vx in product((-2.,0.,2.),(-.25,0.,.25)):
            q = measured[a].copy()
            q[2] += dz*.001
            v = np.r_[vx,0.,causal_rate(measured[:,2],a,7),gyro[a],
                      causal_rate(measured[:,7:],a,7)]
            axis = flat_axis(q[3:7])
            last = None

            def retain(data, _):
                nonlocal last
                last = data.qpos.copy(), data.qvel.copy()

            trajectory = integrate(model,plant,q,v,motor[a:e],motor[a-1],step_observer=retain)
            if trajectory is None or last is None:
                continue
            angular_impulse = momentum(model,*last,axis)-momentum(model,q,v,axis)
            hub = geom.body_x(last[0][7:])-geom.body_x(q[7:])
            trials.append(dict(dz_mm=dz,vx_m_s=vx,angular_impulse_nms=float(angular_impulse),
                               terminal_pitch_rad_s=float(last[1][4]),left_hub_mm=float(hub[1]),
                               left_knee_deg=float(trajectory[-1,3]-trajectory[0,3])))
        med = {key:float(np.median([x[key] for x in trials])) for key in
               ("angular_impulse_nms","terminal_pitch_rad_s","left_hub_mm","left_knee_deg")} if trials else None
        rows[f"{start}_{end}"] = dict(median=med,trials=trials,
                                      real_terminal_gyro_rad_s=float(gyro[e,1]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--impact-timing",action="store_true")
    impact_mode = parser.parse_args().impact_timing
    config = OUT/"m3508_direct_profile.json"
    c = json.loads(config.read_bytes())
    p = build_profile(json.loads(DEFAULT.read_bytes()),c)
    entries = {}
    arms = IMPACT_ARMS if impact_mode else ARMS
    with load_profile(p) as b:
        model = build_model(b["models"]["nominal"])
        mix = native_mix(model)
        geo = HubGeometry(model)
        for tag in (FIT,CHECK):
            capture = read_capture(tag)
            h = prepare(capture,c["shaft_kt_nm_per_a"],archive_angle_divisor=archive_scale(capture,tag))
            observed,hip,knee = geo.decompose(link_angles(h,b))
            trial = entries[tag] = dict(sha256=h["trace_sha"],field=motion(h["ms"],observed,hip,knee),cases={})
            if impact_mode:
                measured,gyro = observed_state(h,b)
                windows = [(380,430),(430,500)]
                if tag == CHECK:
                    windows += [(540,560),(560,630)]
            for arm in arms:
                result = trial["cases"][arm] = measure(b,h,geo,observed,arm,mix,impact_mode)
                if impact_mode:
                    result["impact_windows"] = impact_windows(b,h,variant(b["models"]["nominal"],arm,mix,True),
                                                              measured,gyro,windows)
                print(tag,arm,"Knee",np.round(result["knee_rmse_deg_RL"],2).tolist(),
                      "late hub",np.round(result["late_hub_rmse_mm_RL"],1).tolist(),
                      "pitch",round(result["pitch_rmse_deg"],2),flush=True)
            for key in ("late_hub_rmse_mm_RL","knee_rmse_deg_RL","pitch_rmse_deg"):
                np.testing.assert_allclose(trial["cases"]["reference"][key],
                    trial["cases"]["matched_priority"][key],rtol=1e-6,atol=1e-6)
    mixed = {n:{k:v.tolist() for k,v in p.items()} for n,p in mix.items()}
    scope = ("Fixed tyre footprint, both wheels use the same candidate normal contact or friction. "
             "Short-window angular impulses are inferred from simulation momentum, not measured wheel loads."
             if impact_mode else
             "Isolation of tyre normal contact parameters and footprint. Reaction forces come from the solver.")
    doc = dict(profile_sha256=digest(config),arms=arms,native_contact_parameters=mixed,trials=entries,scope=scope)
    output = "m3508_tyre_pitch_impact.json" if impact_mode else "m3508_tyre_recontact.json"
    (OUT/output).write_text(json.dumps(doc,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        main()
