"""Rebuild the two wheel channels at 1:1 and replay the two 27 November captures offline."""
import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import mujoco
import torch

from calibrate_supported_knee import AXES, digest, load_dense, replay
from register_support_camera_1128 import OUT
from replay_transfer_profile_1128 import DEFAULT, load_profile


W = [2, 5]                         # right, left, CAN IDs 3 and 2
SIGNS = np.array([-1., 1.])
LEGACY = 15.88                     # historical firmware angle, RPM and command convention
KT = .3 / (3591 / 187)             # ideal estimate from the assembled P19
AMP_PER_COUNT = 20 / 16384
FIT, CHECK = "222642", "223449"


def read_capture(tag):
    hw = load_dense(tag)
    path = Path(hw["tag"]) / "high_frequency/result.json"
    samples = [s for s in json.loads(path.read_bytes())["samples"] if s["mode"] == 3]
    np.testing.assert_array_equal([s["tick"] - hw["origin"] for s in samples], hw["ms"])
    raw = np.array([s["raw"] for s in samples])[:, W]
    ticks = np.array([s["motor_tick"] for s in samples])[:, W]
    delta = (np.diff(raw, axis=0) + 4096) % 8192 - 4096
    angle = np.vstack([np.zeros(2), np.cumsum(delta * (2 * np.pi / 8192) * SIGNS, axis=0)])
    velocity = np.array([s["motor_velocity"] for s in samples])[:, W] * LEGACY
    tick_dt = np.diff(ticks, axis=0) / 1000
    if np.any(tick_dt < 0) or np.any(abs(velocity[1:]) * tick_dt >= np.pi):
        raise ValueError("Raw per-frame unwrapping is ambiguous")
    np.testing.assert_allclose(angle, (hw["q"][:, W] - hw["q"][0, W]) * LEGACY, atol=.0001)
    # The dense buffer has the controller request. Reproduce the firmware clip, cast/truncation
    # and wire quantum, and use actual submitted bytes wherever they were captured.
    legacy_gain = SIGNS * KT * LEGACY
    words = np.trunc(np.clip(hw["torque"][:, W] / legacy_gain / AMP_PER_COUNT, -16384, 16384)).astype(int)
    episode = json.loads((path.parent.parent / "episode.json").read_bytes())["samples"]
    common = {}
    for row in episode:
        dt = row["tick_ms"] - hw["origin"]
        if row["mode"] == 3 and row["submitted_mask"] == 3 and 0 <= dt <= hw["ms"][-1] and dt % 2 == 0:
            packet = bytes(row["dji"])
            common[dt // 2] = [int.from_bytes(packet[j:j+2], "big", signed=True) for j in (4, 2)]
    if not common:
        raise ValueError("No submitted CAN packets for this capture")
    idx, wire = np.array(list(common)), np.array(list(common.values()))
    err = np.max(abs(words[idx] - wire), axis=0)
    if max(err) > 1:
        raise ValueError(f"Historical command/CAN mismatch {err}")
    words[idx] = wire
    command_a = words * AMP_PER_COUNT
    speed_integral = np.sum(.5 * (velocity[1:] + velocity[:-1]) * tick_dt, axis=0)
    checks = dict(raw_sha256=digest(path), dense_sha256=hw["trace_sha"],
                  active_samples=len(raw), directly_captured_command_pairs=len(wire),
                  reconstructed_command_pairs=len(raw)-len(wire), wire_max_error_counts=err.tolist(),
                  largest_message_gap_ms=(1000*tick_dt.max(0)).tolist(),
                  last_raw_travel_rev=(angle[-1]/(2*np.pi)).tolist(),
                  integrated_rpm_travel_rev=(speed_integral/(2*np.pi)).tolist(),
                  max_abs_direct_speed_rpm=(abs(velocity).max(0)*60/(2*np.pi)).tolist(),
                  max_abs_reported_current_a=abs(hw["current"][:, W]).max(0).tolist(),
                  max_abs_request_a=abs(command_a).max(0).tolist())
    return hw, angle, velocity, command_a, checks


def filter_current(command, delay, tau):
    state = 0.
    alpha = 1. if tau == 0 else -np.expm1(-.002/tau)
    result = np.empty(len(command))
    for i in range(len(command)):
        state += alpha * ((command[i-delay] if i >= delay else 0.) - state)
        result[i] = state
    return result


def fit_response(capture):
    hw, _, _, cmd, _ = capture
    result = []
    for side, axis in enumerate(W):
        target = hw["current"][:, axis]
        choices = [(np.mean((filter_current(cmd[:, side], d, t) - target)**2), d, t)
                   for d in range(6) for t in np.arange(0, .0201, .001)]
        mse, delay, tau = min(choices)
        result.append(dict(delay_steps=delay, tau_s=float(tau), fit_current_rmse_a=float(np.sqrt(mse))))
    return result


def build_profile(parent, config):
    p = deepcopy(parent)
    p["wheel_efficiency"] = 1.
    model = p["model"]
    spec = model["models"]["nominal"]
    cal = model["calibration"]
    motor = model["motor_response"]
    if "chassis_principal_inertia_kg_m2" in config:
        inertia = np.asarray(config["chassis_principal_inertia_kg_m2"],dtype=float)
        chassis = spec["bodies"][0]
        if (chassis["name"]!="base_link" or inertia.shape!=(3,) or not np.isfinite(inertia).all()
                or min(inertia)<=0. or inertia.sum()<=2.*max(inertia)):
            raise ValueError("Invalid chassis principal inertia for the direct-drive replay")
        chassis["inertia"] = inertia.tolist()
    if "left_flex_reach_rad" in config:
        knee = spec["joints"][4]
        upper = config["left_flex_reach_rad"]
        if knee["name"] != "lf1_Joint" or not np.isfinite(upper) or upper < knee["range"][1]:
            raise ValueError("Invalid left-knee reach for the native replay")
        knee["range"][1] = upper
    for side, idx in enumerate(W):
        signed_gain = SIGNS[side] * config["shaft_kt_nm_per_a"]
        joint = spec["joints"][idx]
        wheel = next(b for b in spec["bodies"] if b["name"] == joint["body"])
        joint.update(armature=config["extra_rotor_inertia_kg_m2"], damping=config["viscous_nm_s_rad"],
                     friction_loss=config["coulomb_nm"], static_friction_nm=0.)
        tire = wheel["geoms"][0]
        tire["size"][0] = config["radius_m"]
        if "tire_friction_override" in config:
            tire["contact_priority"] = 1
            tire["friction"][0] = config["tire_friction_override"]
        model["nominal_nm_per_feedback_amp"][idx] = float(signed_gain)
        motor["feedback_equivalent_nm_per_amp"][idx] = float(signed_gain)
        motor["delay_steps"][idx] = config["response"][side]["delay_steps"]
        motor["time_constant_s"][idx] = config["response"][side]["tau_s"]
        cal["passive_drive"]["damping_nms_rad"][idx] = joint["damping"]
        cal["passive_drive"]["frictionloss_nm"][idx] = joint["friction_loss"]
    cal["wheel_radius_m"] = config["radius_m"]
    cal["reflected_inertia"]["wheel_output_kg_m2"] = config["extra_rotor_inertia_kg_m2"]
    # Native open-loop replay uses recorded currents/words; the parent's policy action
    # limits and speed observations must not be used to deploy this replay profile.
    return p


def leg_response_variant(profile, *, leg_gain=1., spring_gain=1.):
    """Offline sensitivity variant. Keep wheel drive, floor contact and torque limits unchanged."""
    if not all(np.isfinite(gain) and gain > 0 for gain in (leg_gain, spring_gain)):
        raise ValueError("Leg drive and spring multipliers must be positive and finite")
    variant = deepcopy(profile)
    model = variant["model"]
    curve = model["calibration"]["spring"]["curve"]
    curve["force_n"] = [force * spring_gain for force in curve["force_n"]]
    for channel in (0, 1, 3, 4):
        model["nominal_nm_per_feedback_amp"][channel] *= leg_gain
        model["motor_response"]["feedback_equivalent_nm_per_amp"][channel] *= leg_gain
    return variant


def prepare(capture, kt, *, archive_angle_divisor=1.):
    source, angle, velocity, command, _ = capture
    if not np.isfinite(archive_angle_divisor) or archive_angle_divisor<=0:
        raise ValueError("Historical angle scale must be positive and finite")
    hw = dict(source, first=dict(source["first"]), q=source["q"].copy(), torque=source["torque"].copy(),
              vel=source["vel"].copy())
    # Absolute rim phase relative to encoder index is unmeasured. Wheel rotation is
    # continuous and metrics use differences. Choose phase zero at the first sample.
    hw["q"][:, W] = angle / archive_angle_divisor
    hw["torque"][:, W] = command * (SIGNS * kt)
    hw["vel"][:, W] = velocity / archive_angle_divisor
    hw["wheel"] = hw["vel"][:, W]
    hw["first"].update(q_rad=hw["q"][0].tolist(), qd_rad_s=hw["vel"][0].tolist())
    return hw


def archive_scale(capture, tag):
    """Apply an observation correction only to the two camera-verified recordings."""
    proof = json.loads((OUT/"m3508_visible_slow_arcs.json").read_bytes())
    if capture[4]["raw_sha256"] != proof["trials"][tag]["trace_sha256"]:
        raise ValueError("Optical evidence belongs to a different capture")
    return proof["archive_angle_divisor"]


def run(profile, hw, feedback):
    with load_profile(profile) as bundle:
        sim = replay(bundle, hw, feedback=feedback)
    sim_delta = sim["q"] - sim["q"][0]
    real_delta = hw["q"] - hw["q"][0]
    wheel_diff = (sim_delta-real_delta)[:, W]
    pitch_diff = sim["h723_pitch_deg"]-hw["pitch"]
    return dict(field_rev=(real_delta[-1,W]/(2*np.pi)).tolist(),
                sim_rev=(sim_delta[-1,W]/(2*np.pi)).tolist(),
                wheel_rmse_rev=(np.sqrt(np.mean(wheel_diff**2,axis=0))/(2*np.pi)).tolist(),
                speed_rmse_rad_s=np.sqrt(np.mean((sim["wheel"]-hw["wheel"])**2, axis=0)).tolist(),
                knees_rmse_deg=np.degrees(np.sqrt(np.mean((sim["q"][:,[1,4]]-hw["q"][:,[1,4]])**2,axis=0))).tolist(),
                pitch_rmse_deg=float(np.sqrt(np.mean(pitch_diff**2))), spring_outside_steps=sim["spring_invalid_steps"])


def isolated_wheel_response(profile, hw):
    """Counterfactual fixed axle, frictionless, no contact, with the logged wheel current."""
    spec = profile["model"]["models"]["nominal"]
    result = []
    for idx in W:
        joint = spec["joints"][idx]
        body = next(b for b in spec["bodies"] if b["name"] == joint["body"])
        rot = np.empty(9)
        mujoco.mju_quat2Mat(rot,np.array(body["inertia_quat"]))
        axis = np.asarray(joint["axis"])
        principal_axis = rot.reshape(3,3).T @ axis
        offset = np.asarray(body["com"])-np.asarray(joint["pos"])
        J = float(np.dot(body["inertia"],principal_axis**2)+body["mass"]*np.linalg.norm(np.cross(axis,offset))**2)
        net_inertia = J+joint["armature"]
        torque = hw["current"][:, idx] * profile["model"]["nominal_nm_per_feedback_amp"][idx]
        dt = np.diff(hw["ms"])/1000
        omega = hw["vel"][0,idx]+np.r_[0.,np.cumsum(torque[:-1]*dt/net_inertia)]
        result.append(dict(wheel_body_axial_inertia_kg_m2=J,additional_inertia_kg_m2=joint["armature"],
                           fixed_axle_end_rev=float(np.sum((omega[1:]+omega[:-1])*.5*dt)/(2*np.pi)),
                           fixed_axle_peak_rpm=float(abs(omega).max()*60/(2*np.pi))))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial",choices=(FIT,CHECK),help="Replay one capture using the saved 1:1 profile")
    parser.add_argument("--profile",type=Path,default=OUT/"m3508_direct_profile.json")
    parser.add_argument("--input",choices=("current","command"),default="current")
    parser.add_argument("--leg-drive-gain", type=float, default=1.,
                        help="Offline trial multiplier on four leg torque-per-amp coefficients")
    parser.add_argument("--observations",choices=("raw","archive-rim"),
                        help="Single-trial default: camera-checked archive-rim. Use raw explicitly for the counterfactual.")
    args = parser.parse_args()
    if not args.trial and args.observations not in (None,"raw"):
        parser.error("--observations archive-rim requires --trial")
    if not np.isfinite(args.leg_drive_gain) or args.leg_drive_gain <= 0:
        parser.error("--leg-drive-gain must be positive and finite")
    if not args.trial and args.leg_drive_gain != 1.:
        parser.error("--leg-drive-gain requires --trial")
    parent = json.loads(DEFAULT.read_bytes())
    if args.trial:
        cfg = json.loads(args.profile.read_bytes())
        if cfg["ratio"] != 1 or cfg["parent_sha256"] != digest(DEFAULT):
            raise ValueError("Unexpected transmission or parent profile")
        capture = read_capture(args.trial)
        observation = args.observations or "archive-rim"
        scale = archive_scale(capture,args.trial) if observation=="archive-rim" else 1.
        trial = prepare(capture,cfg["shaft_kt_nm_per_a"],archive_angle_divisor=scale)
        profile = leg_response_variant(build_profile(parent,cfg), leg_gain=args.leg_drive_gain)
        result = run(profile,trial,args.input=="current")
        result.update(observation_reference=observation,archive_angle_divisor=scale,mechanical_ratio=cfg["ratio"],
                      leg_drive_gain=args.leg_drive_gain,
                      nominal_left_knee_upper_rad=profile["model"]["models"]["nominal"]["joints"][4]["range"][1],
                      chassis_principal_inertia_kg_m2=profile["model"]["models"]["nominal"]["bodies"][0]["inertia"],
                      wheel_profile_sha256=digest(args.profile),
                      shaft_kt_nm_per_a=cfg["shaft_kt_nm_per_a"],raw_can_travel_rev=capture[4]["last_raw_travel_rev"])
        print(json.dumps(result,indent=2,allow_nan=False))
        return
    captures = {tag:read_capture(tag) for tag in (FIT, CHECK)}
    response = fit_response(captures[FIT])
    nominal = dict(ratio=1., radius_m=.0575, shaft_kt_nm_per_a=KT, extra_rotor_inertia_kg_m2=.00003,
                   viscous_nm_s_rad=.0001, coulomb_nm=.005, response=response, wheel_order=["right","left"],
                   signed_axes=SIGNS.tolist(), current_scale_a_per_count=AMP_PER_COUNT,
                   scope="Native open-loop replay overlay only; relative rim phase zero at capture start.",
                   provenance="Direct mechanical coupling confirmed by operator. Additional rotor inertia, shaft Kt and drag are hypotheses. CAD wheel inertias retained.",
                   parent_sha256=digest(DEFAULT), nominal_direct_fit_trial=FIT)
    if not np.isclose(parent["model"]["nominal_nm_per_feedback_amp"][5]/KT, LEGACY):
        raise ValueError("This decoder requires the 15.88 historical firmware")
    report = dict(order=nominal["wheel_order"], electrical_fit_trial=FIT, held_out_trial=CHECK, trials={})
    for tag, cap in captures.items():
        hw = prepare(cap, KT)
        checks = dict(cap[4])
        checks["report_current_rmse_a"] = [
            float(np.mean((filter_current(cap[3][:,s], r["delay_steps"], r["tau_s"])-hw["current"][:,idx])**2)**.5)
            for s,(idx,r) in enumerate(zip(W,response))]
        checks["peak_estimated_shaft_nm"] = (abs(hw["current"][:, W]).max(0)*KT).tolist()
        profile = build_profile(parent,nominal)
        checks["direct_feedback"] = run(profile, hw, True)
        checks["direct_request"] = run(profile, hw, False)
        checks["isolated_wheels"] = isolated_wheel_response(profile,hw)
        report["trials"][tag]=checks
        print(tag,json.dumps(checks),flush=True)
    # Separate sensitivity tests; never pick parameters by minimizing the withheld trial.
    report["sensitivity"]={}
    for name, overrides in {
        "zero_extra_drag_inertia":dict(extra_rotor_inertia_kg_m2=0.,viscous_nm_s_rad=0.,coulomb_nm=0.),
        "higher_drag_inertia":dict(extra_rotor_inertia_kg_m2=.00008,viscous_nm_s_rad=.0004,coulomb_nm=.015),
        "upper_kt":dict(shaft_kt_nm_per_a=.020),
        "low_wheel_floor_friction":dict(tire_friction_override=.10),
        "near_sliding_wheel_floor":dict(tire_friction_override=.02),
    }.items():
        cfg=nominal | overrides
        report["sensitivity"][name] = {tag:run(build_profile(parent,cfg),prepare(cap,cfg["shaft_kt_nm_per_a"]),True)
                                        for tag,cap in captures.items()}
    for path, value in ((args.profile,nominal),(OUT/"m3508_direct_replay.json",report)):
        path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        main()
