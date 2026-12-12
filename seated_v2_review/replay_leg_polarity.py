"""Offline only. Test actuator, encoder, and paired rewiring hypotheses from measured starts."""
import itertools
import json
from pathlib import Path

import numpy as np
import torch

import calibrate_supported_knee as bench
from calibrate_supported_knee import audit


OUT = audit.HERE / "results/leg_polarity_1128"
LEG = [0, 1, 3, 4]
HIP = [0, 3]
KNEE = [1, 4]
SIDES = np.array([1., -1.])


def candidates():
    for swap in (False, True):
        for bits in itertools.product((1, -1), repeat=4):
            name = ("swapped_" if swap else "") + "".join("+" if v == 1 else "-" for v in bits)
            yield name, ([3, 4, 2, 0, 1, 5] if swap else list(range(6))), [*bits[:2], 1, *bits[2:], 1]
    yield "swap_hip_knee_right", [1, 0, 2, 3, 4, 5], [1]*6
    yield "swap_hip_knee_left", [0, 1, 2, 4, 3, 5], [1]*6
    yield "swap_hip_knee_both", [1, 0, 2, 4, 3, 5], [1]*6
    yield "swap_all_six_by_side", [3, 4, 5, 0, 1, 2], [1]*6
    for name, wheels in (("right", [-1,1]), ("left", [1,-1]), ("both", [-1,-1])):
        yield f"reverse_{name}_wheel", list(range(6)), [1, 1, wheels[0], 1, 1, wheels[1]]


def reconstruct(hw, order, signs, ratio):
    # Keep the observed initial pose as an independent anchor. Compare relative motion;
    # a constant re-zero alone cannot fit any later sample.
    arm0, speed0 = audit.c_sensor(hw["q"][0], hw["vel"][0], ratio)
    path = Path(hw["tag"])/"high_frequency/result.json"
    live = [r for r in json.loads(path.read_bytes())["samples"] if r["mode"] == 3]
    np.testing.assert_array_equal([r["tick"]-hw["origin"] for r in live[:len(hw["ms"])]],hw["ms"])
    raw = np.array([r["raw"] for r in live[:len(hw["ms"])]], dtype=np.int64)
    delta = (np.diff(raw, axis=0) + 4096) % 8192 - 4096
    # Wheel positions use firmware multi-turn prediction, retain its unwrapped trajectory.
    shift = np.zeros_like(hw["q"])
    shift[1:, LEG] = np.cumsum(delta[:, LEG], axis=0)*np.array([-1,-1,1,1])*(2*np.pi/8192)
    shift[:, [2,5]] = hw["q"][:, [2,5]] - hw["q"][0, [2,5]]
    arm = arm0 + shift[:, order]*signs
    speed = speed0[order]*signs
    half = (arm[:, KNEE]-arm[:, HIP])*.5
    beta = half + np.arcsin(ratio*np.sin(half))
    q = arm.copy()
    q[:, HIP] = SIDES*arm[:, HIP]
    q[:, KNEE] = SIDES*(beta-np.pi/2)
    slope = .5 + .5*ratio*np.cos(half[0])/np.sqrt(1-(ratio*np.sin(half[0]))**2)
    qd0 = speed.copy()
    qd0[HIP] = SIDES*speed[HIP]
    qd0[KNEE] = SIDES*slope*(speed[KNEE]-speed[HIP])
    return q, qd0, arm[:, LEG], bool(np.all((half > -np.pi+.0005) & (half < -.0005)))


def metrics(q, pitch, field_q, field_pitch, arm, ratio, invalid, valid_branch):
    sim_arm = np.array([audit.c_sensor(a, np.zeros(6), ratio)[0][LEG] for a in q])
    rms = np.degrees(np.sqrt(np.mean((q[:, LEG]-field_q[:, LEG])**2, axis=0)))
    arm_rms = np.degrees(np.sqrt(np.mean(((sim_arm-sim_arm[0])-(arm-arm[0]))**2, axis=0)))
    pitch_rms = np.sqrt(np.mean((pitch-field_pitch)**2))
    travel = np.degrees(q[262, KNEE]-q[199, KNEE])
    measured = np.degrees(field_q[262, KNEE]-field_q[199, KNEE])
    wheel = np.degrees(np.sqrt(np.mean(((q[:,[2,5]]-q[0,[2,5]]) -
                              (field_q[:,[2,5]]-field_q[0,[2,5]]))**2,axis=0)))
    return dict(knees=travel.tolist(), encoder_knees=measured.tolist(), angle_rmse=rms.tolist(),
                wheel_travel_rmse=wheel.tolist(),
                shaft_rmse=arm_rms.tolist(), pitch_rmse=float(pitch_rms),
                score=float(np.mean([*rms, pitch_rms])), shaft_score=float(np.mean([*arm_rms, pitch_rms])),
                table_excursions=int(invalid), encoder_branch_valid=valid_branch)


def run(tag, bundle):
    hw = bench.load_dense(tag)
    field_sha = hw["trace_sha"]
    # Same time coverage and physical initial pose for every arm, no stop override on hardware.
    for k in ("q","ms","current","torque","vel","gyro","pitch","wheel"):
        hw[k] = hw[k][:263]
    gains = np.array(bundle["nominal_nm_per_feedback_amp"])
    ratio = bundle["models"]["nominal"]["linkage_ratio"]
    nominal_q, nominal_vel, nominal_arm, branch = reconstruct(hw, list(range(6)), np.ones(6), ratio)
    np.testing.assert_allclose(nominal_q, hw["q"], atol=3e-6)
    raw_input = hw["current"]*gains
    prior = np.load(audit.HERE/f"results/grounded_boundary_1128/{tag}_free_w7.npz")["simulation"]
    assert branch
    rows = {}
    cache = {}
    for name, order, signs in candidates():
        signs = np.array(signs)
        measured_q, vel0, measured_arm, valid = reconstruct(hw, order, signs, ratio)
        current = (raw_input[:, order]*signs)/gains
        for layer in ("drive", "encoder", "paired"):
            target, shaft, velocity, legal = ((nominal_q, nominal_arm, nominal_vel, True)
                                             if layer == "drive" else (measured_q, measured_arm, vel0, valid))
            source_current = hw["current"] if layer == "encoder" else current
            key = (velocity.tobytes(), source_current.tobytes())
            if key not in cache:
                start = dict(hw["first"], qd_rad_s=velocity.tolist())
                trace = bench.replay(bundle, dict(hw, first=start, current=source_current), feedback=True)
                cache[key] = trace["q"], trace["pitch"], trace["spring_invalid_steps"]
            q, pitch, invalid = cache[key]
            if name == "++++":
                # Compare a second implementation of the same open-loop physics.
                np.testing.assert_allclose(q, prior[:,1:7], atol=2e-4, rtol=0)
                np.testing.assert_allclose(pitch, prior[:,7], atol=.025, rtol=0)
            rows[f"{layer}:{name}"] = metrics(q,pitch,target,hw["pitch"],shaft,ratio,invalid,legal)
    return dict(source_sha=field_sha,rows=rows)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    bundle = json.loads(audit.MODEL.read_bytes())
    torch.set_num_threads(1)
    ranks = {}
    with torch.inference_mode():
        for tag in (bench.FIT,bench.CHECK):
            result = run(tag,bundle)
            (OUT/f"{tag}.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
            for layer in ("drive","encoder","paired"):
                rows = result["rows"]
                good = [k for k,v in rows.items() if k.startswith(layer+":") and v["encoder_branch_valid"]
                        and not v["table_excursions"]]
                if tag == bench.FIT:
                    ranks[layer] = sorted(good,key=lambda k:rows[k]["score"])[:5]
                print(tag,layer,[(k,round(rows[k]["score"],2)) for k in ranks[layer]],flush=True)
            if tag == bench.FIT:
                (OUT/"first_trial_selection.json").write_text(json.dumps(ranks,indent=2)+"\n")
