"""Native open-loop replay using the 28 November wheel and H723 measurements."""

from copy import deepcopy
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from calibrate_supported_knee import digest, replay
from contact_replay import build_model, held_speed
from diagnose_leg_swing_drives_1128 import HubGeometry
from register_support_camera_1128 import link_angles
from replay_m3508_direct_1128 import DEFAULT, LEGACY, W, build_profile, load_profile


RESULTS = Path(__file__).resolve().parent / "results"
OUT = RESULTS / "wheel_direction_20261128"
TRIAL = OUT / "real_data_collection/wheel_direction_20261128_field_20261128_164906"
TRACE = TRIAL / "high_frequency/result.json"
EPISODE = TRIAL / "episode.json"
TURN = RESULTS / "wheel_turn_fast_20261128_163422/turn_segments.json"
PUSH = RESULTS / "wheel_push_readonly_20261128_164201/summary.json"
BASE = RESULTS / "support_camera_1128/m3508_direct_stock_inertia_profile.json"


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def input_data(scales, trace=TRACE, episode=EPISODE):
    active = [s for s in read(trace)["samples"] if s["mode"] == 3]
    ms = np.array([s["tick"] - active[0]["tick"] for s in active])
    np.testing.assert_array_equal(ms, 2*np.arange(len(active)))
    reference = min(read(episode)["samples"], key=lambda s: abs(s["tick_ms"] - active[0]["tick"]))
    assert abs(reference["tick_ms"] - active[0]["tick"]) <= 2
    q, qd = (np.array([s[key] for s in active]) for key in ("q", "qd"))
    raw = np.array([s["raw"] for s in active])[:, W]
    raw_step = (np.diff(raw, axis=0) + 4096) % 8192 - 4096
    logged_step = np.diff(q[:, W], axis=0) * LEGACY * 8192 / (2*np.pi)
    np.testing.assert_allclose(logged_step, raw_step * np.sign(scales), atol=.05, rtol=0.)
    phase_errors = [np.mean((held_speed(q[:, W], qd[0, W], phase)[5:]-qd[5:, W])**2)
                    for phase in range(5)]
    unwrapped = np.vstack([np.zeros(2), np.cumsum(raw_step, axis=0)])
    q[:, W] = unwrapped * (2*np.pi/8192) / scales
    speeds = np.array([s["motor_velocity"] for s in active])[:, W]
    qd[:, W] = speeds * LEGACY / abs(scales)
    gravity = np.array([s["gravity"] for s in active])
    pitch_deg = np.degrees(np.arctan2(gravity[:, 0], -gravity[:, 2]))
    return dict(ms=ms, q=q, vel=qd, wheel=qd[:, W], pitch=pitch_deg, phase=int(np.argmin(phase_errors)),
                gyro=np.array([s["omega"][1] for s in active]),
                current=np.array([s["feedback"] for s in active]),
                torque=np.array([s["torque"] for s in active]),
                first=dict(quaternion_wxyz=reference["quaternion_wxyz"],
                           omega_rad_s=active[0]["omega"], q_rad=q[0].tolist(), qd_rad_s=qd[0].tolist()))


def with_measured_wheels(baseline, motor_signs, radii, widths, gain=None):
    result = deepcopy(baseline)
    bundle = result["model"]
    spec = bundle["models"]["nominal"]
    for i, channel in enumerate(W):
        gain_before = bundle["nominal_nm_per_feedback_amp"][channel]
        value = float(motor_signs[i] * (abs(gain_before) if gain is None else gain))
        bundle["nominal_nm_per_feedback_amp"][channel] = value
        bundle["motor_response"]["feedback_equivalent_nm_per_amp"][channel] = value
        body = spec["joints"][channel]["body"]
        wheel = next(p for p in spec["bodies"] if p["name"] == body)
        tyre = wheel["geoms"][0]
        assert tyre["kind"] == "cylinder"
        tyre["size"][:2] = [float(radii[i]), float(widths[i] / 2)]
    # This bundle's scalar radius is only the symmetric observation reference.
    bundle["calibration"]["wheel_radius_m"] = float(np.mean(radii))
    return result


def wheel_and_imu_axes(spec, hw):
    model = build_model(spec)
    data = mujoco.MjData(model)
    data.qpos[3:7] = hw["first"]["quaternion_wxyz"]
    data.qpos[7:] = hw["q"][0]
    mujoco.mj_kinematics(model, data)
    base = model.body("base_link").id
    rotation = data.xmat[base].reshape(3, 3)
    axes = np.array([data.xaxis[model.joint(spec["joints"][i]["name"]).id] @ rotation[:, 1] for i in W])
    np.testing.assert_allclose(abs(axes), 1., atol=.01, rtol=0.)
    hips = [data.xanchor[model.joint(spec["joints"][i]["name"]).id] for i in (0, 3)]
    hip_center_body = rotation.T @ (np.mean(hips, axis=0) - data.xpos[base])
    imu_from_hips = np.array([-.290, 0., -.100])
    return np.sign(axes), (hip_center_body + imu_from_hips).tolist()


def export_simulated_imu(sim, ms, imu_position):
    """Evaluate accelerometer specific force at the measured sensor location."""
    pose = sim["link_qpos"]
    rotation = np.empty((len(pose), 3, 3))
    for i, quat in enumerate(pose[:, 3:7]):
        mujoco.mju_quat2Mat(rotation[i].reshape(9), quat)
    hip = pose[:, :3] + rotation @ (np.array(imu_position) + [.290, 0., .100])
    board = pose[:, :3] + rotation @ imu_position
    dt = .002
    gravity_compensation = np.array([0., 0., 9.81])
    world_to_body = rotation[1:-1].transpose(0, 2, 1)

    def specific_force(path):
        world_force = np.diff(path, n=2, axis=0) / dt**2 + gravity_compensation
        return np.einsum("ijk,ik->ij", world_to_body, world_force)

    hip_force, imu_force = specific_force(hip), specific_force(board)
    delta = imu_force - hip_force
    np.savetxt(OUT / "simulated_rear_imu.csv", np.column_stack((ms[1:-1], hip_force, imu_force, delta)),
               delimiter=",", header="ms,hip_ax,hip_ay,hip_az,imu_ax,imu_ay,imu_az,delta_ax,delta_ay,delta_az",
               comments="", fmt="%.6f")
    return dict(diff_rms_m_s2=np.sqrt(np.mean(delta**2, axis=0)).tolist(),
                scope="Kinematic prediction in accelerometer body axes. No raw 2 ms real accelerometer channel in this capture.")


def native_inputs(field, axes):
    # C's positive motion is physical forward; the MJCF joints have the opposite axis.
    hw = dict(field, first=dict(field["first"]))
    if "board_wheel_scale" in field:
        hw["board_wheel_scale"] = np.asarray(field["board_wheel_scale"]) * axes
    for key in ("q", "vel", "torque"):
        hw[key] = field[key].copy()
        hw[key][:, W] *= axes
    hw["wheel"] = hw["vel"][:, W]
    hw["first"].update(q_rad=hw["q"][0].tolist(), qd_rad_s=hw["vel"][0].tolist())
    return hw


def evaluate(profile, field, axes, imu_position=None, *, run=replay):
    hw = native_inputs(field, axes)
    with load_profile(profile) as bundle:
        spec = bundle["models"]["nominal"]
        model = build_model(spec)
        geo = HubGeometry(model)
        sim = run(bundle, hw, feedback=True, contact=True)
        field_hub = geo.decompose(link_angles(hw, bundle))[0]
        predicted_hub = geo.decompose(sim["link_qpos"][:, 7:])[0]
    def rms(a):
        return np.sqrt(np.mean(a*a, axis=0))
    field_delta = hw["q"][:, W] - hw["q"][0, W]
    predicted_delta = sim["q"][:, W] - sim["q"][0, W]
    parts = {}
    for start, end in ((0, 200), (200, 400), (450, 500), (540, 620), (700, 746)):
        if end > hw["ms"][-1]:
            continue
        a,b = start//2,end//2
        mask = (start <= sim["t_force"]) & (sim["t_force"] < end)
        parts[f"{start}_{end}"] = dict(
            measured_wheel_deg=np.degrees((field_delta[b]-field_delta[a])*axes).tolist(),
            predicted_wheel_deg=np.degrees((predicted_delta[b]-predicted_delta[a])*axes).tolist(),
            measured_hub_forward_mm=(field_hub[b]-field_hub[a]).tolist(),
            predicted_hub_forward_mm=(predicted_hub[b]-predicted_hub[a]).tolist(),
            predicted_mean_wheel_load_n=sim["fz"][mask,3:5].mean(0).tolist(),
            predicted_mean_front_guide_load_n=float(sim["part_fz"][mask,5].mean()))
    result = dict(pitch_rmse_deg=float(rms(sim["pitch"]-hw["pitch"])),
                  wheel_angle_rmse_deg=np.degrees(rms(predicted_delta-field_delta)).tolist(),
                  knee_angle_rmse_deg=np.degrees(rms((sim["q"]-hw["q"])[:, [1,4]])).tolist(),
                  invalid_spring_steps=int(sim["spring_invalid_steps"]), segments=parts)
    if imu_position is not None:
        result["simulated_accelerometer"] = export_simulated_imu(sim, hw["ms"], imu_position)
    return result


def main():
    turns, push = read(TURN), read(PUSH)
    sides = ("right", "left")
    scales = np.array([turns["segments"][push["arms"][s]["can_id"]]["signed_raw_counts"] for s in sides]) / 8192
    np.testing.assert_array_equal(np.sign(scales), np.sign([push["arms"][s]["integrated_rpm_counts"] for s in sides]))
    radii = np.array([push["measured_outer_diameter_mm"][s] / 2000 for s in sides])
    widths = np.array([push["measured_tread_width_mm"][s] / 1000 for s in sides])
    hw = input_data(scales)
    direct = read(BASE)
    base = build_profile(read(DEFAULT), direct)
    native_axes, imu_pos = wheel_and_imu_axes(base["model"]["models"]["nominal"], hw)
    native_motor_signs = native_axes * np.sign(scales)
    np.testing.assert_array_equal(np.sign(np.array(base["model"]["nominal_nm_per_feedback_amp"])[W]), native_motor_signs)
    args = base, native_motor_signs, radii, widths
    measured = with_measured_wheels(*args)
    cases = dict(prior_direct=base,
                 measured_geometry=measured,
                 inverted_native_polarity_control=with_measured_wheels(base, -native_motor_signs, radii, widths),
                 firmware_gain_sensitivity=with_measured_wheels(*args, gain=direct["shaft_kt_nm_per_a"]*LEGACY))
    results = {}
    for name, profile in cases.items():
        results[name] = evaluate(profile, hw, native_axes, imu_pos if name == "measured_geometry" else None)
        print(name, results[name]["pitch_rmse_deg"], results[name]["knee_angle_rmse_deg"],
              results[name]["wheel_angle_rmse_deg"], flush=True)
    measured["field_wheel_observation_1128"] = dict(order=sides, signed_can_revs_per_wheel_rev=scales.tolist(),
        geometry_source_sha256=digest(PUSH), observation_source_sha256=digest(TURN),
        native_axis_vs_physical_forward=native_axes.tolist(),
        scope="Native replay candidate. Effective encoder scale does not set transmitted shaft torque.")
    measured["field_imu_mount_1128"] = dict(position_body_m=imu_pos, offset_from_hip_midpoint_m=[-.290, 0., -.100],
        source="Operator measured near board center; exact chip offset unverified. Translational accelerometer location only.")
    write(OUT / "measured_wheel_replay_candidate.json", measured)
    write(OUT / "measured_wheel_replay_comparison.json", dict(
        parents={path.name: digest(path) for path in (BASE, DEFAULT, TURN, PUSH, TRACE, EPISODE)},
        symmetric_wheel_radii_m=radii.tolist(), tread_widths_m=widths.tolist(),
        signed_can_revs_per_wheel_rev=scales.tolist(), native_axis_vs_physical_forward=native_axes.tolist(),
        imu_mount=measured["field_imu_mount_1128"], active_ms=int(hw["ms"][-1]), cases=results))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        main()
