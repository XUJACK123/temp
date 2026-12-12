"""Replay the same measured currents in native MuJoCo and in four Warp worlds."""

import argparse
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from calibrate_supported_knee import digest
from check_tyre_load_transfer_1128 import previous_field
from contact_replay import Plant, build_model
import contact_replay
from replay_measured_wheels_1128 import TRACE, input_data, native_inputs, read, write
from replay_m3508_direct_1128 import W, load_profile
from replay_unloaded_calibrated_wheels_1128 import (
    CALIBRATION, FIELD_PROFILE, bench_rollout, normalized, with_bench_parameters,
)
from warp_contact_contract import put_contact_compatible_model
from wheel_brake_closed_loop import tyre_slip


def slip_at_native_pose(model, data, wheel_ids, pose, velocity):
    data.qpos[:] = pose
    data.qvel[:] = velocity
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    slip = []
    for g in wheel_ids:
        axis = data.geom_xmat[g].reshape(3, 3)[:, 2]
        radial = np.array([0., 0., -1.]) + axis*axis[2]
        point = data.geom_xpos[g] + model.geom_size[g, 0]*radial/np.linalg.norm(radial)
        point -= np.sign(axis[2])*model.geom_size[g, 1]*axis
        jac = np.empty((3, model.nv))
        mujoco.mj_jac(model, data, jac, None, point, model.geom_bodyid[g])
        slip.append(np.linalg.norm((jac @ data.qvel)[:2]))
    return slip


def converged_model(spec):
    model = build_model(spec)
    model.opt.iterations = 48
    model.opt.ls_iterations = 15
    model.opt.tolerance = min(model.opt.tolerance, 1e-10)
    return model


def warp_replay(bundle, fields, native, static, traction, grip_response_s, *,
                compatible_contacts=False, extended_solver=False):
    spec = bundle["models"]["nominal"]
    mj = (converged_model if extended_solver else build_model)(spec)
    template = mujoco.MjData(mj)
    mujoco.mj_forward(mj, template)
    device = "cuda:0"
    wp.init()
    stream = wp.stream_from_torch(torch.cuda.current_stream())
    count = len(fields)
    frames = max(len(field["ms"]) for field in fields)
    currents = np.zeros((frames, count, 6), dtype=np.float32)
    for i, field in enumerate(fields):
        currents[:len(field["ms"]), i] = field["current"]

    def tensor(value):
        return torch.as_tensor(value, dtype=torch.float32, device=device)

    motor_values = tensor(currents) * tensor(bundle["nominal_nm_per_feedback_amp"])
    plant = Plant(spec, bundle["calibration"], device)
    wheels = [mj.geom(f"{side}_wheel_0").id for side in ("right", "left")]
    joints = [mj.joint(j["name"]).id for j in spec["joints"]]
    np.testing.assert_array_equal(mj.jnt_dofadr[joints], np.arange(6, 12))
    base = mj.body("base_link").id
    radii, widths = tensor(mj.geom_size[wheels, :2].T).unbind(0)
    peak = tensor(mj.geom_friction[wheels, 0])
    static = tensor(static)
    samples = torch.empty((frames, count, 6), device=device)
    quats = torch.empty((frames, count, 4), device=device)

    with wp.ScopedDevice(device), wp.ScopedStream(stream):
        model = put_contact_compatible_model(mj) if compatible_contacts else mjw.put_model(mj)
        data = mjw.put_data(mj, template, nworld=count, nconmax=128, njmax=512)

        def repeat_worlds(array):
            return wp.array(np.repeat(array.numpy(), count, axis=0), dtype=array.dtype, device=device)

        model.geom_friction = repeat_worlds(model.geom_friction)
        model.dof_frictionloss = repeat_worlds(model.dof_frictionloss)
        friction = wp.to_torch(model.geom_friction)
        breakaway = wp.to_torch(model.dof_frictionloss)
        assert friction.shape == (count, mj.ngeom, 3)
        assert breakaway.shape == (count, mj.nv)
        qpos, qvel = wp.to_torch(data.qpos), wp.to_torch(data.qvel)
        force = wp.to_torch(data.qfrc_applied)
        xpos, xmat = wp.to_torch(data.xpos), wp.to_torch(data.xmat)
        geom_pos, geom_mat = wp.to_torch(data.geom_xpos), wp.to_torch(data.geom_xmat)
        anchors, axes = wp.to_torch(data.xanchor), wp.to_torch(data.xaxis)
        def slip_now():
            mjw.kinematics(model, data)
            return tyre_slip(
                xmat[:, base], geom_pos[:, wheels], geom_mat[:, wheels, :, 2],
                anchors[:, joints].reshape(count, 2, 3, 3), axes[:, joints].reshape(count, 2, 3, 3),
                xpos[:, base], qvel, radii, widths,
            )

        def place_states(tick):
            indices = [min(tick, len(s["link_qpos"])-1) for s in native]
            pose = np.stack([s["link_qpos"][i] for i,s in zip(indices,native,strict=True)])
            speed = np.stack([s["link_qvel"][i] for i,s in zip(indices,native,strict=True)])
            qpos.copy_(tensor(pose))
            qvel.copy_(tensor(speed))
            return pose, speed

        errors = []
        for tick in (0, 25, 50, 100, 200, 270):
            pose, speed = place_states(tick)
            observed = slip_now().cpu().numpy()
            expected = np.array([slip_at_native_pose(mj,template,wheels,p,v)
                                 for p,v in zip(pose,speed,strict=True)])
            errors.append(abs(observed-expected).max())
        np.testing.assert_array_less(errors, 1e-4)
        place_states(0)
        motor = torch.zeros_like(motor_values[0])
        substeps = round(.002 / mj.opt.timestep)
        grip = peak.expand(count, 2).clone()
        if grip_response_s > 0.:
            blend = float(-np.expm1(-mj.opt.timestep / grip_response_s))
        for i in range(frames):
            q, velocity = qpos[:, 7:], qvel[:, 6:]
            quats[i].copy_(qpos[:, 3:7])
            samples[i].copy_(plant.encoder_positions(q, motor))
            if i+1 == frames:
                break
            motor = motor_values[i]
            effort, _ = plant.effort(q, velocity, motor)
            force[:, 6:].copy_(effort)
            for _ in range(substeps):
                breakaway[:, [8, 11]] = static * (1 - velocity[:, W].abs() / .12).clamp(0., 1.)
                if traction is not None:
                    sliding, transition = traction
                    slip = slip_now()
                    target = sliding + (peak - sliding) * torch.exp(-(slip/transition).square())
                    if grip_response_s > 0.:
                        grip.lerp_(target, blend)
                    else:
                        grip.copy_(target)
                    friction[:, wheels, 0] = grip
                mjw.step(model, data)
        wp.synchronize_stream(stream)
        np.testing.assert_allclose(data.time.numpy(), (frames-1)*.002, atol=2e-5, rtol=0.)
    angles = samples.cpu().numpy()
    w, x, y, z = quats.cpu().numpy().transpose(2, 0, 1)
    pitch = np.degrees(np.arcsin(np.clip(2*(w*y-z*x), -1., 1.)))
    if not np.isfinite(angles).all() or not np.isfinite(pitch).all():
        raise ArithmeticError("Warp replay produced nonfinite coordinates")
    return ([dict(q=angles[:len(f["ms"]), i], pitch=pitch[:len(f["ms"]), i])
             for i, f in enumerate(fields)], float(max(errors)))


def compare(predicted, reference, axes):
    q, goal = predicted["q"], reference["q"]
    residual = np.degrees((q-q[0]) - (goal-goal[0]))

    def rms(values):
        return np.sqrt(np.mean(values*values, axis=0)).tolist()

    i = min(100, len(q)-1)
    wheel_divergence = []
    for j in W:
        bad = abs(residual[:,j]) >= 10.
        stable = np.flatnonzero(np.convolve(bad,np.ones(10),mode="valid") == 10) if len(bad) >= 10 else []
        wheel_divergence.append(int(2*stable[0]) if len(stable) else None)
    return dict(wheel_rmse_deg=rms(residual[:, W]), hip_rmse_deg=rms(residual[:, [0,3]]),
                knee_rmse_deg=rms(residual[:, [1,4]]),
                pitch_rmse_deg=rms(predicted["pitch"]-reference["pitch"]),
                wheel_travel_0_200_deg=np.degrees((q[i, W]-q[0, W])*axes).tolist(),
                first_20ms_wheel_divergence_over_10_deg_ms=wheel_divergence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--relaxation", action="store_true", help="compare 10 and 30 ms grip response times")
    parser.add_argument("--compatible-contacts", action="store_true", help="match native contact distances")
    parser.add_argument("--extended-solver", action="store_true", help="compare both engines with 48 solver iterations")
    args = parser.parse_args()
    trace = args.capture / "high_frequency/result.json"
    profile = with_bench_parameters(read(FIELD_PROFILE), normalized(read(CALIBRATION)), .002)
    obs = profile["field_wheel_observation_1128"]
    axes = np.array(obs["native_axis_vs_physical_forward"])
    scales = np.array(obs["signed_can_revs_per_wheel_rev"])
    cases = {"left_view": input_data(scales, trace, args.capture/"episode/episode.json"),
             "right_view": input_data(scales)}
    hashes = {"left_view": digest(trace), "right_view": digest(TRACE)}
    for tag in ("222642", "223449"):
        cases[tag], provenance = previous_field(tag, scales)
        hashes[tag] = provenance["raw_sha256"]
    fields = [native_inputs(case, axes) for case in cases.values()]
    static = np.array(profile["wheel_bench_response_1128"]["breakaway_nm"])
    report = {}
    cases_to_run = [("fixed_grip",None,0.), ("speed_dependent",(.08,.25),0.)]
    if args.relaxation:
        cases_to_run += [("grip_10_ms",(.08,.25),.010), ("grip_30_ms",(.08,.25),.030)]
    if args.extended_solver:
        cases_to_run = [("speed_dependent",(.08,.25),0.)]
    slip_errors = {}
    with load_profile(profile) as bundle:
        for name, traction, response_s in cases_to_run:
            run = bench_rollout(static, traction, grip_response_s=response_s)
            model_override = patch.object(contact_replay,"build_model",converged_model) if args.extended_solver else nullcontext()
            with model_override:
                native = [run(bundle, f, feedback=True, contact=True) for f in fields]
            gpu, slip_errors[name] = warp_replay(bundle, fields, native, static, traction, response_s,
                                                 compatible_contacts=args.compatible_contacts,
                                                 extended_solver=args.extended_solver)
            print(name,"matched-state maximum slip error (m/s)",slip_errors[name],flush=True)
            report[name] = {}
            for tag, field, cpu, warp in zip(cases, fields, native, gpu, strict=True):
                np.testing.assert_allclose(warp["q"][0], cpu["q"][0], atol=3e-6, rtol=0.)
                row = dict(cpu_vs_field=compare(cpu, field, axes), warp_vs_field=compare(warp, field, axes),
                           warp_vs_cpu=compare(warp, cpu, axes))
                report[name][tag] = row
                print(name,tag,"wheel CPU / Warp / difference",
                      [np.round(r["wheel_rmse_deg"],1).tolist() for r in row.values()],flush=True)
    suffix = ("_compatible" if args.compatible_contacts else "") + ("_solver48" if args.extended_solver else "")
    name = f"warp_field_replay{suffix}.json"
    write(args.capture/name, dict(trace_sha256=hashes, bench_sha256=digest(CALIBRATION),
          model_profile_sha256=digest(FIELD_PROFILE), cases=report,
          same_pose_slip_max_delta_m_s=slip_errors,
          scope="Measured-current replay with per-world dry breakaway and tyre slip. No policy update or hardware access."))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        main()
