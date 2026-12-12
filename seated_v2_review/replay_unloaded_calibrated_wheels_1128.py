"""Check full return replay with wheel dynamics independently constrained by the bench pulse."""

from copy import deepcopy
from unittest.mock import patch

import mujoco
import numpy as np
import torch

from calibrate_supported_knee import digest, replay
from contact_replay import build_model
from replay_m3508_direct_1128 import W
from replay_measured_wheels_1128 import OUT, RESULTS, TRACE, evaluate, input_data, read, write
from test_speed_dependent_tyre_1128 import simulate


CALIBRATION = RESULTS / "wheel_unloaded_ramp_20261128_171809/wheel_response.json"
FIELD_PROFILE = OUT / "measured_wheel_replay_candidate.json"
WHEEL_NAMES = ("r_wheel_Joint", "l_wheel_Joint")


def normalized(raw):
    arms = tuple(raw["wheels"][key] for key in ("right", "left"))
    assert all(r["qualified_motion"] for r in arms)
    gain, coulomb = (np.array([np.mean([row[method][key] for method in ("current_response", "encoder_speed_control")])
                              for row in arms]) for key in ("gain_per_inertia_rad_s2_per_a", "coulomb_per_inertia_rad_s2"))
    breakaway = np.array([r["breakaway_0p1_deg"]["preceding_10ms_mean_a"] for r in arms])
    return gain, coulomb, breakaway


def with_bench_parameters(profile, fit, armature):
    result = deepcopy(profile)
    bundle = result["model"]
    spec = bundle["models"]["nominal"]
    for i in W:
        spec["joints"][i]["armature"] = armature
    model = build_model(spec)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    locked_inertia = []
    for name in WHEEL_NAMES:
        dof = model.jnt_dofadr[model.joint(name).id]
        velocity = np.zeros(model.nv)
        momentum = np.empty_like(velocity)
        velocity[dof] = 1.
        mujoco.mj_mulM(model, data, momentum, velocity)
        locked_inertia.append(float(momentum[dof]))
    alpha, beta, breakaway_a = fit
    gain, dynamic_friction, breakaway_nm = (param * locked_inertia for param in (alpha, beta, alpha*breakaway_a))
    for j,i in enumerate(W):
        old = bundle["nominal_nm_per_feedback_amp"][i]
        signed_gain = float(np.copysign(gain[j],old))
        bundle["nominal_nm_per_feedback_amp"][i] = signed_gain
        bundle["motor_response"]["feedback_equivalent_nm_per_amp"][i] = signed_gain
        spec["joints"][i]["friction_loss"] = float(dynamic_friction[j])
        spec["joints"][i]["static_friction_nm"] = float(breakaway_nm[j])
        bundle["calibration"]["passive_drive"]["frictionloss_nm"][i] = float(dynamic_friction[j])
    result["wheel_bench_response_1128"] = dict(armature_kg_m2=armature, locked_inertia_kg_m2=locked_inertia,
                  inferred_gain_nm_per_a=gain.tolist(), breakaway_current_a=breakaway_a.tolist(),
                  moving_coulomb_nm=dynamic_friction.tolist(), breakaway_nm=breakaway_nm.tolist(),
                  static_transition_rad_s=.12, source_sha256=digest(CALIBRATION),
                  scope="Bench identifies ratios to inertia; high-speed viscous drag retains its prior value.")
    return result


def bench_rollout(static_nm, traction=None, *, load_grip=None, grip_response_s=0.):
    def run(bundle, hw, *, feedback, contact):
        native_step = mujoco.mj_step
        dofs = None
        def step(model, data, nstep=1):
            nonlocal dofs
            if dofs is None:
                dofs = np.array([model.jnt_dofadr[model.joint(name).id] for name in WHEEL_NAMES])
            for _ in range(nstep):
                # Dry breakaway acts around zero speed. The identified moving drag
                # stays in Plant.effort and is not added again at higher speeds.
                fade = np.clip(1-abs(data.qvel[dofs])/.12,0.,1.)
                model.dof_frictionloss[dofs] = static_nm*fade
                native_step(model,data)
        with patch.object(mujoco,"mj_step",step):
            if traction is not None:
                return simulate(bundle, hw, traction, current=feedback, trace=contact, load_grip=load_grip,
                                grip_response_s=grip_response_s)
            return replay(bundle, hw, feedback=feedback, contact=contact)
    return run


def main():
    prior = read(FIELD_PROFILE)
    measurement = prior["field_wheel_observation_1128"]
    field = input_data(np.array(measurement["signed_can_revs_per_wheel_rev"]))
    axes = np.array(measurement["native_axis_vs_physical_forward"])
    fit = normalized(read(CALIBRATION))
    report = {"prior": evaluate(prior,field,axes)}
    for inertia in (.00003,.00045,.002):
        profile = with_bench_parameters(prior,fit,inertia)
        info = profile["wheel_bench_response_1128"]
        static = np.array(info["breakaway_nm"])
        for label,traction in (("constant",None),("sliding",(.20,.4))):
            key = f"{inertia:g}_{label}"
            result = evaluate(profile,field,axes,run=bench_rollout(static,traction))
            report[key] = result | {"drive":info,"contact_slip_parameters":traction}
            print(key,"wheel",np.round(result["wheel_angle_rmse_deg"],1),"late",np.round(
                result["segments"]["540_620"]["predicted_wheel_deg"],1),"pitch",round(result["pitch_rmse_deg"],2),flush=True)
    write(OUT/"bench_calibrated_wheel_replay.json",dict(profile_sha256=digest(FIELD_PROFILE),
          bench_estimate_sha256=digest(CALIBRATION),field_trace_sha256=digest(TRACE),cases=report,
          scope="Three assumed reflected inertias share the independently measured unloaded gain/inertia ratio. "
                "The variable joint friction reproduces breakaway as a diagnostic native model only."))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        main()
