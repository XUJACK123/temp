"""Separate longitudinal tyre coupling from normal wheel support in the 28 Nov replay."""

import argparse
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import torch

from calibrate_supported_knee import digest
from replay_m3508_direct_1128 import SIGNS, W, read_capture
from replay_measured_wheels_1128 import OUT, TRACE, evaluate, input_data, read, write
from replay_unloaded_calibrated_wheels_1128 import (
    CALIBRATION,
    FIELD_PROFILE,
    bench_rollout,
    normalized,
    with_bench_parameters,
)


def without_tangential_support(rollout, window_ms):
    def run(bundle, hw, *, feedback, contact):
        native_step = mujoco.mj_step
        nominal = None
        checked = False

        def step(model, data, nstep=1):
            nonlocal nominal, checked
            if nominal is None:
                assert model.geom("floor").id == 0
                ids = np.array([model.geom(side + "_wheel_0").id for side in ("right", "left")])
                # Equal-priority pairs use the larger dimension. All non-tyre
                # geoms retain at least the original floor dimension.
                other = np.setdiff1d(np.arange(model.ngeom), np.r_[0, ids])
                assert np.all(model.geom_condim[other] >= model.geom_condim[0])
                assert np.all(model.geom_priority[other] >= model.geom_priority[0])
                changed = np.r_[0, ids]
                nominal = ids, changed, model.geom_condim[changed].copy()
            ids, changed, condim = nominal
            for _ in range(nstep):
                active = window_ms[0] <= data.time * 1000 < window_ms[1]
                # Preserve contact priorities and the mixed normal solver
                # parameters while removing tyre tangential constraints.
                model.geom_condim[changed] = 1 if active else condim
                native_step(model, data)
                if active and not checked:
                    for pair in data.contact:
                        if pair.geom1 == 0 and pair.geom2 in ids:
                            assert pair.dim == 1
                            checked = True

        with patch.object(mujoco, "mj_step", step):
            result = rollout(bundle, hw, feedback=feedback, contact=contact)
        assert checked, "No wheel-floor contact observed inside intervention window"
        return result

    return run


def previous_field(tag, signed_scales):
    # The earlier capture retains raw CAN and the old signed coordinate.
    # Transform by channel ID using the new wheel scale rather than video labels.
    field, raw_angle, speed, _, provenance = read_capture(tag)
    field["q"][:, W] = raw_angle / SIGNS / signed_scales
    field["vel"][:, W] = speed / SIGNS / signed_scales
    return field, provenance


def static_grip_screen(profile, axes, scales, latest, *, load_dependent=False):
    fields = {"right_view": input_data(scales),
              "left_view": input_data(scales, latest / "high_frequency/result.json", latest / "episode/episode.json")}
    for tag in ("222642", "223449"):
        fields[tag], _ = previous_field(tag, scales)
    nominal = with_bench_parameters(profile, normalized(read(CALIBRATION)), .002)
    static = np.asarray(nominal["wheel_bench_response_1128"]["breakaway_nm"])
    cases = {}
    grip_settings = ((.75, .75), (.45, .45), (.25, .25), (.12, .12), (.75, .45), (.75, .25), (.75, .12))
    load_settings = (None, (.12, 8., 30.), (.12, 16., 45.), (.12, 25., 60.), (.20, 16., 45.))
    for grip in (load_settings if load_dependent else grip_settings):
        candidate = deepcopy(nominal)
        if not load_dependent:
            spec = candidate["model"]["models"]["nominal"]
            wheels = {b["name"]: b["geoms"][0] for b in spec["bodies"] if b["name"] in ("right_wheel", "left_wheel")}
            for side, coefficient in zip(("right", "left"), grip, strict=True):
                wheels[side+"_wheel"]["friction"][0] = coefficient
        run = bench_rollout(static, (.08, .25), load_grip=grip if load_dependent else None)
        rows = {tag: evaluate(candidate, field, axes, run=run) for tag, field in fields.items()}
        cases["nominal" if grip is None else "_".join(f"{x:g}" for x in grip)] = rows
        print(grip, "0–200 ms left wheel", {tag: round(r["segments"]["0_200"]["predicted_wheel_deg"][1], 1)
                  for tag,r in rows.items()}, "left-view full wheel", np.round(rows["left_view"]["wheel_angle_rmse_deg"], 1),
              "left knee", round(rows["left_view"]["knee_angle_rmse_deg"][1], 1), flush=True)
    path = "load_grip_screen.json" if load_dependent else "static_grip_screen.json"
    scope = ("The low-speed grip of each tyre rises smoothly from a low-load value to the measured-replay nominal "
             "value using the previous substep's solved normal force. The law is identical for both tyres."
             if load_dependent else
             "Set low-speed grip symmetrically or on the observed left tyre only. The sliding minimum remains 0.08.")
    write(latest / path, dict(calibration_sha256=digest(CALIBRATION), cases=cases, scope=scope))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    screen = parser.add_mutually_exclusive_group()
    screen.add_argument("--static-screen", type=Path, help="additional left-view archive for low-speed grip regression")
    screen.add_argument("--load-grip-screen", type=Path, help="additional left-view archive for load-dependent grip regression")
    args = parser.parse_args()
    profile = read(FIELD_PROFILE)
    observation = profile["field_wheel_observation_1128"]
    signed_scales = np.asarray(observation["signed_can_revs_per_wheel_rev"])
    axes = np.asarray(observation["native_axis_vs_physical_forward"])
    if args.static_screen or args.load_grip_screen:
        source = args.static_screen or args.load_grip_screen
        static_grip_screen(profile, axes, signed_scales, source.resolve(), load_dependent=bool(args.load_grip_screen))
        return
    field = input_data(signed_scales)
    bench = normalized(read(CALIBRATION))
    cases = {}
    for armature in (.00003, .002):
        candidate = with_bench_parameters(profile, bench, armature)
        static = np.asarray(candidate["wheel_bench_response_1128"]["breakaway_nm"])
        original = bench_rollout(static)
        for name, window in (("baseline", None), ("transfer", (320, 480)),
                             ("return", (500, 620)), ("both", (320, 620))):
            run = original if window is None else without_tangential_support(original, window)
            row = evaluate(candidate, field, axes, run=run)
            late = row["segments"]["540_620"]
            key = f"{armature:g}_{name}"
            cases[key] = row | {"tangential_disabled_ms": window}
            print(key, "late travel", np.round(late["predicted_wheel_deg"], 1),
                  "load", np.round(late["predicted_mean_wheel_load_n"], 1),
                  "pitch RMSE", round(row["pitch_rmse_deg"], 2), flush=True)
    # This second comparison depends on the state of the tyre alone. The
    # contact solver must still generate the support load through the tyre.
    for armature in (.00045, .002):
        candidate = with_bench_parameters(profile, bench, armature)
        static = np.asarray(candidate["wheel_bench_response_1128"]["breakaway_nm"])
        for traction in ((.08, .09), (.08, .25), (.12, .09), (.12, .25)):
            row = evaluate(candidate, field, axes, run=bench_rollout(static, traction))
            key = f"{armature:g}_slip_{traction[0]:g}_{traction[1]:g}"
            cases[key] = row | {"sliding_mu": traction[0], "transition_m_s": traction[1]}
            print(key, "late travel", np.round(row["segments"]["540_620"]["predicted_wheel_deg"], 1),
                  "wheel RMSE", np.round(row["wheel_angle_rmse_deg"], 1),
                  "pitch RMSE", round(row["pitch_rmse_deg"], 2), flush=True)
    checks = {}
    candidate = with_bench_parameters(profile, bench, .002)
    static = np.asarray(candidate["wheel_bench_response_1128"]["breakaway_nm"])
    for tag in ("222642", "223449"):
        old, provenance = previous_field(tag, signed_scales)
        check = {"provenance": provenance, "last_ms": int(old["ms"][-1])}
        for label, traction in (("baseline", None), ("low_slip", (.08, .25))):
            row = evaluate(candidate, old, axes, run=bench_rollout(static, traction))
            check[label] = row
            print(tag, label, "wheel RMSE", np.round(row["wheel_angle_rmse_deg"], 1),
                  "pitch RMSE", round(row["pitch_rmse_deg"], 2),
                  "knee RMSE", np.round(row["knee_angle_rmse_deg"], 1), flush=True)
        checks[tag] = check
    write(OUT / "tyre_load_transfer_screen.json", {
        "scope": "Replay intervention only. Timed tangential-force loss is a sensitivity bound. "
                 "The additional slip-dependent friction cases do not use an event clock.",
        "field_trace_sha256": digest(TRACE),
        "bench_sha256": digest(CALIBRATION),
        "cases": cases,
        "prior_date_regression": checks,
    })


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        main()
