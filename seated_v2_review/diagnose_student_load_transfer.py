"""Check which corrections from a student's actual states improve low dual-wheel support."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import torch

from probe_seated_contact_mpc import restore, snapshot
from search_board_field_prefix import stance_blend
from search_seated_cross_pose import archived_options
from search_seated_live_load_mpc import LoadPlanner
from train_board_field import FieldEnv, closed_loop, new_policy, save_checkpoint, setup
from train_pure_rl import save_json
from train_recover_ppo import PLANT, POLICY

DIAGNOSTIC_SEED = 310113


def load_planner(factory, env, source):
    read = lambda file: json.loads((source / file).read_bytes())
    archive = env.e.tensor(read("coordinated_search.json")["best_controls"])
    profiles, _ = archived_options(archive)
    choice = env.e.tensor(read("cross_pose.json")["selected"]).long()
    controls = profiles[choice, env.e.tensor([0, 1, 2]).long()]
    options = read("wheel_load_screen.json")["selected_arms"]
    parent = controls.new_tensor([[row["preload_n"], row["common_n_per_fraction"],
                                   row["differential_n_per_fraction"], .001 * row["activate_height_mm"]]
                                  for row in options])
    donors = torch.load(source / "donor_windows.pt", weights_only=True, map_location="cuda")
    planner = LoadPlanner(factory, env, controls, parent, DIAGNOSTIC_SEED, 20, 24,
                          two_phase=True, pre_unload=True, polish=True,
                          commit_support=True, donors=donors)
    return planner, controls


def scheduled(env, nominal, planner, controls):
    wheel, belly, other = env.e._contact_values()
    height = env.e._clearance()
    loaded = (wheel.amin(1) >= .12) & (wheel.sum(1) >= .55) & ~belly & ~other
    mix = stance_blend(env, height, loaded, gate_stance=True)
    blend = torch.maximum(mix, ((env.elapsed - 190) / 10).clamp(0., 1.))
    prefix = controls[env.seat, env.elapsed.clamp_max(controls.shape[1] - 1)]
    return planner(env, torch.lerp(prefix, nominal, blend[:, None]), wheel, height, loaded)


def physical_row(env):
    e = env.e
    wheel, belly, other = e._contact_values()
    hips = e.qpos[:, [7, 10]]
    margin = torch.minimum(hips - env.hip_range[0], env.hip_range[1] - hips)
    return torch.cat((e.qpos, e.qvel, wheel, belly[:, None], other[:, None], e._clearance()[:, None],
                      env.wheel_ground_gap(), margin, env.reason[:, None]), dim=1)


def timeline(env, policy, stop, teacher=None, intervention=None):
    result, labels = [], []
    for tick in range(stop):
        obs = env.history.flatten(1)
        request = policy(obs, env)
        used = request if teacher is None or tick >= intervention else teacher(env, request)
        active = (env.e.phase > 0) & ~env.done
        labels.append((obs.clone(), used.clone(), (active & ((used - request).abs().amax(1) > .025)).clone()))
        env.step(used, 1500)
        result.append(torch.cat((physical_row(env), request, used, env.e.drive, env.e.motor_response.value), 1))
    return torch.stack(result).cpu(), tuple(torch.stack(col).cpu() for col in zip(*labels, strict=True))


def summary(env):
    return ((env.longest[:, 0] - 1).clamp_min(0) * 10).cpu(), env.first[:, 3].cpu()


@torch.inference_mode()
def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    if hashlib.sha256((args.inputs / "wheel_plant.json").read_bytes()).hexdigest() != PLANT:
        raise ValueError("Unexpected frozen plant")
    if hashlib.sha256(args.anchor.read_bytes()).hexdigest() != POLICY:
        raise ValueError("Unexpected #305 checkpoint")
    if not args.seconds > 0:
        raise ValueError("Diagnostic budget must be positive")
    deadline = time.monotonic() + args.seconds
    factory = setup(args.inputs, args.out)
    actor = new_policy()
    actor.load_state_dict(torch.load(args.anchor, map_location="cuda", weights_only=True)["model"])
    policy = closed_loop(actor)
    n = 36
    kinds = torch.full((n,), 4, device="cuda")
    make_env = lambda: FieldEnv(factory, n, DIAGNOSTIC_SEED, "C", kind=kinds.clone())
    live, probe = make_env(), make_env()
    if not torch.allclose(live.e.cap, live.e.tensor([20., 20., 2., 20., 20., 2.])):
        raise ValueError("Unexpected request limits")
    if abs(live.e.ramp_s - .2) > 1e-6 or abs(live.e.step_dt - .01) > 1e-6:
        raise ValueError("Unexpected ramp or control period")
    zero = live.zero
    for _ in range(150):
        if bool(((live.e.phase > 0) | live.done).all()):
            break
        live.step(zero, 1500)
    if not bool(((live.e.phase > 0) & (live.elapsed == 0)).all()):
        raise RuntimeError("Expected 36 valid settled starts at first enable")
    initial = snapshot(live, live.ids)
    traces = []
    for _ in range(2):
        restore(probe, probe.ids, initial, probe.ids)
        traces.append(timeline(probe, policy, 10)[0])
    error = (traces[0] - traces[1]).abs()
    parity = dict(qpos=float(error[:, :, :13].max()), qvel=float(error[:, :, 13:25].max()),
                  wheel_load=float(error[:, :, 25:27].max()), motor_first=float(error[0, :, -12:].max()))
    if any(parity[field] > limit for field, limit in
           dict(qpos=.003, qvel=.15, wheel_load=.015, motor_first=.003).items()):
        save_json(args.out / "parity.json", parity)
        raise RuntimeError(f"Restore diverged beyond first-100-ms tolerances: {parity}")
    baseline_trace, _ = timeline(live, policy, 140)
    save_checkpoint(args.out / "baseline.pt", dict(trace=baseline_trace))
    outcomes, histories, targets, groups = [], [], [], []
    improved = [set(), set(), set()]
    incumbent = make_env()

    def progress(state):
        save_json(args.out / "diagnosis.json", dict(state=state, parity=parity,
            columns="qpos[13],qvel[12],wheels[2],belly,forbidden,clearance,wheel_gap[2],hip_margin[2],stop_bits,"
                    "student_request[6],submitted_request_normalized_before_ramp[6],drive_nm[6],delayed_motor_nm[6]",
            seed=DIAGNOSTIC_SEED, paths=outcomes, improved_by_seat=list(map(len, improved)),
            gate=sum(len(cases) >= 2 for cases in improved) >= 2, frames=sum(len(x) for x in histories)))
    progress("running")
    # The late cohort first executes #305 decisions from a reachable approach, then branches.
    for prefix, branch_at, correction_steps in ((0, 5, 108), (76, 82, 18), (76, 88, 16),
                                                (0, 10, 103), (76, 94, 16), (0, 15, 98)):
        if time.monotonic() >= deadline:
            break
        restore(live, live.ids, initial, live.ids)
        if prefix:
            planner, controls = load_planner(factory, live, args.sources)
            try:
                timeline(live, policy, prefix, lambda env, a: scheduled(env, a, planner, controls), prefix)
            finally:
                planner.close()
        timeline(live, policy, branch_at - prefix)
        shared = snapshot(live, live.ids)
        both = (live.e.phase > 0) & ~live.done
        if not bool(both.any()):
            continue
        restore(incumbent, incumbent.ids, shared, incumbent.ids)
        reference, _ = timeline(incumbent, policy, 140 - branch_at)
        base_ms, base_fall = summary(incumbent)
        restore(probe, probe.ids, shared, probe.ids)
        timeline(probe, policy, 140 - branch_at)
        repeated_ms, repeated_fall = summary(probe)
        repeat_gap = (base_ms - repeated_ms).abs()
        restore(probe, probe.ids, shared, probe.ids)
        planner, controls = load_planner(factory, probe, args.sources)
        try:
            trace, (obs, act, changed) = timeline(probe, policy, 140 - branch_at,
                lambda env, a: scheduled(env, a, planner, controls), correction_steps)
        finally:
            planner.close()
        new_ms, new_fall = summary(probe)
        # A real extension must measure at least 100 ms, gain two intervals, and preserve belly contact timing.
        rescued = (both.cpu() & (new_ms >= 100) & (new_ms >= torch.maximum(base_ms, repeated_ms) + torch.maximum(2 * repeat_gap, torch.full_like(repeat_gap, 20)))
                   & ((new_fall < 0) | ((base_fall >= 0) & (new_fall >= base_fall))))
        rescued &= (new_fall < 0) | ((repeated_fall >= 0) & (new_fall >= repeated_fall))
        # Only label the first corrected decision from the shared student state.
        first_changed = changed[0] & rescued
        # Replay the accepted first request from the same root and verify ramped and delayed output.
        restore(incumbent, incumbent.ids, shared, incumbent.ids)
        incumbent.step(act[0].cuda(), 1500)
        replay = torch.cat((incumbent.e.drive, incumbent.e.motor_response.value), 1).cpu()
        if first_changed.any() and (replay[first_changed] - trace[0, first_changed, -12:]).abs().max() > .003:
            raise RuntimeError("Accepted label did not reproduce the submitted and delayed motor output")
        cases = first_changed.nonzero(as_tuple=True)[0]
        for case in cases.tolist():
            improved[case % 3].add(case)
        if len(cases):
            histories.append(obs[0, cases])
            targets.append(act[0, cases])
            groups.append(cases)
            save_checkpoint(args.out / "labels.pt", dict(x=torch.cat(histories), y=torch.cat(targets),
                parents=torch.cat(groups), seed=DIAGNOSTIC_SEED))
        outcomes.append(dict(shared_teacher_prefix_ms=10 * prefix, branch_ms=10 * branch_at,
                             baseline_ms=base_ms.tolist(), repeated_baseline_ms=repeated_ms.tolist(), corrected_ms=new_ms.tolist(),
                             base_recontact=base_fall.tolist(), corrected_recontact=new_fall.tolist(),
                             accepted_cases=cases.tolist(), corrected_peak_ms=int(new_ms.max())))
        save_checkpoint(args.out / f"paired_{branch_at:03}.pt",
                        dict(reference=reference, correction=trace, accepted=cases))
        progress("running")
        print(f"branch {branch_at * 10} ms | best {int(base_ms.max())} -> {int(new_ms.max())} ms"
              f" | distinct accepts {[len(c) for c in improved]}", flush=True)
    progress("complete")
    for env in (live, probe, incumbent):
        env.e.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "anchor", "sources", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seconds", type=int, default=1200)
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)


if __name__ == "__main__":
    main()