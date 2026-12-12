"""Search for complete seated-to-support trajectories using the board-field trainer."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from train_board_field import FieldEnv, closed_loop, counts, new_policy, report, save_checkpoint, setup
from train_pure_rl import save_json


def stance_blend(env, height, loaded, *, gate_stance=False):
    mix = ((height - .045) / .045).clamp(0., 1.) * loaded
    if gate_stance:
        angle = env.angles(env.e.qpos[:, 3:7])[:, :2].abs().amax(1)
        posture = ((.36 - angle) / .22).clamp(0., 1.)
        hold = ((env.duration[:, 0] - 7) / 12.).clamp(0., 1.)
        mix = mix * posture * hold
    return mix


@torch.inference_mode()
def rollout(env, policy, controls, knot_steps, ramp, *, landing_score=False, startup_score=False,
            catch_score=False, contact_first=False, trace=None, load_transfer=False, witnesses=None,
            loaded_clearance=False, gate_stance=False,
            demonstration=None, adjust_action=None):
    landing = env.e.qpos.new_zeros(env.n)
    closest = landing.clone()
    best_transfer = landing.clone()
    best_witness = landing.clone()
    contact_height = landing.clone()
    sustained_rise = landing.clone()
    for tick in range(350):
        n = env.ids
        time = env.elapsed / knot_steps
        index = time.long().clamp_max(controls.shape[1] - 2)
        alpha = (time - index).clamp(0., 1.)[:, None]
        prefix = torch.lerp(controls[n, index], controls[n, index + 1], alpha)
        nominal = policy(env.history.flatten(1), env)
        wheel, belly, other = env.e._contact_values()
        loaded = (wheel.amin(1) >= .12) & (wheel.sum(1) >= .55) & ~belly & ~other
        height = env.e._clearance()
        progress = stance_blend(env, height, loaded, gate_stance=gate_stance)
        late = ((env.elapsed - ramp[:, 0]) / ramp[:, 1]).clamp(0., 1.)
        mix = torch.maximum(progress, late)[:, None]
        valid = (env.e.phase > 0) & ~env.done
        if load_transfer:
            transfer = env.load_transfer(wheel, other)
            best_transfer = best_transfer.maximum(transfer * valid)
            if loaded_clearance:
                rise = (height / .030).clamp(0., 1.) * transfer * valid
                contact_height = contact_height.maximum(rise)
                sustained_rise += rise
            if witnesses is not None:
                hips = env.e.qpos[:, [7, 10]]
                margin = torch.minimum(hips - env.hip_range[0], env.hip_range[1] - hips).amin(1)
                joints = env.e.qpos[:, [7, 8, 10, 11]]
                error = (joints[:, None] - witnesses).abs().mean(2).amin(1)
                near = (-error / .35).exp() * (margin / .05).clamp(0., 1.)
                best_witness = best_witness.maximum(near * transfer * valid)
        if landing_score or catch_score:
            potential = env.landing_progress(wheel, belly, other, height)
            if catch_score:
                angle = env.angles(env.e.qpos[:, 3:7])[:, :2].abs().amax(1)
                potential *= (1. - angle / .70).clamp(0., 1.)
            if contact_first:
                gap = env.wheel_ground_gap().amax(1).clamp_min(0.)
                hips = env.e.qpos[:, [7, 10]]
                margin = torch.minimum(hips - env.hip_range[0], env.hip_range[1] - hips).amin(1)
                reach = (-gap / .025).exp() * ((height - .003) / .035).clamp(0., 1.)
                load = (wheel.amin(1) / .12).clamp(0., 1.) * (wheel.sum(1) / .55).clamp(0., 1.)
                potential += reach * (.4 + .6 * load) * (margin / .10).clamp(0., 1.)
            landing += potential * valid
            closest = torch.maximum(closest, potential * valid)
        action = torch.lerp(prefix, nominal, mix)
        if adjust_action is not None:
            action = adjust_action(env, action, wheel, height, loaded)
        if demonstration is not None and bool(valid.any()):
            demonstration(env, action, valid)
        if trace is not None:
            e = env.e
            gap = env.wheel_ground_gap()
            trace.append(torch.cat((env.elapsed[:, None], e.phase[:, None], env.done[:, None],
                                    e.qpos, e.qvel, wheel, belly[:, None], other[:, None],
                                    height[:, None], gap, action * e.cap, e.drive), dim=1))
        env.step(action, 225)
        if tick % 10 == 0 and bool(env.done.all()):
            break
    peak = 1000. * env.peak
    quality = (env.longest[:, 1].clamp_max(130).float() + .45 * env.longest[:, 0].clamp_max(80)
               + .25 * peak + 4. * env.lifted)
    if landing_score:
        quality = quality + 24. * closest + .25 * landing
    if startup_score:
        quality += 24. * env.lifted + 1600. * env.startup_clearance.clamp_max(.025)
        quality += 40. * env.startup_flex.clamp_max(.16)
    if load_transfer:
        low = (env.longest[:, 0] - 1).clamp_min(0).float()
        # Short, real contact outranks an unsupported lift. A 100 ms hold outranks all shaping.
        return (1000. * (low >= 10) + 18. * low.clamp_max(40) + 32. * best_transfer
                + 30. * best_witness + 22. * closest + .5 * landing + .12 * quality
                + 190. * contact_height + 1.5 * sustained_rise.clamp_max(60.))
    if catch_score:
        # Prefer approaching supported states after clearance, including short low catches.
        quality += 650. * closest + 3. * landing + 2. * env.longest[:, 0].clamp_max(65)
    if contact_first:
        quality -= 4. * env.lifted
    return quality - 2. * (env.reason != 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("seeds", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worlds-per-seat", type=int, default=384)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--landing-score", action="store_true")
    parser.add_argument("--startup-score", action="store_true")
    parser.add_argument("--optimize-seat", type=int, choices=(0, 1, 2))
    parser.add_argument("--seed", type=int, default=29112983)
    parser.add_argument("--resume-search", type=Path)
    parser.add_argument("--catch-start-ms", type=int,
                        help="Keep the verified early lift timing and search the later support transition")
    parser.add_argument("--contact-first", action="store_true",
                        help="Prioritize low wheel gaps and hip reserve during abdominal unloading")
    parser.add_argument("--load-transfer", action="store_true",
                        help="Prioritize continuous loaded clearance and shape unloading before belly release")
    parser.add_argument("--witnesses", type=Path, help="Verified low loaded joint configurations")
    parser.add_argument("--qualification-seeds", type=int, nargs=2)
    parser.add_argument("--wheel-stiction-profile", type=Path)
    parser.add_argument("--loaded-clearance", action="store_true",
                        help="Seek rising clearance while holding both wheels near ground")
    parser.add_argument("--export-only", action="store_true",
                        help="Export training data with a qualified saved timing without a new search")
    args = parser.parse_args()
    if args.worlds_per_seat < 24 or args.rounds < 1:
        parser.error("Use at least 24 worlds per seat and one round")
    if args.catch_start_ms is not None and (not args.resume_search or not 0 <= args.catch_start_ms < 600):
        parser.error("Catch search requires a previous timing search and a start time below 600 ms")
    if args.contact_first and args.catch_start_ms is None:
        parser.error("--contact-first requires --catch-start-ms")
    if args.qualification_seeds and len(set(args.qualification_seeds + [args.seed])) != 3:
        parser.error("Use two distinct qualification seeds, independent from search")
    if args.export_only and (not args.resume_search or not args.qualification_seeds):
        parser.error("Export uses the saved timing and the paired qualification report")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_float32_matmul_precision("high")
    with torch.cuda.stream(torch.cuda.Stream()):
        search(args)


@torch.inference_mode()
def search(args):
    factory = setup(args.inputs, args.out)
    actor = new_policy()
    actor.load_state_dict(torch.load(args.checkpoint, map_location="cuda", weights_only=True)["model"])
    policy = closed_loop(actor)
    if args.export_only:
        qualification = json.loads((args.resume_search.parent / "qualification.json").read_bytes())
        if not qualification["passed"] or [row["seed"] for row in qualification["groups"]] != args.qualification_seeds:
            raise ValueError("The saved timing has not passed the requested qualification")
        selected = json.loads(args.resume_search.read_bytes())
        args.gate_stance = selected.get("gate_stance", False)
        controls = torch.tensor(selected["best_controls"], device="cuda")
        ramp = torch.tensor(selected["best_ramp"], device="cuda")
        export_teacher(args, factory, policy, controls, ramp, selected["knot_ms"] / 10.)
        return
    n = args.worlds_per_seat * 3
    seed = args.seed
    env = FieldEnv(factory, n, seed, "C", kind=torch.full((n,), 4, device="cuda"), startup_focus=args.startup_score)
    witnesses = None
    if args.witnesses:
        rows = json.loads(args.witnesses.read_bytes())
        if rows["joints_rad"]:
            witnesses = env.e.tensor(rows["joints_rad"])
    previous = [json.loads(path.read_bytes()) for path in args.seeds]
    spacing = [row["knot_ms"] for row in previous]
    if len(set(spacing)) != 1:
        raise ValueError(f"Uneven teacher knot spacing: {spacing}")
    step = float(spacing[0]) / 10.
    seeds = [env.e.tensor(row["commands"]) for row in previous]
    shape = seeds[0].shape
    if any(row.shape != shape for row in seeds) or shape[0] != 3 or shape[2] != 6:
        raise ValueError("Expected matching six-command teacher knots for each of the three seats")
    # Keep distinct initial plans while allowing the smoother teacher to dominate each seat.
    generator = torch.Generator(device="cuda").manual_seed(seed + 2)
    round_results = []
    best_controls = seeds[0].clone()
    best_ramp = env.e.tensor([[65., 24.]]).repeat(3, 1)
    if args.resume_search:
        previous_run = json.loads(args.resume_search.read_bytes())
        if previous_run["knot_ms"] != spacing[0]:
            raise ValueError("Resumed timing and seed timings must use the same spacing")
        best_controls = env.e.tensor(previous_run["best_controls"])
        best_ramp = env.e.tensor(previous_run["best_ramp"])
        seeds.insert(0, best_controls)
    free_knots = None
    if args.catch_start_ms is not None:
        # Subdivision reproduces the seed exactly and gives the solver more control near lift.
        ticks = torch.arange((shape[1] - 1) * 4 + 1, device=env.device) / 4.
        knot = ticks.long().clamp_max(shape[1] - 2)
        alpha = (ticks - knot)[None, :, None]
        best_controls = torch.lerp(best_controls[:, knot], best_controls[:, knot + 1], alpha)
        seeds = [best_controls]
        shape = best_controls.shape
        spacing[0] /= 4.
        step /= 4.
        knot_ms = torch.arange(shape[1], device=env.device) * spacing[0]
        free_knots = (knot_ms > args.catch_start_ms) & (knot_ms <= 650)
        if args.load_transfer and args.catch_start_ms == 0:
            free_knots[0] = True
    best_scores = torch.full((3,), -torch.inf, device="cuda")
    means = best_controls.clone()
    for iteration in range(args.rounds):
        env.reset(env.ids)
        noise = torch.randn((n, *shape[1:]), device="cuda", generator=generator)
        scale = (.32, .23, .16, .12, .09, .06)[min(iteration, 5)]
        if args.load_transfer:
            # Neighboring knots should not fight each other. Preserve a few broad proposals.
            noise[:, 1:-1] = .25 * noise[:, :-2] + .5 * noise[:, 1:-1] + .25 * noise[:, 2:]
            noise[:n // 4] += .5 * torch.randn((n // 4, 1, 6), device=env.device, generator=generator)
            scale = max(.12, scale)
        if iteration == 0:
            seed_idx = torch.arange(n, device="cuda") // 3 % len(seeds)
            center = torch.stack(seeds)[seed_idx, env.seat]
        else:
            center = means[env.seat]
        controls = (center + scale * noise).clamp(-1., 1.)
        ramp = (best_ramp[env.seat] + torch.randn((n, 2), generator=generator, device="cuda")
                * env.e.tensor([15., 6.])).clamp(env.e.tensor([25., 8.]), env.e.tensor([120., 45.]))
        controls[:3] = best_controls
        ramp[:3] = best_ramp
        if iteration == 0 and free_knots is None:
            for i, row in enumerate(seeds, 1):
                controls[i * 3:(i + 1) * 3] = row
        if free_knots is not None:
            controls[:, ~free_knots] = best_controls[env.seat][:, ~free_knots]
        if args.optimize_seat is not None:
            fixed = env.seat != args.optimize_seat
            controls[fixed] = best_controls[env.seat[fixed]]
            ramp[fixed] = best_ramp[env.seat[fixed]]
        score = rollout(env, policy, controls, step, ramp, landing_score=args.landing_score,
                        startup_score=args.startup_score, catch_score=free_knots is not None,
                        contact_first=args.contact_first, load_transfer=args.load_transfer, witnesses=witnesses,
                        loaded_clearance=args.loaded_clearance)
        chosen = score.reshape(-1, 3).topk(max(4, args.worlds_per_seat // 16), dim=0)
        indices = chosen.indices * 3 + env.seat[:3]
        improved = chosen.values[0] > best_scores
        best_scores = torch.maximum(best_scores, chosen.values[0])
        best_controls = torch.where(improved[:, None, None], controls[indices[0]], best_controls)
        best_ramp = torch.where(improved[:, None], ramp[indices[0]], best_ramp)
        means = .65 * best_controls + .35 * controls[indices].mean(0)
        metrics = report(env)
        row = dict(round=iteration + 1, counts=counts(metrics), max_supported_mm=max(metrics["peak_mm"]),
                   max_low_ms=max(metrics["low_ms"]), max_support_ms=max(metrics["support_ms"]),
                   per_seat=[counts(metrics, range(i, n, 3)) for i in range(3)])
        if args.load_transfer:
            row["low100"] = sum(ms >= 100 for ms in metrics["low_ms"])
        round_results.append(row)
        save_json(args.out / "prefix_search.json",
                  dict(rounds=round_results, best_controls=best_controls.tolist(), best_ramp=best_ramp.tolist(),
                       knot_ms=spacing[0], search_seed=seed, target_seat=args.optimize_seat,
                       catch_start_ms=args.catch_start_ms, contact_first=args.contact_first))
        print(json.dumps(row), flush=True)
    env.e.close()
    if args.qualification_seeds:
        qualify(args, factory, policy, best_controls, best_ramp, step, previous[0])
        return
    # Independently perturb all three templates with the selected trajectories.
    n = 72
    held = FieldEnv(factory, n, seed + 100, "C", kind=torch.full((n,), 4, device="cuda"), stress="combined")
    trace = [] if free_knots is not None else None
    rollout(held, policy, best_controls[held.seat], step, best_ramp[held.seat], startup_score=args.startup_score,
            trace=trace)
    row = report(held)
    held.e.close()
    if trace is not None:
        save_checkpoint(args.out / "contact_trace.pt", dict(samples=torch.stack(trace).cpu(), seed=seed + 100,
            fields=("enabled_step", "phase", "done", "qpos[13]", "qvel[12]", "wheel_load[2]",
                    "belly", "other", "clearance", "wheel_gap[2]", "request_nm[6]", "previous_submitted_nm[6]")))
    save_json(args.out / "prefix_holdout.json",
              dict(seed=seed + 100, counts=counts(row), max_supported_mm=max(row["peak_mm"]),
                   max_low_ms=max(row["low_ms"]), max_support_ms=max(row["support_ms"]),
                   per_seat=[counts(row, range(i, n, 3)) for i in range(3)], cases=row))


@torch.inference_mode()
def qualify(args, factory, policy, controls, ramp, step, baseline, *, feedback=None, baseline_feedback=None):
    from standing_perturbations import WheelStiction

    arms = {"lift_timing": (baseline["commands"], baseline["knot_ms"] / 10.,
                            baseline.get("ramp", [[65., 24.]] * 3)),
            "load_transfer": (controls, step, ramp)}
    groups = []
    for seed in args.qualification_seeds:
        results = {}
        for name, (plan, knot, blend) in arms.items():
            env = FieldEnv(factory, 72, seed, "C", kind=torch.full((72,), 4, device="cuda"))
            trace = []
            control = feedback if name == "load_transfer" else baseline_feedback
            adjust_action = control(env) if control is not None else None
            gate = getattr(args, "gate_stance", False) if name == "load_transfer" else getattr(args, "baseline_gate_stance", False)
            rollout(env, policy, env.e.tensor(plan)[env.seat], knot, env.e.tensor(blend)[env.seat], trace=trace,
                    gate_stance=gate,
                    adjust_action=adjust_action)
            row = report(env)
            results[name] = dict(scores=counts(row), cases=row, low100_by_seat=[
                sum(ms >= 100 for ms in row["low_ms"][i::3]) for i in range(3)])
            save_checkpoint(args.out / f"trace_{name}_{seed}.pt", dict(samples=torch.stack(trace).cpu()))
            env.e.close()
        before = [ms >= 100 for ms in results["lift_timing"]["cases"]["low_ms"]]
        after = [ms >= 100 for ms in results["load_transfer"]["cases"]["low_ms"]]
        results["paired_low100"] = dict(
            retained=[i for i, (a, b) in enumerate(zip(before, after, strict=True)) if a and b],
            gained=[i for i, (a, b) in enumerate(zip(before, after, strict=True)) if b and not a],
            lost=[i for i, (a, b) in enumerate(zip(before, after, strict=True)) if a and not b])
        groups.append(dict(seed=seed, **results))
        print(seed, {name: results[name]["low100_by_seat"] for name in arms}, flush=True)
    passed = all(sum(n >= 3 for n in row["load_transfer"]["low100_by_seat"]) >= 2 for row in groups)
    result = dict(passed=passed, groups=groups)
    save_json(args.out / "qualification.json", result)
    if args.wheel_stiction_profile:
        options = json.loads(args.wheel_stiction_profile.read_bytes())
        eval_stiction(args, factory, policy, controls, ramp, step, options, WheelStiction, feedback=feedback)
    if passed:
        export_teacher(args, factory, policy, controls, ramp, step, feedback=feedback)


def eval_stiction(args, factory, policy, controls, ramp, step, options, stiction, *, feedback=None):
    arms = {}
    for name, right, left in (("nominal", False, False), ("left", False, True),
                              ("right", True, False), ("both", True, True)):
        env = FieldEnv(factory, 72, args.qualification_seeds[0], "C",
                       kind=torch.full((72,), 4, device="cuda"))
        disturbance = stiction(env.e, args.qualification_seeds[0], options)
        disturbance.reset(env.ids)
        selected = torch.tensor([right, left], device=env.device)
        disturbance.pending[:] = selected
        disturbance.scale.masked_fill_(~selected, 1.)
        env.stiction = env.e.wheel_plant.stiction = disturbance
        trace = []
        rollout(env, policy, controls[env.seat], step, ramp[env.seat], trace=trace,
                gate_stance=getattr(args, "gate_stance", False),
                adjust_action=feedback(env) if feedback is not None else None)
        row = report(env)
        frames = torch.stack(trace)
        running = (frames[:, :, 1] > 0) & (frames[:, :, 2] == 0)
        wheel_speed = frames[:, :, [24, 27]].abs() * running[:, :, None]
        arms[name] = dict(scores=counts(row), low100=sum(ms >= 100 for ms in row["low_ms"]), cases=row,
                          peak_wheel_speed_rad_s=wheel_speed.amax(0).cpu().tolist(),
                          stiction_duration_ms=(disturbance.duration * 10).cpu().tolist())
        env.e.close()
    save_json(args.out / "stiction_pairs.json", arms)


def export_teacher(args, factory, policy, controls, ramp, step, *, feedback=None):
    seed = args.seed + 1000
    env = FieldEnv(factory, 384, seed, "C", kind=torch.full((384,), 4, device="cuda"))
    demonstration = []
    snapshots = []
    captured = torch.zeros(env.n, dtype=torch.bool, device=env.device)

    def record(current, action, valid):
        demonstration.append((current.history.half().clone(), action.half().clone(), valid.clone()))
        wheel, belly, other = current.e._contact_values()
        height = current.e._clearance()
        ready = valid & ~captured & ~belly & ~other & (height >= .015) & (height < .040)
        ready &= (wheel.amin(1) >= .12) & (wheel.sum(1) >= .55)
        ids = ready.nonzero().flatten()
        if len(ids):
            captured[ids] = True
            snapshots.append((ids, current.capture(ids)))

    rollout(env, policy, controls[env.seat], step, ramp[env.seat], demonstration=record,
            gate_stance=getattr(args, "gate_stance", False),
            adjust_action=feedback(env) if feedback is not None else None)
    success = env.longest[:, 0] >= 11
    if not bool(success.any()):
        raise RuntimeError("No qualified demonstration in the separate training seeds")
    h, a, enabled = map(torch.stack, zip(*demonstration, strict=True))
    valid = enabled & success[None]
    donors = env.ids.expand_as(valid)[valid]
    save_checkpoint(args.out / "seated_teacher.pt", dict(scope="seated_forward_train_only",
                    seed=seed, history=h[valid].flatten(1).cpu(), action=a[valid].cpu(), donor=donors.cpu()))
    if snapshots:
        pool = {name: torch.cat([row[name][success[ids]] for ids, row in snapshots]).cpu()
                for name in snapshots[0][1]}
        pool["donor"] = torch.cat([ids[success[ids]] + 500_000 for ids, _ in snapshots]).cpu()
        digest = hashlib.sha256((args.inputs / "wheel_plant.json").read_bytes()).hexdigest()
        save_checkpoint(args.out / "seated_capture.pt", dict(plant_sha256=digest, pools={3: pool}))
    env.e.close()


if __name__ == "__main__":
    main()
