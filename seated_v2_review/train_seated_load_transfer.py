"""Teach one policy seated load transfer, then gate the complete get-up curriculum."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time
from itertools import chain

import torch

from train_board_field import (FieldEnv, augment_bridge_bank, closed_loop, collect, counts,
                               gpu, new_policy, promotion, run_eval, save_checkpoint, setup, split_bank)
from train_pure_rl import save_json, update


DEV = (296811, 296813)
PROMOTION = (297011, 297019)
FINAL = 297211
PERTURBATIONS = ("nominal", "wheel_gain", "wheel_grip", "wheel_floor", "wheel_stiction",
                 "spring", "knee", "friction", "delay")
COURSE = {"A": (10, 10, 15, 15, 50), "B": (10, 10, 15, 15, 50),
          "C": (5, 5, 10, 10, 70), "long": (5, 5, 10, 10, 70)}


def pair(reference, candidate, field, threshold):
    before, after = reference[field], candidate[field]
    return {name: [i for i, (a, b) in enumerate(zip(before, after, strict=True)) if predicate(a, b)]
            for name, predicate in (
                ("retained", lambda a, b: a >= threshold and b >= threshold),
                ("gained", lambda a, b: a < threshold <= b),
                ("lost", lambda a, b: b < threshold <= a))}


def seated(factory, model, seed, stress="nominal", length=1500, n=72, *, trace=None, mechanics=False,
           done_check_every=1):
    return run_eval(factory, closed_loop(model), seed, [4] * n, length,
                    stress="nominal" if stress == "wheel_stiction" else stress,
                    wheel_stiction=stress in ("wheel_stiction", "final"),
                    perturb_bridge=stress == "final", trace=trace, mechanics=mechanics,
                    done_check_every=done_check_every)


def summary(row):
    return dict(counts(row), low100=sum(ms >= 100 for ms in row["low_ms"]), per_seat=[
        dict(counts(row, range(seat, len(row["kind"]), 3)),
             low100=sum(ms >= 100 for ms in row["low_ms"][seat::3])) for seat in range(3)])


def catch_pass(rows):
    return all(sum(seat["low100"] >= 3 for seat in summary(row)["per_seat"]) >= 2 for row in rows)


def imitate(args, factory, model, anchor):
    teacher = torch.load(args.teacher, weights_only=True, map_location="cuda")
    if teacher["scope"] != "seated_forward_train_only" or teacher["seed"] in (*DEV, *PROMOTION, FINAL):
        raise ValueError("Expected complete seated demonstration from independent training seeds")
    kind = torch.arange(96, device="cuda") % 2 if args.protect_stance else None
    env = FieldEnv(factory, 96, args.seed, "A", kind=kind, stress="nominal", wheel_stiction=False)
    history, action = [], []
    reference = closed_loop(anchor)
    with torch.no_grad():
        for _ in range(100):
            h = env.history.flatten(1)
            a = reference(h, env)
            live = ~env.done
            history.append(h[live])
            action.append(a[live])
            env.step(a, 110)
    env.e.close()
    h_ref, a_ref = torch.cat(history), torch.cat(action)
    h_demo, a_demo = teacher["history"], teacher["action"]
    if args.protect_stance:
        approach = h_demo[:, -1] <= 120. / 300.
        h_demo, a_demo = h_demo[approach], a_demo[approach]
        if not len(h_demo):
            raise ValueError("No seated approach samples in the teacher")
    actor = chain(model.encoder.parameters(), model.speed_head.parameters(), model.action_head.parameters())
    optimizer = torch.optim.Adam(actor, lr=4e-5, fused=True)
    for _ in range(240):
        demonstration = torch.randint(len(h_demo), (512,), device="cuda")
        retained = torch.randint(len(h_ref), (512,), device="cuda")
        h = torch.cat((h_demo[demonstration], h_ref[retained])).float()
        a = torch.cat((a_demo[demonstration], a_ref[retained])).float()
        mean = model.actor(h)[0]
        error = (mean.tanh() - a).square().mean(1)
        if args.protect_stance:
            with torch.no_grad():
                standing_mean = anchor.actor(h[512:])[0]
            standing_error = (mean[512:] - standing_mean).square().mean()
            approach_error = (mean[:512] - a[:512].clamp(-.96, .96).atanh()).square().mean()
            loss = error[:512].mean() + .10 * approach_error + 3. * error[512:].mean() + .20 * standing_error
        else:
            loss = error[:512].mean() + error[512:].mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return float(loss.detach())


@torch.no_grad()
def checkpoint(model, optimizer, source, stage, step, path):
    payload = dict(source, model=model.state_dict(), optimizer=optimizer.state_dict(),
                   cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                   run=dict(stage=stage, updates=step))
    save_checkpoint(path, payload)


def run(args):
    state = dict(state="initializing", update=None, worlds=args.worlds)
    out = args.out

    def status(**values):
        state.update(values, updated_unix=time.time())
        save_json(out / "status.json", state)
        print(json.dumps(state), flush=True)

    profile = json.loads(args.stiction.read_bytes())
    factory = setup(args.inputs, out, wheel_stiction=profile)
    source = torch.load(args.parent, weights_only=True, map_location="cuda")
    digest = hashlib.sha256((args.inputs / "wheel_plant.json").read_bytes()).hexdigest()
    if (digest != source["plant_sha256"]
            or source["contract"] != "h723_160_six_motor_requests_v1"):
        raise ValueError("The parent must match the frozen plant")
    bank, held = split_bank(torch.load(args.bridge_bank, weights_only=True, map_location="cpu"))
    if bank is None:
        raise ValueError("The fixed bridge bank must preserve a held-out cohort")
    if args.capture:
        added = torch.load(args.capture, weights_only=True, map_location="cpu")["pools"]
        if any(len(row["history"]) >= 24 for row in added.values()):
            augment_bridge_bank(bank, args.capture, digest)
    model = new_policy()
    model.load_state_dict(source["model"])
    anchor = deepcopy(model).eval()
    status(stage="anchor_baseline")
    done_check_every = 8 if args.fast_eval else 1
    old_stance = run_eval(factory, closed_loop(anchor), 281211, [0, 1] * 24, 1200, wheel_stiction=False,
                          done_check_every=done_check_every)
    old_seated = [seated(factory, anchor, seed, done_check_every=done_check_every) for seed in DEV]
    optimizer = torch.optim.Adam(model.parameters(), lr=4e-5, fused=True)
    step = source["run"]["updates"]
    stages = (("A", 20), ("B", 25), ("C", 30), ("long", 60))
    if args.resume_evaluation:
        status(stage="verify_curriculum_transfer")
        evidence = json.loads(args.resume_evaluation.read_bytes())
        student = torch.load(args.qualified_student, weights_only=True, map_location="cuda")
        stage = student["run"]["stage"]
        step = student["run"]["updates"]
        path = f"evaluation_A_{step:05d}.json"
        if (stage != "A" or args.resume_evaluation.name != path or not evidence["promoted"]
                or student["plant_sha256"] != digest or student["contract"] != source["contract"]):
            raise ValueError("Expected the promoted checkpoint and its exact evaluation on the same plant")
        model.load_state_dict(student["model"])
        optimizer.load_state_dict(student["optimizer"])
        torch.random.set_rng_state(student["cpu_rng"].cpu())
        torch.cuda.set_rng_state(student["cuda_rng"].cpu())
        stance = run_eval(factory, closed_loop(model), 281211, [0, 1] * 24, 1200, wheel_stiction=False)
        retained = pair(old_stance, stance, "upright_ms", 10000)["retained"]
        fresh = [seated(factory, model, seed) for seed in PROMOTION]
        passed = catch_pass(fresh) and len(retained) >= 44
        save_json(out / "curriculum_transfer.json",
                  dict(passed=passed, stage=stage, update=step, retained=retained, fresh=[summary(x) for x in fresh]))
        if not passed:
            status(state="stopped", reason="curriculum_transfer_not_reproduced")
            return
        stages = stages[1:]
    elif args.qualified_student:
        status(stage="verify_stage_a_transfer")
        prior = json.loads(args.teacher.read_bytes())
        student = torch.load(args.qualified_student, weights_only=True, map_location="cuda")
        if (not prior["passed"] or prior["checkpoint"] != student["run"]["updates"]
                or student["run"]["stage"] != "direct_seated_short"
                or student["plant_sha256"] != digest or student["contract"] != source["contract"]):
            raise ValueError("The direct student must have passed the A gate on the same plant")
        model.load_state_dict(student["model"])
        step = student["run"]["updates"]
        rows = [seated(factory, model, seed) for seed in (*DEV, *PROMOTION)]
        standing = run_eval(factory, closed_loop(model), 281211, [0, 1] * 24, 1200, wheel_stiction=False)
        retained = pair(old_stance, standing, "upright_ms", 10000)["retained"]
        passed = catch_pass(rows) and len(retained) >= 44
        save_json(out / "stage_a_transfer.json", dict(passed=passed, update=step, rows=rows, retained=retained))
        if not passed:
            status(state="stopped", reason="stage_a_transfer_not_reproduced")
            return
        stages = stages[1:]
    else:
        status(stage="imitation")
        status(imitation_loss=imitate(args, factory, model, anchor))
    for stage, minutes in stages:
        prior = [seated(factory, model, seed) for seed in (*DEV, *PROMOTION)] if stage in ("C", "long") else None
        if stage == "long":
            single = {key: seated(factory, model, 297121, key, n=24, mechanics=True) for key in PERTURBATIONS}
            isolated = {key: summary(row) for key, row in single.items()}
            save_json(out / "isolated_stress.json", dict(scores=isolated, cases=single))
        status(state="running", stage=stage, deadline_unix=None, promoted=False)
        worlds = state["worlds"]
        options = dict(stress="wheel_mixture" if stage == "long" else "nominal",
                       course=COURSE[stage], load_transfer_reward=.18,
                       supported_rate_cost=.007 if stage in ("B", "C", "long") else 0.,
                       perturb_bridge=stage == "long", wheel_stiction=stage == "long")
        env = FieldEnv(factory, worlds, args.seed + step, stage, bank, **options)
        deadline = time.time() + 60 * minutes
        status(deadline_unix=deadline)
        best, promoted, updates, stagnant, hot = None, False, 0, 0, 0
        if stage == "long":
            best = (sum(counts(row)["stand10"] for row in prior[:2]),
                    min(row["stand10"] for row in isolated.values()),
                    sum(counts(row)["load1000"] for row in prior[:2]))
        next_eval = time.time() + 900
        best_path = out / f"best_{stage}.pt"
        checkpoint(model, optimizer, source, stage, step, best_path)
        while time.time() < deadline:
            start = time.monotonic()
            batch = collect(env, model, 64, 1500 if stage in ("C", "long") else 600)
            active = int(batch[7].sum())
            sampled = time.monotonic()
            loss = update(model, optimizer, batch, min(16384, max(2048, worlds // 4)), 4e-5,
                          reference=anchor, bc_weight=.60 if args.protect_stance and stage == "A" else .15,
                          cache_reference=args.cache_anchor)
            del batch
            torch.cuda.synchronize()
            optimized = time.monotonic()
            step, updates = step + 1, updates + 1
            checkpoint(model, optimizer, source, stage, step, out / "latest.pt")
            info = gpu()
            hot = hot + 1 if info.get("temperature_c", 0) >= 85 else 0
            extra = {}
            if stage == "long":
                extra.update(stress_worlds=env.stress_group.bincount(minlength=6).cpu().tolist(),
                             stiction_triggers=env.stiction.trigger_count.sum(0).cpu().tolist())
            ended = time.monotonic()
            status(update=step, gpu=info, effective_steps_s=active / (ended - start), loss=loss,
                   timing=dict(sample_seconds=sampled - start, ppo_seconds=optimized - sampled,
                               checkpoint_seconds=ended - optimized), **extra)
            if hot >= 3 and worlds > args.thermal_fallback:
                env.e.close()
                del env
                torch.cuda.empty_cache()
                worlds = args.thermal_fallback
                env = FieldEnv(factory, worlds, args.seed + step, stage, bank, **options)
                hot = 0
                status(worlds=worlds)
            due = time.time() >= next_eval if stage == "long" else updates % 4 == 0
            if not due and time.time() < deadline:
                continue
            eval_start = time.monotonic()
            status(evaluating=True)
            dev = [seated(factory, model, seed, done_check_every=done_check_every) for seed in DEV]
            policy = closed_loop(model)
            low_bridge = run_eval(factory, policy, 281211, [2, 3] * 24, 600, bank=held, wheel_stiction=False,
                                  done_check_every=done_check_every)
            if args.fast_eval:
                short_stance, stance = run_eval(factory, policy, 281211, [0, 1] * 24, 1200,
                                                stance_prefix=450, done_check_every=done_check_every,
                                                wheel_stiction=False)
            else:
                short_stance = run_eval(factory, policy, 281211, [0, 1] * 24, 450, wheel_stiction=False)
                stance = run_eval(factory, policy, 281211, [0, 1] * 24, 1200, wheel_stiction=False)
            bridge = [low_bridge, short_stance]
            kept = pair(old_stance, stance, "upright_ms", 10000)
            baseline = prior[:2] if prior is not None else old_seated
            diagnostics = dict(dev=[summary(row) for row in dev], bridge=[counts(row) for row in bridge],
                               stance=counts(stance), standing_pair=kept, paired=[
                                   {field: pair(ref, row, field, cutoff) for field, cutoff in
                                    (("low_ms", 100), ("support_ms", 1000), ("upright_ms", 10000))}
                                   for ref, row in zip(baseline, dev, strict=True)])
            candidate = catch_pass(dev) and len(kept["retained"]) >= 44
            if stage == "B":
                candidate &= promotion("B", bridge, 48, None)
            if stage == "C":
                candidate &= promotion("C", dev, 48, prior[:2])
            if candidate and stage != "long":
                fresh = [seated(factory, model, seed) for seed in PROMOTION]
                promoted = catch_pass(fresh) and (stage != "C" or promotion("C", fresh, 48, prior[2:]))
                diagnostics["promotion"] = [summary(row) for row in fresh]
            if stage == "long":
                stressed = [seated(factory, model, 297121, key, n=24) for key in PERTURBATIONS]
                diagnostics["stress"] = dict(zip(PERTURBATIONS, map(summary, stressed), strict=True))
                score = (sum(counts(row)["stand10"] for row in dev),
                         min(counts(row)["stand10"] for row in stressed),
                         sum(len(p["support_ms"]["retained"]) for p in diagnostics["paired"]))
            else:
                score = (sum(summary(row)["low100"] for row in dev),
                         sum(counts(row)["load1000"] for row in dev), counts(stance)["stand10"])
            if promoted or (len(kept["retained"]) >= 44 and (best is None or score > best)):
                best, stagnant = score, 0
                checkpoint(model, optimizer, source, stage, step, best_path)
            else:
                stagnant += 1
            save_json(out / f"evaluation_{stage}_{step:05d}.json",
                      dict(diagnostics, promoted=promoted, rows=dev, bridge_rows=bridge))
            status(last_evaluation=diagnostics, evaluation_seconds=time.monotonic() - eval_start,
                   promoted=promoted, evaluating=False)
            next_eval += 900
            if promoted or (stage == "long" and stagnant >= 2):
                break
        env.e.close()
        del env
        torch.cuda.empty_cache()
        if stage != "long" and not promoted:
            status(state="stopped", reason=f"{stage}_promotion_not_met", deadline_unix=None)
            return
        best_saved = torch.load(best_path, weights_only=True, map_location="cuda")
        model.load_state_dict(best_saved["model"])
        optimizer.load_state_dict(best_saved["optimizer"])
        if stage == "C":
            nominal = deepcopy(model).eval()
    status(stage="independent_300", deadline_unix=None)
    results = {}
    for label, policy in (("parent305", anchor), ("nominal_student", nominal), ("robust_student", model)):
        trace = out / f"independent_{label}.pt"
        row = seated(factory, policy, FINAL, "final", n=300, trace=trace, mechanics=True)
        log = torch.load(trace, weights_only=True, map_location="cpu")["samples"]
        rolling = (log[:, :, 0] - log[0, :, 0]).abs() * (log[:, :, -1] == 0)
        row["rolling_range_m"] = rolling.amax(0).tolist()
        row["peak_submitted_nm"] = log[:, :, 36:42].abs().amax(0).tolist()
        results[label] = dict(summary(row), difficult=counts(row, (i for i in range(300) if (i // 3) % 5 == 0)),
                              rows=row)
    save_json(out / "independent_300.json", results)
    status(state="complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for file in ("inputs", "parent", "bridge_bank", "teacher", "stiction", "out"):
        parser.add_argument(file, type=Path)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--qualified-student", type=Path,
                        help="Continue after an independently passed A stage; teacher is then the qualification report")
    parser.add_argument("--resume-evaluation", type=Path, help="Resume B from a promoted A checkpoint and evaluation")
    parser.add_argument("--protect-stance", action="store_true", help="Emphasize frozen stance anchors during A distillation")
    parser.add_argument("--cache-anchor", action="store_true", help="Compute frozen anchor targets once per PPO update")
    parser.add_argument("--fast-eval", action="store_true", help="Reuse the short standing prefix in frozen evaluation")
    parser.add_argument("--worlds", type=int, default=73728)
    parser.add_argument("--thermal-fallback", type=int, default=36864)
    parser.add_argument("--seed", type=int, default=296631)
    args = parser.parse_args()
    if args.resume_evaluation and not args.qualified_student:
        parser.error("--resume-evaluation requires --qualified-student")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.set_float32_matmul_precision("high")
    try:
        run(args)
    except Exception as exc:
        path = args.out / "status.json"
        state = json.loads(path.read_bytes()) if path.is_file() else {}
        save_json(path, dict(state, state="error", error=str(exc)))
        raise


if __name__ == "__main__":
    main()
