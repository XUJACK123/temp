"""Replay and imitate the whole seated rise using the frozen Hero plant."""

import argparse
from contextlib import nullcontext
from pathlib import Path
import sys
import time
from unittest.mock import patch


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "checkpoint", "plan", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--stage", choices=("audit", "screen", "fit", "correct", "diagnose", "tape", "early",
                                           "early_settle", "early_adaptive", "early_validate", "adaptive_validate",
                                           "early_fit", "recontact_search", "recontact_verify", "early_brake",
                                           "brake_validate", "impact_screen", "impact_validate", "student_windows",
                                           "recurrent_fit", "dagger_collect", "dagger_fit", "dagger_observer",
                                           "suffix", "suffix_fit", "suffix_advance", "suffix_diagnose", "suffix_retain",
                                           "suffix_retain_next", "local_feedback", "local_feedback_refine", "local_feedback_7",
                                           "feedback_pulses_7", "query_feedback_7", "feedback_bounds_audit",
                                           "bounded_feedback_7", "observe_state_7", "train_observer_7",
                                           "confirm_observer_7"), required=True)
    parser.add_argument("--repeats", default=3, type=int)
    parser.add_argument("--teacher-choice", type=Path)
    parser.add_argument("--teacher-prefix", type=Path)
    return parser.parse_args()


def main(args):
    if args.device == "cpu":
        from cpu_warp_runtime import CpuModuleFinder, MODULES
        MODULES.update(("search_hero_supported_transition", "probe_hero_grounded_handoff"))
        sys.meta_path.insert(0, CpuModuleFinder())

    import numpy as np
    import torch

    from analyze_support_round import episode
    import search_hero_supported_transition as teacher
    from train_hero_fold_1207 import FoldEnv, arm, digest, geometry, ref_data, setup
    from train_hero_grounded_cycle import load_grounded_policy
    from train_pure_rl import save_json

    seed, cases, ticks = 515013, (24, 7), 1250
    plant = args.root / "motor_envelope_1208" / "candidate_frozen"
    args.out.mkdir(parents=True, exist_ok=True)
    config = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    plan = torch.load(args.plan, map_location="cpu", weights_only=True)
    if (config["physics"], seed, 70, config["updates"]) != (
        plan["physics"], plan["seed"], plan["fork"], plan["update"]
    ) or config["physics"] != digest(plant / "wheel_plant.json"):
        raise ValueError("The plan, #103 checkpoint, and physics must match")

    class Student(torch.nn.Module):
        def __init__(self, privileged=False):
            super().__init__()
            self.base = load_grounded_policy(config)
            self.correction = torch.nn.Sequential(
                torch.nn.Linear(163 if privileged else 160, 128), torch.nn.ELU(), torch.nn.Linear(128, 6)
            ).to(args.device)
            torch.nn.init.zeros_(self.correction[-1].weight)
            torch.nn.init.zeros_(self.correction[-1].bias)
            self.requires_grad_(True)

        def actor(self, history, physical=None):
            logits, velocity = self.base.actor(history)
            features = history if physical is None else torch.cat((history, physical), dim=1)
            return logits + self.correction(features), velocity

    def summarize(samples, centers, case):
        skew = np.abs(centers[:, 0] - centers[:, 1])
        row = episode(samples, np.pad(skew, (0, len(samples) - len(skew)), mode="edge"))
        live = samples[:, 1] > 0
        guard = np.flatnonzero(samples[:, 2] > 0)
        return dict(case=case, stand_ms=row["strict_stand_ms"],
                    stand_start_ms=row["strict_stand_start_ms"],
                    first_guard_ms=int(samples[guard[0], 0]) if len(guard) else None,
                    guard=int(samples[guard[0], 2]) if len(guard) else 0,
                    peak_mm=float(samples[live, 3].max(initial=0.)),
                    controlled_high_ms=row["controlled_high_ms"])

    class RecordingFold(FoldEnv):
        def step(self, action, horizon):
            if self.recording:
                observed = self.history.flatten(1)[self.selected].clone()
                valid = ((self.e.phase > 0) & ~self.done)[self.selected].clone()
                absolute_action = action[self.selected].clone()
                upper, lower, _, _ = geometry(self)
                center = (upper + lower)[self.selected, :, 0] * 1000
                contacts = self.e._contact_values()[0][self.selected]
                height = self.e._clearance()[self.selected]
                speed = (height - self.last_height) * 100 if self.frames else height * 0
                self.frames.append((observed, absolute_action, valid, center,
                                    torch.cat((contacts, speed[:, None]), 1)))
                self.last_height = height.clone()
            return super().step(action, horizon)

        def __init__(self, *positional):
            self.recording = False
            super().__init__(*positional)
            self.selected = self.ids.new_tensor(cases if self.n == 36 and positional[2] == seed else range(self.n))
            self.frames = []

        def recorded(self):
            history, actions, live, centers, physical = (
                torch.stack(values, dim=1).cpu() for values in zip(*self.frames)
            )
            return dict(history=history, actions=actions, live=live, centers=centers, physical=physical)

    class RecordingTrace(teacher.SupportTrace):
        def begin(self, env):
            env.recording = True
            self.env = env
            super().begin(env)

        def finish(self, replay_seed):
            result = super().finish(replay_seed)
            torch.save(self.env.recorded(), self.directory / "commands.pt")
            return result

    def duplicate_lane(env, source, target):
        snapshot = env.capture(source)
        env.restore(target, snapshot, torch.zeros_like(target))
        for key in ("elapsed", "seat", "done", "reason", "duration", "longest", "was_loaded",
                    "past_belly", "lifted", "recontact"):
            field = getattr(env, key)
            field[target] = field[source].clone()
        if not torch.equal(env.history[target], env.history[source].expand(len(target), -1, -1)):
            raise RuntimeError("The paired lanes must share the same decision history")

    @torch.inference_mode()
    def evaluate(factory, ref, actor, out, *, world_seed=seed, horizon=ticks, privileged=False, tape=None):
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(world_seed)
        env = RecordingFold(factory, 36, world_seed, ref)
        try:
            teacher.configure(env, config)
            arm(env, world_seed)
            if hasattr(actor, "reset_episode"):
                actor.reset_episode()
            trace = RecordingTrace(out)
            trace.begin(env)
            trace.sample(env, (env.e.phase > 0) & ~env.done)
            previous = env.e._clearance().clone()
            for tick in range(horizon):
                live = (env.e.phase > 0) & ~env.done
                history = env.history.flatten(1)
                if privileged:
                    height = env.e._clearance()
                    physical = torch.cat((env.e._contact_values()[0], ((height - previous) * 100)[:, None]), 1)
                    previous.copy_(height)
                    cmd = actor.actor(history, physical)[0].tanh()
                else:
                    cmd = actor.actor(history)[0].tanh()
                if tape is not None:
                    cmd[env.selected] = tape[:, tick]
                env.step(cmd, horizon + 1)
                trace.sample(env, live)
                if bool(env.done[env.selected].all()):
                    break
            trace.finish(world_seed)
            return inspect(out, world_seed)
        finally:
            env.e.close()

    def inspect(out, replay_seed=seed):
        commands = torch.load(out / "commands.pt", weights_only=True)
        with np.load(out / f"seed_{replay_seed}.npz") as trace:
            chosen = cases if replay_seed == seed else range(36)
            return [dict(seat=int(trace["seats"][case]), **summarize(trace["samples"][case], centers, case))
                    for case, centers in zip(chosen, commands["centers"].numpy(), strict=True)]

    def save_model(out, student, optimizer, updates, seconds):
        torch.save(dict(physics=config["physics"], model=student.state_dict(), optimizer=optimizer.state_dict(),
                        updates=updates, net_seconds=seconds), out)

    def passed(reviews):
        return all(sum(run[i]["stand_ms"] >= 1000 for run in reviews) >= 2 for i in range(len(cases)))

    def batches(demos, scores, privileged=False):
        result = []
        keys = ("history", "actions", "physical") if privileged else ("history", "actions")
        for lane, score in enumerate(scores):
            indices = torch.arange(demos["actions"].shape[1])
            bounds = (0, 70, score["first_controlled_high_ms"] // 10,
                      score["stand_start_ms"] // 10, (score["stand_start_ms"] + score["stand_ms"]) // 10)
            for start, stop in zip(bounds[:-1], bounds[1:], strict=True):
                selected = (indices >= start) & (indices < stop) & demos["live"][lane]
                if not selected.any():
                    raise ValueError(f"Empty demonstration phase for case {cases[lane]}: {start}:{stop}")
                result.append(tuple(demos[name][lane, selected].to(args.device) for name in keys))
        return result

    def first_divergence(reference, candidate, teacher_out, student_out):
        root_trace = np.load(teacher_out / f"seed_{seed}.npz")["samples"]
        test_trace = np.load(student_out / f"seed_{seed}.npz")["samples"]
        result = []
        for lane, case in enumerate(cases):
            count = min(len(reference["actions"][lane]), len(candidate["actions"][lane]))
            truth, actual = root_trace[case, :count], test_trace[case, :count]
            wheel_error = (reference["centers"][lane, :count] - candidate["centers"][lane, :count]).abs()
            fields = {
                "wheel_position": (wheel_error.amax(1).numpy(), 12.),
                "pitch_rate": (np.abs(truth[:, 13] - actual[:, 13]), .35),
                "height": (np.abs(truth[:, 3] - actual[:, 3]), 12.),
                "wheel_load": (np.abs(truth[:, 8:10] - actual[:, 8:10]).max(1), .20),
            }
            first = {}
            for name, (error, limit) in fields.items():
                live = reference["live"][lane, :count] & candidate["live"][lane, :count]
                window = np.convolve((error > limit) & live.numpy(), np.ones(3, dtype=int), "valid")
                events = np.flatnonzero(window == 3)
                first[name] = int(actual[events[0], 0]) if events.size else None
            result.append(dict(case=case, first_ms=first))
        return result

    context = torch.cuda.stream(torch.cuda.Stream()) if args.device == "cuda" else nullcontext()
    with context:
        import os
        video_review = os.getenv("HERO_PROBE_MODE") == "case7_ascent_long_video"
        probe_feedback = os.getenv("HERO_PROBE_MODE") in ("case7_feedback_probe_1212","case7_feedback_confirm_1212")
        recovery_mode = os.getenv("HERO_PROBE_MODE","").startswith("recovery12_")
        paired_review = recovery_mode or video_review or probe_feedback or os.getenv("HERO_PROBE_MODE") == "case7_ascent_long_paired"
        if paired_review:
            runtime = args.out / "standing_campaign/case7_ascent_3h_1212/physical_review/paired_runtime"
            if probe_feedback:
                runtime = args.out / "standing_campaign/feedback_probe_1212/runtime"
            if recovery_mode:
                runtime = args.out / "standing_campaign/recovery12" / os.environ["HERO_PROBE_MODE"][11:] / "runtime"
            runtime.mkdir(parents=True, exist_ok=True)
            factory = setup(plant, runtime, paired_gyro=True)
        else:
            factory = setup(plant, args.out)
        ref = ref_data(args.root / "calibration", "held")
        parent = load_grounded_policy(config).eval()
        if args.stage == "screen":
            from itertools import product

            poses = teacher.load_balance(args.root, plant)
            project = teacher.policy_action_projection(parent)
            standard = (1.20, 11., 65., -12.)
            designs = [(standard, True), (standard, False)]
            designs.extend((recipe, bounded) for recipe, bounded in product(
                product((1.20, 1.35), (4., 7.), (45., 65.), (-12., -20.)), (True, False)))
            selected = list(range(len(designs)))
            branch = 83

            @torch.inference_mode()
            def screen():
                torch.manual_seed(seed)
                env = FoldEnv(factory, 36, seed, ref)
                source = env.ids.new_tensor([7])
                target = env.ids[:len(selected)]
                rule = plan["feedback_recipe"][plan["cases"].index(7)].to(env.device)
                merge = torch.tensor([v for _, v in designs], dtype=torch.bool, device=env.device)
                merge = torch.cat((merge, torch.ones(36 - len(merge), dtype=torch.bool, device=env.device)))
                variants = [recipe for recipe, _ in designs] + [standard] * (36 - len(designs))
                try:
                    teacher.configure(env, config)
                    arm(env, seed)
                    audit = teacher.SupportTrace(args.out / "capture_variants")
                    audit.begin(env)
                    enabled = torch.zeros_like(env.done)
                    off = torch.zeros_like(env.done)
                    handoff = torch.zeros_like(env.elapsed)
                    fork = plan["fork"]
                    for tick in range(650):
                        if tick == branch:
                            duplicate_lane(env, source, target)
                            previous[:] = previous[7].clone()
                            off[:] = off[7].clone()
                            capture = teacher.CaptureBalance(env, *poses, variants, enabled)
                        live = (env.e.phase > 0) & ~env.done
                        audit.sample(env, live)
                        observed = env.history.flatten(1)
                        action = parent.actor(observed)[0].tanh()
                        if tick == fork:
                            origin = teacher.balance_state(env)[source][:, (0, 1, 7)]
                            feedback = teacher.AscentFeedback(env, *poses, origin.expand(36, -1))
                            previous = action.clone()
                        if fork <= tick < fork + len(rule):
                            candidate = teacher.apply_recipe(env, feedback, action, previous, rule[tick - fork].expand(36, -1))
                            if tick < branch:
                                action[source] = project(observed[source], candidate[source], live[source], tick)
                            else:
                                action = candidate
                        if tick >= branch:
                            height, _, _, _, tilt, rates, speed, _, _, carrying = teacher.frame_metrics(env)
                            enter = teacher.ready_for_ascent(carrying, height, tilt, rates, speed) & live & ~off & ~enabled
                            capture.arm_lanes(enter, teacher.balance_state(env), height)
                            handoff = torch.where(enter, env.elapsed, handoff)
                            action = capture.step(action, torch.where(enabled, env.elapsed - handoff, 0))
                            action = torch.where(merge[:, None], project(observed, action, live, tick), action)
                        previous = action
                        env.step(action, 651)
                        off |= teacher.frame_metrics(env)[-2] & live
                        if tick >= branch and bool(env.done[target].all()):
                            break
                    audit.finish(seed)
                finally:
                    env.e.close()

            screen()
            rows = []
            with np.load(args.out / "capture_variants" / f"seed_{seed}.npz") as raw:
                for lane, (recipe, bounded) in enumerate(designs):
                    sample = raw["samples"][lane, branch:]
                    rows.append(dict(lane=lane, recipe=recipe, bounded=bounded,
                                     **summarize(sample, np.zeros((len(sample), 2)), lane)))
            rows.sort(key=lambda row: (row["stand_ms"], row["controlled_high_ms"]), reverse=True)
            save_json(args.out / "capture_screen.json", dict(candidates=rows, best=rows[0], branch_ms=branch * 10))
            print("teacher variants", rows[:6], flush=True)
            return
        if args.stage == "audit":
            started = time.monotonic()
            poses = teacher.load_balance(args.root, plant)
            project = teacher.policy_action_projection(parent)
            audit = dict(device=args.device, physics=config["physics"], teacher=[], parent=[])
            patches = dict(FoldEnv=RecordingFold, SupportTrace=RecordingTrace)
            audit_actor = parent
            if args.teacher_prefix is not None:
                prefix = torch.load(args.teacher_prefix, map_location=args.device, weights_only=True)["actions"][:, :70]
                prefix = prefix.clamp(-.9999999, .9999999).atanh()
                audit["teacher_prefix"] = str(args.teacher_prefix)

                class RecordedTeacherPrefix:
                    def actor(self, history):
                        logits, velocity = parent.actor(history)
                        elapsed = (history[list(cases), -1] * 300).round().long()
                        logits[list(cases)] = torch.where(
                            (elapsed < 70)[:, None], prefix[torch.arange(2, device=elapsed.device), elapsed.clamp_max(69)],
                            logits[list(cases)],
                        )
                        return logits, velocity

                audit_actor = RecordedTeacherPrefix()
            if args.teacher_choice is not None:
                import json
                choice = json.loads(args.teacher_choice.read_text())["best"]
                if choice["stand_ms"] < 1000:
                    raise ValueError("Teacher variant did not stand in the recovery screen")
                audit["teacher_choice"] = choice
                capture_class = teacher.CaptureBalance
                original_project = project

                def capture_variant(env, pose, gains, recipes, enabled):
                    recipes[7] = choice["recipe"]
                    return capture_class(env, pose, gains, recipes, enabled)

                def project(observed, action, live, tick):
                    clipped = original_project(observed, action, live, tick)
                    if not choice["bounded"]:
                        lane = plan["cases"].index(7)
                        clipped[lane] = action[lane]
                    return clipped

                patches["CaptureBalance"] = capture_variant
            for repeat in range(1, args.repeats + 1):
                out = args.out / f"teacher_{repeat}"
                with patch.multiple(teacher, **patches):
                    result, _ = teacher.replay(
                        factory, ref, config, audit_actor, seed, plan["cases"], plan["actions"], plan["fork"],
                        ticks, out, recipe=plan["feedback_recipe"], poses=poses, stand_early=True,
                        capture_ready=True, project_action=project,
                    )
                rows = inspect(out)
                with np.load(out / f"seed_{seed}.npz") as data:
                    for row in rows:
                        frames = data["samples"][row["case"]]
                        t, on, g, h, belly, other, gap0, gap1, load0, load1, _, pitch, _, rate, _ = frames.T
                        controlled = (on > 0) & (g == 0) & (h >= 80) & (belly == 0) & (other == 0)
                        controlled &= (np.maximum(gap0, gap1) <= 8) & (np.minimum(load0, load1) >= .12)
                        controlled &= (load0 + load1 >= .55) & (np.abs(pitch) <= np.deg2rad(10)) & (np.abs(rate) <= 2)
                        row["first_controlled_high_ms"] = int(t[controlled][0]) if controlled.any() else None
                audit["teacher"].append(rows)
                save_json(args.out / "audit.json", dict(audit, wall_seconds=time.monotonic() - started))
                print("teacher", repeat, rows, flush=True)
                rows = evaluate(factory, ref, parent, args.out / f"parent_{repeat}")
                audit["parent"].append(rows)
                save_json(args.out / "audit.json", dict(audit, wall_seconds=time.monotonic() - started))
                print("parent", repeat, rows, flush=True)
            save_json(args.out / "audit.json", dict(audit, passed=passed(audit["teacher"]),
                                                   wall_seconds=time.monotonic() - started))
            return

        import json
        audit = json.loads((args.out / "audit.json").read_text())
        if not audit["passed"] or len(audit["parent"]) != 3:
            raise ValueError("Stage B requires a completed Stage A on this backend")
        demo_index = next(i for i, rows in enumerate(audit["teacher"], 1)
                          if all(row["stand_ms"] >= 1000 for row in rows))
        teacher_out = args.out / f"teacher_{demo_index}"
        demo = torch.load(teacher_out / "commands.pt", weights_only=True)
        if args.stage == "feedback_bounds_audit":
            directory = args.out/"local_feedback_7_augmented"
            trials = json.loads((directory/"result.json").read_text())["trials"]
            project = teacher.policy_action_projection(parent)
            findings = []
            with torch.inference_mode():
                for trial in trials:
                    i = Path(trial["checkpoint"]).stem.split("_")[-1]
                    for r in range(1,4):
                        data = torch.load(directory/f"floor_{i}_{r}"/"commands.pt",map_location=args.device,weights_only=True)
                        for start, end in ((70,85),(85,98),(98,115),(115,140),(140,180)):
                            h = data["history"][1,start:end]
                            cmd = data["actions"][1,start:end]
                            live = data["live"][1,start:end]
                            if not live.any():
                                continue
                            err = (cmd-project(h,cmd,live,start)).abs()[live]
                            findings.append(dict(id=i,repeat=r,start=start,end=end,
                                                 max_delta=float(err.max()),mean_by_channel=err.mean(0).tolist(),
                                                 fraction_above_002=float((err.amax(1)>.02).float().mean())))
            save_json(directory/"command_bounds.json",dict(windows=findings))
            return
        if args.stage == "feedback_pulses_7":
            from functools import partial
            from whole_seated_local_feedback import collect_feedback_pulses
            from whole_seated_early_recovery import replay

            prefix = Student().to(args.device).eval()
            saved = torch.load(args.out/"minute_10.pt", map_location=args.device, weights_only=True)
            if saved["physics"] != config["physics"]:
                raise ValueError("Feedback probe and student use different physics")
            prefix.load_state_dict(saved["model"])
            run = partial(replay, factory, ref, config, parent, prefix, plan, demo,
                          teacher.load_balance(args.root, plant), FoldEnv, arm, duplicate_lane, summarize)
            collect_feedback_pulses(run,args.out,seed,summarize)
            return
        if args.stage in ("suffix", "suffix_fit", "suffix_advance", "suffix_diagnose", "suffix_retain", "suffix_retain_next", "local_feedback", "local_feedback_refine", "local_feedback_7", "query_feedback_7", "bounded_feedback_7", "observe_state_7", "train_observer_7","confirm_observer_7"):
            from whole_seated_dagger import ObservedRise
            from whole_seated_early_recovery import replay

            actor = ObservedRise(Student()).to(args.device).eval()
            prefix = Student().to(args.device).eval()
            for model, name in ((actor, "dagger_05"), (prefix, "minute_10")):
                saved = torch.load(args.out / (name + ".pt"), weights_only=True, map_location=args.device)
                if saved["physics"] != config["physics"]:
                    raise ValueError("Checkpoint and simulation physics differ")
                model.load_state_dict(saved["model"])
            cuts = [225, 175, 125, 98, 85]
            root = args.out / "suffix_24"
            root.mkdir(exist_ok=True)
            if args.stage in ("query_feedback_7","bounded_feedback_7","observe_state_7","train_observer_7","confirm_observer_7"):
                from functools import partial
                from whole_seated_local_feedback import query_learner, restore_seated
                folder = args.out / "local_feedback_7_augmented"
                if args.stage in ("observe_state_7", "train_observer_7","confirm_observer_7"):
                    folder = args.out / "local_feedback_7_on_policy"
                trials = json.loads((folder / "result.json").read_text())["trials"]
                def rank_trial(trial):
                    rows = [r[1] for r in trial["independent"]]
                    return (sum(r["stand_ms"] >= 1000 for r in rows), sum(r["stand_ms"] for r in rows),
                            sum(r["controlled_high_ms"] for r in rows),sum(r["peak_mm"] for r in rows))
                chosen = max((t for t in trials if len(t["independent"]) == 3),key=rank_trial)
                student = restore_seated(folder,chosen,prefix,actor,config,demo["history"][:,0].to(args.device))
                if args.stage in ("train_observer_7","confirm_observer_7"):
                    from whole_seated_observer import fit_observer, ObserverPolicy, evaluate_observer, StateObserver
                    directory=args.out/"observer_7"
                    poses=teacher.load_balance(args.root,plant)
                    recipe=plan["feedback_recipe"][plan["cases"].index(7)].to(args.device)
                    if args.stage == "confirm_observer_7":
                        checks=json.loads((directory/"policy/result.json").read_text())["checks"]
                        best=max(checks,key=rank_trial)
                        frozen=torch.load(directory/"policy"/best["checkpoint"],map_location=args.device,weights_only=True)
                        if frozen["physics"]!=config["physics"]:
                            raise ValueError("Confirmation checkpoint physics mismatch")
                        observer=StateObserver(torch.zeros(2,160),torch.zeros(2,28)).to(args.device)
                        student.second=ObserverPolicy(parent,prefix,observer,student.second.nominal,frozen["poses"],recipe,teacher)
                        student.load_state_dict(frozen["model"])
                        student.first.settings=torch.tensor(frozen["first_settings"],device=args.device)
                        student.second.settings=torch.tensor([frozen["settings"]],device=args.device)
                        student.eval()
                        import os
                        if os.getenv("HERO_REPEATABILITY"):
                            if os.getenv("HERO_PROBE_MODE") == "case24_screen":
                                from standing_case24_screen import screen
                                screen(directory.parent/"standing_campaign/case24_approach", student, factory,
                                       ref, config, teacher, FoldEnv, arm, seed, Path(os.environ["HERO_REPEATABILITY"])/
                                       "real_replay/matched_input_audit.json")
                                return
                            if os.getenv("HERO_PROBE_MODE") in ("case24_wheel_followup","case24_wheel_servo"):
                                from standing_case24_screen import wheel_followup
                                wheel_followup(directory.parent/"standing_campaign/case24_approach", student, factory,
                                               ref, config, teacher, FoldEnv, arm, seed, Path(os.environ["HERO_REPEATABILITY"])/
                                               "real_replay/matched_input_audit.json",
                                               servo=os.getenv("HERO_PROBE_MODE")=="case24_wheel_servo")
                                return
                            if os.getenv("HERO_PROBE_MODE") == "case24_servo_confirmation":
                                from standing_case24_screen import confirm_servo
                                confirm_servo(directory.parent/"standing_campaign/case24_approach", student, factory,
                                              ref, config, teacher, FoldEnv, arm, seed, Path(os.environ["HERO_REPEATABILITY"])/
                                              "real_replay/matched_input_audit.json")
                                return
                            if os.getenv("HERO_PROBE_MODE") == "case24_controller_handoff":
                                from standing_case24_screen import screen_handoff
                                screen_handoff(directory.parent/"standing_campaign/case24_approach", student, factory,
                                               ref, config, teacher, FoldEnv, arm, seed, Path(os.environ["HERO_REPEATABILITY"])/
                                               "real_replay/matched_input_audit.json")
                                return
                            if os.getenv("HERO_PROBE_MODE") == "case24_height_hold":
                                from standing_case24_screen import screen_height
                                screen_height(directory.parent/"standing_campaign/case24_approach", student, factory,
                                              ref, config, teacher, FoldEnv, arm, seed, Path(os.environ["HERO_REPEATABILITY"])/
                                              "real_replay/matched_input_audit.json")
                                return
                            if os.getenv("HERO_PROBE_MODE") == "case24_pitch_response":
                                from standing_case24_screen import probe_pitch
                                probe_pitch(directory.parent/"standing_campaign/case24_approach", student, factory,
                                            ref, config, teacher, FoldEnv, arm, seed, Path(os.environ["HERO_REPEATABILITY"])/
                                            "real_replay/matched_input_audit.json")
                                return
                            if os.getenv("HERO_PROBE_MODE") == "case24_pitch_expanded":
                                from standing_case24_screen import expanded_pitch
                                expanded_pitch(directory.parent/"standing_campaign/case24_approach", student, factory,
                                               ref, config, teacher, FoldEnv, arm, seed, Path(os.environ["HERO_REPEATABILITY"])/
                                               "real_replay/matched_input_audit.json")
                                return
                            if os.getenv("HERO_PROBE_MODE") == "case24_high_capture":
                                from standing_case24_screen import screen_high_capture
                                screen_high_capture(directory.parent/"standing_campaign/case24_approach", student, factory,
                                                    ref, config, teacher, FoldEnv, arm, seed, Path(os.environ["HERO_REPEATABILITY"])/
                                                    "real_replay/matched_input_audit.json")
                                return
                            if os.getenv("HERO_PROBE_MODE") == "case24_coupled_grid":
                                from standing_case24_residual import experiment
                                experiment(directory.parent/"standing_campaign/case24_approach", student, factory,
                                           ref, config, teacher, FoldEnv, arm, seed, Path(os.environ["HERO_REPEATABILITY"])/
                                           "real_replay/matched_input_audit.json")
                                return
                            if os.getenv("HERO_PROBE_MODE") == "case24_high_balance_bank":
                                from standing_case24_residual import collect_high_balance
                                collect_high_balance(directory.parent/"standing_campaign/case24_approach", student,
                                                     factory, ref, config, teacher, FoldEnv, arm, seed, Path(os.environ["HERO_REPEATABILITY"])/
                                                     "real_replay/matched_input_audit.json")
                                return
                            if os.getenv("HERO_PROBE_MODE") == "case24_rate_correction":
                                from standing_case24_residual import screen_rate_correction
                                screen_rate_correction(directory.parent/"standing_campaign/case24_approach", student,
                                                       factory, ref, config, teacher, FoldEnv, arm, seed, Path(os.environ["HERO_REPEATABILITY"])/
                                                       "real_replay/matched_input_audit.json")
                                return
                            if os.getenv("HERO_PROBE_MODE") in ("case24_specialist_train","case24_specialist_review","case24_combined_review","case24_compare_saved","case24_compare_components","case24_confirm_both","case24_resume_train","case24_resume_review","case24_long_train","case24_early_train","case24_early_review","case24_early_long_train"):
                                from standing_case24_train import train as case24_train, review as case24_review, review_combined, compare_components, compare_saved, review_early
                                folder = directory.parent/"standing_campaign/case24_approach/ppo_1212"
                                parameters = (folder, student, factory, ref, config, teacher, FoldEnv, arm, seed)
                                if os.getenv("HERO_PROBE_MODE") == "case24_specialist_train":
                                    case24_train(*parameters, Path(os.environ["HERO_REPEATABILITY"])/
                                                 "real_replay/matched_input_audit.json")
                                elif os.getenv("HERO_PROBE_MODE") == "case24_specialist_review":
                                    case24_review(*parameters)
                                elif os.getenv("HERO_PROBE_MODE") == "case24_compare_saved":
                                    compare_saved(*parameters)
                                elif os.getenv("HERO_PROBE_MODE") in ("case24_compare_components","case24_confirm_both"):
                                    compare_components(*parameters, Path(os.environ["HERO_REPEATABILITY"])/
                                                       "real_replay/matched_input_audit.json",
                                                       confirm=os.environ["HERO_PROBE_MODE"]=="case24_confirm_both")
                                elif os.getenv("HERO_PROBE_MODE") == "case24_resume_train":
                                    case24_train(folder.with_name("ppo_1212_resume"), *parameters[1:],
                                                 Path(os.environ["HERO_REPEATABILITY"])/"real_replay/matched_input_audit.json",
                                                 initial=folder/"minute_05.pt")
                                elif os.getenv("HERO_PROBE_MODE") == "case24_resume_review":
                                    case24_review(folder.with_name("ppo_1212_resume"), *parameters[1:],
                                                  minutes=(5,10),report_folder="ppo_resume_reviews")
                                elif os.getenv("HERO_PROBE_MODE") == "case24_long_train":
                                    case24_train(folder.with_name("ppo_3h_1212"), *parameters[1:],
                                                 Path(os.environ["HERO_REPEATABILITY"])/"real_replay/matched_input_audit.json",
                                                 initial=folder/"minute_05.pt",long_training=True)
                                elif os.getenv("HERO_PROBE_MODE") == "case24_early_train":
                                    case24_train(folder.with_name("ppo_early_entry_1212"), *parameters[1:],
                                                 Path(os.environ["HERO_REPEATABILITY"])/"real_replay/matched_input_audit.json",
                                                 early_training=True)
                                elif os.getenv("HERO_PROBE_MODE") == "case24_early_review":
                                    review_early(folder.with_name("ppo_early_entry_1212"), *parameters[1:-1],
                                                 Path(os.environ["HERO_REPEATABILITY"])/"real_replay/matched_input_audit.json")
                                elif os.getenv("HERO_PROBE_MODE") == "case24_early_long_train":
                                    case24_train(folder.with_name("ppo_early_3h_1212"), *parameters[1:],
                                                 Path(os.environ["HERO_REPEATABILITY"])/"real_replay/matched_input_audit.json",
                                                 initial=folder.with_name("ppo_early_entry_1212")/"latest.pt",
                                                 long_training=True,early_training=True)
                                else:
                                    review_combined(*parameters)
                                return
                            if os.getenv("HERO_PROBE_MODE") == "case7_recheck":
                                from standing_case7_recheck import recheck
                                recheck(directory.parent/"standing_campaign/case7_recheck", student, factory,
                                        ref, config, teacher, FoldEnv, arm, seed)
                                return
                            if os.getenv("HERO_PROBE_MODE") == "case7_route_diagnosis":
                                from standing_case7_recheck import diagnose_routes
                                diagnose_routes(directory.parent/"standing_campaign/case7_recheck", student, factory,
                                                ref, config, teacher, FoldEnv, arm, seed)
                                return
                            if os.getenv("HERO_PROBE_MODE") == "case7_route_candidate":
                                from standing_case7_recheck import recheck_routes
                                recheck_routes(directory.parent/"standing_campaign/case7_recheck", student, factory,
                                               ref, config, teacher, FoldEnv, arm, seed)
                                return
                            if os.getenv("HERO_PROBE_MODE") == "case7_route_bank":
                                from standing_route_bank import collect as collect_routes
                                collect_routes(directory.parent/"standing_campaign/case7_route_bank", student, factory,
                                               ref, config, teacher, FoldEnv, arm, seed)
                                return
                            if os.getenv("HERO_PROBE_MODE") == "case7_progress_trial":
                                from standing_case7_progress_trial import screen as screen_ascent
                                screen_ascent(directory.parent/"standing_campaign/case7_progress_trial", student,
                                              factory, ref, config, teacher, FoldEnv, arm)
                                return
                            if os.getenv("HERO_PROBE_MODE") == "case7_ascent_common_state":
                                from standing_case7_ascent_train import compare_from_common_state
                                compare_from_common_state(directory.parent/"standing_campaign/case7_ascent_common_state",
                                                          student,factory,ref,config,teacher,FoldEnv,arm,duplicate_lane)
                                return
                            if recovery_mode:
                                from recovery12 import experiment
                                experiment(runtime.parent,student,factory,ref,config,teacher,FoldEnv,arm)
                                return
                            if probe_feedback:
                                if os.getenv("HERO_PROBE_MODE")=="case7_feedback_confirm_1212":
                                    from feedback_confirm_1212 import check
                                else:
                                    from feedback_probe_1212 import check
                                check(directory.parent/"standing_campaign",student,factory,ref,config,teacher,FoldEnv,arm)
                                return
                            if os.getenv("HERO_PROBE_MODE") == "case7_ascent_long_review" or paired_review:
                                from review_ascent_long import review_long
                                review_long(directory.parent/"standing_campaign/case7_ascent_3h_1212",student,
                                            factory,ref,config,teacher,FoldEnv,arm,paired=paired_review,video=video_review)
                                return
                            if os.getenv("HERO_PROBE_MODE") == "case7_ascent_long_train":
                                from standing_case7_ascent_train import train as ascent_train
                                ascent_train(directory.parent/"standing_campaign/case7_ascent_3h_1212",student,factory,
                                             ref,config,teacher,FoldEnv,arm,seed,long_training=True)
                                return
                            if os.getenv("HERO_PROBE_MODE") == "case7_ascent_confirm_known":
                                from standing_case7_ascent_train import confirm_known_grid
                                confirm_known_grid(directory.parent/"standing_campaign/case7_ascent_updates_1212",
                                                   student,factory,ref,config,teacher,FoldEnv,arm,seed)
                                return
                            if os.getenv("HERO_PROBE_MODE") == "case7_ascent_confirm_seat_gate":
                                from standing_case7_ascent_train import confirm_seat_gate
                                confirm_seat_gate(directory.parent/"standing_campaign/case7_ascent_updates_1212",
                                                  student,factory,ref,config,teacher,FoldEnv,arm,seed)
                                return
                            if os.getenv("HERO_PROBE_MODE") in ("case7_ascent_train","case7_ascent_review",
                                                               "case7_ascent_updates_train","case7_ascent_updates_review"):
                                from standing_case7_ascent_train import train as ascent_train, review as ascent_review
                                mode=os.environ["HERO_PROBE_MODE"]
                                action=ascent_train if mode.endswith("_train") else ascent_review
                                budgeted="_updates_" in mode
                                folder="case7_ascent_updates_1212" if budgeted else "case7_ascent_1212"
                                action(directory.parent/"standing_campaign"/folder,student,factory,
                                       ref,config,teacher,FoldEnv,arm,seed,update_budget=5 if budgeted else None)
                                return
                            if os.getenv("HERO_PROBE_MODE")=="fold_direction_screen":
                                from standing_fold_probe import screen
                                screen(directory.parent/"standing_campaign",student,factory,ref,config,teacher,FoldEnv,arm,seed)
                                return
                            if os.getenv("HERO_PROBE_MODE")=="combined_review":
                                from standing_selection import combine_reviewed
                                combine_reviewed(directory.parent/"standing_campaign",student,factory,ref,config,
                                                 teacher,FoldEnv,arm,seed)
                                return
                            if os.getenv("HERO_PROBE_MODE") in ("selective_review","latched_review"):
                                from standing_selection import selective_review
                                selective_review(directory.parent/"standing_campaign",student,factory,ref,config,
                                                 teacher,FoldEnv,arm,seed,case=24 if os.getenv("HERO_PROBE_MODE")=="latched_review" else 7)
                                return
                            if os.getenv("HERO_PROBE_MODE") == "start_check":
                                from standing_start_check import check
                                check(directory.parent/"standing_campaign",student,factory,ref,config,teacher,FoldEnv,arm,seed)
                                return
                            if os.getenv("HERO_PROBE_MODE") == "board_routing":
                                from standing_routing import compare
                                compare(directory.parent/"standing_campaign"/"board_routing",student,factory,ref,
                                        config,teacher,FoldEnv,arm,seed)
                                return
                            if os.getenv("HERO_PROBE_MODE") == "standing_parity":
                                from standing_selection import zero_parity
                                zero_parity(directory.parent/"standing_campaign",directory,student)
                                return
                            if os.getenv("HERO_PROBE_MODE") == "third_pose_routing":
                                from standing_baseline import evaluate_parent
                                for route in (0,1):
                                    evaluate_parent(directory.parent/"standing_campaign"/f"third_pose_route_{route}",
                                                    student,factory,ref,config,teacher,FoldEnv,arm,seed,
                                                    runs=(0,),diagnostic_route=route)
                                return
                            if os.getenv("HERO_PROBE_MODE") == "standing_selection":
                                from standing_selection import experiment as select_branches
                                select_branches(directory.parent/"standing_campaign",student,factory,ref,config,
                                                teacher,FoldEnv,arm,seed)
                                return
                            if os.getenv("HERO_PROBE_MODE") in ("standing_fold_ppo","standing_balance_ppo","selective_fold_ppo","latched_balance_ppo"):
                                from standing_ppo import train
                                latched=os.getenv("HERO_PROBE_MODE")=="latched_balance_ppo"
                                balance=latched or os.getenv("HERO_PROBE_MODE")=="standing_balance_ppo"
                                selective=os.getenv("HERO_PROBE_MODE")=="selective_fold_ppo"
                                folder="selective_fold" if selective else ("balance_ppo" if balance else "fold_ppo")
                                if latched:
                                    folder="latched_balance"
                                train(directory.parent/"standing_campaign"/folder,student,frozen,factory,ref,
                                      config,teacher,FoldEnv,arm,seed,Path(os.environ["HERO_REPEATABILITY"])/
                                      "real_replay"/"matched_input_audit.json",case=24 if balance else 7,selective=selective,latched=latched)
                                return
                            if os.getenv("HERO_PROBE_MODE") == "standing_baseline":
                                from standing_baseline import evaluate_parent
                                if best["checkpoint"] != "candidate_23.pt":
                                    raise ValueError("Unexpected parent checkpoint")
                                evaluate_parent(directory.parent/"standing_campaign", student, factory, ref,
                                                config, teacher, FoldEnv, arm, seed)
                                return
                            if os.getenv("HERO_PROBE_MODE") == "video":
                                from seated_success_video import record
                                assert best["checkpoint"] == "candidate_23.pt"
                                record(Path(os.environ["HERO_REPEATABILITY"]), student, factory, ref, config,
                                       teacher, FoldEnv, arm, duplicate_lane, summarize, seed)
                                return
                            if os.getenv("HERO_PROBE_MODE") == "short":
                                from repeatability_short import run_short
                                run_short(Path(os.environ["HERO_REPEATABILITY"]),directory,student,frozen,
                                          lambda p, **kw: evaluate(factory,ref,student,p,horizon=1500,**kw))
                                return
                            if os.getenv("HERO_PROBE_MODE") == "handoff":
                                from repeatability_probe import handoff
                                handoff(Path(os.environ["HERO_REPEATABILITY"]), student, factory, ref, config,
                                        teacher, FoldEnv, arm, duplicate_lane, summarize, seed)
                                return
                            from repeatability_probe import diagnose
                            diagnose(Path(os.environ["HERO_REPEATABILITY"]), directory, student, factory, ref,
                                     config, teacher, FoldEnv, arm, duplicate_lane, summarize, seed)
                            return
                        output=directory/"confirmation"
                        output.mkdir(exist_ok=False)
                        report=dict(checkpoint=best["checkpoint"],independent=[])
                        for i in range(6):
                            report["independent"].append(evaluate(factory,ref,student,output/f"floor_{i+1}"))
                            save_json(output/"result.json",report)
                        if all(sum(r[j]["stand_ms"]>=1000 for r in report["independent"])>=4 for j in (0,1)):
                            report["development"]=evaluate(factory,ref,student,output/"development",world_seed=530001,horizon=1500)
                            save_json(output/"result.json",report)
                        return
                    observer=fit_observer(directory,args.device)
                    student.second=ObserverPolicy(parent,prefix,observer,student.second.nominal,poses,recipe,teacher)
                    student.eval()
                    evaluate_observer(student,directory,factory,ref,config,seed,teacher,FoldEnv,arm,duplicate_lane,
                                      summarize,evaluate,folder/chosen["checkpoint"])
                    return
                if args.stage == "bounded_feedback_7":
                    output = args.out/"local_feedback_7_bounded"
                    output.mkdir(exist_ok=False)
                    student.second.project_after_rebound = teacher.policy_action_projection(parent)
                    report = dict(source=str(folder/chosen["checkpoint"]),projection_start_ms=980,independent=[])
                    for i in range(3):
                        report["independent"].append(evaluate(factory,ref,student,output/f"floor_{i+1}"))
                        save_json(output/"result.json",report)
                    if all(sum(r[j]["stand_ms"]>=1000 for r in report["independent"])>=2 for j in (0,1)):
                        report["development"] = evaluate(factory,ref,student,output/"development",world_seed=530001,horizon=1500)
                        save_json(output/"result.json",report)
                    return
                run = partial(replay,factory,ref,config,parent,student,plan,demo,teacher.load_balance(args.root,plant),
                              FoldEnv,arm,duplicate_lane,summarize)
                if args.stage == "observe_state_7":
                    from whole_seated_observer import collect
                    collect(run,student,args.out/"observer_7",seed)
                    return
                bounded_path = args.out/"local_feedback_7_bounded"/"result.json"
                bounded = False
                if bounded_path.is_file():
                    trial = json.loads(bounded_path.read_text())
                    bounded = len(trial["independent"]) == 3 and rank_trial(trial) > rank_trial(chosen)
                    if bounded:
                        student.second.project_after_rebound = teacher.policy_action_projection(parent)
                query_learner(run,student,args.out,seed,summarize,folder/chosen["checkpoint"],bounded)
                return
            if args.stage in ("local_feedback", "local_feedback_refine", "local_feedback_7"):
                from whole_seated_local_feedback import experiment
                folder = root / "retain_full_suffix"
                selected = None
                while (folder / "fit.json").exists():
                    results = json.loads((folder / "fit.json").read_text())["records"]
                    for row in results:
                        if "reviews" not in row:
                            continue
                        if all(sum(r["suffix_ms"][str(c*10)] >= 1000 for r in row["reviews"]) >= 2
                               for c in cuts if c*10 >= row["boundary_ms"]):
                            selected = folder / f"suffix_{row['minute']:02d}.pt"
                    folder = folder / "earlier"
                if selected is None:
                    raise ValueError("No verified retained student")
                state = torch.load(selected, map_location=args.device, weights_only=True)
                if state["physics"] != config["physics"]:
                    raise ValueError("Incompatible local feedback baseline")
                actor.load_state_dict(state["model"])
                preserve = None
                if args.stage == "local_feedback_7":
                    directory = args.out / "local_feedback_24_refined"
                    results = json.loads((directory / "result.json").read_text())
                    confirmed = next((t for t in results["trials"] if len(t["independent"]) == 3
                                      and sum(r[0]["stand_ms"] >= 1000 for r in t["independent"]) >= 2), None)
                    if confirmed is None:
                        raise ValueError("Case 24 full seated evaluation has not passed")
                    preserve = directory / confirmed["checkpoint"], demo["history"][:,0]
                experiment(factory,ref,config,prefix,actor,args.out,seed,FoldEnv,teacher,arm,
                           duplicate_lane,summarize,evaluate,selected,refine=args.stage != "local_feedback",preserve=preserve)
                return
            if args.stage in ("suffix_fit", "suffix_advance", "suffix_diagnose", "suffix_retain", "suffix_retain_next"):
                from whole_seated_suffix import fit
                from functools import partial
                run = partial(replay, factory, ref, config, parent, actor, plan, demo,
                              teacher.load_balance(args.root, plant), FoldEnv, arm, duplicate_lane, summarize)
                if args.stage in ("suffix_retain", "suffix_retain_next"):
                    if args.stage == "suffix_retain_next":
                        root = root / "retain_full_suffix"
                        while (root / "earlier" / "fit.json").is_file():
                            root = root / "earlier"
                    result = json.loads((root / "fit.json").read_text())["records"][-1]
                    if not all(sum(row["suffix_ms"][str(c*10)] >= 1000 for row in result["reviews"]) >= 2
                               for c in cuts if c*10 >= result["boundary_ms"]):
                        raise ValueError("The current and later handoffs must pass before moving earlier")
                    state = torch.load(root / f"suffix_{result['minute']:02d}.pt", weights_only=True, map_location=args.device)
                    if state["physics"] != config["physics"]:
                        raise ValueError("Incompatible retention checkpoint")
                    actor.load_state_dict(state["model"])
                    output = root / ("retain_full_suffix" if args.stage == "suffix_retain" else "earlier")
                    output.mkdir(exist_ok=False)
                    save_json(output / "baseline.json", dict(results=result["reviews"]))
                    fit(actor, prefix, run, output, seed, summarize, config["physics"], cuts, retention_source=root)
                    return
                if args.stage != "suffix_fit":
                    while (root / "next_boundary" / "fit.json").exists():
                        root = root / "next_boundary"
                    record = json.loads((root / "fit.json").read_text())["records"][-1]
                    tests = record["reviews"]
                    minute = record["minute"]
                    state = torch.load(root / f"suffix_{minute:02d}.pt", weights_only=True, map_location=args.device)
                    actor.load_state_dict(state["model"])
                    if args.stage == "suffix_diagnose":
                        from whole_seated_suffix import diagnose
                        diagnose(actor, root, minute, seed, cuts)
                        folder = root / "clock_check"
                        observations = []
                        check_tick = record["boundary_ms"] // 10

                        class ClockProbe(FoldEnv):
                            def step(self, action, horizon):
                                tick = int(self.elapsed[2]) if hasattr(self, "elapsed") else -1
                                if not (check_tick - 5 <= tick < check_tick + 25):
                                    return super().step(action, horizon)
                                issued = action[2].detach().clone()
                                previous_target = self.inner.action[2].clone()
                                received = []
                                original = self.inner.request

                                def observe(*args):
                                    received.append(self.inner.action[2].clone())
                                    return original(*args)

                                with patch.object(self.inner, "request", observe):
                                    result = super().step(action, horizon)
                                if not received:
                                    raise RuntimeError("Motor request was not observed")
                                targets = torch.stack(received)
                                observations.append(dict(tick=tick, motor_calls=len(received),
                                    max_error=(targets-issued).abs().amax(0).tolist(),
                                    command_change=(issued-previous_target).abs().tolist()))
                                return result

                        actor.reset_episode()
                        replay(factory, ref, config, parent, actor, plan, demo, teacher.load_balance(args.root, plant),
                               ClockProbe, arm, duplicate_lane, summarize, folder, seed, 24, 26,
                               [(None, 0., 0., False)] + [("track", .35, -.16, False)]*2, check_tick+35,
                               student_windows=[(0,0),(0,0),(check_tick,check_tick+35)], paired_decisions={check_tick:[(1,2)]},
                               prefix_actor=prefix)
                        save_json(folder / "timing.json", dict(observations=observations))
                        return
                    good = [sum(r["suffix_ms"][str(c*10)] >= 1000 for r in tests) >= 2 for c in cuts]
                    if not all(ok for c, ok in zip(cuts, good) if c*10 >= record["boundary_ms"]):
                        raise ValueError("Failed boundary requires diagnosis")
                    if all(good):
                        raise ValueError("All tested handoffs passed; evaluate earlier seated transitions")
                    root = root / "next_boundary"
                    root.mkdir(exist_ok=True)
                    save_json(root / "baseline.json", dict(results=tests))
                fit(actor, prefix, run, root, seed, summarize, config["physics"], cuts)
                return
            results = []
            with torch.inference_mode():
                for repeat in range(1, 4):
                    actor.reset_episode()
                    folder = root / f"reset_{repeat}"
                    pairs = {tick: [(1, i + 2)] for i, tick in enumerate(cuts)}
                    rows = replay(factory, ref, config, parent, actor, plan, demo, teacher.load_balance(args.root, plant),
                                  FoldEnv, arm, duplicate_lane, summarize, folder, seed, 24, 26,
                                  [(None, 0., 0., False)] + [("track", .35, -.16, False)] * 6, 600,
                                  student_windows=[(0, 0)] * 2 + [(tick, 600) for tick in cuts],
                                  paired_decisions=pairs, prefix_actor=prefix)
                    suffix = {}
                    with np.load(folder / f"seed_{seed}.npz") as archive:
                        frames = archive["samples"]
                        for i, cut in enumerate(cuts):
                            trace = np.concatenate((frames[24, :26], frames[1, 26:cut], frames[i+2, cut:]))
                            trace[:cut+1, -1] = 0
                            suffix[cut*10] = summarize(trace, np.zeros((len(trace), 2)), 24)["stand_ms"]
                    results.append(dict(teacher=rows[1], suffix_ms=suffix))
                    save_json(root / "baseline.json", dict(results=results))
                    print(repeat, suffix, flush=True)
            return
        if args.stage == "dagger_observer":
            from whole_seated_dagger import ObservedRise, review_observer

            report = json.loads((args.out / "dagger_fit.json").read_text())
            if report["phase"] != "finished":
                raise ValueError("Finish the independent student rollouts before reviewing the observer")
            observer = ObservedRise(Student()).to(args.device).eval()
            results = []
            for record in report["records"]:
                name = record["checkpoint"]
                learned = torch.load(args.out / f"{name}.pt", weights_only=True, map_location=args.device)
                if learned["physics"] != config["physics"]:
                    raise ValueError("The observer checkpoint uses different physics")
                observer.load_state_dict(learned["model"])
                rows = [review_observer(observer, args.out / name / f"reset_{repeat}", seed, cases)
                        for repeat in range(1, 4)]
                results.append(dict(checkpoint=name, reviews=rows))
            save_json(args.out / "dagger_observer.json", dict(units=["weight", "weight", "mm", "m/s", "rad", "rad/s"],
                                                             results=results))
            return
        if args.stage == "dagger_fit":
            from whole_seated_dagger import ObservedRise, train as train_dagger, training_records

            folder = args.out / "early_recovery" / "dagger"
            collection = json.loads((folder / "collection.json").read_text())
            if collection["phase"] != "finished":
                raise ValueError("Finish the matched correction collection first")
            bank = training_records(teacher_out, demo, audit["teacher"][demo_index - 1], folder, collection, seed, cases)
            torch.manual_seed(421803)
            learned = ObservedRise(Student()).to(args.device)
            initial = torch.load(args.out / "recurrent_05.pt", weights_only=True, map_location=args.device)
            if initial["physics"] != config["physics"]:
                raise ValueError("The initializing policy uses different physics")
            missing, unexpected = learned.load_state_dict(initial["model"], strict=False)
            if set(missing) != {"physical_head.weight", "physical_head.bias", "physical_feedback.weight"} or unexpected:
                raise ValueError("Only the new observation and feedback weights may be missing")
            save_json(args.out / "dagger_data.json", dict(complete=len(bank[0]),
                      corrections={k: len(v) for k, v in bank[1].items()}, failed_observations={k: len(v) for k, v in bank[2].items()}))

            def review(actor, folder, *, development=False):
                return evaluate(factory, ref, actor, folder, world_seed=530001, horizon=1500) if development else evaluate(factory, ref, actor, folder)

            train_dagger(learned, bank, args.out, review, config["physics"])
            return
        if args.stage == "recurrent_fit":
            from whole_seated_recurrent import RecurrentRise, rollout_examples, train_checkpoints

            folder = args.out / "early_recovery"
            verified = json.loads((folder / "impact_validation.json").read_text())
            if verified["phase"] != "finished" or {row["case"] for row in verified["results"] if row["status"] == "passed"} != set(cases):
                raise ValueError("Recurrent imitation requires the two independently verified correction sources")
            torch.manual_seed(421701)
            learned = RecurrentRise(Student()).to(args.device)
            with torch.inference_mode():
                sample = demo["history"][:, :5].to(args.device)
                assert sample.shape == (2, 5, 160)
                logits = parent.actor(sample[:, 0])[0]
                predicted = learned.actor(sample[:, 0])[0]
                torch.testing.assert_close(logits, predicted, rtol=0., atol=0.)
                learned.reset_episode()

            def review(actor, folder, *, development=False):
                if development:
                    return evaluate(factory, ref, actor, folder, world_seed=530001, horizon=1500)
                return evaluate(factory, ref, actor, folder)

            full, corrected = rollout_examples(demo, audit["teacher"][demo_index - 1], verified, folder, cases)
            train_checkpoints(learned, full, corrected, args.out, review, save_json, config["physics"])
            return
        if args.stage in ("student_windows", "dagger_collect"):
            from whole_seated_impact import isolate_student
            from whole_seated_dagger import collect as collect_dagger

            report = json.loads((args.out / "early_fit.json").read_text())
            if report["phase"] != "finished":
                raise ValueError("Finish the student short replay before the window diagnosis")
            def rank(record):
                rows = [row for repeat in record["reviews"] for row in repeat]
                return sum(row["stand_ms"] >= 1000 for row in rows), sum(row["controlled_high_ms"] for row in rows), sum(row["peak_mm"] for row in rows)

            winner = max(report["records"], key=rank)
            learned, source = Student().eval(), Student().eval()
            for actor, name in ((learned, winner["checkpoint"] + ".pt"), (source, "minute_10.pt")):
                checkpoint = torch.load(args.out / name, weights_only=True, map_location=args.device)
                actor.load_state_dict(checkpoint["model"])
            print(f"{args.stage} for {winner['checkpoint']}", flush=True)
            diagnostic = isolate_student if args.stage == "student_windows" else collect_dagger
            diagnostic(factory, ref, config, parent, learned, source, plan, demo, teacher.load_balance(args.root, plant),
                       FoldEnv, arm, duplicate_lane, summarize, args.out / "early_recovery")
            return
        if args.stage in ("early", "early_settle", "early_adaptive", "early_validate", "adaptive_validate",
                          "recontact_search", "recontact_verify", "early_brake", "brake_validate", "impact_screen",
                          "impact_validate"):
            from functools import partial
            from whole_seated_early_recovery import screen, search_recontact, settle_screen, validate, verify_recontact
            from whole_seated_impact import experiment as impact_experiment

            learned = Student().eval()
            saved = torch.load(args.out / "minute_10.pt", weights_only=True, map_location=args.device)
            if saved["physics"] != config["physics"]:
                raise ValueError("The student checkpoint uses different physics")
            learned.load_state_dict(saved["model"])
            experiment = dict(early=screen, early_settle=settle_screen, early_validate=validate,
                              early_adaptive=partial(settle_screen, adaptive=True),
                              adaptive_validate=partial(validate, alternative="adaptive"),
                              recontact_search=search_recontact, recontact_verify=verify_recontact,
                              early_brake=partial(settle_screen, before_unload=True),
                              brake_validate=partial(validate, alternative="before_unload"), impact_screen=impact_experiment,
                              impact_validate=partial(impact_experiment, validate=True))[args.stage]
            experiment(factory, ref, config, parent, learned, plan, demo, teacher.load_balance(args.root, plant),
                       FoldEnv, arm, duplicate_lane, summarize, args.out / "early_recovery")
            return
        if args.stage == "tape":
            reviews = []
            tape = demo["actions"].to(args.device)
            for repeat in range(1, args.repeats + 1):
                directory = args.out / f"exact_tape_{repeat}"
                review = evaluate(factory, ref, parent, directory, horizon=tape.shape[1], tape=tape)
                records = torch.load(directory / "commands.pt", weights_only=True)
                n = records["actions"].shape[1]
                torch.testing.assert_close(records["actions"], demo["actions"][:, :n], atol=0., rtol=0.)
                reviews.append(review)
                save_json(args.out / "tape.json", dict(reviews=reviews, bit_exact_commands=True))
                print("exact recorded commands", repeat, review, flush=True)
            return
        privileged = args.stage == "diagnose"
        data = batches(demo, audit["teacher"][demo_index - 1], privileged)
        if args.stage == "fit":
            parent_out = args.out / "parent_1"
            parent_frames = torch.load(parent_out / "commands.pt", weights_only=True)
            save_json(args.out / "parent_divergences.json", first_divergence(demo, parent_frames, teacher_out, parent_out))
        torch.manual_seed(515103)
        student = Student(privileged)
        student.eval()
        with torch.no_grad():
            sample = data[0][0][:8]
            physical = data[0][2][:8] if privileged else None
            torch.testing.assert_close(student.actor(sample, physical)[0], parent.actor(sample)[0], atol=0, rtol=0)
        optimizer = torch.optim.AdamW((p for p in student.parameters() if p.requires_grad), lr=1e-4, weight_decay=0.)
        seconds, updates, records = 0., 0, []
        corrections = []
        targets = (120, 300, 600)
        if args.stage == "early_fit":
            folder = args.out / "early_recovery"
            source = next(path for path in (folder / "impact_validation.json", folder / "before_unload_validation.json", folder / "adaptive_validation.json",
                                            folder / "validation.json") if path.exists())
            report = json.loads(source.read_text())
            if report["phase"] != "finished" or {r["case"] for r in report["results"] if r["status"] == "passed"} != set(cases):
                raise ValueError("Both seated cases require repeatably verified correction labels")
            checkpoint = torch.load(args.out / "minute_10.pt", map_location=args.device, weights_only=True)
            student.load_state_dict(checkpoint["model"])
            optimizer = torch.optim.AdamW(student.parameters(), lr=3e-5, weight_decay=0.)
            provenance = []
            for case_result in report["results"]:
                accepted = next(item for item in case_result["attempts"] if item["passed"])
                rows = []
                for trial in accepted["repeats"]:
                    expert = trial["expert"]
                    if expert["stand_ms"] < 1000 or expert["stand_ms"] <= trial["baseline"]["stand_ms"]:
                        continue
                    steps = torch.load(folder / trial["path"] / "corrections.pt", weights_only=True)
                    stop = (expert["stand_start_ms"] + 1000) // 10 - steps["sample_tick"]
                    alive = steps["live"][1, :stop]
                    rows.append(tuple(steps[key][1, :stop][alive].to(args.device) for key in ("history", "actions")))
                    provenance.append(dict(case=case_result["case"], path=trial["path"], frames=int(alive.sum())))
                corrections.append(tuple(torch.cat(columns) for columns in zip(*rows, strict=True)))
            save_json(args.out / "early_fit_data.json", dict(source="minute_10.pt", corrections=provenance))
            targets = (120, 300)
        if args.stage == "correct":
            before = json.loads((args.out / "fit.json").read_text())
            if before["phase"] != "finished" or any(row["passed"] for row in before["records"]):
                raise ValueError("Correction is only for a completed imitation run that did not pass")
            def rank(record):
                scores = [row["stand_ms"] for run in record["reviews"] for row in run]
                high = sum(row["controlled_high_ms"] for run in record["reviews"] for row in run)
                peak = sum(row["peak_mm"] for run in record["reviews"] for row in run)
                return sum(ms >= 1000 for ms in scores), sum(scores), high, peak

            best = max(before["records"], key=rank)
            checkpoint = torch.load(args.out / f"{best['checkpoint']}.pt", map_location=args.device, weights_only=True)
            student.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            student_out = args.out / best["checkpoint"] / "repeat_1"
            trial = torch.load(student_out / "commands.pt", weights_only=True)
            divergences = first_divergence(demo, trial, teacher_out, student_out)
            attempts = []
            poses = teacher.load_balance(args.root, plant)
            project = teacher.policy_action_projection(parent)
            recorded_prefix = demo["actions"][:, :70].to(args.device).clamp(-.9999999, .9999999).atanh()

            class PrefixStudent:
                def __init__(self, switch_tick):
                    self.switch_tick = switch_tick

                def actor(self, history):
                    early = (history[:, -1] * 3000. < self.switch_tick * 10. - .5)[:, None]
                    a, velocity = student.actor(history)
                    nominal = parent.actor(history)[0]
                    if "teacher_prefix" in audit:
                        elapsed = (history[list(cases), -1] * 300).round().long()
                        scheduled = recorded_prefix[torch.arange(2, device=elapsed.device), elapsed.clamp_max(69)]
                        nominal[list(cases)] = torch.where((elapsed < 70)[:, None], scheduled, nominal[list(cases)])
                    return torch.where(early, a, nominal), velocity

            for lane, case in enumerate(cases):
                found = [ms for ms in divergences[lane]["first_ms"].values() if ms is not None]
                first = min(found, default=800)
                begin = max(5, (first - 100) // 10)
                plan_lane = plan["cases"].index(case)
                for switch in sorted({begin, max(5, begin - 10), max(5, begin - 20), 5}, reverse=True):
                    fork = max(70, switch)
                    skip = fork - 70
                    actions = plan["actions"][[plan_lane, plan_lane], skip:]
                    recipes = plan["feedback_recipe"][[plan_lane, plan_lane], skip:]
                    out = args.out / f"correction_case_{case}_tick_{switch}"
                    comparison = case + 1

                    class PairedFold(RecordingFold):
                        copied = False

                        def step(self, action, horizon):
                            if self.recording and not self.copied and len(self.frames) == switch:
                                duplicate_lane(self, self.ids[case:case + 1], self.ids[comparison:comparison + 1])
                                self.copied = True
                            if self.copied:
                                state = self.history[comparison:comparison + 1].flatten(1)
                                action[comparison:comparison + 1] = student.actor(state)[0].tanh()
                            return super().step(action, horizon)

                    with patch.multiple(teacher, FoldEnv=PairedFold, SupportTrace=RecordingTrace):
                        teacher.replay(factory, ref, config, PrefixStudent(switch), seed, [case, comparison], actions,
                                       fork, ticks, out, recipe=recipes, poses=poses, stand_early=True,
                                       capture_ready=True, project_action=project)
                    outcome = inspect(out)[lane]
                    with np.load(out / f"seed_{seed}.npz") as trace:
                        samples = trace["samples"][comparison, switch + 1:]
                        incumbent = summarize(samples, np.zeros((len(samples), 2)), case)
                    improved = (outcome["stand_ms"], outcome["controlled_high_ms"]) > (
                        incumbent["stand_ms"], incumbent["controlled_high_ms"])
                    attempts.append(dict(case=case, switch_ms=switch * 10, improved=improved,
                                         outcome=outcome, matched_student=incumbent))
                    save_json(args.out / "correction_audit.json", dict(divergences=divergences, attempts=attempts))
                    print("correction branch", attempts[-1], flush=True)
                    if improved:
                        branch = torch.load(out / "commands.pt", weights_only=True)
                        valid = branch["live"][lane].clone()
                        valid[:switch] = False
                        if outcome["stand_start_ms"] is not None:
                            valid[(outcome["stand_start_ms"] + 500) // 10:] = False
                        corrections.append(tuple(branch[key][lane, valid].to(args.device)
                                                 for key in ("history", "actions")))
                        break
            if not corrections:
                save_json(args.out / "correction.json", dict(phase="no_useful_labels", records=[]))
                return
            targets = (300,)
        log_name = dict(fit="fit.json", correct="correction.json", diagnose="diagnosis.json",
                        early_fit="early_fit.json")[args.stage]
        for target in targets:
            started = time.monotonic()
            while seconds + time.monotonic() - started < target:
                x, y, sensor = [], [], []
                for obs, action, *physical in data:
                    take = torch.randint(len(obs), (48,), device=obs.device)
                    x.append(obs[take])
                    y.append(action[take])
                    if privileged:
                        sensor.append(physical[0][take])
                for obs, action in corrections:
                    take = torch.randint(len(obs), (384 // len(corrections),), device=obs.device)
                    x.append(obs[take])
                    y.append(action[take])
                error = student.actor(torch.cat(x), torch.cat(sensor) if privileged else None)[0].tanh() - torch.cat(y)
                loss = error.square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.)
                optimizer.step()
                updates += 1
                if updates % 100 == 0 and args.device == "cuda":
                    torch.cuda.synchronize()
            if args.device == "cuda":
                torch.cuda.synchronize()
            seconds += time.monotonic() - started
            prefix = dict(fit="minute", correct="corrected", diagnose="diagnostic", early_fit="early_fit")[args.stage]
            name = f"{prefix}_{target // 60:02d}"
            save_model(args.out / f"{name}.pt", student, optimizer, updates, seconds)
            record = dict(checkpoint=name, updates=updates, net_seconds=seconds, mse=float(loss.detach()), reviews=[])
            records.append(record)
            save_json(args.out / log_name, dict(records=records, phase="evaluating"))
            for repeat in range(1, 4):
                result = evaluate(factory, ref, student, args.out / name / f"repeat_{repeat}", privileged=privileged)
                record["reviews"].append(result)
                save_json(args.out / log_name, dict(records=records, phase="evaluating"))
                print(name, repeat, result, flush=True)
            record["passed"] = passed(record["reviews"])
            student_out = args.out / name / "repeat_1"
            record["divergences"] = first_divergence(demo, torch.load(student_out / "commands.pt", weights_only=True),
                                                     teacher_out, student_out)
            if record["passed"] and not privileged:
                review = evaluate(factory, ref, student, args.out / name / "development", world_seed=530001,
                                  horizon=1500)
                record["development"] = review
            save_json(args.out / log_name, dict(records=records, phase="training"))
        save_json(args.out / log_name, dict(records=records, phase="finished"))


if __name__ == "__main__":
    main(arguments())
