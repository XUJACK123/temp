"""Compare feedback teachers on the same early states reached by the student."""

from itertools import product
import json

import numpy as np
import torch

import search_hero_supported_transition as teacher
from train_pure_rl import save_json


def candidate_settings():
    yield (None, 0., 0., False)
    yield ("closed", 0., 0., False)
    for continuation, leg_gain, wheel_gain, recapture in product(
        ("closed", "track"), (.35, .75, 1.25), (0., -.16, .16), (False, True)
    ):
        if continuation == "track" and leg_gain == .35 and wheel_gain == 0.:
            continue
        yield (continuation, leg_gain, wheel_gain, recapture)


def track(action, reference_frame, actual_frame, scale, leg_gain, wheel_gain):
    leg_error = reference_frame[9:13] - actual_frame[:, 9:13]
    hip = leg_error[:, (0, 2)]
    leg_error[:, (0, 2)] = torch.atan2(hip.sin(), hip.cos())
    velocity_error = (reference_frame[13:19] - actual_frame[:, 13:19]) * 20.
    output = action.expand(len(actual_frame), -1).clone()
    legs = (0, 1, 3, 4)
    correction = leg_gain[:, None] * (leg_error + .045 * velocity_error[:, legs]) / scale[..., legs]
    output[:, legs] += correction.clamp(-.45, .45)
    pitch_rate_error = (reference_frame[1] - actual_frame[:, 1]) * 4.
    pitch_error = reference_frame[3] - actual_frame[:, 3]
    wheel = wheel_gain * (pitch_rate_error + 3. * pitch_error)
    output[:, (2, 5)] += wheel[:, None].clamp(-.36, .36)
    return output.clamp(-1., 1.)


@torch.inference_mode()
def replay(factory, ref, config, parent, student, plan, demo, poses, env_class, arm, duplicate_lane,
           summarize, out, seed, case, switch, settings, horizon, *, snapshot_ticks=(), impact=None, align_tick=None,
           student_windows=None, prefix_actor=None, paired_decisions=None, action_pulses=None,
           record_estimator_targets=False):
    torch.manual_seed(seed)
    worlds = max(36, len(settings))
    env = env_class(factory, worlds, seed, ref)
    try:
        teacher.configure(env, config)
        arm(env, seed)
        trace = teacher.SupportTrace(out)
        # The trace includes lanes before branching. Branch scoring starts at the shared state.
        trace.begin(env)
        targets = env.ids[:len(settings)]
        original_lane = env.ids[case:case + 1]
        project = teacher.policy_action_projection(parent)
        teacher_lane = plan["cases"].index(case)
        demo_lane = (24, 7).index(case)
        tape = demo["actions"][demo_lane].to(env.device)
        board = demo["history"][demo_lane, :, -32:].to(env.device)
        recipes = plan["feedback_recipe"][teacher_lane].to(env.device)
        rule_start = plan["fork"]
        is_teacher = env.ids < len(settings)
        is_teacher[0] = False
        track_after = torch.zeros(worlds, dtype=torch.bool, device=env.device)
        track_after[targets] = env.e.tensor([entry[0] == "track" for entry in settings]).bool()
        can_recatch = torch.zeros_like(track_after)
        can_recatch[targets] = env.e.tensor([entry[3] for entry in settings]).bool()
        leg_gain = env.e.tensor([entry[1] for entry in settings] + [0.] * (worlds - len(settings)))
        wheel_gain = env.e.tensor([entry[2] for entry in settings] + [0.] * (worlds - len(settings)))
        settle = [entry[4:7] or (1., 1., 0.) for entry in settings]
        settle += [(1., 1., 0.)] * (worlds - len(settle))
        settle_wheel, settle_rate, reanchor = env.e.tensor(settle).T
        quiet_ticks = env.e.tensor([entry[7] if len(entry) > 7 else 0 for entry in settings]
                                   + [0] * (worlds - len(settings))).long()
        brake, brake_start = env.e.tensor([entry[8:] or (0., 0.) for entry in settings]
                                         + [(0., 0.)] * (worlds - len(settings))).T
        quiet_elapsed = torch.zeros_like(env.elapsed)
        settled = quiet_ticks == 0
        quiet_start = torch.full_like(env.elapsed, -1)
        active_capture = torch.zeros_like(env.done)
        reanchored = torch.zeros_like(env.done)
        capture_tick = torch.full_like(env.elapsed, -1)
        age_start = torch.zeros_like(env.elapsed)
        off = torch.zeros_like(env.done)
        histories, commands, valid, snapshots = [], [], [], []
        prefix_history, prefix_actions, decisions = [], [], []
        estimator_targets = []
        impact_gain = None if impact is None else env.e.tensor(impact + [(0., 0., 0.)] * (worlds - len(impact)))
        windows = None if student_windows is None else env.ids.new_tensor(student_windows + [(0, 0)] * (worlds - len(settings)))
        pulses = {} if action_pulses is None else {t:env.e.tensor(v) for t,v in action_pulses.items()}
        for tick in range(horizon):
            if tick == switch:
                duplicate_lane(env, original_lane, targets)
                if hasattr(student, "copy_episode_lanes"):
                    student.copy_episode_lanes(original_lane, targets)
                elif getattr(student, "hidden", None) is not None:
                    student.hidden[:, targets] = student.hidden[:, original_lane].clone()
                off[targets] = off[original_lane].clone()
                shared = env.history[targets].flatten(1)
                if not torch.equal(shared, shared[:1].expand_as(shared)):
                    raise RuntimeError("The interventions did not begin on an identical board history")
                capture = teacher.CaptureBalance(env, *poses, [(1.20, 11., 65., -12.)] * worlds, active_capture)
            def match_state(source, affected):
                duplicate_lane(env, source, affected)
                state = (off, previous, active_capture, reanchored, age_start, capture_tick, quiet_elapsed,
                         quiet_start, settled, capture.origin, capture.origin_xy, capture.stage, capture.previous_goal)
                if tick > rule_start:
                    state += (feedback.origin,)
                for value in state:
                    value[affected] = value[source].clone()
                if hasattr(student, "copy_episode_lanes"):
                    student.copy_episode_lanes(source, affected)
                elif getattr(student, "hidden", None) is not None:
                    student.hidden[:, affected] = student.hidden[:, source].clone()
                return torch.equal(env.history[affected], env.history[source].expand_as(env.history[affected]))

            if tick == align_tick:
                if not match_state(env.ids[1:2], targets[1:]):
                    raise RuntimeError("The initial matched histories differ")
            queried = [] if paired_decisions is None else paired_decisions.get(tick, ())
            for expert_lane, control_lane in queried:
                same = match_state(env.ids[expert_lane:expert_lane + 1], env.ids[control_lane:control_lane + 1])
                if not same:
                    raise RuntimeError("Paired intervention histories differ at the queried tick")
            live = (env.e.phase > 0) & ~env.done
            trace.sample(env, live)
            history = env.history.flatten(1)
            acting = prefix_actor if tick < switch and prefix_actor is not None else student
            if acting is not student and hasattr(student, "reset_episode"):
                student.actor(history)
            action = acting.actor(history)[0].tanh()
            if tick >= switch:
                if record_estimator_targets:
                    height_y,loads_y,gap_y,_,_,_,_,_,off_y,carrying_y = teacher.frame_metrics(env)
                    estimator_targets.append(torch.cat((teacher.balance_state(env),height_y[:,None],loads_y,gap_y,
                                                        off_y[:,None],carrying_y[:,None]),1)[targets].clone())
                reference_tick = min(tick, len(tape) - 1)
                tracked = track(tape[reference_tick], board[reference_tick], history[:, -32:],
                                env.inner.scale, leg_gain, wheel_gain)
                if tick < rule_start:
                    requested = tracked
                else:
                    if tick == rule_start:
                        origin = teacher.balance_state(env)[:, (0, 1, 7)].clone()
                        feedback = teacher.AscentFeedback(env, *poses, origin)
                    nominal = parent.actor(history)[0].tanh()
                    if tick - rule_start < len(recipes):
                        closed = teacher.apply_recipe(env, feedback, nominal, previous,
                                                      recipes[tick - rule_start].expand(worlds, -1))
                    else:
                        closed = nominal
                    requested = torch.where(track_after[:, None], tracked, closed)
                    height, loads, _, _, tilt, rate, vz, _, _, carrying = teacher.frame_metrics(env)
                    enter = teacher.ready_for_ascent(carrying, height, tilt, rate, vz)
                    enter &= is_teacher & live & ~active_capture & (~off | can_recatch)
                    capture.arm_lanes(enter, teacher.balance_state(env), height)
                    age_start = torch.where(enter, env.elapsed, age_start)
                    capture_tick = torch.where(enter, env.elapsed, capture_tick)
                    reentry = active_capture & live & ~reanchored & (reanchor > 0) & (env.elapsed >= reanchor)
                    reentry &= carrying & (height >= .040) & (tilt.abs().amax(1) < .24) & (rate.abs().amax(1) < 2.2)
                    capture.arm_lanes(reentry, teacher.balance_state(env), height)
                    reanchored |= reentry
                    quiet = (active_capture & carrying & (loads.amin(1) >= .16) & (loads.sum(1) >= .66)
                             & (tilt.abs().amax(1) <= .14) & (rate.abs().amax(1) <= .60) & (vz.abs() <= .18))
                    quiet_elapsed = torch.where(quiet, quiet_elapsed + 1, 0)
                    quiet_start = torch.where(~settled & (quiet_elapsed >= quiet_ticks), env.elapsed, quiet_start)
                    settled |= quiet_elapsed >= quiet_ticks
                    requested = capture.step(requested, torch.where(active_capture, env.elapsed - age_start, 0),
                                             wheel_feedback_scale=settle_wheel, progress_scale=settle_rate * settled)
                    clipped = project(history, requested, live, tick)
                    requested = torch.where(track_after[:, None] & ~active_capture[:, None], requested, clipped)
                    # Brake during the first rapid pitch change, before the rebound unloads both wheels.
                    slope = ((-rate[:, 1] - 1.2) / 2.5).clamp(0., 1.)
                    rising = ((vz + .02) / .32).clamp(0., 1.)
                    window = (env.elapsed >= brake_start) & (env.elapsed <= 96) & (height >= .035) & (height <= .105)
                    requested[:, (2, 5)] += (brake * slope * rising * window)[:, None]
                    if impact_gain is not None and 85 <= tick <= 97:
                        risk = torch.maximum(((-rate[:, 1] - 1.) / 3.).clamp(0., 1.),
                                             ((vz - .08) / .45).clamp(0., 1.))
                        fade = min(1., (98. - tick) / 4.)
                        pitch, extension, wheel_bias = (impact_gain * (risk * fade)[:, None]).unbind(1)
                        requested += torch.stack((pitch, extension, wheel_bias,
                                                  -pitch, -extension, wheel_bias), dim=1)
                    requested.clamp_(-1., 1.)
                takeover = is_teacher
                if windows is not None:
                    takeover = is_teacher & ~((tick >= windows[:, 0]) & (tick < windows[:, 1]))
                action = torch.where(takeover[:, None], requested, action)
                if tick in pulses:
                    action = (action + pulses[tick]*live[:,None]).clamp(-1.,1.)
                for expert_lane, control_lane in queried:
                    decisions.append(dict(tick=tick, expert=expert_lane, control=control_lane,
                                          live=bool(live[expert_lane]), matched=True,
                                          action_delta=float((action[expert_lane] - action[control_lane]).abs().amax())))
                if tick in snapshot_ticks:
                    picked = (is_teacher & live & ~off & (height >= .035) & (height <= .105)).nonzero().flatten()
                    if len(picked):
                        snapshots.append(dict(tick=tick, lanes=picked.cpu(), height=height[picked].cpu(),
                                              load=loads[picked].cpu(), rate=rate[picked].cpu(),
                                              anchor=teacher.balance_state(env)[picked][:, (0, 1, 7)].cpu(),
                                              previous=previous[picked].cpu(),
                                              physical={k: v.cpu() for k, v in env.capture(picked).items()}))
                histories.append(history[targets].clone())
                commands.append(action[targets].clone())
                valid.append(live[targets].clone())
            elif paired_decisions is not None:
                prefix_history.append(history[original_lane[0]].clone())
                prefix_actions.append(action[original_lane[0]].clone())
            previous = action
            env.step(action, horizon + 1)
            off |= teacher.frame_metrics(env)[-2] & live
            if tick > switch and bool(env.done[targets].all()):
                break
        trace.sample(env, (env.e.phase > 0) & ~env.done)
        trace.finish(seed)
        with np.load(out / f"seed_{seed}.npz") as data:
            samples = data["samples"]
            rows = []
            matched_prefix = {d["control"]: (d["expert"], d["tick"]) for d in decisions}
            for lane, candidate in enumerate(settings):
                # Include the real student history before branching when applying the strict no-flight criterion.
                if lane in matched_prefix:
                    expert, cut = matched_prefix[lane]
                    matched = np.concatenate((samples[case, :switch], samples[expert, switch:cut], samples[lane, cut:]), axis=0)
                elif align_tick is not None and lane:
                    matched = np.concatenate((samples[case, :switch], samples[1, switch:align_tick],
                                              samples[lane, align_tick:]), axis=0)
                else:
                    matched = np.concatenate((samples[case, :switch], samples[lane, switch:]), axis=0)
                row = summarize(matched, np.zeros((len(matched), 2)), case)
                latched = int(capture_tick[lane])
                quiet_at = int(quiet_start[lane])
                rows.append(dict(lane=lane, settings=candidate, capture_ms=latched * 10 if latched >= 0 else None,
                                 settled_ms=quiet_at * 10 if quiet_at >= 0 else None,
                                 reanchored=bool(reanchored[lane]), **row))
        recording = dict(history=torch.stack(histories, dim=1).cpu(), actions=torch.stack(commands, dim=1).cpu(),
                         live=torch.stack(valid, dim=1).cpu(), sample_tick=switch, decisions=decisions)
        if estimator_targets:
            recording["estimator_targets"] = torch.stack(estimator_targets,dim=1).cpu()
        if prefix_history:
            recording.update(prefix_history=torch.stack(prefix_history).cpu(), prefix_actions=torch.stack(prefix_actions).cpu())
        torch.save(recording, out / "corrections.pt")
        if snapshot_ticks:
            torch.save(snapshots, out / "snapshots.pt")
        return rows
    finally:
        env.e.close()


def screen(factory, ref, config, parent, student, plan, demo, poses, env_class, arm, duplicate_lane, summarize, out):
    out.mkdir()
    settings = list(candidate_settings())
    results = []
    for case, switches in ((7, (7, 17, 26)), (24, (26,))):
        for switch in switches:
            folder = out / f"case_{case}_tick_{switch}"
            rows = replay(factory, ref, config, parent, student, plan, demo, poses, env_class, arm, duplicate_lane,
                          summarize, folder, plan["seed"], case, switch, settings, 650)
            baseline, *teachers = rows
            top = sorted(teachers, key=lambda x: (x["stand_ms"], x["controlled_high_ms"]), reverse=True)
            print(f"case {case}, switch {switch * 10} ms, baseline {baseline['stand_ms']} ms, top {top[:3]}", flush=True)
            results.append(dict(case=case, switch_ms=switch * 10, baseline=baseline, trials=teachers))
            save_json(out / "screen.json", dict(phase="screening", results=results))
    save_json(out / "screen.json", dict(phase="finished", results=results))


def settle_screen(factory, ref, config, parent, student, plan, demo, poses, env_class, arm, duplicate_lane,
                  summarize, out, *, adaptive=False, before_unload=False):
    previous = json.loads((out / "screen.json").read_text())
    if previous["phase"] != "finished":
        raise ValueError("The early feedback screen must finish first")
    groups = [r for r in previous["results"] if r["case"] == 7 and (not before_unload or r["switch_ms"] == 70)]
    results = []
    for result in groups:
        switch_ms = result["switch_ms"]
        if not (adaptive or before_unload) and any(row["stand_ms"] >= 1000 for row in result["trials"]):
            continue
        # Prefer the existing closed-loop teacher when the prefix screen produced no standing trajectory.
        base = ("closed", 0., 0., False)
        settings = [(None, 0., 0., False), base]
        if before_unload:
            label = "before_unload"
            settings.extend(base + profile + pulse for profile, pulse in product(
                ((1.20, .75, 0., 5), (1.35, 1., 98., 5)),
                tuple(product((-.48, -.28, -.14, .14, .28, .48), (80., 86.)))))
        elif adaptive:
            label = "adaptive"
            settings.extend(base + option for option in product((.85, 1.15, 1.45), (.65, 1.), (0., 98.), (5, 10)))
        else:
            label = "settle"
            settings.extend(base + option for option in product((.7, 1., 1.35, 1.7), (.65, 1.), (0., 98., 110.))
                            if option != (1., 1., 0.))
        folder = out / f"{label}_case_7_ms_{switch_ms}"
        baseline, *rows = replay(factory, ref, config, parent, student, plan, demo, poses, env_class, arm,
                                 duplicate_lane, summarize, folder, plan["seed"], 7, switch_ms // 10, settings, 650)
        top = sorted(rows, key=lambda x: (x["stand_ms"], x["controlled_high_ms"]), reverse=True)
        print(f"case 7, switch {switch_ms} ms, settling changes: {top[:3]}", flush=True)
        results.append(dict(case=7, switch_ms=switch_ms, baseline=baseline, trials=rows))
        save_json(out / f"{label}.json", dict(phase="screening", results=results))
    save_json(out / f"{label}.json", dict(phase="finished", results=results))


def validate(factory, ref, config, parent, student, plan, demo, poses, env_class, arm, duplicate_lane, summarize,
             out, *, alternative=None):
    source = f"{alternative}.json" if alternative else "screen.json"
    report = f"{alternative}_validation.json" if alternative else "validation.json"
    status = json.loads((out / source).read_text())
    if status["phase"] != "finished":
        raise ValueError("The early-state screen must finish before validation")
    if not alternative and (out / "settle.json").exists():
        settle_status = json.loads((out / "settle.json").read_text())
        if settle_status["phase"] != "finished":
            raise ValueError("The settling screen must finish before validation")
        status["results"].extend(settle_status["results"])
    results = []
    if alternative:
        previous = json.loads((out / "validation.json").read_text())
        if previous["phase"] != "finished":
            raise ValueError("The first validation must finish before adaptive validation")
        results.extend(row for row in previous["results"] if row["case"] != 7)
    for case in ((7,) if alternative else (7, 24)):
        pool = [dict(row, switch_ms=trial["switch_ms"]) for trial in status["results"] if trial["case"] == case
                for row in trial["trials"] if row["stand_ms"] >= 1000]
        if not pool:
            results.append(dict(case=case, status="no_screened_teacher"))
            continue
        scores = {}
        for candidate in pool:
            key = tuple(candidate["settings"])
            scores.setdefault(key, []).append(candidate)
        ranked = sorted(scores, key=lambda key: (len(scores[key]), max(row["stand_ms"] for row in scores[key])),
                        reverse=True)
        attempts = []
        for index, key in enumerate(ranked[:2], 1):
            candidate = max(scores[key], key=lambda row: (row["stand_ms"], row["switch_ms"]))
            switch = candidate["switch_ms"] // 10
            repeats = []
            for repeat in range(1, 4):
                label = f"validate_{alternative}" if alternative else "validate"
                folder = out / f"{label}_case_{case}_candidate_{index}_repeat_{repeat}"
                baseline, expert = replay(factory, ref, config, parent, student, plan, demo, poses, env_class, arm,
                                          duplicate_lane, summarize, folder, plan["seed"], case, switch,
                                          [(None, 0., 0., False), key], 1250)
                repeats.append(dict(baseline=baseline, expert=expert, path=folder.name))
                print(f"validation case {case}, candidate {index}, reset {repeat}: "
                      f"student {baseline['stand_ms']} ms, feedback {expert['stand_ms']} ms", flush=True)
            accepted = sum(r["expert"]["stand_ms"] >= 1000 and r["expert"]["stand_ms"] > r["baseline"]["stand_ms"]
                           for r in repeats) >= 2
            attempts.append(dict(candidate=candidate, passed=accepted, repeats=repeats))
            save_json(out / report, dict(phase="validating", results=results, current=dict(case=case, attempts=attempts)))
            if accepted:
                break
        results.append(dict(case=case, status="passed" if attempts[-1]["passed"] else "failed", attempts=attempts))
    save_json(out / report, dict(phase="finished", results=results))


def search_recontact(factory, ref, config, parent, student, plan, demo, poses, env_class, arm,
                     duplicate_lane, summarize, out):
    directory = out / "recontact_search"
    directory.mkdir()
    baseline = (None, 0., 0., False)
    anchored = ("closed", 0., 0., False, 1.35, 1., 98.)
    quiet = ("closed", 0., 0., False, 1.45, 1., 0., 5)
    snapshots = []
    for repeat in range(1, 4):
        folder = directory / f"reset_{repeat}"
        replay(factory, ref, config, parent, student, plan, demo, poses, env_class, arm, duplicate_lane,
               summarize, folder, plan["seed"], 7, 7, [baseline, anchored, quiet], 116,
               snapshot_ticks=(99, 103, 107, 111))
        snapshots.extend((repeat, row) for row in torch.load(folder / "snapshots.pt", weights_only=True))

    results = []
    for tick in (99, 103, 107, 111):
        roots = []
        for repeat, row in snapshots:
            if row["tick"] != tick:
                continue
            good = (row["load"].amin(1) >= .12) & (row["load"].sum(1) >= .55)
            for lane in good.nonzero().flatten().tolist():
                roots.append((repeat, row, lane))
        if not roots:
            continue
        device = next(parent.parameters()).device
        snapshots_batch = {name: torch.stack([row["physical"][name][lane] for _, row, lane in roots]).to(device)
                           for name in roots[0][1]["physical"]}
        anchors = torch.stack([row["anchor"][lane] for _, row, lane in roots]).to(device)
        actions = torch.stack([row["previous"][lane] for _, row, lane in roots]).to(device)
        target = directory / f"beam_tick_{tick}"
        target.mkdir()
        tape, recipes = teacher.beam(factory, ref, config, parent, plan["seed"], snapshots_batch,
                                     [7] * len(roots), anchors, actions, poses, tick, 12, 5, 4, 10,
                                     target, capture_ready=True)
        masks = json.loads((target / "beam.json").read_text())["history"][-1]
        torch.save(dict(physics=config["physics"], tick=tick, roots={k: v.cpu() for k, v in snapshots_batch.items()},
                        anchors=anchors.cpu(), previous=actions.cpu(), actions=tape, recipes=recipes), target / "plans.pt")
        results.append(dict(tick=tick, source_resets=[n for n, _, _ in roots],
                            lanes=[int(row["lanes"][i]) for _, row, i in roots], screen=masks))
        save_json(directory / "result.json", dict(phase="searching", results=results))
    save_json(directory / "result.json", dict(phase="finished", results=results))


@torch.inference_mode()
def verify_recontact(factory, ref, config, parent, student, plan, demo, poses, env_class, arm,
                     duplicate_lane, summarize, out):
    directory = out / "recontact_search"
    search = json.loads((directory / "result.json").read_text())
    if search["phase"] != "finished":
        raise ValueError("Recontact search must finish before verification")
    device = next(parent.parameters()).device
    when = directory / "verification.json"
    results = json.loads(when.read_text())["results"] if when.exists() else []
    scored = {row["tick"] for row in results}
    for item in search["results"]:
        tick = item["tick"]
        if tick in scored:
            continue
        folder = directory / f"beam_tick_{tick}"
        beam = torch.load(folder / "plans.pt", weights_only=True, map_location=device)
        viable = [alive or ready >= 60 for alive, ready in zip(item["screen"]["surviving"], item["screen"]["ready_ms"], strict=True)]
        candidates = [(i, route, quiet, wheel) for i, keep in enumerate(viable) if keep
                      for route, quiet, wheel in product((0, 1), (3, 8), (1., 1.45))]
        if not candidates:
            continue
        torch.manual_seed(plan["seed"])
        env = env_class(factory, len(candidates), plan["seed"], ref)
        try:
            teacher.configure(env, config)
            root, route, dwell = env.ids.new_tensor([r[:3] for r in candidates]).T
            wheel = env.e.tensor([r[3] for r in candidates])
            env.restore(env.ids, beam["roots"], root)
            env.seat.fill_(1)
            env.elapsed.fill_(tick)
            env.init_geometry()
            trace = teacher.SupportTrace(folder / "verify")
            trace.begin(env)
            feedback = teacher.AscentFeedback(env, *poses, beam["anchors"][root])
            previous = beam["previous"][root]
            enabled = torch.zeros_like(env.done)
            capture = teacher.CaptureBalance(env, *poses, [(1.20, 8., 55., -12.)] * env.n, enabled)
            stable = torch.zeros_like(env.elapsed)
            entered = torch.zeros_like(env.elapsed)
            off = torch.zeros_like(env.done)
            commands, boards = [], []
            for offset in range(650 - tick):
                live = (env.e.phase > 0) & ~env.done
                trace.sample(env, live)
                history = env.history.flatten(1)
                nominal = parent.actor(history)[0].tanh()
                if offset < beam["recipes"].shape[2]:
                    nominal = teacher.apply_recipe(env, feedback, nominal, previous, beam["recipes"][root, route, offset])
                h, _, _, _, tilt, rate, speed, _, _, carrying = teacher.frame_metrics(env)
                good = teacher.ready_for_ascent(carrying, h, tilt, rate, speed) & live & ~off
                stable = torch.where(good, stable + 1, 0)
                start = ~enabled & (stable >= dwell)
                capture.arm_lanes(start, teacher.balance_state(env), h)
                entered = torch.where(start, env.elapsed, entered)
                previous = capture.step(nominal, torch.where(enabled, env.elapsed - entered, 0), wheel_feedback_scale=wheel)
                boards.append(history.clone())
                commands.append(previous.clone())
                env.step(previous, 651)
                off |= teacher.frame_metrics(env)[-2] & live
                if bool(env.done.all()):
                    break
            trace.sample(env, (env.e.phase > 0) & ~env.done)
            trace.finish(plan["seed"])
            with np.load(folder / "verify" / f"seed_{plan['seed']}.npz") as stored:
                rows = [dict(candidate=settings, capture_ms=int(entered[lane]) * 10 if enabled[lane] else None,
                             **summarize(samples, np.zeros((len(samples), 2)), 7))
                        for lane, (settings, samples) in enumerate(zip(candidates, stored["samples"], strict=True))]
            torch.save(dict(history=torch.stack(boards, dim=1).cpu(), actions=torch.stack(commands, dim=1).cpu()),
                       folder / "verify" / "commands.pt")
            results.append(dict(tick=tick, candidates=rows))
            print(f"recontact {tick * 10} ms: {sum(r['stand_ms'] >= 1000 for r in rows)}/{len(rows)} stood, "
                  f"longest {max(r['stand_ms'] for r in rows)} ms", flush=True)
            save_json(directory / "verification.json", dict(phase="verifying", results=results))
        finally:
            env.e.close()
    save_json(directory / "verification.json", dict(phase="finished", results=results))
