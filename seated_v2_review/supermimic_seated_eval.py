"""Frozen paired simulation reviews and offline model-action validation."""

import torch

from supermimic_dynamics import action_of
from supermimic_seated_env import GAMMA, METRICS, REWARDS, SeatedEnv, reward_update, wheel_conditions
from train_fudan_recover import vary_seated_starts


def starts(factory, n, seed, reward_profile=None):
    env = SeatedEnv(factory, n, seed, reward_profile)
    try:
        vary_seated_starts(env, seed, None)
        env.forward()
        return env.snapshot(env.ids)
    finally:
        env.e.close()


def concatenate(rows):
    return {k: torch.cat([row[k] for row in rows]) for k in rows[0]}


@torch.no_grad()
def review(factory, actors, seeds, n, notify):
    width = n * len(seeds)
    snapshots = concatenate([starts(factory, n, seed) for seed in seeds])
    env = SeatedEnv(factory, width * len(actors), seeds[0])
    try:
        env.seed_from(snapshots, env.ids % width)
        max_active = int(env.e.pre_enable_wait.max())
        for tick in range(max_active + 1500):
            history = env.history.flatten(1)
            commands = [action_of(actor, history[j * width:(j + 1) * width]) for j, actor in enumerate(actors.values())]
            env.step(torch.cat(commands), 1500)
            if tick % 300 == 0:
                notify(tick, max_active + 1500)
            if tick % 16 == 15 and bool(env.done.all()):
                break
        batches = []
        for i, seed in enumerate(seeds):
            rows = []
            for j, name in enumerate(actors):
                block = slice(j * width + i * n, j * width + (i + 1) * n)
                ms = ((env.best_achievement[block] - 1).clamp_min(0) * 10).tolist()
                rows.append(dict(name=name, metrics={k:[s[col] for s in ms] for col, k in enumerate(METRICS)},
                                 poses=env.seat[block].tolist(), stops=env.reason[block].tolist(),
                                 first_stop_ms=env.first_stop[block].tolist(),
                                 first_transfer_ms=env.first_transfer[block].tolist(),
                                 first_loss_ms=env.first_loss[block].tolist(),
                                 first_loss_side=env.loss_side[block].tolist(),
                                 components=dict(zip(REWARDS, env.episode_rewards[block].mean(0).tolist(), strict=True))))
            batches.append(dict(seed=seed, count=n, rows=rows))
        return batches
    finally:
        env.e.close()


def summarize(batches):
    result = []
    for batch in batches:
        parent = batch["rows"][0]["metrics"]
        rows = []
        for row in batch["rows"]:
            m = row["metrics"]
            paired = list(zip(parent["transfer50"], m["transfer50"], strict=True))
            rows.append(dict(name=row["name"], share45_20=sum(t >= 20 for t in m["share45"]),
                        transfer50_50=sum(t >= 50 for t in m["transfer50"]),
                        retained50=sum(a >= 50 and b >= 50 for a,b in paired),
                        parent50=sum(a >= 50 for a,b in paired),
                        loaded3_50=sum(t >= 50 for t in m["loaded3"]),
                        loaded3_100=sum(t >= 100 for t in m["loaded3"]),
                        new3_100=sum(a < 100 <= b for a,b in zip(parent["loaded3"], m["loaded3"], strict=True)),
                        loaded15_200=sum(t >= 200 for t in m["loaded15"]),
                        loaded15_poses=len({s for s,t in zip(row["poses"],m["loaded15"],strict=True) if t >= 200}),
                        loaded80_1000=sum(t >= 1000 for t in m["loaded80"]),
                        upright3=sum(t >= 3000 for t in m["upright"]), upright10=sum(t >= 10000 for t in m["upright"]),
                        hip=sum(bool(t & 1) for t in row["stops"]), tilt=sum(bool(t & 4) for t in row["stops"]),
                        stopped=sum(t != 0 for t in row["stops"])))
        result.append(dict(seed=batch["seed"], count=batch["count"], rows=rows))
    return result


@torch.no_grad()
def catch_states(factory, actor, seed, per_pose, reward_profile=None, *, capture_graph=True,
                 capture_tick=None, loaded_ticks=3):
    n = per_pose * 3
    source = SeatedEnv(factory, n, seed, reward_profile)
    if not capture_graph:
        source.e.v2_graphs = {}
    captured = []
    case_ids = []
    seen = torch.zeros_like(source.done)
    try:
        source.seed_from(starts(factory, n, seed, reward_profile), source.ids)
        for _ in range(int(source.e.pre_enable_wait.max()) + 180):
            source.step(action_of(actor, source.history.flatten(1)), 1500)
            # Retain all suitable seeds once, so each paired arm has the exact same age.
            capture = source.achieved_prefix
            if capture_tick is not None:
                capture = source.elapsed >= capture_tick
            elif reward_profile is not None and reward_profile.loaded_closing:
                capture = source.achievement[:, 2] >= loaded_ticks
            elif reward_profile is not None and reward_profile.precatch:
                w, belly, _, gap = wheel_conditions(source.final_state)
                effective = torch.minimum(w.sum(1), 1. - belly)
                early = ((source.elapsed >= 35) & (gap <= .012) & (w.amin(1) >= .06)
                         & (effective >= .26))
                capture = early | capture
            take = (capture & ~seen & ~source.done).nonzero().flatten()
            if len(take):
                captured.append(source.snapshot(take))
                case_ids.append(take)
                seen[take] = True
            if bool((seen | source.done).all()):
                break
    finally:
        source.e.close()
    if not captured:
        raise RuntimeError("No confirmed catch state for the paired action check")
    return concatenate(captured), torch.cat(case_ids)


@torch.no_grad()
def action_branches(factory, actor, seed, per_pose=12, reward_profile=None):
    start, _ = catch_states(factory, actor, seed, per_pose, reward_profile)
    width = len(start["history"])
    patterns = torch.tensor([[0.,0.,0.,0.,0.,0.], [0.,0.,0.,0.,0.,0.],
                             [0.,0.,-.16,0.,0.,-.16], [0.,0.,.16,0.,0.,.16],
                             [-.11,.09,0.,.11,-.09,0.], [.11,-.09,0.,-.11,.09,0.],
                             [-.11,.09,-.16,.11,-.09,-.16]],
                            device="cuda").repeat_interleave(width, dim=0)
    env = SeatedEnv(factory, len(patterns), seed, reward_profile)
    try:
        env.seed_from(start, env.ids % width)
        rows = []
        for _ in range(16):
            action = (action_of(actor, env.history.flatten(1)) + patterns).clamp(-1., 1.)
            rows.append(env.transition(action, 1500))
        return rows, width, env.hip_range.clone(), env.e.height
    finally:
        env.e.close()


@torch.no_grad()
def search_loaded_closing(factory, actor, seed, per_pose, profile, capture_tick=None, *, lift=False,
                          alignment_first=False, after_catch=False):
    """Compare action changes from identical Warp states around load transfer."""
    early = capture_tick is not None
    start, case_ids = catch_states(factory, actor, seed, per_pose, profile, capture_graph=False,
                                  capture_tick=capture_tick, loaded_ticks=4 if after_catch else 3)
    width = len(case_ids)
    axes = torch.eye(6, device="cuda")
    coupled = axes[0] - axes[3], axes[1] - axes[4], axes[2] + axes[5], axes[0] - axes[1] - axes[3] + axes[4]
    if lift:
        axes = torch.stack((axes[3], axes[4], axes[5], axes[0] + axes[3], axes[1] + axes[4],
                            axes[1] - axes[4], axes[2] + axes[5], axes[4] - axes[5]))
    elif early:
        axes = torch.stack((axes[0], axes[3], axes[4], axes[5], axes[4] - axes[1],
                            axes[4] - axes[5], axes[4] - axes[1] - axes[5]))
    else:
        axes = torch.cat((axes, torch.stack(coupled)))
    small, large = (.12, .26) if early or lift else (.10, .23)
    patterns = torch.cat((axes.new_zeros((2, 6)), small * axes, -small * axes, large * axes, -large * axes))
    action_ticks, follow_ticks = (12, 34) if early or lift else (8, 22)
    if alignment_first:
        patterns = torch.cat((patterns, .36 * axes, -.36 * axes))
        action_ticks = 8 if after_catch else 14
    batch_arms = 8
    env = SeatedEnv(factory, batch_arms * width, seed, profile)
    env.e.v2_graphs = {}
    try:
        gaps, supports, observations, requests, durations, rewards = [], [], [], [], [], []
        heights = []
        for offset in range(0, len(patterns), batch_arms):
            arms = torch.arange(offset, offset + batch_arms, device=env.device)
            count = min(batch_arms, len(patterns) - offset)
            increments = patterns[arms.clamp_max(len(patterns) - 1)].repeat_interleave(width, dim=0)
            env.seed_from(start, env.ids % width)
            distance, loaded, histories, actions = [], [], [], []
            highest = torch.zeros_like(env.elapsed, dtype=torch.float32)
            earned = torch.zeros_like(highest)
            for tick in range(follow_ticks):
                history = env.history.flatten(1)
                action = action_of(actor, history)
                if tick < action_ticks:
                    action = (action + increments).clamp(-1., 1.)
                    histories.append(history[:count * width].half().float())
                    actions.append(action[:count * width])
                step_reward, _, _ = env.step(action, 1500)
                earned += step_reward
                distance.append(profile.wheel_separation(env.final_state).reshape(-1, width)[:count] * 1000.)
                supported = (env.achievement[:, 2] > 0) & ~env.done
                loaded.append(supported.reshape(-1, width)[:count])
                if lift:
                    highest = torch.maximum(highest, torch.where(supported, env.final_state[:, 3] * 100., 0.))
            window = slice(0, 4 if profile.alignment_90 else 8) if after_catch else (
                slice(0, 30) if early or lift else slice(2, 18))
            gaps.append(torch.stack(distance)[window])
            supports.append(torch.stack(loaded)[window])
            observations.append(torch.stack(histories))
            requests.append(torch.stack(actions))
            durations.append(env.best_achievement[:, 2:5].reshape(-1, width, 3)[:count].clone())
            rewards.append(earned.reshape(-1, width)[:count])
            if lift:
                heights.append(highest.reshape(-1, width)[:count])
        distance, loaded = torch.cat(gaps, dim=1), torch.cat(supports, dim=1)
        shared = loaded & loaded[:, :1]
        paired_frames = shared.sum(0)
        saved_mm = torch.where(shared, distance[:, :1] - distance, 0.).sum(0) / paired_frames.clamp_min(1)
        hold, high_hold, _ = (torch.cat(durations) - 1).clamp_min(0).unbind(-1)
        eligible = ((paired_frames >= 4)
                    & (saved_mm > torch.maximum(saved_mm.new_tensor(3.), 2. * saved_mm[1].abs())))
        if alignment_first:
            # Keep an observable aligned contact window; 100 ms is a diagnostic here.
            eligible &= hold >= 4
        else:
            eligible &= (hold >= hold[:1]) & (hold >= 10)
        early_frames = loaded & (loaded.cumsum(0) <= 3)
        measured = early_frames.sum(0)
        early_mean = torch.where(early_frames, distance, 0.).sum(0) / measured.clamp_min(1)
        early_gain = early_mean[:1] - early_mean
        if early:
            eligible &= (measured >= 3) & (measured[:1] >= 3)
            eligible &= early_gain > torch.maximum(early_gain.new_tensor(2.), 2. * early_gain[1].abs())
        improvement = .55 * early_gain + .45 * saved_mm if early else saved_mm
        if profile.alignment_90:
            actual_reward = torch.cat(rewards)
            improvement = actual_reward - actual_reward[:1]
            eligible &= improvement > torch.maximum(improvement.new_tensor(.005), 2. * improvement[1].abs())
        if lift:
            peaks = torch.cat(heights)
            peak_gain = peaks - peaks[:1]
            high_gain = high_hold - high_hold[:1]
            gap_tolerance = torch.maximum(saved_mm.new_tensor(4.), 2. * saved_mm[1].abs())
            eligible = ((paired_frames >= 4) & (hold >= hold[:1] - 1) & (hold >= 10)
                        & (saved_mm >= -gap_tolerance)
                        & ((high_gain >= 1) | ((high_gain >= 0) & (peak_gain >= 4.))))
            improvement = 5. * high_gain + peak_gain.clamp(-10., 20.) + .15 * saved_mm
        eligible[:2] = False
        score = torch.where(eligible, improvement, -torch.inf)
        improvement, best = score.max(0)
        passed = torch.isfinite(improvement)
        selected_cases = passed.nonzero().flatten()
        selected_arms = best[passed]
        selected = selected_arms * width + selected_cases
        labels = dict(history=torch.cat(observations, dim=1)[:, selected].flatten(0, 1),
                      targets=torch.cat(requests, dim=1)[:, selected].flatten(0, 1))
        result = dict(seed=seed, captured=width, accepted=int(passed.sum()),
                            poses=(case_ids[passed] % 3).tolist(),
                            baseline_repeat_mm=saved_mm[1].abs().tolist(),
                            capture_tick=capture_tick, alignment_first=alignment_first, after_catch=after_catch,
                            saved_mm=saved_mm[selected_arms, selected_cases].tolist(),
                            early_saved_mm=early_gain[selected_arms, selected_cases].tolist() if early else [],
                            original_hold_ms=(10 * hold[0, passed]).tolist(),
                            selected_hold_ms=(10 * hold[selected_arms, selected_cases]).tolist(),
                            actions=patterns[best[passed]].tolist())
        if lift:
            result.update(peak_gain_mm=peak_gain[selected_arms, selected_cases].tolist(),
                          original_high_hold_ms=(10 * high_hold[0, passed]).tolist(),
                          selected_high_hold_ms=(10 * high_hold[selected_arms, selected_cases]).tolist())
        if profile.alignment_90:
            result["reward_gains"] = improvement[passed].tolist()
        return labels, result
    finally:
        env.e.close()


def score_precatch_alignment(trace, reference_ms):
    """Score the first confirmed catch using fixed, contact-relative windows."""
    time, support, distance, gap, weak_load = trace.unbind(-1)
    support = support.bool()
    hits = support.unfold(0, 4, 1).all(-1)
    first = hits.long().argmax(0)
    lanes = torch.arange(trace.shape[1], device=trace.device)
    valid = hits.any(0) & (first >= 8) & (first + 8 <= len(trace))
    shift = torch.arange(-8, 8, device=trace.device)
    ticks = (first[:, None] + shift).clamp(0, len(trace) - 1)
    sampled = trace[ticks, lanes[:, None]]
    d = sampled[..., 2]
    near = (sampled[:, :8, 3] <= 8.) & (sampled[:, :8, 4] >= .06)
    approach = (((260. - d[:, :8]) / 100.).clamp(0., 1.) * near).mean(1)
    continuous = sampled[:, 8:, 1].long().cumprod(1).bool()
    aligned = ((360. - d[:, 8:]) / 160.).clamp(0., 1.) * continuous
    contact_ms = time[first, lanes]
    timely = (1. - (contact_ms - reference_ms).clamp_min(0.) / 150.).clamp_min(0.)
    score = (.30 * approach + .40 * aligned[:, :4].mean(1)
             + .20 * aligned[:, 4:].mean(1) + .10 * timely) * valid
    return score, d[:, 8:12].mean(1), d[:, 12:].mean(1), contact_ms, valid, valid & continuous[:, -1]


@torch.no_grad()
def search_precatch_hips(factory, actor, seed, per_pose, profile, amplitude, *, shared=False,
                         right_support=False, geometry_only=False):
    """Score paired changes before contact and during load transfer in Warp."""
    start, case_ids = catch_states(factory, actor, seed, per_pose, profile,
                                  capture_graph=False, capture_tick=55)
    width = len(case_ids)
    hip = torch.eye(6, device="cuda")[[0, 3]]
    directions = torch.stack((hip[0], hip[1], hip[0] + hip[1], hip[0] - hip[1]))
    pulses = torch.cat((amplitude * directions, -amplitude * directions))
    patterns = torch.cat((pulses.new_zeros((2, 6)), pulses, pulses))
    delays = torch.tensor([0] * (2 + len(pulses)) + [8] * len(pulses), device="cuda")
    pulse_steps, rollout_steps, batch_arms = 10, 70, 8
    if right_support:
        closing = -amplitude * torch.stack((hip.sum(0), hip[1]))
        right = torch.eye(6, device="cuda")[:3] * pulses.new_tensor([.06, .08, .16])[:, None]
        options = torch.cat((pulses.new_zeros((1, 6)), right, -right))
        patterns = torch.cat((pulses.new_zeros((2, 6)), closing.repeat_interleave(2 * len(options), dim=0)))
        delays = torch.full((len(patterns),), 8, device="cuda", dtype=torch.long)
        later = torch.cat((options[:1].expand(2, -1), options.repeat(4, 1)))
        later_delays = torch.tensor([18, 18] + ([18] * len(options) + [22] * len(options)) * 2,
                                    device="cuda")
        label_steps = 28
    else:
        later = torch.zeros_like(patterns)
        later_delays = torch.zeros_like(delays)
        label_steps = pulse_steps + 8
    label_ticks = torch.arange(label_steps, device="cuda")[:, None]
    approach_active = (label_ticks >= delays) & (label_ticks < delays + pulse_steps)
    follow_active = (label_ticks >= later_delays) & (label_ticks < later_delays + 6)
    schedule = approach_active[:, :, None] * patterns + follow_active[:, :, None] * later
    env = SeatedEnv(factory, batch_arms * width, seed, profile)
    env.e.v2_graphs = {}
    try:
        traces, histories, actions = [], [], []
        for start_arm in range(0, len(patterns), batch_arms):
            arm = torch.arange(start_arm, start_arm + batch_arms, device=env.device).clamp_max(len(patterns) - 1)
            count = min(batch_arms, len(patterns) - start_arm)
            changes = schedule[:, arm].repeat_interleave(width, dim=1)
            env.seed_from(start, env.ids % width)
            trajectory, h_rows, u_rows = [], [], []
            for tick in range(rollout_steps):
                h = env.history.flatten(1)
                u = action_of(actor, h)
                if tick < label_steps:
                    u = (u + changes[tick]).clamp(-1., 1.)
                    h_rows.append(h[:count * width].half().float())
                    u_rows.append(u[:count * width])
                env.step(u, 1500)
                w, _, _, gap = wheel_conditions(env.final_state)
                trajectory.append(torch.column_stack((
                    env.elapsed * 10, (env.achievement[:, 2] > 0) & ~env.done,
                    profile.wheel_separation(env.final_state) * 1000., gap * 1000., w.amin(1), ~env.done
                ))[:count * width])
            traces.append(torch.stack(trajectory))
            histories.append(torch.stack(h_rows))
            actions.append(torch.stack(u_rows))
        trace = torch.cat(traces, dim=1)
        if geometry_only:
            age, _, separation, _, _, alive = trace.unbind(-1)
            early = (age >= 600.) & (age < 800.) & alive.bool()
            late = (age >= 800.) & (age < 1000.) & alive.bool()
            first_mean = (separation * early).sum(0) / early.sum(0).clamp_min(1)
            late_mean = (separation * late).sum(0) / late.sum(0).clamp_min(1)
            complete = (early.sum(0) == 20) & (late.sum(0) == 20)
            result = (-(first_mean + late_mean) / 200., first_mean, late_mean, age[0], complete, complete)
        else:
            _, _, _, t0, _, _ = score_precatch_alignment(trace[:, :width, :5], trace[0, :width, 0])
            result = score_precatch_alignment(trace[:, :, :5], t0.repeat(len(patterns)))
        score, first, late, ms, valid, complete = (x.reshape(-1, width) for x in result)
        gain = score - score[:1]
        early_change, late_change = first - first[:1], late - late[:1]
        early_tolerance = torch.maximum(first.new_tensor(2.), early_change[1].abs())
        accept = (complete & complete[:1] & (early_change <= early_tolerance)
                  & (late_change <= -2.) & (gain > .005))
        accept[:2] = False
        if shared:
            return dict(seed=seed, poses=case_ids % 3, actions=patterns, delays=delays, schedule=schedule,
                        later=later, later_delays=later_delays,
                        histories=torch.cat(histories, dim=1), targets=torch.cat(actions, dim=1),
                        early=early_change, late=late_change, complete=complete)
        ranked = torch.where(accept, gain, -torch.inf)
        best_gain, best_arm = ranked.max(0)
        cases = torch.isfinite(best_gain).nonzero().flatten()
        chosen = best_arm[cases]
        ticks = delays[chosen, None] + torch.arange(pulse_steps, device=env.device)
        lanes = (chosen * width + cases)[:, None]
        labels = dict(history=torch.cat(histories, dim=1)[ticks, lanes].flatten(0, 1),
                      targets=torch.cat(actions, dim=1)[ticks, lanes].flatten(0, 1))
        return labels, dict(seed=seed, captured=width, accepted=int(len(cases)),
                            poses=(case_ids[cases] % 3).tolist(), starts_bilateral=int(valid[0].sum()),
                            actions=patterns[chosen].tolist(), start_ms=(550 + delays[chosen] * 10).tolist(),
                            saved_mm=(-late_change[chosen, cases]).tolist(),
                            early_saved_mm=(-early_change[chosen, cases]).tolist(),
                            score_gain=gain[chosen, cases].tolist(),
                            catch_delay_ms=(ms[chosen, cases] - ms[0, cases]).tolist())
    finally:
        env.e.close()


def shared_approach_labels(searches):
    """Choose the same correction for a seated template in both search batches."""
    first = searches[0]
    patterns, delays = first["actions"], first["delays"]
    summaries, collected = [], []
    for pose in range(3):
        batches = []
        for search in searches:
            pose_mask = search["poses"] == pose
            complete = search["complete"][:, pose_mask]
            paired = complete & complete[:1] & complete[1:2]
            missing = (complete[:1] & ~complete).sum(1)
            early = search["early"][:, pose_mask].masked_fill(~paired, torch.nan).nanmedian(1).values
            late = search["late"][:, pose_mask].masked_fill(~paired, torch.nan).nanmedian(1).values
            batches.append(dict(seed=search["seed"], matched=paired.sum(1), missing=missing,
                                early=early, late=late))
        passes = torch.stack([(b["matched"] >= 8) & (b["missing"] <= b["missing"][1] + 1)
                              & (b["early"] <= 2.) & (b["late"] <= -2.) for b in batches]).all(0)
        passes[:2] = False
        worst_late = torch.stack([b["late"] for b in batches]).amax(0).masked_fill(~passes, torch.inf)
        chosen = int(worst_late.argmin()) if bool(passes.any()) else None
        summaries.append(dict(pose=pose, chosen=chosen, arms=[
            dict(start_ms=550 + int(delays[i]) * 10, action=patterns[i].tolist(), eligible=bool(passes[i]),
                 followup=first["later"][i].tolist(), followup_start_ms=550 + int(first["later_delays"][i]) * 10,
                 paired=[dict(seed=b["seed"], matched=int(b["matched"][i]), missing=int(b["missing"][i]),
                              early_mm=float(b["early"][i]) if b["matched"][i] else None,
                              late_mm=float(b["late"][i]) if b["matched"][i] else None) for b in batches])
            for i in range(len(patterns))]))
        if chosen is None:
            continue
        for search in searches:
            cases = ((search["poses"] == pose) & search["complete"][chosen]).nonzero().flatten()
            ticks = (first["schedule"][:, chosen].abs().amax(1) > 0.).nonzero().flatten()
            lanes = chosen * len(search["poses"]) + cases
            collected.append((search["histories"][ticks[None, :], lanes[:, None]].flatten(0, 1),
                              search["targets"][ticks[None, :], lanes[:, None]].flatten(0, 1)))
    if not collected:
        return None, summaries
    return dict(history=torch.cat([h for h, _ in collected]),
                targets=torch.cat([a for _, a in collected])), summaries


@torch.no_grad()
def handoff_review(factory, actor, parent, seeds, per_pose, notify, *, motor_offsets=False):
    zero = [0.] * 6
    variants = [("student", 0., 0, zero), ("student_repeat", 0., 0, zero)]
    if motor_offsets:
        patterns = (("hips", [.08, 0., 0., -.08, 0., 0.]),
                    ("knees", [0., -.08, 0., 0., .08, 0.]),
                    ("legs", [.08, -.08, 0., -.08, .08, 0.]),
                    ("wheels", [0., 0., .10, 0., 0., .10]))
        variants.extend((name + suffix, 0., 4, [sign * x for x in offset])
                        for name, offset in patterns for suffix, sign in (("_plus", 1.), ("_minus", -1.)))
    else:
        variants.extend((name, mix, ticks, zero) for name, mix, ticks in (
            ("half_30ms", .5, 3), ("parent_30ms", 1., 3),
            ("half_60ms", .5, 6), ("parent_60ms", 1., 6)))
    batches = []
    for seed in seeds:
        start, case_ids = catch_states(factory, actor, seed, per_pose)
        width = len(case_ids)
        env = SeatedEnv(factory, len(variants) * width, seed)
        try:
            env.seed_from(start, env.ids % width)
            mix = env.e.tensor([amount for _, amount, _, _ in variants]).repeat_interleave(width)
            ticks = env.ids.new_tensor([span for _, _, span, _ in variants]).repeat_interleave(width)
            offsets = env.e.tensor([offset for _, _, _, offset in variants]).repeat_interleave(width, dim=0)
            trajectory = []
            for tick in range(160):
                history = env.history.flatten(1)
                action = action_of(actor, history)
                if tick < 6:
                    intervene = (ticks > tick)[:, None]
                    if not motor_offsets:
                        action = torch.lerp(action, action_of(parent, history), mix[:, None] * intervene)
                    action = (action + offsets * intervene).clamp(-1., 1.)
                env.step(action, 1500)
                if tick < 16:
                    trajectory.append(env.final_state[:, :6])
                if tick % 40 == 0:
                    notify(seed, tick, 160)
                if tick % 16 == 15 and bool(env.done.all()):
                    break
            trace = torch.stack(trajectory, dim=1).tolist()
            rows = []
            for i, (name, _, _, _) in enumerate(variants):
                block = slice(i * width, (i + 1) * width)
                ms = ((env.best_achievement[block] - 1).clamp_min(0) * 10).tolist()
                rows.append(dict(name=name, poses=(case_ids % 3).tolist(), stops=env.reason[block].tolist(),
                                 metrics={k: [d[j] for d in ms] for j, k in enumerate(METRICS)},
                                 early_state=trace[block]))
            batches.append(dict(seed=seed, count=width, total_starts=per_pose * 3,
                                case_ids=case_ids.tolist(), handoff_ms=(start["counter.elapsed"] * 10).tolist(),
                                rows=rows))
        finally:
            env.e.close()
    return dict(step_ms=10, followup_ticks=160, variants=variants,
                early_state_columns=("right_load", "left_load", "belly_load",
                                     "clearance_over_0p1m", "right_gap_over_0p1m", "left_gap_over_0p1m"),
                cases=batches, summary=summarize(batches))


@torch.no_grad()
def predict_branches(model, rows, width, hip_range, height, horizon, reward_profile=None):
    state = rows[0].state
    frame = rows[0].history[:, -32:]
    context = rows[0].state_context
    memory = rows[0].memory
    survival = torch.ones_like(rows[0].reward)
    pred = torch.zeros_like(survival)
    actual = torch.zeros_like(survival)
    weak_error, height_error, leg_error = [], [], []
    for t, row in enumerate(rows[:horizon]):
        state, frame, _, failure, _ = model(state, frame, row.action, context)
        parts, memory = reward_update(state, memory, hip_range, height, reward_profile)
        survival *= 1. - failure.sigmoid()
        pred += GAMMA ** t * survival * parts.sum(1)
        actual += GAMMA ** t * row.reward
        ok = row.live & ~row.ended
        weak_error.append((state[:, :2].amin(1) - row.next_state[:, :2].amin(1)).abs()[ok])
        height_error.append((state[:, 3] - row.next_state[:, 3]).abs()[ok] * 100.)
        if reward_profile is not None and reward_profile.precatch:
            expected = reward_profile.leg_difference(state)
            actual_gap = reward_profile.leg_difference(row.next_state)
            leg_error.append((expected - actual_gap).rad2deg().abs()[ok])
    return (actual.reshape(-1, width), pred.reshape(-1, width),
            float(torch.cat(weak_error).mean()), float(torch.cat(height_error).mean()),
            float(torch.cat(leg_error).mean()) if leg_error else None)


def validate_model(model, rows, width, hip_range, height, horizon, reward_profile=None):
    a, p, weak, clearance, leg = predict_branches(model, rows, width, hip_range, height, horizon, reward_profile)
    x, y = torch.triu_indices(len(a), len(a), 1, device=a.device)
    reference_variation = (a[0] - a[1]).abs()
    diff = a[x] - a[y]
    enough = (diff.abs() > (.015 + reference_variation)[None]) & ~((x == 0) & (y == 1))[:, None]
    agrees = enough & ((p[x] - p[y]) * diff > 0)
    pairs = int(enough.sum())
    rank = int(agrees.sum()) / max(1, pairs)
    return dict(horizon=horizon, paired_states=width, weak_load_mae=weak, clearance_mae_mm=clearance, leg_gap_mae_deg=leg,
                pairs=pairs, rank_agreement=rank, baseline_variation=float(reference_variation.mean()),
                actual_score_by_arm=a.mean(1).tolist(), imagined_score_by_arm=p.mean(1).tolist(),
                passed=weak <= .08 and clearance <= 2. and pairs > 0 and rank >= .70)


@torch.no_grad()
def disagreeing_windows(model, rows, width, hip_range, height, reward_profile=None):
    a, p, *_ = predict_branches(model, rows, width, hip_range, height, 16, reward_profile)
    disagreement = ((p - p[:2].mean(0)) - (a - a[:2].mean(0))).abs().amax(0)
    live = torch.stack([row.live for row in rows])
    valid = live.unfold(0, 8, 1).all(-1)
    eligible = valid.reshape(-1, len(a), width).any(dim=(0, 1)).nonzero().flatten()
    if not len(eligible):
        raise RuntimeError("No fully enabled 8-step windows in the supplemental Warp runs")
    selected = eligible[disagreement[eligible].topk(min(len(eligible), max(1, width // 3))).indices]
    arms = torch.arange(len(a), device=a.device)
    lanes = (arms[:, None] * width + selected).flatten()
    windows, lane_indices = valid[:, lanes].nonzero(as_tuple=True)
    ticks = windows[:, None] + torch.arange(8, device=a.device)
    indices = lanes[lane_indices, None]
    fields = ("state", "history", "action", "state_context", "next_state",
              "next_frame", "submitted", "executed", "ended")
    batch = {name: torch.stack([getattr(row, name) for row in rows])[ticks, indices] for name in fields}
    return batch, dict(selected_states=len(selected), windows=len(windows),
                       max_relative_return_error=float(disagreement.max()))
