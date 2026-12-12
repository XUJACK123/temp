"""Train and evaluate one board-compatible policy on the calibrated wheel plant."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from statistics import median
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / "data").is_dir():
    os.environ.setdefault("WHEELLEG_DATA_ROOT", str(ROOT / "data"))

from board_field_env import FieldEnv, STATE_FEATURES, setup
from standing_step_ppo import advantages
from train_pure_rl import Policy, log_probability, replace_with_retry, save_json, update


HORIZON = {"A": 450, "B": 600, "C": 1500, "long": 1500}
DEV = (281211, 281221)
HELD = 281299
UPDATE_INTERVAL = 4


def gpu():
    try:
        result = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"], text=True, timeout=3.)
        return dict(zip(("temperature_c", "utilization_percent", "used_mib", "total_mib"),
                        map(int, result.splitlines()[0].split(",")), strict=True))
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}


def new_policy():
    return Policy(False, features=160, state_features=STATE_FEATURES).cuda()


@torch.no_grad()
def collect(env, net, steps, horizon, *, gate_exploration=False, target_actions=False, gamma=.995,
            record_worlds=None, action_slice=None, on_episode_end=None, full_precision_history=False,
            min_gate_scale=0., exploration_gate=None, sample_kind=None, normalized_command_noise=False,
            gae_lambda=.95):
    if target_actions and normalized_command_noise:
        raise ValueError("Normalized exploration and physical-unit target exploration are distinct modes")
    h, s, v = env.observation()
    # Keep complete trajectories for the recorded worlds so GAE still spans each window.
    n = env.n if record_worlds is None else min(env.n, record_worlds)
    recorded = slice(None) if n == env.n else torch.randperm(env.n, device=h.device)[:n]
    values = h.new_empty((steps, n))
    history_dtype = torch.float32 if full_precision_history else torch.float16
    inputs = torch.empty((steps, n, 160), dtype=history_dtype, device=h.device)
    states = h.new_empty((steps, n, STATE_FEATURES))
    velocities = h.new_empty((steps, n, 3))
    actions = h.new_empty((steps, n, 6))
    means = torch.empty_like(actions)
    action_scales = torch.empty_like(values) if gate_exploration else None
    logs = torch.empty_like(values)
    next_values = torch.empty_like(values)
    rewards = torch.empty_like(values)
    terminated = torch.empty_like(values, dtype=torch.bool)
    boundary = torch.empty_like(terminated)
    enabled = torch.empty_like(terminated)
    eligible = torch.empty_like(terminated) if gate_exploration else None
    kind = torch.empty_like(values, dtype=torch.long)
    std = net.std()
    density_slice = action_slice if action_slice is not None else slice(None)
    for tick in range(steps):
        h = h.to(history_dtype)
        inputs[tick].copy_(h[recorded])
        states[tick].copy_(s[recorded])
        velocities[tick].copy_(v[recorded])
        origins = env.kind if sample_kind is None else sample_kind()
        kind[tick].copy_(origins[recorded])
        h = h.float()
        mean, _ = net.actor(h)
        if normalized_command_noise:
            mean = mean.tanh()
        noise = torch.randn_like(mean)
        if gate_exploration:
            gate = net.gate(h) if exploration_gate is None else exploration_gate(h)
            can_act = gate >= .05
            eligible[tick] = can_act[recorded]
            scales = torch.where(can_act, gate.clamp_min(min_gate_scale), 1.)
            action_scales[tick] = scales[recorded]
            step_std = std * scales[:, None]
            z = torch.where(can_act[:, None], mean + step_std * noise, mean)
        else:
            step_std = std
            z = mean + std * noise
        if action_slice is not None:
            # Only the selected motors explore. PPO uses the same marginal distribution.
            explored = z[:, action_slice]
            z = mean.clone()
            z[:, action_slice] = explored
        enabled[tick] = env.e.phase[recorded] > 0
        means[tick], actions[tick] = mean[recorded], z[recorded]
        recorded_std = step_std[recorded] if gate_exploration else step_std
        logs[tick] = log_probability(z[recorded, density_slice], mean[recorded, density_slice],
                                     recorded_std[..., density_slice])
        values[tick] = net.value(h[recorded], s[recorded])
        if normalized_command_noise:
            # PPO scores z itself. Clipping is part of applying the sampled command to the plant.
            command = z.clamp(-1., 1.)
        else:
            command = z.clamp(-100., 100.) if target_actions else z.tanh()
        reward, ended, timeout = env.step(command, horizon)
        all_boundary = ended | timeout
        rewards[tick], terminated[tick] = reward[recorded], ended[recorded]
        boundary[tick] = all_boundary[recorded]
        # Bootstrap at the end of the current episode, before resetting its world.
        h, s, v = env.observation()
        next_values[tick] = net.value(h[recorded].to(history_dtype).float(), s[recorded])
        done = all_boundary.nonzero(as_tuple=True)[0]
        if len(done):
            if on_episode_end is not None:
                # The episode's actual settings are still present before reset.
                on_episode_end(done, ended[done], timeout[done])
            env.reset(done)
            h, s, v = env.observation()
    gae = advantages(rewards, values, next_values, terminated, boundary, enabled, gamma=gamma, lam=gae_lambda)
    actor_enabled = enabled
    behavior_std = std.expand(steps, n, 6)
    if gate_exploration:
        actor_enabled = enabled & eligible
        behavior_std = behavior_std * action_scales[:, :, None]
    samples = (inputs, states, velocities, actions, values, rewards, boundary, actor_enabled, logs, means,
               behavior_std, kind, gae, values + gae)
    return tuple(x.flatten(0, 1) for x in samples)


def report(env):
    durations = ((env.longest - 1).clamp_min(0) * 10).cpu()
    result = dict(kind=env.kind.cpu().tolist(), seat=env.seat.cpu().tolist(), lift=env.lifted.cpu().tolist(),
                  low_ms=durations[:, 0].tolist(), support_ms=durations[:, 1].tolist(),
                  upright_ms=durations[:, 2].tolist(), recontact=env.recontact.cpu().tolist(),
                  longest_stance_start_ms=(10 * env.longest_stance_start).cpu().tolist(),
                  peak_mm=(1000. * env.peak).cpu().tolist(), stop_bits=env.reason.cpu().tolist(),
                  first_ms=(env.first * 10).cpu().tolist(), partial=not bool(env.done.all()),
                  saturated=(env.saturation / env.elapsed.clamp_min(1)).cpu().tolist(),
                  support_steps=env.support_steps.cpu().tolist(),
                  fast_support_steps=env.fast_support_steps.cpu().tolist(),
                  spring=env.e.spring_force_scale[:, 0].cpu().tolist(), knee=env.knee_gain.cpu().tolist())
    if env.startup_focus:
        result.update(startup_frames=env.startup_frames.cpu().tolist(),
                      startup_flex_deg=torch.rad2deg(env.startup_flex).cpu().tolist(),
                      startup_clearance_mm=(1000 * env.startup_clearance).cpu().tolist())
    if env.stiction is not None:
        result["wheel_stiction_first_ms"] = (env.stiction.first * 10).cpu().tolist()
    return result


def counts(row, indices=None):
    selected = list(range(len(row["lift"]))) if indices is None else list(indices)
    return dict(n=len(selected), lift=sum(row["lift"][i] for i in selected),
                low300=sum(row["low_ms"][i] >= 300 for i in selected),
                load300=sum(row["support_ms"][i] >= 300 for i in selected),
                load1000=sum(row["support_ms"][i] >= 1000 for i in selected),
                stand3=sum(row["upright_ms"][i] >= 3000 for i in selected),
                stand10=sum(row["upright_ms"][i] >= 10000 for i in selected),
                recontact=sum(row["recontact"][i] for i in selected),
                hip_stop=sum(bool(row["stop_bits"][i] & 1) for i in selected))


def supported_a_details(row, before=None):
    high_start = [i for i, kind in enumerate(row["kind"]) if kind == 1]
    upright_ms = [row["upright_ms"][i] for i in high_start]
    total_steps = sum(row["support_steps"][i] for i in high_start)
    fast_steps = sum(row["fast_support_steps"][i] for i in high_start)
    result = dict(upright155_median_ms=median(upright_ms), upright155_max_ms=max(upright_ms),
                  upright155_3s=sum(t >= 3000 for t in upright_ms),
                  fast_supported155_fraction=fast_steps / max(1, total_steps))
    starts = [row["longest_stance_start_ms"][i] for i in high_start]
    observed_starts = [t for t in starts if t >= 0]
    result["upright155_start_median_ms"] = median(observed_starts) if observed_starts else None
    result["upright155_start_by_1500"] = sum(0 <= t <= 1500 for t in starts)
    if before is not None:
        result["retained_1s"] = sum(a >= 1000 and b >= 1000
                                    for a, b in zip(before["support_ms"], row["support_ms"], strict=True))
        result["baseline_1s"] = sum(a >= 1000 for a in before["support_ms"])
    return result


def check_parent_replay(args, row):
    expected = json.loads(args.resume_evaluation.read_bytes())
    baseline = expected["rows"][0]
    if expected["stage"] != "A" or expected["update"] != args.parent_update:
        raise ValueError("Paired baseline must describe the resumed A checkpoint")
    if any(baseline[key] != row[key] for key in ("kind", "seat", "lift", "spring", "knee")):
        raise ValueError("Resumed evaluator differs from the paired 48-case baseline")
    errors = {key: max(abs(a-b) for a, b in zip(baseline[key], row[key], strict=True))
              for key in ("support_ms", "upright_ms")}
    scores, reference = counts(row), counts(baseline)
    changed_gate = any((a >= threshold) != (b >= threshold)
                       for key, threshold in (("support_ms", 1000), ("upright_ms", 3000))
                       for a, b in zip(baseline[key], row[key], strict=True))
    if (max(errors.values()) > 20 or changed_gate
            or any(scores[key] != reference[key] for key in scores if key != "hip_stop")):
        raise ValueError(f"Resumed evaluator did not reproduce the paired baseline: {errors}")
    # A different first guard near a simultaneous stop is diagnostic data; scoring and per-case durations are checked above.
    errors["stop_bit_changes"] = [dict(case=i, archived=a, replayed=b) for i, (a, b) in
                                  enumerate(zip(baseline["stop_bits"], row["stop_bits"], strict=True)) if a != b]
    return errors


@torch.inference_mode()
def run_eval(factory, policy, seed, kind, horizon, **options):
    training_stream = torch.cuda.current_stream()
    evaluation_stream = torch.cuda.Stream()
    evaluation_stream.wait_stream(training_stream)
    with torch.cuda.stream(evaluation_stream):
        row = replay_eval(factory, policy, seed, kind, horizon, **options)
    training_stream.wait_stream(evaluation_stream)
    return row


def replay_eval(factory, policy, seed, kind, horizon, *, bank=None, stress="light", trace=None, legacy_guards=False,
                startup_focus=False, perturb_bridge=False, wheel_stiction=False, mechanics=False,
                done_check_every=1, stance_prefix=None, action_interface="motor_requests"):
    if done_check_every < 1:
        raise ValueError("Done check interval must be positive")
    if stance_prefix is not None and (not 0 < stance_prefix < horizon or any(k not in (0, 1) for k in kind)):
        raise ValueError("A stance prefix requires a shorter horizon and only standing starts")
    if trace is not None:
        done_check_every = 1
    torch.manual_seed(seed)
    kinds = torch.as_tensor(kind, dtype=torch.long, device="cuda")
    env = FieldEnv(factory, len(kind), seed, "A", bank, kind=kinds, stress=stress,
                   legacy_guards=legacy_guards, startup_focus=startup_focus, perturb_bridge=perturb_bridge,
                   wheel_stiction=wheel_stiction)
    if action_interface != "motor_requests":
        env.set_coordination_action_interface(action_interface)
    values = [] if trace is not None else None
    tick = 0
    prefix = None
    while tick % done_check_every or not bool(env.done.all()):
        if policy is None:
            action = env.static_motor[env.kind.clamp_max(1)] / env.e.cap
        else:
            h = env.history.flatten(1) if done_check_every > 1 else env.observation()[0]
            action = policy(h, env)
        if values is not None:
            e = env.e
            wheel, belly, other = e._contact_values()
            values.append(torch.cat((e.qpos, e.qvel, wheel, belly[:, None], other[:, None],
                                      e._clearance()[:, None], action * e.cap, e.drive,
                                      e.motor_response.value, env.done[:, None]), 1).cpu())
        env.step(action, horizon)
        tick += 1
        if tick == stance_prefix:
            if not bool((env.done | (env.elapsed >= stance_prefix)).all()):
                raise RuntimeError("Standing prefix was sampled before the equivalent short run ended")
            prefix = report(env)
            prefix["partial"] = False
    row = report(env)
    if mechanics:
        row["physical_parameters"] = dict(
            wheel_gain=(env.e.motor_effectiveness[:, [2, 5]] / env.default_gain[:, [2, 5]]).cpu().tolist(),
            floor_friction=env.p.floor_scale.cpu().tolist(), tire_grip=env.tyre_scale.cpu().tolist(),
            delay_steps=env.p.delays.cpu().tolist())
    if values is not None:
        save_checkpoint(trace, dict(samples=torch.stack(values), seed=seed,
                                    fields=("qpos[13]", "qvel[12]", "wheel_load[2]", "belly", "other",
                                            "clearance", "requested_nm[6]", "submitted_nm[6]", "delayed_motor_nm[6]", "done")))
    env.e.close()
    if stance_prefix is not None:
        return prefix if prefix is not None else dict(row), row
    return row


def closed_loop(net):
    return lambda h, env: net.actor(h.half().float())[0].tanh()


def startup_scores(row, indices):
    scores = counts(row, indices)
    stops = [row["first_ms"][i][4] for i in indices if row["stop_bits"][i]]
    for duration in (200, 300, 400):
        scores[f"clear{duration}"] = sum(row["first_ms"][i][4] < 0 or row["first_ms"][i][4] > duration
                                         for i in indices)
    scores["bilateral_flex_deg"] = median(row["startup_flex_deg"][i] for i in indices)
    scores["clearance_gain_mm"] = median(row["startup_clearance_mm"][i] for i in indices)
    scores["first_stop_ms"] = median(stops) if stops else None
    return scores


def evaluate_startup(factory, model, held_low, *, confirmation=False, wheel=False):
    policy = closed_loop(model)
    seated_seed, low_seeds = (291587, (291513, 291517)) if confirmation else (291567, (291491, 291497))
    wheel_options = dict(stress="wheel", perturb_bridge=True, wheel_stiction=True) if wheel else {}
    seated = run_eval(factory, policy, seated_seed, [4] * 96, 150, startup_focus=True,
                      **(wheel_options or dict(stress="combined")))
    low = [run_eval(factory, policy, seed, [3] * 48, 450, bank=held_low, **wheel_options) for seed in low_seeds]
    return dict(seated=seated, low=low, scores=startup_scores(seated, range(96)),
                seats=[startup_scores(seated, range(i, 96, 3)) for i in range(3)],
                low_scores=[counts(row) for row in low])


def startup_rank(metrics):
    scores = metrics["scores"]
    return tuple(scores[key] for key in ("load1000", "load300", "lift", "clearance_gain_mm", "bilateral_flex_deg"))


def startup_improved(base, candidate):
    return sum(after["lift"] > before["lift"] or (after["bilateral_flex_deg"] >= before["bilateral_flex_deg"] + 1.
                and after["clearance_gain_mm"] >= before["clearance_gain_mm"] + 2.)
               for before, after in zip(base["seats"], candidate["seats"], strict=True)) >= 2


def startup_retained(base, candidate, bridge_base, bridge):
    return (all(after["load1000"] >= .90 * before["load1000"] for before, after in
                zip(base["low_scores"], candidate["low_scores"], strict=True))
            and bridge[0]["load1000"] >= bridge_base[0]["load1000"] - 1
            and bridge[1]["load1000"] >= .90 * bridge_base[1]["load1000"]
            and bridge[1]["stand3"] >= bridge_base[1]["stand3"] - 2)


def startup_lift_gate(metrics):
    return sum(seat["lift"] >= 4 for seat in metrics["seats"]) >= 2


def startup_sampling(env):
    counters = torch.stack((env.startup_frames, env.startup_episodes, env.startup_stops))
    per_seat = torch.stack([counters[:, i::3].sum(1) for i in range(3)], 1).tolist()
    counters = dict(zip(("frames_0_200_ms", "enabled_episodes", "stops_0_400_ms"), per_seat, strict=True))
    env.startup_frames.zero_()
    env.startup_episodes.zero_()
    env.startup_stops.zero_()
    return counters


def save_checkpoint(path, payload):
    pending = path.with_suffix(".pending")
    torch.save(payload, pending)
    replace_with_retry(pending, path)


def check(factory, folder, *, plant_sha256=None):
    static = run_eval(factory, None, 281132, [0, 1, 0] * 6, 104, stress="nominal", legacy_guards=True)
    guarded = run_eval(factory, None, 281132, [0, 1, 0] * 6, 104, stress="nominal")
    static_counts = counts(static)
    seated = run_eval(factory, lambda h, env: env.zero, 281144, [4] * 18, 24, stress="nominal")
    torch.manual_seed(281146)
    env = FieldEnv(factory, 12, 281146, "A", stress="nominal", wheel_stiction=False)
    command = env.static_motor[env.kind] / env.e.cap
    for _ in range(5):
        env.step(command, 100)
    env.forward()
    snapshot = env.capture(env.ids)
    done_at_snapshot = env.done.clone()
    elapsed_at_snapshot = env.elapsed.clone()

    def draw():
        result = []
        for _ in range(10):
            env.step(command, 100)
            e = env.e
            result.append(torch.cat((e.qpos, e.qvel, e.drive, e._contact_values()[0], env.history.flatten(1)), 1).clone())
        return torch.stack(result)

    torch.manual_seed(81)
    reference = draw()
    errors = []
    for _ in range(2):
        env.restore(env.ids, snapshot, env.ids)
        env.done.copy_(done_at_snapshot)
        env.elapsed.copy_(elapsed_at_snapshot)
        torch.manual_seed(81)
        delta = (draw() - reference).abs()
        errors.append({name: float(delta[:, :, lo:hi].max()) for name, lo, hi
                       in (("position", 0, 13), ("velocity", 13, 25), ("motor_nm", 25, 31),
                           ("wheel_weight_fraction", 31, 33), ("history", 33, 193))})
    env.e.close()
    passed = (static_counts["load300"] >= 11 and max(static["support_ms"]) >= 450
              and not any(x & 64 for x in seated["stop_bits"]) and max(max(row.values()) for row in errors) <= .003
              and not any(seated["lift"]))
    result = dict(passed=passed, plant_sha256=plant_sha256, static=static_counts, best_static_ms=max(static["support_ms"]),
                  guarded_static=counts(guarded), guarded_stop_bits=guarded["stop_bits"],
                  zero_seated=counts(seated), invalid_seated=sum(bool(x & 64) for x in seated["stop_bits"]),
                  restart_max_error=errors)
    save_json(folder / "preflight.json", result)
    print(json.dumps(result), flush=True)
    if not passed:
        raise RuntimeError("Board-field regression did not pass")


def initialize(factory, net, seed):
    env = FieldEnv(factory, 128, seed, "A", stress="light")
    expected = env.static_motor[env.kind] / env.e.cap
    observations, requests = [], []
    with torch.no_grad():
        for _ in range(50):
            active = ~env.done
            observations.append(env.history[active].flatten(1).half())
            requests.append(expected[active])
            env.step(expected, 80)
    history, targets = torch.cat(observations), torch.cat(requests)
    if len(history) < 256:
        raise RuntimeError("Insufficient valid static demonstration frames")
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    for _ in range(160):
        ids = torch.randint(len(history), (256,), device="cuda")
        error = (net.actor(history[ids].float())[0].tanh() - targets[ids]).square().mean()
        opt.zero_grad(set_to_none=True)
        error.backward()
        opt.step()
    env.e.close()
    return float(error.detach())


@torch.no_grad()
def collect_bank(factory, net, seed, out):
    chunks = {2: [], 3: []}
    for trial in range(3):
        env = FieldEnv(factory, 384, seed + trial, "A", stress="light", wheel_stiction=False)
        captured = torch.zeros((2, env.n), dtype=torch.bool, device="cuda")
        direction = torch.rand((env.n, 6), generator=env.rng, device="cuda") * 2. - 1.
        amount = (.16, .30, .48)[trial]
        for tick in range(135):
            h, _, _ = env.observation()
            act = net.actor(h.half().float())[0].tanh()
            ramp = min(1., tick / 28.) * min(1., (135 - tick) / 20.)
            env.step((act + amount * ramp * direction).clamp(-1., 1.), 145)
            wheels, belly, other = env.e._contact_values()
            z = env.e._clearance()
            carry = (wheels.amin(1) >= .12) & (wheels.sum(1) >= .55) & ~belly & ~other & ~env.done
            for i, (lo, hi) in enumerate(((.040, .080), (.015, .040))):
                ids = (carry & ~captured[i] & (z >= lo) & (z < hi)).nonzero(as_tuple=True)[0]
                if len(ids):
                    captured[i, ids] = True
                    chunk = env.capture(ids)
                    chunk["donor"] = ids + trial * env.n
                    chunks[i+2].append({key: value.cpu() for key, value in chunk.items()})
        env.e.close()
    pools = {key: {name: torch.cat([row[name] for row in rows]) for name in rows[0]}
             for key, rows in chunks.items() if rows}
    save_checkpoint(out / "bridge_bank.pt", pools)
    sizes = {key: len(pools[key]["history"]) if key in pools else 0 for key in (2, 3)}
    save_json(out / "bridge_bank.json", dict(counts=sizes, qualified=all(x >= 24 for x in sizes.values())))
    if min(sizes.values()) < 24:
        return None, None
    return split_bank(pools)


def split_bank(pools):
    train = {}
    held = {}
    donor = sorted({int(i) for rows in pools.values() for i in rows["donor"]})
    # Split by mother trajectory and require enough rows in both height bands.
    for shift in range(4):
        held_ids = torch.tensor([i for j, i in enumerate(donor) if j % 4 == shift])
        for key, rows in pools.items():
            mask = torch.isin(rows["donor"], held_ids)
            train[key] = {name: value[~mask].cuda() for name, value in rows.items()}
            held[key] = {name: value[mask].cuda() for name, value in rows.items()}
        if min(len(row["history"]) for row in held.values()) >= 6 and min(len(row["history"]) for row in train.values()) >= 12:
            return train, held
    return None, None


def prefer_recoverable_starts(bank, hip_range, mix):
    stats = {}
    for kind, pool in bank.items():
        hip = pool["sim.qpos"][:, [7, 10]]
        speed = pool["sim.qvel"][:, [6, 9]]
        limits = hip.new_tensor(hip_range)
        margin = torch.where(speed >= 0., limits[1] - hip, hip - limits[0])
        preferred = ((margin - .08 * speed.abs()) > .03).all(1)
        count = int(preferred.sum())
        if count:
            pool["sampling_weight"] = (1. - mix) / len(hip) + mix * preferred.float() / count
        stats[kind] = dict(preferred=count, total=len(hip))
    return stats


def augment_bridge_bank(bank, checkpoint_path, plant_sha256, *, reserve_holdout=False):
    saved = torch.load(checkpoint_path, weights_only=True, map_location="cuda")
    if saved["plant_sha256"] != plant_sha256:
        raise ValueError("Added bridge snapshots must match the active simulation")
    counts = {}
    for kind, added in saved["pools"].items():
        if reserve_holdout:
            train = added["donor"] % 4 != 0
            added = {name: state[train] for name, state in added.items()}
        original = bank[kind]
        before, extra = len(original["history"]), len(added["history"])
        if extra < 24:
            continue
        weight = original.pop("sampling_weight", original["history"].new_full((before,), 1. / before))
        combined = {name: torch.cat((state, added[name]), dim=0) for name, state in original.items()}
        combined["sampling_weight"] = torch.cat((.65 * weight, weight.new_full((extra,), .35 / extra)))
        bank[kind] = combined
        counts[kind] = extra
    if not counts:
        raise ValueError("The augmentation did not contain a usable height band")
    return counts


def evaluate(factory, net, phase, held):
    policy = closed_loop(net)
    if phase == "A":
        rows = [run_eval(factory, policy, DEV[0], [0, 1] * 24, 450)]
    elif phase == "B":
        rows = [run_eval(factory, policy, DEV[0], [2, 3] * 24, 600, bank=held),
                run_eval(factory, policy, DEV[0], [0, 1] * 24, 450)]
    else:
        rows = [run_eval(factory, policy, seed, [4] * 72, 1500, stress="combined") for seed in DEV]
    return rows


def evaluate_bridge_robustness(factory, model, original, low, *, seeds=(291641, 291647), stress="combined"):
    policy = closed_loop(model)
    stressed = [run_eval(factory, policy, seeds[0], [2, 3] * 24, 600, bank=original,
                         stress=stress, perturb_bridge=True, wheel_stiction=True)]
    stressed.extend(run_eval(factory, policy, seed, [3] * 48, 450, bank=low,
                             stress=stress, perturb_bridge=True, wheel_stiction=True) for seed in seeds)
    return stressed


def wheel_trigger_counts(rows):
    return [{"right": sum(right >= 0 for right, _ in row["wheel_stiction_first_ms"]),
             "left": sum(left >= 0 for _, left in row["wheel_stiction_first_ms"]),
             "either": sum(max(pair) >= 0 for pair in row["wheel_stiction_first_ms"]),
             "n": len(row["wheel_stiction_first_ms"])} for row in rows]


def bridge_robustness_rank(scores):
    low = [row["load1000"] for row in scores[1:]]
    return min(low), sum(low), scores[0]["load1000"], scores[0]["load300"], sum(x["load300"] for x in scores[1:])


def randomized_bridge_ranges(env):
    bridge = env.kind >= 2
    e = env.e
    parameters = dict(spring=e.spring_force_scale[:, 0], knee_gain=env.knee_gain, floor=env.p.floor_scale,
                      knee_friction=env.p.knee_scale, delay_steps=env.delay_delta,
                      right_wheel=e.motor_effectiveness[:, 2], left_wheel=e.motor_effectiveness[:, 5])
    if env.stress == "wheel":
        parameters = {key: parameters[key] for key in ("floor", "right_wheel", "left_wheel")}
        parameters.update(stiction_right=env.stiction.scale[:, 0], stiction_left=env.stiction.scale[:, 1])
    ranges = {name: [float(values[bridge].amin()), float(values[bridge].amax())] for name, values in parameters.items()}
    if any(hi <= lo for lo, hi in ranges.values()):
        raise RuntimeError(f"A bridge freeze restored nominal parameters after randomization: {ranges}")
    return ranges


def promotion(phase, rows, anchor, baseline):
    totals = [counts(row) for row in rows]
    if phase == "A":
        return totals[0]["load1000"] >= 36 and counts(rows[0], range(1, 48, 2))["stand3"] >= 12
    if phase == "B":
        return (totals[0]["load300"] >= 18 and totals[0]["load1000"] >= 6
                and totals[1]["load1000"] >= .90 * anchor)
    if phase == "C":
        return (all(t["load1000"] >= 12 and t["lift"] >= .90 * counts(b)["lift"] for t, b in zip(totals, baseline))
                and all(counts(row, range(i, 72, 3))["load1000"] >= 3 for row in rows for i in range(3))
                and sum(x["stand3"] for x in totals) >= 6)
    return False


def rank(phase, rows):
    totals = [counts(r) for r in rows]
    if phase == "A":
        return (totals[0]["load1000"], counts(rows[0], range(1, 48, 2))["stand3"],
                sum(rows[0]["support_ms"]))
    if phase == "B":
        return (totals[0]["load1000"], totals[0]["load300"], totals[1]["load1000"], sum(rows[0]["support_ms"]))
    difficult = [counts(r, (i for i, (s, k) in enumerate(zip(r["spring"], r["knee"])) if s >= 1.05 and k <= .98))
                 for r in rows]
    return (sum(x["stand10"] for x in totals), sum(x["stand10"] for x in difficult),
            sum(x["load1000"] for x in totals), sum(x["stand3"] for x in totals))


def train(args, factory):
    wheel_robustness = args.wheel_stiction_profile is not None
    robustness_stress = "wheel" if wheel_robustness else "combined"
    out = args.out
    model = new_policy()
    opt = torch.optim.Adam(model.parameters(), lr=args.learning_rate, fused=True)
    state = dict(state="running", stage="initialization", updates=0, worlds=args.worlds,
                 start_unix=time.time(), deadline_unix=None, gpu=gpu(), evaluations=[],
                 transition_potential=args.transition_potential, seated_prefix=args.seated_prefix,
                 startup_focus=args.startup_curriculum or args.startup_alternate is not None,
                 startup_curriculum=args.startup_curriculum, robustness_b=args.robustness_b,
                 bridge_coverage=args.bridge_coverage)
    write = lambda: save_json(out / "status.json", state)
    write()
    resume_rows = None
    resume = args.resume_b or args.resume_a
    expected_stage = "B" if args.resume_b else "A"
    if resume is None:
        state["imitation_loss"] = initialize(factory, model, args.seed)
    else:
        saved = torch.load(resume, weights_only=True, map_location="cuda")
        if (saved["run"]["stage"] != expected_stage or saved["bundle_sha256"] != args.bundle_sha256
                or (saved["plant_sha256"] != args.plant_sha256 and not args.transfer_recapture_b)
                or saved["contract"] != "h723_160_six_motor_requests_v1"):
            raise ValueError(f"Resume requires a {expected_stage} checkpoint from the same calibrated physics")
        model.load_state_dict(saved["model"])
        if not args.transfer_recapture_b:
            opt.load_state_dict(saved["optimizer"])
        else:
            state["plant_transfer"] = dict(from_plant=saved["plant_sha256"], to_plant=args.plant_sha256,
                                           new_optimizer=True, recapture_bridge=True)
        torch.random.set_rng_state(saved["cpu_rng"].cpu())
        torch.cuda.set_rng_state(saved["cuda_rng"].cpu())
        state.update(resumed_from=str(resume), parent_update=saved["run"]["updates"],
                     updates=saved["run"]["updates"], hip_margin_cost=args.hip_margin_cost,
                     supported_rate_cost=args.supported_rate_cost, early_stance_bonus=args.early_stance_bonus,
                     bridge_hip_brake_cost=args.bridge_hip_brake_cost)
        if args.resume_evaluation is not None:
            args.parent_update = state["parent_update"]
            state["stage"] = "resume_a_baseline"
            write()
            rng = torch.cuda.get_rng_state()
            resume_rows = evaluate(factory, model, "A", None)
            torch.cuda.set_rng_state(rng)
            row = resume_rows[0]
            state["parent_replay_error"] = check_parent_replay(args, row)
            paired = dict(update=state["parent_update"], scores=counts(row), a_details=supported_a_details(row))
            state["paired_baseline"] = paired
            state["best"] = dict(stage="A", update=state["parent_update"], scores=[paired["scores"]],
                                 checkpoint="best_A.pt")
            save_checkpoint(out / "best_A.pt", saved)
            save_json(out / "resumed_a_baseline.json", dict(paired, row=row,
                                                           error_ms=state["parent_replay_error"]))
            print(json.dumps(dict(stage="resume_a_baseline", **paired)), flush=True)
    bank, held, anchor, baseline = None, None, 0, None
    startup_base, startup_best, held_low = None, None, None
    worlds = args.worlds
    benchmark = args.mode == "benchmark"
    stages = (("A", args.a_minutes), ("B", args.b_minutes), ("C", args.c_minutes), ("long", 60))
    for stage, minutes in (stages[1:] if args.resume_b else stages):
        if stage == "B":
            if args.resume_b and not args.transfer_recapture_b:
                state["stage"] = "resume_b_baseline"
                write()
                pools = torch.load(args.bridge_bank, weights_only=True, map_location="cpu")
                bank, held = split_bank(pools)
            else:
                state["stage"] = "collect_bridge"
                donor = model
                if args.bridge_donor:
                    checkpoint = torch.load(args.bridge_donor, weights_only=True, map_location="cuda")
                    if (checkpoint["run"]["stage"] != "A" or checkpoint["bundle_sha256"] != args.bundle_sha256
                            or checkpoint["contract"] != "h723_160_six_motor_requests_v1"):
                        raise ValueError("Bridge donor requires an A checkpoint with the same bundle and policy contract")
                    donor = new_policy()
                    donor.load_state_dict(checkpoint["model"])
                    state["bridge_donor"] = dict(path=str(args.bridge_donor), update=checkpoint["run"]["updates"])
                write()
                bank, held = collect_bank(factory, donor, args.seed + 123, out)
            if bank is None:
                state.update(state="stopped", reason="insufficient_valid_low_and_mid_snapshots")
                write()
                return
            if args.bridge_recovery_mix:
                selection = prefer_recoverable_starts(bank, factory[2]["hip_range"], args.bridge_recovery_mix)
                state["bridge_recovery_sampling"] = dict(preferred_mix=args.bridge_recovery_mix, bands=selection)
                save_json(out / "bridge_recovery_sampling.json", state["bridge_recovery_sampling"])
            if args.bridge_augment:
                extra = augment_bridge_bank(bank, args.bridge_augment, args.plant_sha256,
                                            reserve_holdout=state["startup_focus"] or args.robustness_b)
                state["bridge_augmentation"] = dict(source=str(args.bridge_augment), counts=extra, mix=.35)
                save_json(out / "bridge_augmentation.json", state["bridge_augmentation"])
            if (state["startup_focus"] or args.robustness_b) and args.bridge_augment:
                low_rows = torch.load(args.bridge_augment, weights_only=True, map_location="cuda")["pools"][3]
                sample = low_rows["donor"] % 4 == 0
                held_low = {3: {name: value[sample] for name, value in low_rows.items()}}
            elif state["startup_focus"]:
                held_low = {3: held[3]}
            if args.startup_alternate:
                state["stage"] = "startup_paired_baseline"
                write()
                startup_base = evaluate_startup(factory, model, held_low)
                original_base = evaluate(factory, model, "B", held)
                alternate = torch.load(args.startup_alternate, weights_only=True, map_location="cuda")
                if any(alternate[key] != saved[key] for key in ("plant_sha256", "bundle_sha256", "contract")):
                    raise ValueError("Startup comparison needs checkpoints from the same plant and interface")
                model.load_state_dict(alternate["model"])
                comparison = evaluate_startup(factory, model, held_low)
                alternate_rows = evaluate(factory, model, "B", held)
                retain = startup_retained(startup_base, comparison, [counts(r) for r in original_base],
                                          [counts(r) for r in alternate_rows])
                use_alternate = retain and startup_improved(startup_base, comparison)
                save_json(out / "startup_parent_comparison.json", dict(
                    alternate_selected=use_alternate, student=startup_base, alternate=comparison,
                    student_bridge=[counts(r) for r in original_base], alternate_bridge=[counts(r) for r in alternate_rows]))
                if use_alternate:
                    saved, startup_base = alternate, comparison
                    opt.load_state_dict(saved["optimizer"])
                    state.update(resumed_from=str(args.startup_alternate), parent_update=saved["run"]["updates"],
                                 updates=saved["run"]["updates"])
                else:
                    model.load_state_dict(saved["model"])
                torch.random.set_rng_state(saved["cpu_rng"].cpu())
                torch.cuda.set_rng_state(saved["cuda_rng"].cpu())
                startup_best = startup_rank(startup_base)
                state["startup_baseline"] = startup_base["scores"]
            elif args.startup_curriculum:
                state["stage"] = "startup_paired_baseline"
                write()
                rng = torch.cuda.get_rng_state()
                startup_base = evaluate_startup(factory, model, held_low)
                torch.cuda.set_rng_state(rng)
                startup_best = startup_rank(startup_base)
                state["startup_baseline"] = startup_base["scores"]
                state["startup_baseline_seats"] = startup_base["seats"]
                state["startup_baseline_low"] = startup_base["low_scores"]
                save_json(out / "startup_parent_comparison.json", startup_base)
                if not args.robustness_b:
                    confirmation_base = evaluate_startup(factory, model, held_low, confirmation=True)
                    torch.cuda.set_rng_state(rng)
                    save_json(out / "startup_confirmation_baseline.json", confirmation_base)
            if args.resume_b:
                rng = torch.cuda.get_rng_state()
                resume_rows = evaluate(factory, model, "B", held)
                torch.cuda.set_rng_state(rng)
                baseline_scores = [counts(row) for row in resume_rows]
                if baseline_scores[1]["load1000"] < .90 * args.b_anchor_load:
                    raise RuntimeError("The B checkpoint did not retain the original A support anchor")
                anchor = args.b_anchor_load
                paired = dict(update=state["parent_update"], scores=baseline_scores)
                state["paired_bridge_baseline"] = paired
                state["best"] = dict(stage="B", **paired, checkpoint="best_B.pt")
                if args.transfer_recapture_b:
                    initial = dict(model=model.state_dict(), optimizer=opt.state_dict(), run=state.copy(),
                                   cpu_rng=torch.random.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                                   bundle_sha256=args.bundle_sha256, plant_sha256=args.plant_sha256,
                                   contract="h723_160_six_motor_requests_v1")
                    initial["run"]["stage"] = "B"
                else:
                    initial = saved
                save_checkpoint(out / "best_B.pt", initial)
                save_json(out / "resumed_b_baseline.json", dict(paired, rows=resume_rows))
                print(json.dumps(dict(stage="resume_b_baseline", **paired)), flush=True)
            if args.robustness_b:
                state["stage"] = "bridge_robustness_baseline"
                write()
                rng = torch.cuda.get_rng_state()
                robust_rows = evaluate_bridge_robustness(factory, model, held, held_low, stress=robustness_stress)
                torch.cuda.set_rng_state(rng)
                state["robustness_baseline"] = [counts(row) for row in robust_rows]
                if wheel_robustness:
                    state["wheel_robustness"] = factory[2]["wheel_stiction"]
                    state["wheel_stiction_baseline"] = wheel_trigger_counts(robust_rows)
                if args.startup_curriculum:
                    wheel_startup_base = evaluate_startup(factory, model, held_low, wheel=True)
                    state["wheel_startup_baseline"] = wheel_startup_base["scores"]
                save_json(out / "robustness_baseline.json", dict(scores=state["robustness_baseline"], rows=robust_rows))
                print(json.dumps(dict(stage=state["stage"], scores=state["robustness_baseline"])), flush=True)
        if stage == "C":
            state["stage"] = "seated_paired_baseline"
            write()
            baseline = evaluate(factory, model, stage, held)
            save_json(out / "seated_paired_baseline.json", baseline)
        if stage == "long":
            state["stage"] = "robustness_isolated"
            write()
            isolated = {key: counts(run_eval(factory, closed_loop(model), DEV[0], [4]*24, 1500, stress=key))
                        for key in ("nominal", "spring", "knee", "friction", "delay")}
            save_json(out / "isolated_stress.json", isolated)
        rate_cost = args.supported_rate_cost if stage == "A" else 0.
        stance_bonus = args.early_stance_bonus if stage == "A" else 0.
        brake_cost = args.bridge_hip_brake_cost if stage == "B" else 0.
        placement = args.transition_potential if stage != "A" else 0.
        seated_prefix = args.seated_prefix and stage == "B"
        bridge_coverage = args.bridge_coverage and stage == "B"
        stress = robustness_stress if args.robustness_b else ("combined" if stage == "long" else "light")
        env = FieldEnv(factory, worlds, args.seed + state["updates"], stage, bank,
                       stress=stress,
                       hip_margin_cost=args.hip_margin_cost, supported_rate_cost=rate_cost,
                       early_stance_bonus=stance_bonus, bridge_hip_brake_cost=brake_cost,
                       transition_potential=placement, seated_prefix=seated_prefix,
                       startup_focus=startup_base is not None, perturb_bridge=args.robustness_b,
                       bridge_coverage=bridge_coverage)
        if args.robustness_b:
            state["robustness_ranges"] = randomized_bridge_ranges(env)
        state.update(stage=stage, deadline_unix=time.time() + 60 * minutes, stage_updates=0)
        write()
        best, selected, promoted = None, None, False
        heat_samples, unchanged = 0, 0
        evaluation_interval = 360 if args.robustness_b else 900
        next_eval = time.time() + evaluation_interval if stage == "long" or args.robustness_b else None
        if stage == expected_stage and resume_rows is not None:
            best, selected = rank(stage, resume_rows), out / f"best_{stage}.pt"
        if args.robustness_b:
            best = bridge_robustness_rank(state["robustness_baseline"])
        if bridge_coverage and best is not None:
            best = (best[1], best[0], best[2], baseline_scores[1]["stand3"], *best[3:])
        if stage == "long":
            previous = evaluate(factory, model, stage, held)
            best = rank(stage, previous)
            selected = out / "best_C.pt"
        while benchmark or time.time() < state["deadline_unix"]:
            start = time.monotonic()
            batch = collect(env, model, args.steps, HORIZON[stage])
            active_steps = int(batch[7].sum())
            sampled = time.monotonic()
            loss = update(model, opt, batch, min(16384, max(2048, worlds // 4)), args.learning_rate)
            torch.cuda.synchronize()
            end = time.monotonic()
            del batch
            state["updates"] += 1
            state["stage_updates"] += 1
            state.update(gpu=gpu(), active_steps=active_steps, sampling_s=sampled-start, ppo_s=end-sampled,
                         effective_steps_s=active_steps / (end-start), loss=loss)
            if startup_base is not None:
                state["startup_sampling"] = startup_sampling(env)
            if wheel_robustness:
                state["wheel_stiction_training_triggers"] = env.stiction.trigger_count.sum(0).cpu().tolist()
            write()
            print(json.dumps({key: state[key] for key in ("stage","updates","active_steps","effective_steps_s","gpu","loss")}), flush=True)
            if benchmark:
                state.update(state="complete", reason="benchmark_update_finished")
                write()
                env.e.close()
                return
            payload = dict(model=model.state_dict(), optimizer=opt.state_dict(), run=state.copy(),
                           cpu_rng=torch.random.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                           env_rng=env.rng.get_state(), bundle_sha256=args.bundle_sha256,
                           plant_sha256=args.plant_sha256, contract="h723_160_six_motor_requests_v1")
            save_checkpoint(out / "latest.pt", payload)
            heat = state["gpu"].get("temperature_c", 0)
            heat_samples = heat_samples + 1 if heat >= 85 else 0
            if heat_samples >= 3 and worlds > args.thermal_fallback_worlds:
                env.e.close()
                del env
                torch.cuda.empty_cache()
                worlds = args.thermal_fallback_worlds
                env = FieldEnv(factory, worlds, args.seed + state["updates"], stage, bank,
                               stress=stress,
                               hip_margin_cost=args.hip_margin_cost, supported_rate_cost=rate_cost,
                               early_stance_bonus=stance_bonus, bridge_hip_brake_cost=brake_cost,
                               transition_potential=placement, seated_prefix=seated_prefix,
                               startup_focus=startup_base is not None, perturb_bridge=args.robustness_b,
                               bridge_coverage=bridge_coverage)
                state.update(worlds=worlds, thermal_fallback=True)
                heat_samples = 0
                write()
            due = time.time() >= next_eval if next_eval is not None else state["stage_updates"] % UPDATE_INTERVAL == 0
            if not due and time.time() < state["deadline_unix"]:
                continue
            state.update(evaluating=True)
            write()
            saved_rng = torch.cuda.get_rng_state()
            rows = evaluate(factory, model, stage, held)
            torch.cuda.set_rng_state(saved_rng)
            current = rank(stage, rows)
            is_promotion = promotion(stage, rows, anchor, baseline)
            evaluation = dict(stage=stage, update=state["updates"], scores=[counts(row) for row in rows], rank=current,
                              promoted=is_promotion)
            retained = True
            if bridge_coverage:
                scores = evaluation["scores"]
                current = (current[1], current[0], current[2], scores[1]["stand3"], *current[3:])
                retained = scores[0]["load1000"] >= 6 and scores[1]["load1000"] >= .90 * anchor
                evaluation.update(rank=current, retained=retained)
            if args.robustness_b:
                stressed = evaluate_bridge_robustness(factory, model, held, held_low, stress=robustness_stress)
                torch.cuda.set_rng_state(saved_rng)
                robust_scores = [counts(row) for row in stressed]
                current = bridge_robustness_rank(robust_scores)
                scores = evaluation["scores"]
                retained = (scores[1]["load1000"] >= .90 * baseline_scores[1]["load1000"]
                            and scores[1]["stand3"] >= baseline_scores[1]["stand3"] - 2
                            and scores[0]["load1000"] >= baseline_scores[0]["load1000"] - 1)
                evaluation.update(robustness_scores=robust_scores, retained=retained, rank=current,
                                  bridge_gate_met=is_promotion, promoted=False)
                if wheel_robustness:
                    evaluation["wheel_stiction"] = wheel_trigger_counts(stressed)
                is_promotion = False
                save_json(out / f"robustness_{state['updates']:05d}.json", dict(scores=robust_scores, rows=stressed))
            if stage == "A":
                evaluation["a_details"] = supported_a_details(rows[0], resume_rows[0] if resume_rows else None)
            if startup_base is not None:
                startup = evaluate_startup(factory, model, held_low)
                torch.cuda.set_rng_state(saved_rng)
                startup_keep = startup_retained(startup_base, startup, baseline_scores, evaluation["scores"])
                improved = startup_improved(startup_base, startup)
                evaluation.update(startup_scores=startup["scores"], startup_seats=startup["seats"],
                                  new_low=startup["low_scores"], startup_qualified=startup_keep and improved)
                save_json(out / f"startup_{state['updates']:05d}.json", startup)
                if args.startup_curriculum and args.robustness_b:
                    wheel_startup = evaluate_startup(factory, model, held_low, wheel=True)
                    torch.cuda.set_rng_state(saved_rng)
                    evaluation["wheel_startup_scores"] = wheel_startup["scores"]
                    evaluation["retained"] = retained = (retained and startup_keep and startup_lift_gate(startup)
                                                         and wheel_startup["scores"]["lift"] >= .90 * wheel_startup_base["scores"]["lift"])
                elif startup_keep and improved and startup_rank(startup) > startup_best:
                    startup_best = startup_rank(startup)
                    state["best_startup_update"] = state["updates"]
                    save_checkpoint(out / "best_startup.pt", payload)
                    unchanged = 0
                else:
                    unchanged += 1
                if args.startup_curriculum and not args.robustness_b:
                    evaluation["startup_lift_gate_met"] = startup_lift_gate(startup)
                    is_promotion = False
                    if startup_keep and promotion("B", rows, anchor, baseline) and startup_lift_gate(startup):
                        confirm = evaluate_startup(factory, model, held_low, confirmation=True)
                        torch.cuda.set_rng_state(saved_rng)
                        confirm_keep = all(after["load1000"] >= .90 * before["load1000"] for before, after in
                                           zip(confirmation_base["low_scores"], confirm["low_scores"], strict=True))
                        is_promotion = confirm_keep and startup_lift_gate(confirm)
                        evaluation["startup_confirmation"] = dict(scores=confirm["scores"], seats=confirm["seats"],
                                                                  low_scores=confirm["low_scores"], passed=is_promotion)
                        save_json(out / f"startup_confirmation_{state['updates']:05d}.json", confirm)
                    evaluation["promoted"] = is_promotion
            state["evaluations"].append(evaluation)
            state["evaluating"] = False
            save_json(out / f"evaluation_{stage}_{state['updates']:05d}.json", dict(evaluation, rows=rows))
            print(json.dumps(evaluation), flush=True)
            if retained and (best is None or current > best or is_promotion):
                best, selected = current, out / f"best_{stage}.pt"
                save_checkpoint(selected, payload)
                state["best"] = dict(stage=stage, update=state["updates"], scores=evaluation["scores"],
                                     checkpoint=selected.name)
                if args.robustness_b:
                    state["best"]["robustness_scores"] = evaluation["robustness_scores"]
                if startup_base is None:
                    unchanged = 0
            elif startup_base is None:
                unchanged += 1
            write()
            if args.robustness_b:
                next_eval = time.time() + evaluation_interval
                continue
            if startup_base is not None:
                if args.startup_curriculum and is_promotion:
                    save_checkpoint(out / "qualified_startup_B.pt", payload)
                    if args.bridge_augment is None:
                        promoted = True
                        startup_base = None
                        break
                    state.update(state="complete", reason="startup_bridge_gate_met", deadline_unix=None,
                                 qualified_checkpoint="qualified_startup_B.pt", qualified_update=state["updates"])
                    write()
                    env.e.close()
                    return
                if not args.startup_curriculum and unchanged >= 2:
                    state.update(state="stopped", reason="startup_no_repeatable_progress")
                    write()
                    env.e.close()
                    return
                continue
            if is_promotion:
                promoted = True
                if stage == "A":
                    anchor = counts(rows[0])["load1000"]
                break
            if stage == "long":
                next_eval += 900
                if unchanged >= 2:
                    break
        env.e.close()
        del env
        torch.cuda.empty_cache()
        if selected is not None:
            saved = torch.load(selected, weights_only=True, map_location="cuda")
            model.load_state_dict(saved["model"])
            opt.load_state_dict(saved["optimizer"])
        if args.robustness_b:
            state.update(stage="bridge_robustness_final", deadline_unix=None, evaluating=True)
            write()
            seeds = (291661, 291667)
            chosen = evaluate_bridge_robustness(factory, model, held, held_low, seeds=seeds, stress=robustness_stress)
            initial = torch.load(args.resume_b, weights_only=True, map_location="cuda")
            model.load_state_dict(initial["model"])
            parent = evaluate_bridge_robustness(factory, model, held, held_low, seeds=seeds, stress=robustness_stress)
            final = dict(update=state["best"]["update"], seeds=seeds, parent=[counts(row) for row in parent],
                         selected=[counts(row) for row in chosen])
            if wheel_robustness:
                final.update(parent_stiction=wheel_trigger_counts(parent), selected_stiction=wheel_trigger_counts(chosen))
            if args.startup_curriculum:
                final["parent_startup"] = evaluate_startup(factory, model, held_low, confirmation=True, wheel=True)["scores"]
                model.load_state_dict(torch.load(out / "best_B.pt", weights_only=True, map_location="cuda")["model"])
                final["selected_startup"] = evaluate_startup(factory, model, held_low, confirmation=True, wheel=True)["scores"]
            save_json(out / "robustness_final.json", dict(final, parent_rows=parent, rows=chosen))
            state.update(state="complete", evaluating=False, reason="bridge_robustness_budget_finished",
                         robustness_final=final)
            write()
            return
        if stage == "C" and promoted and args.stop_after_c:
            state.update(state="complete", reason="transfer_c_promotion_met", deadline_unix=None)
            write()
            return
        if startup_base is not None:
            state.update(state="stopped" if args.startup_curriculum else "complete",
                         reason="startup_bridge_gate_not_met" if args.startup_curriculum else "startup_specialist_budget_finished",
                         deadline_unix=None)
            write()
            return
        if stage != "long" and not promoted:
            state.update(state="stopped", reason=f"{stage}_promotion_not_met", stage=stage, evaluating=False)
            write()
            kind = [0, 1] * 24 if stage == "A" else ([2, 3] * 24 if stage == "B" else [4] * 72)
            trace = out / "stopped_candidate_trace.pt"
            run_eval(factory, closed_loop(model), DEV[0], kind, HORIZON[stage], bank=held, trace=trace)
            return
    state.update(stage="independent_300", deadline_unix=None, evaluating=True)
    write()
    rows = run_eval(factory, closed_loop(model), HELD, [4] * 300, 1500, stress="final")
    result = dict(total=counts(rows), by_seat=[counts(rows, range(i, 300, 3)) for i in range(3)],
                  difficult=counts(rows, (i for i in range(300) if (i // 3) % 5 == 0)), rows=rows)
    save_json(out / "independent_300.json", result)
    state.update(state="complete", evaluating=False, independent_300=result["total"])
    write()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("check", "benchmark", "train"), default="train")
    parser.add_argument("--worlds", type=int, default=2048)
    parser.add_argument("--thermal-fallback-worlds", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=8e-5)
    parser.add_argument("--seed", type=int, default=281201)
    parser.add_argument("--resume-a", type=Path)
    parser.add_argument("--resume-b", type=Path)
    parser.add_argument("--bridge-bank", type=Path)
    parser.add_argument("--transfer-recapture-b", action="store_true")
    parser.add_argument("--bridge-donor", type=Path)
    parser.add_argument("--bridge-augment", type=Path)
    parser.add_argument("--transition-potential", type=float, default=0.)
    parser.add_argument("--seated-prefix", action="store_true")
    parser.add_argument("--robustness-b", action="store_true")
    parser.add_argument("--wheel-stiction-profile", type=Path)
    parser.add_argument("--bridge-coverage", action="store_true")
    parser.add_argument("--startup-alternate", type=Path)
    parser.add_argument("--startup-curriculum", action="store_true")
    parser.add_argument("--b-anchor-load", type=int, default=48)
    parser.add_argument("--resume-evaluation", type=Path)
    parser.add_argument("--a-minutes", type=int, default=20)
    parser.add_argument("--b-minutes", type=int, default=25)
    parser.add_argument("--c-minutes", type=int, default=30)
    parser.add_argument("--stop-after-c", action="store_true")
    parser.add_argument("--hip-margin-cost", type=float, default=0.)
    parser.add_argument("--supported-rate-cost", type=float, default=0.)
    parser.add_argument("--early-stance-bonus", type=float, default=0.)
    parser.add_argument("--bridge-hip-brake-cost", type=float, default=0.)
    parser.add_argument("--bridge-recovery-mix", type=float, default=0.)
    args = parser.parse_args()
    if args.bridge_coverage and not (args.resume_b and args.bridge_bank and args.bridge_augment
                                     and not args.robustness_b and not args.startup_alternate):
        parser.error("--bridge-coverage needs B training with separated transition snapshots")
    if args.c_minutes <= 0 or args.thermal_fallback_worlds <= 0:
        parser.error("C budget and thermal fallback worlds must be positive")
    if args.robustness_b and (not (args.resume_b and args.bridge_bank and args.bridge_augment)
                              or args.startup_alternate or args.mode != "train"):
        parser.error("--robustness-b requires B training with a checkpoint and both snapshot banks")
    if args.wheel_stiction_profile and not args.robustness_b:
        parser.error("--wheel-stiction-profile requires --robustness-b")
    if args.startup_curriculum:
        has_bank = args.transfer_recapture_b or args.bridge_bank
        if (not args.resume_b or not has_bank or args.startup_alternate or args.bridge_coverage
                or args.mode != "train" or (args.robustness_b and not args.wheel_stiction_profile)):
            parser.error("Startup curriculum requires a B checkpoint and new or existing snapshot banks")
    if not 1e-5 <= args.learning_rate <= 8e-5:
        parser.error("--learning-rate must be between 1e-5 and 8e-5")
    if args.startup_alternate and not (args.resume_b and args.bridge_bank and args.bridge_augment):
        parser.error("--startup-alternate requires the B checkpoint and both snapshot banks")
    if args.resume_evaluation is not None and args.resume_a is None:
        parser.error("--resume-evaluation requires --resume-a")
    if args.resume_b and (args.resume_a or bool(args.bridge_bank) == args.transfer_recapture_b):
        parser.error("--resume-b needs exactly one of --bridge-bank and --transfer-recapture-b")
    if args.transfer_recapture_b and not args.resume_b:
        parser.error("--transfer-recapture-b requires --resume-b")
    if args.bridge_donor and not args.transfer_recapture_b:
        parser.error("--bridge-donor requires --transfer-recapture-b")
    if args.bridge_augment and not (args.resume_b and args.bridge_bank):
        parser.error("--bridge-augment requires --resume-b and --bridge-bank")
    if not 0. <= args.transition_potential <= 2.:
        parser.error("--transition-potential must be between 0 and 2")
    if args.b_minutes <= 0 or not 1 <= args.b_anchor_load <= 48 or not 0. <= args.bridge_hip_brake_cost <= .05:
        parser.error("Invalid B budget, A anchor support count, or hip braking reward")
    if not 0. <= args.bridge_recovery_mix < 1.:
        parser.error("Bridge recovery mix must be in [0, 1)")
    if args.a_minutes <= 0 or not 0. <= args.supported_rate_cost <= .016:
        parser.error("A budget must be positive and the supported rate cost must be in [0, .016]")
    if not 0. <= args.early_stance_bonus <= .02:
        parser.error("Early stance bonus must be in [0, .02]")
    plant = (args.inputs / "wheel_plant.json").read_bytes()
    stiction = None
    if args.wheel_stiction_profile:
        profile = json.loads(args.wheel_stiction_profile.read_bytes())
        stiction = profile.pop("wheel_stiction", None)
        if not stiction or profile != json.loads(plant):
            parser.error("The wheel profile must add stiction to the same validated base plant")
    args.out.mkdir(parents=True, exist_ok=False)
    args.plant_sha256 = hashlib.sha256(plant).hexdigest()
    from full_env import HASH
    args.bundle_sha256 = HASH
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.set_float32_matmul_precision("high")
    factory = setup(args.inputs, args.out, wheel_stiction=stiction)
    if args.mode == "check":
        check(factory, args.out, plant_sha256=args.plant_sha256)
    else:
        train(args, factory)


if __name__ == "__main__":
    main()
