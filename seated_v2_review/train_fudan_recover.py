"""Train and freeze-review a fresh first-recover policy on the local GPU."""

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import time
import traceback

import torch

from board_field_env import FieldEnv, setup
from fudan_recover import HORIZON, ROLLOUT_OUTCOMES, WEIGHTS, WINDOW, WORLD_COUNT
from fudan_recover import RecoverEnv, RecoverInference, RecoverPolicy
from fudan_recover import collect, leg_vectors, log_probability, reward_terms, update
from train_board_field import new_policy, report, save_checkpoint
from train_pure_rl import save_json
from wheel_catch_sync import WheelCatchSync


ROOT = Path(__file__).resolve().parent
AUDIT = ROOT / "results/right_knee_audit_1202"
INPUTS = AUDIT / "contact/warp_hip_damping/no_extra_drag_with142/inputs"
PARENT = ROOT / "results/right_knee_phase_coordination_1201/loaded_fudan_sync_3h_1202/final.pt"
PHYSICS = "b9047928835fa5a90c629601dc31fdb1eb2f6e7e40cbd720dc38bc5424a618bd"
STARTS = "72339472b6eb75740bc8ddacb5743fb2b7c81902fd059b0d35e9a76165b9ff37"
PARENT_HASH = "89c9ee92a1366f9f407ee6f955b838552660d77c236b425e26d3e96272c7b030"
TRAIN = 630011
DEVELOPMENT = (630301, 630307)
HOLDOUT = 630401
ROUND_SECONDS = 1800


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def status(root, **values):
    data = dict(last_write=time.time(), worlds=WORLD_COUNT, **values)
    save_json(root / "status.json", data)
    print({k: v for k, v in data.items() if k not in ("reward", "latest")}, flush=True)


def cleanup(env):
    env.e.close()
    del env
    gc.collect()
    torch.cuda.empty_cache()


def counters(env):
    fields = ("flags", "duration", "longest", "elapsed", "support_steps", "fast_support_steps",
              "lifted", "was_loaded", "past_belly", "recontact", "failed", "done", "reason",
              "peak", "saturation", "first", "longest_stance_start", "actions_taken", "early_actions",
              "stress_group")
    return {key: getattr(env, key) for key in fields}


def checkpoint(path, policy, optimizers, env, manifest, update_no, spent, *, training):
    payload = dict(model=policy.state_dict(), optimizers=[o.state_dict() for o in optimizers],
                   manifest=manifest, update=update_no, training_s=spent)
    if training:
        payload.update(environment=env.capture(env.ids), counters=counters(env),
                       rng=env.rng.get_state(), plant_rng=env.e.random.get_state(),
                       cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state())
    save_checkpoint(path, payload)


def restore(path, policy, optimizers, env, manifest, *, new_distribution=False):
    saved = torch.load(path, map_location="cuda", weights_only=True)
    if saved["manifest"] != manifest:
        raise ValueError("Resume checkpoint belongs to a different physics, source or observation contract")
    policy.load_recover_state(saved["model"])
    for opt, state in zip(optimizers, saved["optimizers"], strict=True):
        opt.load_state_dict(state)
    env.rng.set_state(saved["rng"].cpu())
    env.e.random.set_state(saved["plant_rng"].cpu())
    torch.set_rng_state(saved["cpu_rng"].cpu())
    torch.cuda.set_rng_state(saved["cuda_rng"].cpu())
    for key, value in counters(env).items():
        value.copy_(saved["counters"][key])
    if new_distribution:
        env.reset(env.ids)
    else:
        env.restore(env.ids, saved["environment"], env.ids)
    return saved["update"], saved["training_s"]


def objective(row, indices):
    return dict(
        n=len(indices), lift=sum(row["lift"][i] for i in indices),
        knee10=sum(row["knee10_ms"][i] >= 0 for i in indices),
        median_right_flex_deg=round(float(torch.tensor([row["right_flex_deg"][i] for i in indices]).median()), 2),
        wrong_way=sum(row["wrong_way"][i] for i in indices),
        sync50=sum(row["sync_ms"][i] >= 50 for i in indices),
        sync100=sum(row["sync_ms"][i] >= 100 for i in indices),
        sync200=sum(row["sync_ms"][i] >= 200 for i in indices),
        sync300=sum(row["sync_ms"][i] >= 300 for i in indices),
        low100=sum(row["low_ms"][i] >= 100 for i in indices),
        high1000=sum(row["support_ms"][i] >= 1000 for i in indices),
        stand3=sum(row["upright_ms"][i] >= 3000 for i in indices),
        stand10=sum(row["upright_ms"][i] >= 10000 for i in indices),
        hip_stop=sum(bool(row["stop_bits"][i] & 1) for i in indices),
        recontact=sum(row["recontact"][i] for i in indices))


def rank(row):
    terms = ("stand10", "stand3", "high1000", "sync200", "sync100", "sync50", "lift")
    by_seat = [seat for batch in row for seat in batch["seats"]]
    return tuple(sum(batch["totals"][key] for batch in row) for key in terms) + min(
        tuple(seat[key] for key in terms) for seat in by_seat)


def apply_seated_offsets(env, ids, offset):
    """Apply sampled pose differences to selected seated starts."""
    e = env.e
    roll, pitch = (offset[:, :2] * .5).unbind(1)
    cr, sr, cp, sp = roll.cos(), roll.sin(), pitch.cos(), pitch.sin()
    rw, rx, ry, rz = cr*cp, sr*cp, cr*sp, -(sr*sp)
    w, x, y, z = e.qpos[ids, 3:7].unbind(1)
    pose = torch.stack((w*rw-x*rx-y*ry-z*rz, w*rx+x*rw+y*rz-z*ry,
                        w*ry-x*rz+y*rw+z*rx, w*rz+x*ry-y*rx+z*rw), 1)
    e.qpos[ids, 3:7] = pose
    e.qpos[ids[:, None], [7, 8, 10, 11]] += offset[:, 2:6]
    e.qpos[ids, 2] = e.terrain_z[ids] - e._belly_floor_offset(env.rotation(pose)[:, 2])
    e.observer.last_q[ids] = e.wheel_plant.board_view(e.qpos[:, 7:])[ids]
    env.history[ids] = env.frame()[ids,None]


def vary_seated_starts(env, seed, second_seed):
    """Use small seeded start-angle differences within each measured pose family."""
    chunks = (seed,) if second_seed is None else (seed, second_seed)
    block = env.n // len(chunks)
    offset = torch.cat([
        (torch.rand((block, 6), device=env.device,
                    generator=torch.Generator(device=env.device).manual_seed(s)) * 2. - 1.)
        * math.radians(.15)
        for s in chunks
    ])
    apply_seated_offsets(env,torch.arange(env.n,device=env.device),offset)
    return offset.rad2deg().cpu().tolist()


@torch.no_grad()
def review(factory, policy, seed, n, *, baseline=False, standing=False, perturb="nominal",
           trace_path=None, fixed_tape=None, second_seed=None, contact_heights_mm=(), reference_trace=None):
    if second_seed is not None:
        n *= 2
    kinds = torch.arange(n, device="cuda") % 2 if standing else None
    if baseline:
        env = FieldEnv(factory, n, seed, "A", None, kind=kinds, course=(0, 0, 0, 0, 100),
                       stress="nominal")
    else:
        env = RecoverEnv(factory, n, seed, kinds=kinds, perturb=perturb)
    offsets = None if standing else vary_seated_starts(env, seed, second_seed)
    env.forward()
    e = env.e
    sync = WheelCatchSync(env)
    onset = e.qpos[:, 8].clone()
    knee10 = torch.full_like(env.seat, -1)
    peak = torch.zeros_like(onset)
    peak_load = torch.zeros_like(e.qpos[:, :2])
    touchdown = torch.full_like(peak_load, -1, dtype=torch.long)
    if contact_heights_mm:
        contact_heights = e.tensor(contact_heights_mm) * .001
        at_height = torch.zeros((n, len(contact_heights_mm)), device=env.device, dtype=torch.long)
        longest_at_height = torch.zeros_like(at_height)
    trace = []
    diagnostic = reference_trace[0](env) if reference_trace is not None else None
    for i in range(HORIZON + 160):
        enabled = (e.phase != 0) & ~env.done
        recording = diagnostic is not None and i < 320
        if recording:
            diagnostic.before(enabled)
        starting = enabled & (env.elapsed == 0)
        onset.copy_(torch.where(starting, e.qpos[:, 8], onset))
        if fixed_tape is not None:
            action = fixed_tape[env.elapsed.clamp_max(len(fixed_tape) - 1)]
        elif baseline:
            action = policy.actor(env.history.flatten(1).half().float())[0].tanh()
        else:
            action = policy.targets(policy(env.history[:, -1], env.history.flatten(1)))
        _, ended, _ = env.step(action, HORIZON)
        active = enabled & ~ended
        flex = (onset - e.qpos[:, 8]).rad2deg()
        peak.copy_(torch.maximum(peak, torch.where(active, flex, 0.)))
        knee10.copy_(torch.where(active & (knee10 < 0) & (flex >= 10.), env.elapsed * 10, knee10))
        wheel, belly, other = e._contact_values()
        height = e._clearance()
        if recording:
            diagnostic.after(active, wheel, belly, other, height)
        valid = active & ~belly & ~other & (height >= .015)
        sync.step(active, valid & (wheel.amin(1) >= .12) & (wheel.sum(1) >= .55), wheel, height)
        if contact_heights_mm:
            holding = active & ~belly & ~other & (wheel.amin(1) >= .12) & (wheel.sum(1) >= .55)
            supported = holding[:, None] & (height[:, None] >= contact_heights)
            at_height = torch.where(supported, at_height + 1, 0)
            longest_at_height = torch.maximum(longest_at_height, at_height)
        current = active[:, None] & (wheel >= .12) & ~belly[:, None]
        touchdown.copy_(torch.where(current & (touchdown < 0), env.elapsed[:, None] * 10, touchdown))
        peak_load.copy_(torch.maximum(peak_load, torch.where(active[:, None], wheel, 0.)))
        if trace_path is not None:
            ctrl = e.coordination_target_controller
            requested = action * e.cap if baseline else ctrl.requested
            target = torch.zeros_like(action) if baseline else ctrl.target
            executed = e.motor_response.value if baseline else ctrl.motor
            trace.append(torch.cat((env.elapsed[:, None], active[:, None], e.qpos, e.qvel,
                                    wheel, height[:, None], belly[:, None], action, target,
                                    requested, e.drive, executed), dim=1))
        if i % 8 == 7 and bool(env.done.all()):
            break
    if not bool(env.done.all()):
        raise RuntimeError("Evaluation did not finish every trajectory")
    row = report(env)
    row.update(sync_ms=((sync.longest - 1).clamp_min(0)*10).cpu().tolist(),
               wrong_way=sync.wrong_way_catch.cpu().tolist(), right_flex_deg=peak.cpu().tolist(),
               knee10_ms=knee10.cpu().tolist(), touchdown_ms=touchdown.cpu().tolist(),
               peak_wheel_load=peak_load.cpu().tolist())
    if offsets is not None:
        row["start_angle_offset_deg"] = offsets
    if contact_heights_mm:
        for index, mm in enumerate(contact_heights_mm):
            row[f"hold_{mm}mm_ms"] = ((longest_at_height[:, index] - 1).clamp_min(0) * 10).cpu().tolist()
    if diagnostic is not None:
        save_checkpoint(reference_trace[1], dict(seed=seed, second_seed=second_seed, **diagnostic.summary()))
    if trace:
        scores = list(zip(row["upright_ms"], row["support_ms"], row["sync_ms"],
                          row["lift"], row["right_flex_deg"], strict=True))
        order = [max(range(n), key=scores.__getitem__), min(range(n), key=scores.__getitem__)]
        save_checkpoint(trace_path, dict(index=order, seed=seed, samples=torch.stack(
            [t[order] for t in trace]).cpu(), fields=("elapsed", "active", "qpos[13]", "qvel[12]",
            "wheel_load[2]", "clearance", "belly", "policy_action[6]", "limited_target[6]",
            "PD_request[6]", "submitted[6]", "executed[6]")))
    cleanup(env)
    def summary(result, label):
        seats = result["seat"]
        return dict(seed=label, perturb=perturb, totals=objective(result, list(range(len(seats)))),
                    seats=[objective(result, [i for i, tag in enumerate(seats) if tag == seat])
                           for seat in range(3)], cases=result)
    if second_seed is not None:
        first, second = ({key: value[lo:hi] if isinstance(value, list) else value
                          for key, value in row.items()}
                         for lo, hi in ((0, n // 2), (n // 2, n)))
        return [summary(first, seed), summary(second, second_seed)]
    return summary(row, seed)


@torch.no_grad()
def authority(factory, *, broad=False):
    amplitudes = torch.tensor([-.1, -.25, -.5, -.75, -1., 0., .25, .5, .75, 1.], device="cuda")
    if broad:
        amplitudes = torch.cat((amplitudes, amplitudes.new_tensor([-2., -1.5, 1.5, 2.])))
    choices = torch.cartesian_prod(amplitudes, amplitudes, amplitudes.new_tensor([0., -.5, .5]))
    commands = torch.zeros((len(choices), 6), device="cuda")
    commands[:, 3:5] = choices[:, :2]
    commands[:, [0, 1]] = -choices[:, :2]
    commands[:, [2, 5]] = choices[:, 2:3]
    single = torch.eye(6, device="cuda").repeat(6, 1) * commands.new_tensor(
        [-1., -.5, -.25, .25, .5, 1.]).repeat_interleave(6)[:, None]
    commands = torch.cat((torch.zeros_like(single[:1]), single, commands)).repeat_interleave(3, dim=0)
    env = RecoverEnv(factory, len(commands), TRAIN + 80)
    e = env.e
    env.forward()
    reference_q = e.qpos[:, 8].clone()
    reference_belly = e.contacts.data.net_forces_w[:, e.belly_contact, 2].clone()
    peak = torch.zeros_like(reference_q)
    unload = peak.clone()
    simultaneous = env.done.clone()
    test_target = None
    test_request = None
    for index in range(190):
        active = (e.phase > 0) & ~env.done
        beginning = active & (env.elapsed == 0)
        reference_q.copy_(torch.where(beginning, e.qpos[:, 8], reference_q))
        belly_before = e.contacts.data.net_forces_w[:, e.belly_contact, 2]
        reference_belly.copy_(torch.where(beginning, belly_before, reference_belly))
        command = torch.where((env.elapsed < 60)[:, None], commands, 0.)
        _, ended, _ = env.step(command, 150)
        flex = (reference_q - e.qpos[:, 8]).rad2deg()
        belly = e.contacts.data.net_forces_w[:, e.belly_contact, 2]
        released = ((reference_belly - belly) / e.weight).clamp_min(0.)
        active &= ~ended & (env.elapsed <= 60)
        peak.copy_(torch.maximum(peak, torch.where(active, flex, 0.)))
        unload.copy_(torch.maximum(unload, torch.where(active, released, 0.)))
        simultaneous |= active & (flex >= 5.) & (released >= .03)
        if index == 110:
            test_target = e.coordination_target_controller.target[:21].cpu().tolist()
            test_request = e.coordination_target_controller.requested[:21].cpu().tolist()
    evidence = []
    for seat in range(3):
        ids = (env.seat == seat).nonzero().flatten()
        success = ids[simultaneous[ids]]
        i = int(ids[peak[ids].argmax()])
        evidence.append(dict(seat=seat, accepted=len(success), peak_right_flex_deg=float(peak[i]),
                             unload_fraction_at_best_peak=float(unload[i]), best_action=commands[i].cpu().tolist(),
                             accepted_action=commands[success[0]].cpu().tolist() if len(success) else None))
    cleanup(env)
    return dict(passed=sum(r["accepted"] > 0 for r in evidence) >= 2, by_seat=evidence,
                target_examples=test_target, request_examples=test_request)


def validate_reward():
    zero = torch.zeros((4, 6))
    height = torch.tensor([.15, .27, .27, .35])
    v = zero[:, :3].clone()
    v[1, 2] = .6
    g = v * 0.
    g[1, 0] = .4
    raw = reward_terms(v, v*0., g, height, .35, zero, zero, zero, zero, zero, zero,
                       height*0., zero[:, :4])
    result = (raw * torch.tensor(list(WEIGHTS.values()))*.01).clamp(-.01, .01).sum(1)
    if not all(result[-1] > result[:3]):
        raise RuntimeError("Stable standing fails the reward fixture")
    return result.tolist()


def preflight(factory, root, manifest):
    status(root, stage="control_scan")
    scanned = authority(factory)
    save_json(root / "authority.json", scanned)
    if not scanned["passed"]:
        status(root, stage="control_scan", scan="extended")
        scanned = authority(factory, broad=True)
        save_json(root / "authority_extended.json", scanned)
    if not scanned["passed"]:
        raise RuntimeError("No safe flexion and simultaneous belly unloading in at least two seated templates")
    status(root, stage="ppo_preflight")
    rewards = validate_reward()
    env = RecoverEnv(factory, WORLD_COUNT, TRAIN, stagger=True)
    policy = RecoverPolicy().cuda()
    optim = policy.optimizers()
    with torch.no_grad():
        for _ in range(160):
            env.step(torch.zeros_like(env.zero))
            if bool(((env.e.phase > 0) | env.done).all()):
                break
        if not bool((env.e.phase > 0).any()):
            raise RuntimeError("No valid enabled seated worlds")
        sample_path = root / "preflight_resume.pt"
        checkpoint(sample_path, policy, optim, env, manifest, 0, 0., training=True)
        for _ in range(10):
            env.step(torch.zeros_like(env.zero))
        expected = env.e.qpos.clone()
        restore(sample_path, policy, optim, env, manifest)
        for _ in range(10):
            env.step(torch.zeros_like(env.zero))
        replay_error = (env.e.qpos - expected).abs().max().item()
        if replay_error > 2e-5:
            raise RuntimeError(f"Snapshot changes fixed-action replay by {replay_error:g}")
        restore(sample_path, policy, optim, env, manifest)
        start = time.monotonic()
        data, std, _ = collect(env, policy)
        obs, history, states, action, _, old_log, *_ = data
        ratio = ((log_probability(action, policy(obs, history), std) - old_log).exp() - 1.).abs().max().item()
        if states.shape[1] != 141 or ratio > 2e-4:
            raise RuntimeError(f"Incorrect observation shape or PPO probability ratio: {ratio}")
    result = update(policy, optim, data, std)
    if result is None:
        raise RuntimeError("Insufficient active samples in preflight")
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    sample_count = len(obs)
    memory = torch.cuda.max_memory_allocated() / 2**20
    cleanup(env)
    del data, optim, policy, env
    save_json(root / "preflight.json", dict(passed=True, reward_fixture=rewards, accepted_scan=scanned,
              observation=[25, 125, 141], probability_error=ratio, replay_error=replay_error,
              active_samples=sample_count, effective_steps_s=sample_count / elapsed, max_tensor_mib=memory,
              seconds=elapsed, worlds=WORLD_COUNT, policy_ms=10, pd_ms=2, integration_ms=.5, ppo=result))


def freeze(factory, root, policy, number, label, round_no):
    status(root, stage="evaluating", round=round_no, update=number,
           evaluation=f"{label} · 两批各 72 条正在复评")
    finished = review(factory, policy, DEVELOPMENT[0], 72, second_seed=DEVELOPMENT[1])
    save_json(root / f"{label}.json", finished)
    return finished


def load_policy(path):
    policy = RecoverPolicy().cuda()
    policy.load_recover_state(torch.load(path, map_location="cuda", weights_only=True)["model"])
    return policy


def run(root, mode, rounds, *, from_round=None, exploration_floor=1e-4,
        exploration_init=None, bounded=False, warmstart_path=None):
    starting = time.time()
    for path, expected in ((INPUTS / "wheel_plant.json", PHYSICS), (INPUTS / "starts.json", STARTS), (PARENT, PARENT_HASH)):
        if digest(path) != expected:
            raise ValueError(f"Frozen input changed: {path}")
    factory = setup(INPUTS, root)
    manifest = dict(physics=PHYSICS, starts=STARTS, parent=PARENT_HASH, worlds=WORLD_COUNT,
                    observation=[25, 125, 141], weights=WEIGHTS,
                    exploration_floor=exploration_floor, exploration_init=exploration_init,
                    bounded_targets=bounded,
                    transfer=digest(from_round) if from_round else None,
                    warmstart=digest(warmstart_path) if warmstart_path else None,
                    sources={p.name: digest(p) for p in (Path(__file__), ROOT / "fudan_recover.py",
                                                       ROOT / "board_field_env.py")})
    save_json(root / "manifest.json", manifest)
    transfer = None
    warmstart = None
    if from_round is not None:
        source_round = int(from_round.stem.removeprefix("round_"))
        transfer = torch.load(from_round, map_location="cpu", weights_only=True)
        for key in ("physics", "starts", "parent", "worlds", "observation", "weights"):
            if transfer["manifest"][key] != manifest[key]:
                raise ValueError(f"Exploration transfer changes the {key} contract")
        prior = from_round.parent
        preflight = json.loads((prior / "preflight.json").read_bytes())
        if not preflight.get("passed") or not (prior / f"round_{source_round:02d}.json").is_file():
            raise ValueError("Exploration restart needs a completed and evaluated checkpoint")
        preflight["reused_from"] = str(prior)
        save_json(root / "preflight.json", preflight)
    if warmstart_path is not None:
        warmstart = torch.load(warmstart_path, map_location="cpu", weights_only=True)
        if any(warmstart["manifest"][key] != manifest[key] for key in
               ("physics", "starts", "parent", "worlds", "observation", "weights")):
            raise ValueError("Warm-start policy uses a different training contract")
    if mode == "preflight":
        preflight(factory, root, manifest)
        status(root, stage="preflight_complete")
        return
    if not (root / "preflight.json").is_file():
        preflight(factory, root, manifest)
    progress_file = root / "progress.json"
    resumed = root / "resume.pt"
    progress = dict(round=0, best_round=0, mode="nominal", short=False, stagnant=0, baseline=None,
                    best=None, progress_reason="fresh Fudan initialization")
    if progress_file.exists():
        progress.update(json.loads(progress_file.read_bytes()))
    elif transfer is not None:
        summaries = ["initial.json", "baseline_1029.json"] + [
            f"round_{i:02d}.json" for i in range(1, source_round + 1)]
        for name in summaries:
            save_json(root / name, json.loads((prior / name).read_bytes()))
        initial = json.loads((root / "initial.json").read_bytes())
        completed = json.loads((root / f"round_{source_round:02d}.json").read_bytes())
        previous = json.loads((prior / "progress.json").read_bytes())
        save_checkpoint(root / "initial.pt", torch.load(prior / "initial.pt", map_location="cpu",
                                                        weights_only=True))
        save_checkpoint(root / f"round_{source_round:02d}.pt", transfer)
        winner = prior / "best.pt"
        if not winner.is_file():
            winner = prior / "initial.pt"
        save_checkpoint(root / "best.pt", torch.load(winner, map_location="cpu", weights_only=True))
        reason = ("与第二轮共用 #125 起点，将探索平滑映射到可执行目标范围" if bounded
                  else "从首轮冻结权重重开第二轮，只提高探索标准差")
        progress.update(round=source_round, baseline=initial, last=completed,
                        best=previous["best"], best_round=previous["best_round"], short=False,
                        progress_reason=reason)
        save_json(progress_file, progress)
    torch.manual_seed(TRAIN)
    policy = RecoverPolicy().cuda()
    optim = policy.optimizers()
    if progress["baseline"] is None:
        status(root, stage="evaluating", round=0, evaluation="Fudan #0 and #1029 direct baseline")
        checkpoint(root / "initial.pt", policy, optim, None, manifest, 0, 0., training=False)
        current = freeze(factory, root, policy, 0, "initial", 0)
        reference = new_policy()
        legacy = torch.load(PARENT, map_location="cuda", weights_only=True)
        reference.load_state_dict(legacy["model"])
        baseline = review(factory, reference, DEVELOPMENT[0], 72, baseline=True, second_seed=DEVELOPMENT[1])
        save_json(root / "baseline_1029.json", baseline)
        del reference, legacy
        progress.update(best=current, baseline=current, last=current)
        save_json(progress_file, progress)
    for round_no in range(progress["round"] + 1, rounds + 1):
        if mode == "evaluate":
            break
        env = RecoverEnv(factory, WORLD_COUNT, TRAIN, short=progress["short"],
                         perturb=progress["mode"], stagger=True)
        number, spent = 0, 0.
        if resumed.is_file():
            decision = progress.get("distribution_changed", False) or not (root / "checkpoint_runtime.json").is_file()
            number, spent = restore(resumed, policy, optim, env, manifest, new_distribution=decision)
            if progress.get("distribution_changed"):
                winner = torch.load(root / "best.pt", map_location="cuda", weights_only=True)
                policy.load_recover_state(winner["model"])
                for opt, state in zip(optim, winner["optimizers"], strict=True):
                    opt.load_state_dict(state)
                del winner
        elif transfer is not None and round_no == source_round + 1:
            weights = transfer if warmstart is None else warmstart
            policy.load_recover_state(weights["model"])
            for opt, state in zip(optim, weights["optimizers"], strict=True):
                opt.load_state_dict(state)
            optim[0].state.pop(policy.std, None)
            with torch.no_grad():
                policy.std.fill_(exploration_init)
            number, spent = transfer["update"], transfer["training_s"]
        elif round_no != 1:
            raise RuntimeError("Missing full checkpoint for continuation")
        if bounded:
            policy.set_action_range(env.e.coordination_target_controller)
        with torch.no_grad():
            policy.std.clamp_min_(exploration_floor)
        checkpoint_clock = progress.get("round_start_s", spent)
        if progress.get("in_progress_round") != round_no:
            checkpoint_clock = spent
        progress.update(in_progress_round=round_no, round_start_s=checkpoint_clock,
                        distribution_changed=False)
        save_json(progress_file, progress)
        save_json(root / "checkpoint_runtime.json", dict(round=round_no))
        initial_round_wall = time.time()
        status(root, stage="training", round=round_no, update=number, training_s=spent,
               mode=progress["mode"], short=progress["short"], reason=progress["progress_reason"],
               exploration_floor=exploration_floor, bounded_targets=bounded,
               std=policy.std.detach().cpu().tolist(),
               round_s=spent-checkpoint_clock, eta=initial_round_wall+ROUND_SECONDS-(spent-checkpoint_clock))
        next_checkpoint = spent + 300
        round_active = 0
        sampled = torch.zeros(len(ROLLOUT_OUTCOMES), device=env.device, dtype=torch.long)
        initial_early = int(env.early_actions.sum())
        while spent - checkpoint_clock < ROUND_SECONDS:
            step_start = time.monotonic()
            data, std, totals = collect(env, policy)
            if bounded and not (root / "bounded_preflight.json").exists() and len(data[0]) >= 256:
                with torch.no_grad():
                    obs, history, _, action, _, saved_log, *_ = (t[:256] for t in data)
                    ratio = ((log_probability(action, policy(obs, history), std)
                              - saved_log).exp() - 1.).abs().max().item()
                    limited = policy.targets(action)
                    lower, upper = policy.action_limits.unbind()
                    if ratio > 2e-4 or bool(((limited < lower - 1e-6) | (limited > upper + 1e-6)).any()):
                        raise RuntimeError("Bounded policy rollout violated its likelihood or target range")
                    save_json(root / "bounded_preflight.json", dict(probability_error=ratio,
                              limits=policy.action_limits.cpu().tolist(), samples=256))
            stats = update(policy, optim, data, std, std_floor=exploration_floor)
            sampled += env.last_rollout_outcomes
            torch.cuda.synchronize()
            elapsed = time.monotonic() - step_start
            if stats is not None:
                spent += elapsed
                number += 1
                round_active += len(data[0])
            if stats and (number % 4 == 0 or number == 1 or spent - checkpoint_clock >= ROUND_SECONDS):
                frames = len(data[0])
                reduced = (totals / max(frames, 1)).cpu().tolist()
                reward = {key: [r[i] for r in reduced] for i, key in enumerate(WEIGHTS)}
                status(root, stage="training", round=round_no, update=number,
                       round_s=spent-checkpoint_clock, training_s=spent, steps_s=frames / elapsed,
                       attempts=env.actions_taken.cpu().tolist(), early=env.early_actions.cpu().tolist(),
                       latest=[r["totals"] for r in progress["last"]], reward=reward, **stats,
                       sampled=dict(zip(ROLLOUT_OUTCOMES, sampled.cpu().tolist(), strict=True)),
                       exploration_floor=exploration_floor, bounded_targets=bounded,
                       mode=progress["mode"], short=progress["short"],
                       torque_sat=float((env.e.drive.abs() >= .99*env.e.cap).float().mean()),
                       target_sat=float(((env.latest[:, [3, 4, 5, 0, 1, 2]]
                                         - env.e.coordination_target_controller.action).abs() > 1e-5).float().mean()),
                       eta=time.time()+max(0., ROUND_SECONDS-(spent-checkpoint_clock)))
            if spent >= next_checkpoint:
                checkpoint(resumed, policy, optim, env, manifest, number, spent, training=True)
                next_checkpoint = spent + 300
        label = f"round_{round_no:02d}"
        checkpoint(resumed, policy, optim, env, manifest, number, spent, training=True)
        checkpoint(root / f"{label}.pt", policy, optim, env, manifest, number, spent, training=False)
        early_fraction = (int(env.early_actions.sum()) - initial_early) / max(1, round_active)
        del data, stats, totals, std
        cleanup(env)
        del env
        if not (root / "best.pt").exists():
            save_checkpoint(root / "best.pt", torch.load(root / "initial.pt", weights_only=True))
        status(root, stage="evaluating", round=round_no, update=number, evaluation=label)
        current = freeze(factory, root, policy, number, label, round_no)
        if rank(current) > rank(progress["best"]):
            progress.update(best=current, best_round=round_no, stagnant=0)
            checkpoint(root / "best.pt", policy, optim, None, manifest, number, spent, training=False)
        else:
            progress["stagnant"] += 1
        adequate = all(batch["totals"]["sync100"] >= 3
                       and sum(s["sync100"] > 0 for s in batch["seats"]) >= 2 for batch in progress["best"])
        progress.update(round=round_no, in_progress_round=None, last=current,
                        progress_reason="原配置继续训练")
        if round_no >= 6 and adequate and progress["mode"] == "nominal":
            progress.update(mode="mixture", distribution_changed=True,
                            progress_reason="协调承重 100 ms 已跨坐姿复现，加入经过验证的扰动")
        elif (round_no >= 4 and progress["stagnant"] >= 2 and not progress["short"]
              and not adequate and early_fraction < .20):
            progress.update(short=True, distribution_changed=True,
                            progress_reason="冻结成绩平台且起步采样不足，用短回合增加完整坐地起步")
        save_json(progress_file, progress)
        status(root, stage="round_complete", round=round_no, update=number, training_s=spent,
               next_reason=progress["progress_reason"], best_round=progress["best_round"], early_fraction=early_fraction,
               sampled=dict(zip(ROLLOUT_OUTCOMES, sampled.cpu().tolist(), strict=True)),
               latest=[r["totals"] for r in current], seats=[r["seats"] for r in current])
        if round_no >= 6 and progress["stagnant"] >= 3:
            break
        if starting + 6*3600 - time.time() < ROUND_SECONDS + 30*60:
            break
    best_path = root / "best.pt"
    selected = best_path if best_path.is_file() else root / "initial.pt"
    status(root, stage="final_review", round=progress["round"], best_round=progress["best_round"])
    best = load_policy(selected)
    independent = review(factory, best, HOLDOUT, 300, trace_path=root / "representative_traces.pt")
    save_json(root / "final_300.json", independent)
    standing = review(factory, best, HOLDOUT + 12, 48, standing=True)
    save_json(root / "final_standing.json", standing)
    stress = {}
    for condition in ("drive", "grip", "delay"):
        stress[condition] = review(factory, best, HOLDOUT + 18, 72, perturb=condition)
    save_json(root / "final_stress.json", stress)
    traced = torch.jit.trace(RecoverInference(best),
                             (torch.zeros((1, 25), device="cuda"), torch.zeros((1, 125), device="cuda")))
    traced.save(str(root / "policy_25_125.pt"))
    status(root, stage="complete", round=progress["round"], best_round=progress["best_round"],
           latest=[independent["totals"]], standing=standing["totals"], finished=time.time())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("preflight", "train", "evaluate"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--from-round", type=Path)
    parser.add_argument("--exploration-floor", type=float, default=1e-4)
    parser.add_argument("--exploration-init", type=float)
    parser.add_argument("--bounded-targets", action="store_true")
    parser.add_argument("--warmstart", type=Path)
    args = parser.parse_args()
    if args.from_round is not None and (
            args.exploration_init is None or not math.isfinite(args.exploration_init)
            or not 0. < args.exploration_floor <= args.exploration_init):
        parser.error("Exploration transfer requires a positive floor and a finite init at or above it")
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        run(args.output, args.mode, args.rounds, from_round=args.from_round,
            exploration_floor=args.exploration_floor, exploration_init=args.exploration_init,
            bounded=args.bounded_targets, warmstart_path=args.warmstart)
    except Exception as error:
        status(args.output, stage="failed", error=str(error))
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
