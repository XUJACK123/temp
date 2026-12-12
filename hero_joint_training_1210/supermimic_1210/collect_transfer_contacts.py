"""Record controlled Warp branches around loss and recapture of wheel support."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np
import torch

from certify_transfer_wm import real_branches
from hero_grounded_wm import model_state
from probe_hero_grounded_handoff import configure
from probe_hero_handoff_gate import CASES, SNAPSHOT_FIELDS
from screen_hero_grounded_checkpoints import SupportTrace
from train_hero_fold_1207 import arm, digest, ref_data, setup
from train_hero_grounded_cycle import GroundedRise, load_grounded_policy
from train_pure_rl import save_json


def contact_state(env):
    """Warm start and actuator state are available to the WM, never to the actor."""
    e = env.e
    driver = e.wheel_plant.hero_port().driver
    return torch.column_stack((model_state(env), e.warmstart.clamp(-4000., 4000.) * .002,
                               e.qfrc.clamp(-200., 200.) * .02, driver.value / e.cap,
                               (e.qpos[:, 2] - e.floor_z) * 10.))


def contact_context(env):
    e = env.e
    return torch.column_stack((env.p.floor_scale, env.p.knee_scale, env.p.delays.float() * .1,
                               env.p.side.float(), env.tyre_scale, env.knee_gain,
                               e.spring_force_scale[:, :1], e.cap.expand(env.n, -1)))


def event_ticks(trace):
    _, enabled, guard, height, belly, other, right_gap, left_gap, right, left = trace[:, :10].T
    live = (enabled > 0) & (guard == 0)
    clear = live & (height >= 12.) & (belly == 0) & (other == 0)
    load = np.column_stack((right, left))
    gap = np.column_stack((right_gap, left_gap))
    held = clear & (load.min(1) >= .12) & (load.sum(1) >= .55) & (gap.max(1) <= 8.)
    lead = np.flatnonzero(held[:-1] & (load[1:].min(1) < .12) & live[1:]) + 1
    if not len(lead):
        return []
    loss = lead[0]
    weak = int(load[loss].argmin())
    windows = [(loss - 6, "pre_loss"), (loss, "loss")]
    air = np.flatnonzero(live[loss:loss+22] & (gap[loss:loss+22, weak] > 8.)
                         & (load[loss:loss+22, weak] < .06))
    if len(air) and air[0] > 1:
        windows.append((loss + air[0], "airborne"))
    recatch = np.flatnonzero(held[loss+1:-1] & held[loss+2:])
    if len(recatch) and recatch[0] < 35:
        at = loss + 1 + recatch[0]
        windows.extend(((at - 2, "pre_recapture"), (at + 1, "recapture")))
    return [(int(tick), phase, weak, int(loss)) for tick, phase in windows if tick >= 0 and live[tick]]


@torch.no_grad()
def gather_starts(factory, ref, config, actor, seed, folder, *, include_approach=False):
    env = GroundedRise(factory, CASES, seed, ref)
    trace = SupportTrace(folder)
    try:
        configure(env, config)
        env.e.gyro_noise = 0.
        arm(env, seed)
        trace.begin(env)
        captures = {}
        for tick in range(180):
            trace.sample(env, (env.e.phase > 0) & ~env.done)
            if 40 <= tick <= 168:
                captures[tick] = env.capture(env.ids), {key: getattr(env, key).clone() for key in SNAPSHOT_FIELDS}
            env.step(actor.actor(env.history.flatten(1))[0].tanh(), 181)
        report = trace.finish(seed)
        rows = torch.stack(trace.samples, dim=1).cpu().numpy()
        rng = np.random.default_rng(seed)
        groups = {}
        for case, samples in enumerate(rows):
            seat = report["cases"][case]["seat"]
            for tick, phase, weak, loss in event_ticks(samples):
                if tick in captures:
                    groups.setdefault((seat, phase), []).append((case, tick, weak, loss))
            if include_approach:
                live = (samples[:, 1] > 0) & (samples[:, 2] == 0)
                transfer = live & (samples[:, 0] >= 620) & (samples[:, 0] <= 1250)
                available = [i for i in np.flatnonzero(transfer) if i in captures]
                if available:
                    load = samples[available, 8:10]
                    clear = samples[available, 3]
                    near = (clear >= 8.) & (clear <= 80.)
                    quality = (load.min(axis=1).clip(0., .55) + .4 * near).argmax()
                    tick = available[quality]
                    weak = int(samples[tick, 8:10].argmin())
                    groups.setdefault((seat, "approach"), []).append((case, tick, weak, None))
        events, banks, progress = [], [], []
        for (seat, phase), entries in sorted(groups.items()):
            limit = 6 if phase == "pre_loss" else 3
            for index in sorted(rng.choice(len(entries), min(limit, len(entries)), replace=False)):
                case, tick, weak, loss = entries[index]
                values, status = captures[tick]
                events.append(dict(seed=seed, case=case, seat=seat, kind=phase, weak_side=weak,
                                   start_ms=int(rows[case, tick, 0]),
                                   original_loss_ms=None if loss is None else int(rows[case, loss, 0])))
                banks.append({key: value[case] for key, value in values.items()})
                progress.append({key: value[case] for key, value in status.items()})
        if not events:
            raise ValueError(f"No wheel contact transitions in seed {seed}")
        limits = dict(hip=env.hip_range.cpu().tolist(), knee=env.knee_guard.cpu().tolist(),
                      knee_rest=env.e.rest[[1, 4]].cpu().tolist(),
                      legacy=env.legacy_guards, soft=bool(getattr(env, "soft_joint_limits", False)),
                      board_speed=env.actor_encoder_velocity_age_ms is None)
        return dict(sources=events, start={key: torch.stack([row[key] for row in banks]) for key in banks[0]},
                    progress={key: torch.stack([row[key] for row in progress]) for key in progress[0]}, limits=limits)
    finally:
        env.e.close()


def save_record(path, config, agent_digest, tape, count, events, limits):
    target = path.with_suffix(".partial")
    torch.save(dict(physics=config["physics"], actor_sha256=agent_digest,
                    tape={key: value.cpu() for key, value in tape.items()}, count=count, events=events,
                    limits=limits), target)
    target.replace(path)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "checkpoint", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--seed", type=int, action="append", required=True)
    cli.add_argument("--trace-motor-ticks", action="store_true")
    args = cli.parse_args()
    plant = args.root / "motor_envelope_1208" / "candidate_frozen"
    config = torch.load(args.checkpoint, map_location="cuda", weights_only=True)
    agent_digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if config["physics"] != digest(plant / "wheel_plant.json"):
        raise ValueError("Data collection and #103 must share the frozen physics")
    args.out.mkdir(parents=True, exist_ok=True)
    factory = setup(plant, args.out)
    reference = ref_data(args.root / "calibration", "held")
    actor = load_grounded_policy(config).eval()
    for seed in args.seed:
        path = args.out / f"seed_{seed}_branches.pt"
        if path.exists():
            item = torch.load(path, map_location="cpu", weights_only=True)
            if (item["physics"], item["actor_sha256"]) != (config["physics"], agent_digest):
                raise ValueError(f"Different source for existing transition data {path}")
            continue
        archive = gather_starts(factory, reference, config, actor, seed, args.out / f"baseline_{seed}")
        chosen = list(range(len(archive["sources"])))
        if args.trace_motor_ticks:
            phases = {(event["kind"], event["seat"]): i for i, event in enumerate(archive["sources"])}
            chosen = sorted(phases.values())
        tape, count, events = real_branches(factory, reference, config, actor, archive, seed,
                                          chosen=chosen, state_fn=contact_state, context_fn=contact_context,
                                          steps=16 if args.trace_motor_ticks else 22, trace_guards=True,
                                          trace_motor_ticks=args.trace_motor_ticks)
        save_record(path, config, agent_digest, tape, count, events, archive["limits"])
        print(seed, count, dict(Counter(event["kind"] for event in events)), flush=True)
        guards = tape["guard"][tape["ended"]].cpu().tolist()
        save_json(args.out / f"seed_{seed}_coverage.json", dict(seed=seed, snapshots=count,
                  phases=dict(Counter(event["kind"] for event in events)), action_branches=tape["live"].shape[1],
                  guards=dict(Counter(guards)), limits=archive["limits"]))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
