"""Fit verified transfer pulses while preserving the parent's observed seated actions."""

import argparse
from pathlib import Path

import torch

from probe_hero_grounded_handoff import configure
from screen_hero_grounded_checkpoints import SupportTrace, review_paired
from train_hero_fold_1207 import arm, digest, ref_data, setup
from train_hero_grounded_cycle import GroundedRise, load_grounded_policy
from train_joint_pilot import age_ms, command_error
from train_pure_rl import save_json


ANCHOR_SEEDS = (501131, 501149)
REVIEW_SEEDS = (501251, 501257)


@torch.inference_mode()
def record_anchors(factory, ref, config, actor, seed, begin, end):
    env = GroundedRise(factory, 36, seed, ref)
    try:
        configure(env, config)
        env.e.gyro_noise = 0.
        arm(env, seed)
        observed, actions = [], []
        for _ in range(end // 10 + 2):
            history = env.history.flatten(1)
            command = actor.actor(history)[0].tanh()
            age = age_ms(history)
            selected = (env.e.phase > 0) & ~env.done & (age >= begin) & (age <= end)
            observed.append(history[selected])
            actions.append(command[selected])
            env.step(command, 300)
        return torch.cat(observed), torch.cat(actions)
    finally:
        env.e.close()


@torch.no_grad()
def verified_edits(parent, labels):
    inputs, targets, by_start = [], [], []
    for row in labels:
        h = row["history"].flatten(0, 1)
        u = row["actions"].flatten(0, 1)
        active = ((row["trace"][:, 1:, 1] > 0) & (row["trace"][:, 1:, 2] == 0)).flatten()
        changed = (u - parent.actor(h)[0].tanh()).abs().amax(1) > .012
        mask = active & changed & (age_ms(h) <= 1350.)
        if bool(mask.any()):
            inputs.append(h[mask])
            targets.append(u[mask])
            by_start.append(dict(seed=row["seed"], case=row["case"], seat=row["seat"], edited_frames=int(mask.sum())))
    if len(inputs) < 4 or len({row["seat"] for row in by_start}) < 2:
        raise ValueError("Four independent verified early edits are required")
    return torch.cat(inputs), torch.cat(targets), by_start


def fit(parent_config, h, u, anchors, begin, end, anchor_weight):
    torch.manual_seed(501159)
    policy = load_grounded_policy(parent_config).eval().requires_grad_(False)
    policy.set_recatch_approach(.95, begin, end, command_room=True)
    policy.recatch_approach.requires_grad_(True)
    optimizer = torch.optim.Adam(policy.recatch_approach.parameters(), lr=5e-4)
    anchor_h, anchor_u = anchors
    for _ in range(360):
        i = torch.randint(len(h), (192,), device=h.device)
        j = torch.randint(len(anchor_h), (384,), device=h.device)
        imitation = command_error(policy, h[i], u[i])
        keep = command_error(policy, anchor_h[j], anchor_u[j])
        optimizer.zero_grad(set_to_none=True)
        (imitation + anchor_weight * keep).backward()
        torch.nn.utils.clip_grad_norm_(policy.recatch_approach.parameters(), 1.)
        optimizer.step()
    with torch.no_grad():
        fit_error = float(command_error(policy, h, u).sqrt())
        anchor_error = float(command_error(policy, anchor_h, anchor_u).sqrt())
    config = dict(parent_config, model=policy.state_dict(), recatch_approach_window=(.95, begin, end),
                  recatch_command_room=True)
    return config, dict(edited_frame_rmse=fit_error, parent_anchor_rmse=anchor_error)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "checkpoint", "demonstrations", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    args = cli.parse_args()
    plant = args.root / "motor_envelope_1208" / "candidate_frozen"
    parent = torch.load(args.checkpoint, map_location="cuda", weights_only=True)
    sources = torch.load(args.demonstrations, map_location="cuda", weights_only=True)
    if len({digest(plant / "wheel_plant.json"), parent["physics"], sources["physics"]}) != 1:
        raise ValueError("Verified edits and parent must share the frozen physics")
    args.out.mkdir(parents=True, exist_ok=False)
    factory = setup(plant, args.out)
    ref = ref_data(args.root / "calibration", "held")
    actor = load_grounded_policy(parent).eval().requires_grad_(False)
    h, u, edits = verified_edits(actor, sources["labels"])
    begin = max(0, int(age_ms(h).min().round()) - 40)
    end = int(age_ms(h).max().round()) + 40
    rows = [record_anchors(factory, ref, parent, actor, seed, begin, end) for seed in ANCHOR_SEEDS]
    anchors = tuple(torch.cat(part) for part in zip(*rows, strict=True))
    if not len(anchors[0]):
        raise ValueError("The parent produced no supported action history for anchoring")
    configs = {"parent": parent, "repeat": parent}
    results = dict(phase="fitting", physics=parent["physics"], edited_mothers=edits, anchor_seeds=ANCHOR_SEEDS,
                   anchor_frames=len(anchors[0]), window_ms=[begin, end], fits={}, reviews=[])
    for weight in (1., 4.):
        config, fit_result = fit(parent, h, u, anchors, begin, end, weight)
        for scale in (.5, 1.):
            name = f"anchor_{int(weight)}_command_{int(scale * 100)}"
            variant = dict(config, recatch_approach_window=(.95 * scale, begin, end))
            torch.save(variant, args.out / f"{name}.pt")
            configs[name] = variant
        results["fits"][str(weight)] = fit_result
    actors = [load_grounded_policy(config).eval() for config in configs.values()]
    for seed in REVIEW_SEEDS:
        trace = SupportTrace(args.out / f"seated_{seed}")
        paired = review_paired(factory, ref, actors, tuple(configs.values()), seed, 300, trace)
        reproducible = [i for i, (a, b) in enumerate(zip(paired[0]["rise_by_case"], paired[1]["rise_by_case"],
                                                       strict=True)) if a and b]
        data = {name: dict(row, retained_parent=sum(row["rise_by_case"][i] for i in reproducible))
                for name, row in zip(configs, paired, strict=True)}
        results["reviews"].append(dict(seed=seed, reproducible_parent=len(reproducible), policies=data))
        save_json(args.out / "progress.json", dict(results, phase="evaluating"))
    save_json(args.out / "progress.json", dict(results, phase="finished"))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
