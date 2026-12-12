"""Replay recorded teacher requests and replace selected prefixes on identical seated starts."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from train_board_field import FieldEnv, closed_loop, new_policy, report, save_checkpoint, setup
from train_pure_rl import save_json
from train_seated_load_transfer import pair, summary


ARMS = ("teacher", "student", "anchor", "first_200", "right_wheel_200", "first_620",
        "to_first_catch", "to_first_catch_anchor")


def load_requests(path, cases, device):
    with np.load(path) as compact:
        case = torch.from_numpy(compact["case"]).long()
        enabled_steps = torch.from_numpy(compact["enabled_steps"]).long()
        request = torch.from_numpy(compact["requests"])
        if int(compact["cases"]) != cases:
            raise ValueError(f"Mismatched teacher case count in {path}")
    if not torch.isfinite(request).all() or not len(case):
        raise ValueError(f"No finite active teacher requests in {path}")
    enabled = torch.zeros((226, cases), dtype=torch.bool)
    if len(torch.unique(enabled_steps * cases + case)) != len(case):
        raise ValueError(f"Duplicate enabled step in {path}")
    enabled[enabled_steps, case] = True
    commands = torch.zeros((226, cases, 6))
    commands[enabled_steps, case] = request
    return commands.to(device), enabled.to(device)


@torch.inference_mode()
def replay(factory, seed, commands, available, student, anchor, arm):
    torch.manual_seed(seed)
    n = commands.shape[1]
    env = FieldEnv(factory, n, seed, "C", kind=torch.full((n,), 4, device="cuda"))
    try:
        e = env.e
        policy = anchor if arm in ("anchor", "to_first_catch_anchor") else student
        policy = closed_loop(policy)
        first_unload = torch.full_like(env.elapsed, -1)
        first_switch = torch.full_like(env.elapsed, -1)
        previous_override = torch.zeros(n, dtype=torch.bool, device=e.device)
        final_hip_margin = e.qpos.new_zeros((n, 2))
        samples = []
        while not bool(env.done.all()):
            active = (e.phase > 0) & ~env.done
            index = env.elapsed.clamp_max(len(commands) - 1)
            recorded = active & available[index, env.ids]
            teacher = (commands[index, env.ids] / e.cap).clamp(-1., 1.)
            action = policy(env.history.flatten(1), env)
            if arm == "teacher":
                # Stop using the trace as soon as its original rollout has ended.
                action = torch.where(recorded[:, None], teacher, torch.zeros_like(action))
                override = recorded
            elif arm in ("first_200", "right_wheel_200", "first_620"):
                override = recorded & (env.elapsed < (62 if arm == "first_620" else 20))
                if arm == "right_wheel_200":
                    action[:, 2] = torch.where(override, teacher[:, 2], action[:, 2])
                else:
                    action = torch.where(override[:, None], teacher, action)
            elif arm in ("to_first_catch", "to_first_catch_anchor"):
                override = recorded & (env.first[:, 1] < 0)
                action = torch.where(override[:, None], teacher, action)
            else:
                override = torch.zeros_like(recorded)
            first_switch = torch.where(active & previous_override & ~override & (first_switch < 0),
                                       env.elapsed * 10, first_switch)
            previous_override = override
            ended_before = env.done.clone()
            env.step(action, 225)
            wheel, belly, other = e._contact_values()
            first_unload = torch.where(active & ~belly & (first_unload < 0), env.elapsed * 10, first_unload)
            hips = e.qpos[:, [7, 10]]
            margin = torch.minimum(hips - env.hip_range[0], env.hip_range[1] - hips)
            final_hip_margin = torch.where((env.done & ~ended_before)[:, None], margin, final_hip_margin)
            belly_fraction = e.contacts.data.net_forces_w[:, e.belly_contact, 2].clamp_min(0.) / e.weight
            pose = env.angles(e.qpos[:, 3:7])[:, :2]
            samples.append(torch.cat((env.elapsed[:, None], active[:, None], override[:, None], env.done[:, None],
                                      margin, e.qpos[:, [7, 8, 10, 11]], pose, e.qvel[:, 3:5], e._clearance()[:, None],
                                      env.wheel_ground_gap(), wheel, belly_fraction[:, None], belly[:, None],
                                      other[:, None], action, e.drive, e.motor_response.value), 1).cpu())
        row = report(env)
        row["first_unload_ms"] = first_unload.cpu().tolist()
        row["teacher_release_ms"] = first_switch.cpu().tolist()
        row["first_hip_stop_sides"] = [[name for name, value in zip(("right", "left"), margins) if value < 0.]
                                       if bits & 1 else []
                                       for bits, margins in zip(row["stop_bits"], final_hip_margin.cpu().tolist())]
        return row, torch.stack(samples)
    finally:
        e.close()


def main(args):
    args.out.mkdir(parents=True, exist_ok=False)
    source = json.loads((args.teacher / "qualification.json").read_bytes())
    plant_hash = hashlib.sha256((args.inputs / "wheel_plant.json").read_bytes()).hexdigest()
    models = []
    for path in (args.parent, args.student):
        weights = torch.load(path, weights_only=True, map_location="cuda")
        if weights["plant_sha256"] != plant_hash:
            raise ValueError(f"{path} belongs to a different frozen plant")
        model = new_policy().eval()
        model.load_state_dict(weights["model"])
        models.append(model)
    anchor, student = models
    factory = setup(args.inputs, args.out)
    results = []
    groups = [group for group in source["groups"] if not args.seed or group["seed"] in args.seed]
    if not groups:
        raise ValueError("No recorded teacher rollouts for the requested seeds")
    state = dict(state="running", plant_sha256=plant_hash, arms_total=len(args.arms) * len(groups), groups=results)

    def status():
        save_json(args.out / "prefix_status.json", dict(state, updated_unix=time.time()))

    status()
    for group in groups:
        seed = group["seed"]
        reference = group["load_transfer"]["cases"]
        commands, available = load_requests(args.teacher / f"requests_load_transfer_{seed}.npz",
                                            len(reference["seat"]), "cuda")
        arms = {}
        results.append(dict(seed=seed, arms=arms))
        for arm in args.arms:
            state.update(seed=seed, evaluating=arm)
            status()
            row, values = replay(factory, seed, commands, available, student, anchor, arm)
            scores = summary(row)
            scores["max_low_ms"] = max(row["low_ms"])
            data = dict(scores=scores, cases=row, paired_to_teacher=pair(reference, row, "low_ms", 100))
            if arm == "teacher":
                data["exact_classification"] = all(
                    (a >= 100) == (b >= 100) for a, b in zip(reference["low_ms"], row["low_ms"], strict=True))
            arms[arm] = data
            save_checkpoint(args.out / f"trace_{seed}_{arm}.pt", dict(samples=values, fields=(
                "enabled_ms_in_10ms_steps", "active_before_step", "teacher_override", "done", "hip_margin[2]",
                "hip_knee_angles[4]", "pitch_roll[2]", "angular_rates[2]", "height", "wheel_gap[2]",
                "wheel_load[2]", "belly_weight_fraction", "belly_contact", "other_contact", "request_norm[6]",
                "submitted_nm[6]", "delayed_motor_nm[6]")))
            save_json(args.out / "prefix_results.json", state)
            status()
            print(seed, arm, scores["lift"], scores["low100"], scores["max_low_ms"], flush=True)
    state.update(state="complete", evaluating=None)
    save_json(args.out / "prefix_results.json", state)
    status()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "parent", "student", "teacher", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--seed", type=int, action="append")
    with torch.cuda.stream(torch.cuda.Stream()):
        main(parser.parse_args())
