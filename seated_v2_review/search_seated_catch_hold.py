"""Search bounded continuations from contact states reached by seated teacher requests."""

import argparse
import json
from pathlib import Path
import time

import torch

from diagnose_seated_teacher_prefix import load_requests
from probe_seated_contact_mpc import contact_score, restore, snapshot
from train_board_field import FieldEnv, closed_loop, new_policy, report, save_checkpoint, setup
from train_pure_rl import save_json


def seated_env(factory, cases, seed):
    return FieldEnv(factory, cases, seed, "C", kind=torch.full((cases,), 4, device="cuda"))


def capture_catches(factory, commands, available, seed):
    n = commands.shape[1]
    torch.manual_seed(seed)
    env = seated_env(factory, n, seed)
    captures = []
    try:
        while not bool(env.done.all()):
            tick = env.elapsed.clamp_max(len(commands) - 1)
            requests = commands[tick, env.ids] / env.e.cap
            action = torch.where(available[tick, env.ids, None], requests, 0.).clamp(-1., 1.)
            env.step(action, 225)
            ids = ((env.first[:, 1] == env.elapsed) & ~env.done & (env.duration[:, 0] == 1)).nonzero().flatten()
            if len(ids):
                captures.append((ids.clone(), snapshot(env, ids), action[ids].clone()))
        scores = report(env)
    finally:
        env.e.close()
    if not captures:
        return scores, None
    ids = torch.cat([row[0] for row in captures])
    packed = tuple({key: torch.cat([snap[part][key] for _, snap, _ in captures])
                    for key in captures[0][1][part]} for part in range(2))
    return scores, (ids, packed, torch.cat([row[2] for row in captures]))


def evaluate(factory, seed, captured, proposals, anchor, steps):
    torch.manual_seed(seed + 557)
    _, root, _ = captured
    paths, n = proposals.shape[:2]
    env = seated_env(factory, paths * n, seed)
    try:
        origin = env.ids % n
        restore(env, env.ids, root, origin)
        rolling = torch.ones_like(env.done)
        duration = torch.zeros_like(env.elapsed)
        quality = env.peak.new_zeros(len(env.ids))
        quality_start = env.elapsed.clone()
        controls = proposals.flatten(0, 1)
        nominal = closed_loop(anchor)
        for i in range(steps):
            if i < 30:
                action = controls[:, min(i // 10, 2)]
                action = torch.where(torch.isfinite(action), action, nominal(env.history.flatten(1), env))
            else:
                action = nominal(env.history.flatten(1), env)
            env.step(action, 225)
            rolling &= (env.duration[:, 0] > 0) & ~env.done
            duration += rolling
            quality += contact_score(env, settle=True) * (i < 30)
        supported = (env.longest[:, 0] - 1).clamp_min(0) * 10
        score = 4. * duration + .10 * supported + .15 * quality + 12. * env.peak
        details = dict(first_hold_ms=(duration * 10).reshape(paths, n),
                       longest_ms=supported.reshape(paths, n), high_ms=((env.longest[:, 1] - 1).clamp_min(0)
                       * 10).reshape(paths, n), start_ms=quality_start.reshape(paths, n) * 10)
        return score.reshape(paths, n), details
    finally:
        env.e.close()


@torch.inference_mode()
def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    factory = setup(args.inputs, args.out)
    anchor = new_policy().eval()
    anchor.load_state_dict(torch.load(args.parent, weights_only=True, map_location="cuda")["model"])
    source = json.loads((args.teacher / "qualification.json").read_bytes())
    state = dict(state="running", groups=[])

    def write(**fields):
        state.update(fields, updated_unix=time.time())
        save_json(args.out / "hold_status.json", state)

    write()
    for group in source["groups"]:
        seed = group["seed"]
        reference = group["load_transfer"]["cases"]
        commands, available = load_requests(args.teacher / f"requests_load_transfer_{seed}.npz",
                                            len(reference["seat"]), "cuda")
        write(seed=seed, stage="capture")
        row, captured = capture_catches(factory, commands, available, seed)
        if captured is None:
            state["groups"].append(dict(seed=seed, captured=0))
            continue
        cases, root, prior = captured
        n = len(cases)
        fallback = prior[:, None].expand(n, 3, 6).contiguous()
        trained = fallback.clone()
        identified = root[1]["elapsed"]
        archived = torch.stack([commands[(identified + tick).clamp_max(len(commands) - 1), cases]
                                for tick in (0, 10, 20)], 1)
        limits = prior.new_tensor((20., 20., 2., 20., 20., 2.))
        archived = (archived / limits).clamp(-1., 1.)
        baseline = torch.full_like(fallback, float("nan"))
        rng = torch.Generator(device="cuda").manual_seed(seed + 88)
        iterations = []
        for i in range(args.rounds):
            write(seed=seed, stage="search", round=i + 1, captured=n)
            noise = torch.randn((args.paths, n, 3, 6), device="cuda", generator=rng)
            noise = .60 * noise + .40 * noise[:, :, :1]
            proposals = (trained + max(.12, .50 * .75 ** i) * noise).clamp(-1., 1.)
            proposals[0], proposals[1], proposals[2], proposals[3] = baseline, trained, fallback, archived
            score, details = evaluate(factory, seed, captured, proposals, anchor, 30)
            score[0] = -torch.inf
            best = score.argmax(0)
            case_index = torch.arange(n, device="cuda")
            trained = proposals[best, case_index].clone()
            hold = details["first_hold_ms"][best, case_index]
            record = dict(round=i + 1, captured=n, hold100=int((hold >= 100).sum()),
                          hold300=int((hold >= 300).sum()), longest_hold_ms=int(hold.max()))
            iterations.append(record)
            print(seed, record, flush=True)
        write(seed=seed, stage="paired_restore")
        controls = torch.stack((baseline, trained))
        trials = []
        for _ in range(2):
            _, details = evaluate(factory, seed, captured, controls, anchor, 50)
            trials.append({name: values.cpu().tolist() for name, values in details.items()})
        evidence = dict(seed=seed, captured=n, cases=cases.cpu().tolist(), source_trace_replay=row,
                        iterations=iterations, trials=trials)
        state["groups"].append(evidence)
        save_checkpoint(args.out / f"hold_candidates_{seed}.pt", dict(cases=cases.cpu(), controls=trained.cpu(),
                        captured=tuple({k: v.cpu() for k, v in part.items()} for part in root)))
        write(seed=seed, stage="seed_complete")
    write(state="complete", stage="complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "parent", "teacher", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--paths", type=int, default=96)
    parser.add_argument("--rounds", type=int, default=5)
    arguments = parser.parse_args()
    if arguments.paths < 4 or arguments.rounds < 1:
        parser.error("Use at least four paths and one search round")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(arguments)
