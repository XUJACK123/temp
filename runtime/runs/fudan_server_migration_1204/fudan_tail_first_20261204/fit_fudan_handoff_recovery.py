"""Train the existing Fudan actor on recoverable states from paired seated replays."""
import argparse
import json
from pathlib import Path
import time

import torch

from fit_fudan_lift_demonstrations import early_examples, objective
from search_fudan_seated_transfer import spawn
from train_fudan_tail_first_v9 import keeps, load_policy, review, save, save_json, setup, status
from verify_fudan_student_recovery_replay import replay


def collect(factory, reference, student, paths, recipes, mixes, seed, brake):
    width = 24
    source = spawn(factory, seed, width)
    arm_demos = []
    fractions = torch.tensor(mixes, device="cuda", dtype=torch.float32).repeat_interleave(width, 0)
    bank = {k: v.repeat((len(mixes),) + (1,) * (v.ndim - 1)) for k, v in source.items()}
    for plan in recipes:
        _, rows, _ = replay(factory, reference, bank, paths, plan, seed, record=True, brake=brake,
                           student=student, student_fraction=fractions, record_recovery=True)
        arm_demos.extend(row for row in rows if not row["score"]["stop_reason"])
    return arm_demos


def groups(demos, time_band):
    selected = []
    for row in demos:
        time = row["time_ms"] - row["transfer_at_ms"]
        mask = (time >= time_band[0]) & (time < time_band[1])
        if mask.any():
            selected.append((row["history"][mask], row["action"][mask]))
    if not selected:
        raise ValueError(f"No independent demonstrations in phase {time_band}")
    return [torch.cat(data).cuda() for data in zip(*selected, strict=True)]


def compare(batches):
    after = [batch["rows"][1] for batch in batches]
    return (min(row["lift"] for row in after), min(row["transfer"] for row in after),
            sum(row["transfer"] for row in after), min(row["share_mean"] for row in after))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "reference", "student", "paths", "recipes", "handoff", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--brake", type=float, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(657341)
    paths, recipes, handoffs = (json.loads(path.read_text()) for path in (args.paths, args.recipes, args.handoff))
    robust = set.intersection(*[{arm["arm"] for arm in b["arms"] if arm["no_stop_transfer"] >= 3}
                                for b in handoffs])
    allowable = [a["student_fraction"] for a in handoffs[0]["arms"]
                 if a["arm"] in robust and a["arm"] != "student"]
    if not allowable or not any(any(mix) for mix in allowable):
        status(args.out, "no_recoverable_student_handoff")
        return
    # Each selected variation is known to have reproduced transfer in two distinct batches.
    allowable.sort(key=sum)
    mixes = allowable[:1] + allowable[-2:]
    mixes = [list(t) for t in dict.fromkeys(map(tuple, mixes))]
    with torch.cuda.stream(torch.cuda.Stream()):
        factory = setup(args.inputs, args.out)
        teacher = load_policy(args.reference)
        parent, student = (load_policy(args.student) for _ in range(2))
        opt = torch.optim.Adam(student.actor.parameters(), lr=2.e-4)
        early = early_examples(factory, teacher)
        best, latest = None, []
        for epoch, seed in enumerate((657347, 657349), 1):
            status(args.out, "collecting_recoverable_states", epoch=epoch, seed=seed, mixes=mixes)
            fresh = collect(factory, teacher, student, paths, recipes, mixes, seed, args.brake)
            if len(set(row["seat"] for row in fresh)) < 2:
                status(args.out, "insufficient_recoverable_seats", examples=len(fresh))
                break
            latest.extend(fresh)
            try:
                prepare, change, recover = (groups(latest, band) for band in ((-10000, -400), (-400, 10), (10, 600)))
            except ValueError as error:
                status(args.out, "insufficient_recovery_phase", reason=str(error))
                break
            torch.cuda.synchronize()
            started = time.monotonic()
            norm = early[1].new_tensor([.75, .75, 1.5, .75, .75, 1.5])
            for _ in range(310):
                losses = []
                for h, y in (early, prepare, change, recover):
                    ids = torch.randint(len(y), (256,), device=y.device)
                    losses.append(objective(student, h[ids], y[ids], norm))
                p, a, t, r = losses
                opt.zero_grad(set_to_none=True)
                (.9 * p + 1.1 * a + 2.0 * t + 1.35 * r).backward()
                torch.nn.utils.clip_grad_norm_(student.actor.parameters(), 1., error_if_nonfinite=True)
                opt.step()
            torch.cuda.synchronize()
            duration = time.monotonic() - started
            status(args.out, "frozen_recovery_review", epoch=epoch, net_fit_seconds=duration)
            batches = review(factory, [parent, student], (657359, 657361), 36, decisions_after_enable=650)
            checkpoint = save(args.out, f"candidate_{epoch:02d}.pt", student, student.optimizers(), epoch, duration)
            report = dict(batches=batches, epoch=epoch, demonstrations=len(latest), learned_mixes=mixes,
                          checkpoint=str(checkpoint), net_fit_seconds=duration)
            save_json(args.out / f"candidate_{epoch:02d}.json", report)
            if all(keeps(batch) for batch in batches) and (best is None or compare(batches) > compare(best["batches"])):
                best = report
                save_json(args.out / "selected.json", best)
    status(args.out, "recovery_training_reviewed", selected=best is not None)


if __name__ == "__main__":
    main()
