"""Cross-reset screen for joint leg/wheel corrections at first loaded ascent."""

from itertools import product
import json

import numpy as np

from train_pure_rl import save_json
from whole_seated_early_recovery import replay


def measure(folder, seed, rows):
    with np.load(folder / f"seed_{seed}.npz") as archive:
        for row, samples in zip(rows, archive["samples"], strict=False):
            interval = samples[(samples[:, 0] >= 850) & (samples[:, 0] <= 1020) & (samples[:, 1] > 0)]
            off = (interval[:, 8:10].max(1) < .02) & (interval[:, 6:8].min(1) > .5)
            row["dual_unload_ticks"] = int(off.sum())
            row["peak_pitch_speed"] = float(np.abs(interval[:, 13]).max(initial=0.))


def experiment(factory, ref, config, parent, student, plan, demo, poses, env_class, arm,
               duplicate_lane, summarize, out, *, validate=False):
    directory = out / "impact"
    directory.mkdir(exist_ok=True)
    seed = plan["seed"]
    baseline = (None, 0., 0., False)
    base = ("closed", 0., 0., False, 1.35, 1., 98.)

    def evaluate(folder, gains, *, aligned, horizon):
        rows = replay(factory, ref, config, parent, student, plan, demo, poses, env_class, arm, duplicate_lane,
                      summarize, folder, seed, 7, 7, [baseline] + [base] * (len(gains) - 1), horizon,
                      impact=gains, align_tick=85 if aligned else None)
        for row, gain in zip(rows, gains, strict=True):
            row["impact"] = gain
        measure(folder, seed, rows)
        return rows

    if not validate:
        zero = (0., 0., 0.)
        gains = [zero, zero] + [x for x in product((-.16, 0., .16), (-.16, 0., .16), (-.26, 0., .26)) if x != zero]
        results = []
        for repeat in range(1, 4):
            rows = evaluate(directory / f"screen_reset_{repeat}", gains, aligned=True, horizon=550)
            results.append(rows)
            print(f"impact matched reset {repeat}: {sum(r['stand_ms'] >= 1000 for r in rows)} stood, "
                  f"longest {max(r['stand_ms'] for r in rows)} ms", flush=True)
            save_json(directory / "screen.json", dict(phase="screening", results=results))

        ranked = []
        for lane, group in enumerate(zip(*results, strict=True)):
            if lane == 0:
                continue
            ranked.append(dict(impact=gains[lane], passes=sum(r["stand_ms"] >= 1000 for r in group),
                               stand_ms=[r["stand_ms"] for r in group],
                               controlled_high_ms=sum(r["controlled_high_ms"] for r in group),
                               unload_ticks=sum(r["dual_unload_ticks"] for r in group)))
        ranked.sort(key=lambda r: (r["passes"], sum(r["stand_ms"]), r["controlled_high_ms"], -r["unload_ticks"]), reverse=True)
        save_json(directory / "screen.json", dict(phase="finished", results=results, ranked=ranked))
        return

    result = json.loads((directory / "screen.json").read_text())
    if result["phase"] != "finished":
        raise ValueError("The impact screen must finish before validation")
    previous = json.loads((out / "validation.json").read_text())
    carry = [row for row in previous["results"] if row["case"] == 24]
    candidates = [row for row in result["ranked"] if row["passes"] and any(row["impact"])][:2]
    attempts = []
    for index, candidate in enumerate(candidates, 1):
        repeats = []
        for repeat in range(1, 4):
            folder = directory / f"validate_candidate_{index}_repeat_{repeat}"
            learner, expert = evaluate(folder, [(0., 0., 0.), tuple(candidate["impact"])], aligned=False, horizon=1250)
            repeats.append(dict(baseline=learner, expert=expert, path=f"impact/{folder.name}"))
            print(f"impact candidate {index}, independent reset {repeat}: {expert['stand_ms']} ms", flush=True)
        accepted = sum(row["expert"]["stand_ms"] >= 1000 and row["expert"]["stand_ms"] > row["baseline"]["stand_ms"]
                       for row in repeats) >= 2
        attempts.append(dict(candidate=candidate, passed=accepted, repeats=repeats))
        if accepted:
            break
    carry.append(dict(case=7, status="passed" if attempts and attempts[-1]["passed"] else "failed", attempts=attempts))
    save_json(out / "impact_validation.json", dict(phase="finished", results=carry))


def isolate_student(factory, ref, config, parent, student, prefix_actor, plan, demo, poses, env_class, arm,
                    duplicate_lane, summarize, out):
    verification = json.loads((out / "impact_validation.json").read_text())
    directory = out / "student_windows"
    directory.mkdir()
    results = []
    for case_result in verification["results"]:
        case = case_result["case"]
        accepted = next(entry["candidate"] for entry in case_result["attempts"] if entry["passed"])
        if case == 7:
            switch = 7
            base = ("closed", 0., 0., False, 1.35, 1., 98.)
            gain = tuple(accepted["impact"])
        else:
            switch = accepted["switch_ms"] // 10
            base = tuple(accepted["settings"])
            gain = (0., 0., 0.)
        windows = [(0, 0), (0, 0)] + [(a, b) for a, b in ((7, 26), (26, 70), (70, 85), (85, 98),
                   (98, 125), (125, 175), (175, 245), (245, 350)) if a >= switch]
        settings = [(None, 0., 0., False)] + [base] * (len(windows) - 1)
        for repeat in range(1, 4):
            rows = replay(factory, ref, config, parent, student, plan, demo, poses, env_class, arm, duplicate_lane,
                          summarize, directory / f"case_{case}_reset_{repeat}", plan["seed"], case, switch,
                          settings, 600, impact=[(0., 0., 0.)] + [gain] * (len(windows) - 1), student_windows=windows,
                          prefix_actor=prefix_actor)
            labels = ["student_after_switch", "teacher"] + [[a * 10, b * 10] for a, b in windows[2:]]
            results.append(dict(case=case, repeat=repeat, labels=labels,
                                stand_ms=[row["stand_ms"] for row in rows],
                                peak_mm=[row["peak_mm"] for row in rows],
                                first_guard_ms=[row["first_guard_ms"] for row in rows]))
            save_json(directory / "result.json", dict(phase="checking", results=results))
            print(f"case {case}, reset {repeat}, stand ms {results[-1]['stand_ms']}", flush=True)
    save_json(directory / "result.json", dict(phase="finished", results=results))
