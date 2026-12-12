"""Compare complete seated rollouts and preserve per-case gains and regressions."""
import argparse
import json
from pathlib import Path
from statistics import median

from transfer_recovery import save_json


CONTRACT = ("bundle_sha256", "rise_reference_sha256", "balance_checkpoint_sha256",
            "seed", "envs", "randomization_profile", "observation_mode", "anchored")


def read_run(path):
    status = json.loads((path / "status.json").read_text())
    cases = json.loads((path / "cases.json").read_text())["cases"]
    if status["state"] != "complete" or len(cases["finished"]) != status["envs"] or not all(cases["finished"]):
        raise ValueError(f"Incomplete cohort at {path}")
    passed = {i for i, (sim, board) in enumerate(zip(cases["passed"], cases["board_ticks"], strict=True))
              if sim and board >= 1000}
    return status, cases, passed


def metrics(cases, passed, selected):
    return dict(worlds=len(selected),
                hold300=sum(cases["supported_ticks"][i] >= 30 for i in selected),
                hold1000=sum(cases["supported_ticks"][i] >= 100 for i in selected),
                handoff=sum(cases["board_handoff"][i] for i in selected),
                stand10=len(passed & selected))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", nargs="+", metavar="NAME=PATH")
    args = parser.parse_args()
    runs = {}
    for label, path in (item.split("=", 1) for item in args.runs):
        runs[label] = read_run(Path(path))
    first = next(iter(runs.values()))[0]
    baseline = set().union(*(passed for name, (_, _, passed) in runs.items() if name.startswith("baseline")))
    comparison = {}
    for name, (status, cases, passed) in runs.items():
        if any(status[key] != first[key] for key in CONTRACT):
            raise ValueError(f"Rollout contract differs in {name}")
        result = metrics(cases, passed, set(range(status["envs"])))
        result.update(sha256=status["checkpoint_sha256"], passed_ids=sorted(passed))
        result.update(added=sorted(passed-baseline), lost=sorted(baseline-passed))
        if cases.get("field_pose") is not None:
            result["field_poses"] = {str(index): metrics(cases, passed, {
                i for i, group in enumerate(cases["field_pose"]) if group == index
            }) for index in sorted(set(cases["field_pose"]))}
        if cases.get("motor_pre") is not None:
            switches = []
            for i, handoff in enumerate(cases["board_handoff"]):
                if handoff:
                    before, after = cases["motor_pre"][i], cases["motor_post"][i]
                    switches.append(dict(case=i, before_nm=before, after_nm=after, gyro_rad_s=cases["gyro_post"][i],
                                         max_change_nm=max(abs(x-y) for x,y in zip(before, after, strict=True)),
                                         balanced=i in passed, overlap_ticks=cases["board_ticks"][i]))
            result["handoff_samples"] = switches
            if switches:
                result["median_max_change_nm"] = median(x["max_change_nm"] for x in switches)
        comparison[name] = result
    save_json(args.output, dict(seed=first["seed"], known_successes=sorted(baseline), comparison=comparison))
    for name, result in comparison.items():
        print(name, {k: v for k,v in result.items() if k != "handoff_samples"})


if __name__ == "__main__":
    main()
