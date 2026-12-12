"""Fit the verified seated controller on calibrated edge cases for one GPU hour."""

from pathlib import Path
import os
import subprocess

from scale_handoff_parallel import hardware_limit, start_production, trial
from switch_handoff_to_1024 import read, require_exit, sha, start, write

RUN = Path("runs/remote_robust_1h")
INITIAL = Path("runs/handoff_local_6h_thermal/train_cool_5096/policy.pt")
INITIAL_SHA = "2c4940e863f3de9bd975e6c770c98042ee7fcd7cc3314e4ad30f2d2e2752c96c"
REFERENCE_SEED = 97615036
TRAIN_SEED = 128902116
BUDGET = 3600
SIZES = (8192, 16384, 32768, 49152, 65536, 98304, 131072, 196608)
EVALUATIONS = {"uniform": 97615040, "edges": 97615041}


def validate(out, checkpoint, profile, seed, worlds):
    require_exit(start(out, checkpoint, "--randomization-profile", profile, "--num-envs", worlds,
                       "--seed", seed, "--record-cases"))
    data = read(out / "status.json")
    if (data["state"] != "complete" or data["finished"] != worlds or data["seed"] != seed
            or data["randomization_profile"] != profile
            or data["checkpoint_sha256"] != sha(checkpoint.read_bytes())):
        raise ValueError(f"Incomplete validation: {out}")
    return data


def compare(profile, seed, final):
    rows = {}
    for label, checkpoint in (("before", INITIAL), ("after", final)):
        out = RUN / f"heldout_{profile}_{label}"
        data = validate(out, checkpoint, profile, seed, 300)
        rows[label] = {key: data[key] for key in ("checkpoint_sha256", "supported_50ms", "handoffs",
                                                 "completed_stand_10s", "success_rate")}
        rows[label]["cases"] = read(out / "cases.json")["cases"]["passed"]
    before, after = (rows[label].pop("cases") for label in ("before", "after"))
    return dict(seed=seed, worlds=300, **rows,
                gained=sum(not a and b for a, b in zip(before, after)),
                lost=sum(a and not b for a, b in zip(before, after)))


def main():
    if sha(INITIAL.read_bytes()) != INITIAL_SHA:
        raise ValueError("Unexpected initial model")
    RUN.mkdir(parents=True)
    status_path = RUN / "status.json"
    info = {"state": "baseline_replay", "budget_s": BUDGET, "benchmarks": []}
    write(status_path, info)
    try:
        start_score = validate(RUN / "reference_96", INITIAL, "uniform", REFERENCE_SEED, 96)
        passed = start_score["completed_stand_10s"]
        proof = RUN / "readiness.json"
        write(proof, dict(checkpoint_sha256=INITIAL_SHA, selected_checkpoint=str(INITIAL),
                          paired_worlds=96, selected_complete=passed, baseline_complete=passed))
        resume = RUN / "resume.json"
        write(resume, dict(kind="saved_torque_ppo", sha256=INITIAL_SHA, source=str(INITIAL)))
        if passed < 75:
            raise RuntimeError(f"Cross-host replay retained only {passed}/96 full successes")

        info.update(state="sampling_bank", reference_complete=passed, reference_handoffs=start_score["handoffs"])
        write(status_path, info)
        bank = RUN / "calibrated_contact_bank"
        require_exit(start(bank, INITIAL, "--stability-curriculum", "--randomization-profile", "mixed",
                           "--collect-contact-bank", "--num-envs", 512, "--seed", TRAIN_SEED - 1))
        bank_status = read(bank / "status.json")
        if (bank_status["randomization_profile"] != "mixed" or bank_status["late_bank_cases"] <= 0
                or not (bank / "contact_bank.pt").is_file()):
            raise RuntimeError("The edge-case transition bank is missing")
        probe_args = ("--stability-curriculum", "--randomization-profile", "mixed", "--contact-bank",
                      bank / "contact_bank.pt", "--local-readiness", proof, "--resume-status", resume,
                      "--seed", TRAIN_SEED)
        info.update(state="benchmarking", bank_cases=bank_status["bank_cases"])
        for envs in SIZES:
            info["probing_envs"] = envs
            write(status_path, info)
            try:
                result = trial(envs, probe_args, RUN, INITIAL, track_hardware=True)
            except (KeyError, OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
                result = dict(envs=envs, state="error", reason=str(exc))
            info["benchmarks"].append(result)
            limit = hardware_limit(info["benchmarks"], envs, SIZES)
            if limit:
                info["limit_reason"] = limit
                break
        valid = sorted((x for x in info["benchmarks"] if x["state"] == "complete"),
                       key=lambda x: x["fps"], reverse=True)
        info.update(state="starting_training", probing_envs=None)
        job = None
        for envs in [*(row["envs"] for row in valid), 4096]:
            out = RUN / f"train_{envs}"
            info.update(envs=envs, active_run=str(out))
            write(status_path, info)
            try:
                job = start_production(out, envs, (*probe_args, "--local-budget-seconds", BUDGET), INITIAL)
            except (KeyError, OSError, RuntimeError, ValueError) as exc:
                info["startup_failure"] = str(exc)
            else:
                break
        if job is None:
            raise RuntimeError("No tested parallel scale could start the training run")
        info["state"] = "running"
        write(status_path, info)
        require_exit(job)
        info["state"] = "validating"
        write(status_path, info)
        final = out / "policy.pt"
        results = {}
        for profile, seed in EVALUATIONS.items():
            results[profile] = compare(profile, seed, final)
            write(RUN / "heldout_comparison.json", results)
        info["state"] = "complete"
        write(status_path, info)
    except Exception as exc:
        info.update(state="error", reason=str(exc))
        write(status_path, info)
        raise


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    main()
