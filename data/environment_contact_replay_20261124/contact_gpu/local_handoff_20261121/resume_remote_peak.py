"""Compare a degraded continuation with its seed before the deadline training."""

from pathlib import Path
import math
import os
import signal
import sys
import time

from run_remote_robust_1h import EVALUATIONS, INITIAL, RUN, TRAIN_SEED, compare, validate
from scale_handoff_parallel import start_production
from switch_handoff_to_1024 import read, require_exit, sha, write
from tune_remote_peak import BENCH, DEV_SEED, DEV_WORLDS, STATUS


def finish_intercepted_replay(info, pid):
    after_path = BENCH / "dev_after/status.json"
    for _ in range(165):
        if after_path.is_file() and read(after_path)["state"] in ("complete", "error"):
            break
        time.sleep(1)
    else:
        raise TimeoutError("Speed-probe replay did not finish")
    proc = Path(f"/proc/{pid}/cmdline")
    if proc.is_file() and b"tune_remote_peak.py" in proc.read_bytes():
        os.kill(pid, signal.SIGTERM)
        os.kill(pid, signal.SIGCONT)
    info["development_after"] = read(after_path).get("completed_stand_10s")


def main(pid):
    info = read(STATUS)
    if info["state"] != "development_replay" or info["active_run"] != str(BENCH / "dev_after"):
        raise RuntimeError("Unexpected prior training phase")
    try:
        finish_intercepted_replay(info, pid)
        before = read(BENCH / "dev_before/status.json")["completed_stand_10s"]
        origin = BENCH / "dev_original"
        info.update(state="reference_replay", active_run=str(origin), development_before=before)
        write(STATUS, info)
        reference = validate(origin, INITIAL, "mixed", DEV_SEED, DEV_WORLDS)
        original_complete = reference["completed_stand_10s"]
        info["development"] = dict(before=before, after=info["development_after"],
                                   original=original_complete, worlds=DEV_WORLDS)
        checkpoint = INITIAL if original_complete >= before else BENCH / "policy_before_peak.pt"
        resume = RUN / "resume.json" if checkpoint == INITIAL else BENCH / "resume.json"
        best = max((row for row in info["peak_benchmarks"] if row["state"] == "complete"),
                   key=lambda row: row["fps"])
        envs, factor = best["envs"], best["factor"]
        deadline = info["deadline_unix"]
        remaining = math.ceil(deadline - time.time())
        if remaining <= 0:
            raise RuntimeError("The requested training cutoff has arrived")
        out = RUN / f"train_guarded_{envs}_x{factor}"
        learning_rate = 3.75e-5
        info.update(state="starting_training", active_run=str(out), envs=envs,
                    selected_minibatch_scale=factor, selected_fps=best["fps"],
                    remaining_budget_s=remaining, selected_checkpoint=str(checkpoint),
                    selected_checkpoint_sha256=sha(checkpoint.read_bytes()), learning_rate=learning_rate)
        write(STATUS, info)
        job = start_production(
            out, envs,
            ("--stability-curriculum", "--randomization-profile", "mixed", "--contact-bank",
             RUN / "calibrated_contact_bank/contact_bank.pt", "--local-readiness", RUN / "readiness.json",
             "--resume-status", resume, "--seed", TRAIN_SEED + 6, "--fused-adam", "--ppo-minibatch-scale", factor,
             "--ppo-learning-rate", learning_rate, "--local-deadline-unix", deadline,
             "--local-budget-seconds", remaining),
            checkpoint)
        info["state"] = "running"
        write(STATUS, info)
        require_exit(job)
        info["state"] = "validating"
        write(STATUS, info)
        results = {}
        for profile, seed in EVALUATIONS.items():
            results[profile] = compare(profile, seed, out / "policy.pt")
            write(RUN / "heldout_comparison.json", results)
        info["state"] = "complete"
        write(STATUS, info)
    except Exception as exc:
        info.update(state="error", reason=str(exc))
        write(STATUS, info)
        raise


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    main(int(sys.argv[1]))
