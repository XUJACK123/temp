"""Compare PPO update implementations and continue the same remote training hour."""

from pathlib import Path
import math
import os
from statistics import median
import subprocess
import sys
import time

from run_remote_robust_1h import BUDGET, EVALUATIONS, RUN, TRAIN_SEED, compare
from scale_handoff_parallel import start_production, verify
from switch_handoff_to_1024 import checkpoint_and_stop, read, require_exit, start, stop, throughput, updates, write


TUNING = RUN / "optimizer_tuning"
STATUS = RUN / "status.json"
VARIANTS = {
    "default": (),
    "fused": ("--fused-adam",),
    "fused_double": ("--fused-adam", "--ppo-minibatch-scale", 2),
}


def benchmark(name, envs, checkpoint, args):
    out = TUNING / name
    job = start(out, checkpoint, "--num-envs", envs, "--updates", 3, *VARIANTS[name], *args)
    try:
        code = job.wait(timeout=210)
        if code:
            status = out / "status.json"
            reason = read(status).get("message") if status.is_file() else None
            raise RuntimeError(reason or f"Trainer exited with code {code}")
        state = verify(out, envs, 3)
        records = updates(out)
        if state["state"] != "complete" or len(records) != 3:
            raise RuntimeError("The timing window is incomplete")
        return dict(name=name, state="complete", fps=throughput(records),
                    ppo_s=round(median(row["update_s"] for row in records[1:]), 3),
                    collection_s=round(median(row["collection_s"] for row in records[1:]), 3),
                    ppo_batch_samples=state["ppo_batch_samples"], fused_adam=state["fused_adam"],
                    peak_device_mib=max(row["device_used_mib"] for row in records))
    finally:
        stop(job)


def wait_for_supervisor_exit(pid):
    command = Path(f"/proc/{pid}/cmdline")
    for _ in range(30):
        if not command.exists() or b"run_remote_robust_1h.py" not in command.read_bytes():
            return
        time.sleep(.5)
    raise RuntimeError("The previous supervisor still owns the run status")


def main(pid, supervisor_pid):
    info = read(STATUS)
    if info["state"] != "running":
        raise RuntimeError("No active one-hour training segment to continue")
    TUNING.mkdir()
    checkpoint = TUNING / "policy_before_tuning.pt"
    state, prior_fps = checkpoint_and_stop(pid, run=Path(info["active_run"]), envs=info["envs"],
                                            budget=BUDGET, checkpoint=checkpoint, wait_seconds=420)
    wait_for_supervisor_exit(supervisor_pid)
    remaining = math.ceil(BUDGET - state["elapsed_s"])
    envs = state["envs"]
    args = ("--stability-curriculum", "--randomization-profile", "mixed", "--contact-bank",
            RUN / "calibrated_contact_bank/contact_bank.pt", "--local-readiness", RUN / "readiness.json",
            "--resume-status", TUNING / "resume.json", "--seed", TRAIN_SEED + 2)
    info.update(state="optimizer_benchmarking", remaining_budget_s=remaining, prior_segment=state,
                prior_fps=prior_fps, optimizer_benchmarks=[])
    try:
        for name in VARIANTS:
            info.update(optimizer_probe=name, active_run=str(TUNING / name))
            write(STATUS, info)
            try:
                result = benchmark(name, envs, checkpoint, args)
            except (KeyError, OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
                result = dict(name=name, state="error", reason=str(exc))
            info["optimizer_benchmarks"].append(result)
        preserving = [x for x in info["optimizer_benchmarks"]
                      if x["name"] in ("default", "fused") and x["state"] == "complete"]
        selected = max(preserving, key=lambda row: row["fps"])["name"] if preserving else "default"
        for name in dict.fromkeys((selected, "default")):
            out = RUN / f"train_resumed_{name}"
            info.update(state="starting_training", optimizer_probe=None, active_run=str(out),
                        selected_optimizer=name)
            write(STATUS, info)
            try:
                job = start_production(out, envs, (*VARIANTS[name], *args, "--local-budget-seconds", remaining),
                                       checkpoint)
            except (KeyError, OSError, RuntimeError, ValueError) as exc:
                if name == "default":
                    raise
                info["optimizer_startup_failure"] = str(exc)
            else:
                break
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
    main(int(sys.argv[1]), int(sys.argv[2]))
