"""Measure 1,024 environments and continue the current six-hour run."""

import hashlib
import json
import math
import os
from pathlib import Path
import signal
from statistics import median
import subprocess
import sys
import time

RUNS = Path("runs")
ORIGINAL = RUNS / "handoff_local_6h"
SWITCH = RUNS / "handoff_local_6h_switch"
PROOF = RUNS / "six_hour_start.json"
CHECKPOINT = SWITCH / "policy_512.pt"
RESUME = SWITCH / "resume.json"
BUDGET = 21600


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def updates(run):
    prefix = b"TORQUE_PPO "
    with run.with_suffix(".log").open("rb") as log:
        start = max(0, log.seek(0, os.SEEK_END) - 65536)
        log.seek(start)
        if start:
            log.readline()
        return [json.loads(line[len(prefix):]) for line in log
                if line.startswith(prefix) and line.endswith(b"\n")]


def throughput(rows):
    return round(median((b["samples"] - a["samples"]) / (b["elapsed_s"] - a["elapsed_s"])
                        for a, b in zip(rows, rows[1:])), 1)


def command_matches(pid, run=ORIGINAL, envs=512):
    try:
        args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except FileNotFoundError:
        return False
    return (b"run_local_torque.py" in args
            and b"--num-envs" in args and args[args.index(b"--num-envs") + 1] == str(envs).encode()
            and b"--out" in args and args[args.index(b"--out") + 1] == os.fsencode(run))


def checkpoint_and_stop(pid, run=ORIGINAL, envs=512, budget=BUDGET, checkpoint=CHECKPOINT, wait_seconds=110):
    status = run / "status.json"
    for _ in range(wait_seconds):
        if not command_matches(pid, run, envs):
            raise RuntimeError(f"The {envs}-world trainer is unavailable")
        state = read(status)
        if state["state"] != "running" or state["envs"] != envs or state["budget_s"] != budget:
            raise RuntimeError("The six-hour run is no longer eligible for a switch")
        if state["update"] > 0 and state["update"] % 10 == 0:
            data = (run / "policy.pt").read_bytes()
            rows = [row for row in updates(run) if row["update"] <= state["update"]]
            if len(rows) >= 6 and rows[-1]["update"] == state["update"]:
                baseline = throughput(rows[-6:])
                checkpoint.write_bytes(data)
                write(checkpoint.parent / "resume.json", {"kind": "saved_torque_ppo", "sha256": sha(data),
                                                          "source": str(run), "source_status": state})
                if read(status)["update"] != state["update"]:
                    continue
                os.kill(pid, signal.SIGTERM)
                for _ in range(50):
                    if not command_matches(pid, run, envs):
                        return state, baseline
                    time.sleep(.2)
                raise RuntimeError("The original trainer did not release the GPU")
        time.sleep(1)
    raise TimeoutError(f"No fresh {envs}-world checkpoint was found")


def start(run, initial, *args):
    with run.with_suffix(".log").open("xb") as log:
        return subprocess.Popen(
            [sys.executable, "-u", "run_local_torque.py", "--observation-mode", "board",
             "--anchored", "--initial", str(initial), "--out", str(run), *map(str, args)],
            stdout=log, stderr=subprocess.STDOUT)


def require_exit(job):
    code = job.wait()
    if code:
        raise RuntimeError(f"Trainer exited with code {code}")


def stop(job):
    if job is not None and job.poll() is None:
        job.terminate()
        try:
            job.wait(timeout=15)
        except subprocess.TimeoutExpired:
            job.kill()
            job.wait()


def measure(job, run):
    for _ in range(130):
        if job.poll() is not None:
            raise RuntimeError(f"1,024-world trainer exited with code {job.returncode}")
        status = run / "status.json"
        if status.is_file():
            state = read(status)
            if state["state"] == "error":
                raise RuntimeError(state["message"])
            if state["update"] >= 8:
                rows = updates(run)
                if len(rows) >= 8 and rows[-1]["update"] >= 8:
                    if not (state["optimizer_resumed"] and state["transition_restores"] > 0
                            and (run / "policy.pt").stat().st_size):
                        raise RuntimeError("The resumed trial did not restore training state")
                    return throughput(rows[-6:]), state["update"]
        time.sleep(2)
    raise TimeoutError("1,024-world trainer did not complete eight updates")


def evaluate(run):
    paired = {}
    for stage, checkpoint in (("before", Path(read(PROOF)["selected_checkpoint"])),
                              ("after", run / "policy.pt")):
        out = RUNS / f"handoff_local_6h_{stage}_96"
        require_exit(start(out, checkpoint, "--num-envs", 96, "--seed", 97615036))
        result = read(out / "status.json")
        if (result["seed"] != 97615036 or result["state"] != "complete" or result["finished"] != 96
                or result["checkpoint_sha256"] != sha(checkpoint.read_bytes())):
            raise ValueError(f"Invalid paired validation result for {stage}")
        paired[stage] = {k: result[k] for k in
                         ("checkpoint_sha256", "supported_50ms", "handoffs", "completed_stand_10s")}
    write(RUNS / "handoff_local_6h_final_pair.json",
          {"seed": 97615036, "worlds": 96, "progress": paired})


def main(pid):
    SWITCH.mkdir()
    status_path = SWITCH / "status.json"
    info = {"state": "waiting_for_512_checkpoint", "envs": 1024}
    write(status_path, info)
    try:
        old, baseline = checkpoint_and_stop(pid)
        remaining = math.ceil(BUDGET - old["elapsed_s"])
        resume_args = ("--stability-curriculum", "--contact-bank", RUNS / "six_hour_late_bank/contact_bank.pt",
                       "--local-readiness", PROOF, "--local-budget-seconds", remaining, "--resume-status",
                       RESUME, "--seed", old["seed"])
        run = RUNS / "handoff_local_6h_1024"
        info.update(state="benchmarking", original=old, baseline_fps=baseline,
                    remaining_budget_s=remaining, active_run=run.name)
        write(status_path, info)
        job = None
        try:
            job = start(run, CHECKPOINT, "--num-envs", 1024, *resume_args)
            faster, update = measure(job, run)
            info.update(benchmark_fps=faster, benchmark_update=update)
            if faster <= baseline:
                raise RuntimeError("The 1,024-world trial did not improve rollout throughput")
        except (KeyError, OSError, RuntimeError, ValueError) as exc:
            stop(job)
            run = RUNS / "handoff_local_6h_512_resume"
            info.update(state="fallback_512", envs=512, active_run=run.name, reason=str(exc))
            write(status_path, info)
            job = start(run, CHECKPOINT, "--num-envs", 512, *resume_args)
        else:
            info["state"] = "running_1024"
            write(status_path, info)
        require_exit(job)
        info["state"] = "validating"
        write(status_path, info)
        evaluate(run)
        info["state"] = "complete"
        write(status_path, info)
    except Exception as exc:
        info.update(state="error", reason=str(exc))
        write(status_path, info)
        raise


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    main(int(sys.argv[1]))
