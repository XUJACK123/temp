"""Find a faster CUDA training shape and run until a requested wall-clock cutoff."""

from datetime import datetime
from pathlib import Path
import math
import os
from statistics import median
import subprocess
import sys
import time

from run_remote_robust_1h import EVALUATIONS, RUN, TRAIN_SEED, compare, validate
from scale_handoff_parallel import gpu_sample, start_production, verify
from switch_handoff_to_1024 import checkpoint_and_stop, read, require_exit, start, stop, throughput, updates, write


BENCH = RUN / "device_peak"
STATUS = RUN / "status.json"
DEV_SEED = 97615044
DEV_WORLDS = 32


def benchmark(envs, factor, args, checkpoint):
    out = BENCH / f"probe_{envs}_x{factor}"
    job = start(out, checkpoint, "--num-envs", envs, "--updates", 3,
                "--fused-adam", "--ppo-minibatch-scale", factor, *args)
    gpu = []
    try:
        expires = time.monotonic() + 210
        while job.poll() is None:
            if time.monotonic() >= expires:
                raise TimeoutError("The three-update probe did not finish")
            path = out / "status.json"
            if path.is_file() and read(path).get("update", 0) >= 1:
                try:
                    gpu.append(gpu_sample())
                except (OSError, ValueError, subprocess.SubprocessError):
                    pass
            time.sleep(2)
        code = job.wait()
        if code:
            status = out / "status.json"
            reason = read(status).get("message") if status.is_file() else None
            raise RuntimeError(reason or f"Trainer exited with code {code}")
        state = verify(out, envs, 3)
        records = updates(out)
        if state["state"] != "complete" or len(records) != 3:
            raise RuntimeError("Incomplete timing window")
        return dict(state="complete", envs=envs, factor=factor, checkpoint=str(out / "policy.pt"),
                    fps=throughput(records), ppo_s=round(median(x["update_s"] for x in records[1:]), 3),
                    collection_s=round(median(x["collection_s"] for x in records[1:]), 3),
                    ppo_batch_samples=state["ppo_batch_samples"],
                    peak_device_mib=max(x["device_used_mib"] for x in records),
                    gpu_median_pct=median(x["util"] for x in gpu) if gpu else None,
                    gpu_max_pct=max(x["util"] for x in gpu) if gpu else None)
    finally:
        stop(job)


def wait_for_supervisor(pid):
    for _ in range(30):
        try:
            command = Path(f"/proc/{pid}/cmdline").read_bytes()
        except FileNotFoundError:
            return
        if b"tune_remote_ppo.py" not in command:
            return
        time.sleep(.5)
    raise RuntimeError("Previous supervisor did not release the run")


def main(pid, previous_pid, deadline):
    info = read(STATUS)
    if info["state"] != "running":
        raise RuntimeError("No active training segment")
    BENCH.mkdir()
    checkpoint = BENCH / "policy_before_peak.pt"
    old_run = Path(info["active_run"])
    old = read(old_run / "status.json")
    segment, _ = checkpoint_and_stop(pid, run=old_run, envs=old["envs"], budget=old["budget_s"],
                                     checkpoint=checkpoint, wait_seconds=380)
    wait_for_supervisor(previous_pid)
    segments = [info["prior_segment"], segment]
    args = ("--stability-curriculum", "--randomization-profile", "mixed", "--contact-bank",
            RUN / "calibrated_contact_bank/contact_bank.pt", "--local-readiness", RUN / "readiness.json",
            "--resume-status", BENCH / "resume.json", "--seed", TRAIN_SEED + 4)
    info.update(state="device_benchmarking", prior_segments=segments, peak_benchmarks=[],
                deadline_unix=deadline, reason=None)
    start_search = time.time()

    def probe(envs, factor):
        info["active_run"] = str(BENCH / f"probe_{envs}_x{factor}")
        write(STATUS, info)
        try:
            result = benchmark(envs, factor, args, checkpoint)
        except (KeyError, OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
            result = dict(state="error", envs=envs, factor=factor, reason=str(exc))
        info["peak_benchmarks"].append(result)
        return result

    try:
        best = dict(envs=segment["envs"], factor=1, fps=segment["fps"], checkpoint=str(checkpoint))
        for factor in (2, 4, 8, 16):
            result = probe(segment["envs"], factor)
            if result["state"] != "complete":
                break
            gain = result["fps"] / best["fps"] - 1
            if gain > 0:
                best = result
            if gain < .04:
                break
        factor = best["factor"]
        for envs in (98304, 131072, 196608, 262144):
            if time.time() - start_search >= 400:
                info["stop_reason"] = "Speed-test time budget reached"
                break
            result = probe(envs, factor)
            if result["state"] != "complete":
                info["stop_reason"] = result["reason"]
                break
            gain = result["fps"] / best["fps"] - 1
            if gain > 0:
                best = result
            if gain < .04 or result["peak_device_mib"] >= .90 * 32607:
                info["stop_reason"] = "Throughput plateau or available VRAM"
                break

        if best["factor"] != 1:
            info.update(state="development_replay", active_run=str(BENCH / "dev_before"))
            write(STATUS, info)
            before = validate(BENCH / "dev_before", checkpoint, "mixed", DEV_SEED, DEV_WORLDS)
            info["active_run"] = str(BENCH / "dev_after")
            write(STATUS, info)
            after = validate(BENCH / "dev_after", Path(best["checkpoint"]), "mixed", DEV_SEED, DEV_WORLDS)
            info["development"] = {label: row["completed_stand_10s"]
                                   for label, row in (("before", before), ("after", after))}
            if after["completed_stand_10s"] + 3 < before["completed_stand_10s"]:
                best = dict(envs=segment["envs"], factor=1, fps=segment["fps"])
                info["selection_reason"] = "Faster probe regressed on the paired seated replay"

        envs, factor = best["envs"], best["factor"]
        out = RUN / f"train_peak_{envs}_x{factor}"
        remaining = max(1, math.ceil(deadline - time.time()))
        info.update(state="starting_training", active_run=str(out), envs=envs,
                    selected_minibatch_scale=factor, selected_fps=best["fps"], remaining_budget_s=remaining)
        write(STATUS, info)
        job = start_production(out, envs,
                               (*args, "--fused-adam", "--ppo-minibatch-scale", factor,
                                "--local-deadline-unix", deadline, "--local-budget-seconds", remaining),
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
    main(int(sys.argv[1]), int(sys.argv[2]), datetime.fromisoformat(sys.argv[3]).timestamp())
