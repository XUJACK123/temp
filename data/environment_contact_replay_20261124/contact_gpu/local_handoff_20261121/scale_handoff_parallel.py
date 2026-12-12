"""Benchmark three CUDA batch sizes and resume the same net training budget."""

import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

from switch_handoff_to_1024 import (
    BUDGET, PROOF, RUNS, SWITCH, checkpoint_and_stop, evaluate, read, require_exit,
    sha, start, stop, throughput, updates, write,
)

SCALE = RUNS / "handoff_local_6h_scale"
HARDWARE = RUNS / "handoff_local_6h_hardware"
THERMAL = RUNS / "handoff_local_6h_thermal"
TRIAL_UPDATES = 6
HARDWARE_SIZES = (5096, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 98304)


def verify(run, envs, update):
    state = read(run / "status.json")
    if (state["envs"] != envs or not state["optimizer_resumed"] or state["update"] < update
            or state["transition_restores"] <= 0 or not (run / "policy.pt").stat().st_size):
        raise RuntimeError(f"{envs}-world run did not restore or save its training state")
    return state


def available_host_mib():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024
    raise RuntimeError("WSL available memory telemetry is missing")


def gpu_sample():
    fields = ("utilization.gpu,temperature.gpu,power.draw,memory.total,"
              "clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown,"
              "clocks_event_reasons.sw_power_cap")
    result = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                            text=True, capture_output=True, timeout=5, check=True)
    util, temp, watts, total, thermal_hw, thermal_sw, power = map(str.strip, result.stdout.splitlines()[0].split(","))
    return dict(util=float(util), temp=float(temp), watts=float(watts), total_mib=int(total),
                thermal="Active" in (thermal_hw, thermal_sw), power=power == "Active")


def trial(envs, args, folder, checkpoint, track_hardware):
    run = folder / f"probe_{envs}"
    job = start(run, checkpoint, "--num-envs", envs, "--updates", TRIAL_UPDATES, *args)
    gpu = []
    host = []
    try:
        deadline = time.monotonic() + 240
        while track_hardware and job.poll() is None:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"{envs}-world trial exceeded the sampling window")
            host.append(available_host_mib())
            if len(host) >= 3 and max(host[-3:]) < 256:
                raise RuntimeError("WSL available memory stayed below 256 MiB")
            path = run / "status.json"
            if path.is_file() and read(path).get("update", 0) >= 2:
                try:
                    gpu.append(gpu_sample())
                except (OSError, ValueError, subprocess.SubprocessError):
                    pass
            time.sleep(2)
        code = job.wait(timeout=240)
        if code:
            status = run / "status.json"
            reason = read(status).get("message") if status.is_file() else None
            raise RuntimeError(reason or f"Trainer exited with code {code}")
        state = verify(run, envs, TRIAL_UPDATES)
        rows = updates(run)
        if state["state"] != "complete" or len(rows) != TRIAL_UPDATES:
            raise RuntimeError("Incomplete throughput measurement")
        result = {"envs": envs, "state": "complete", "fps": throughput(rows[1:]),
                  "peak_device_mib": max(row["device_used_mib"] for row in rows),
                  "samples": state["samples"]}
        if host:
            result["min_host_mib"] = round(min(host))
        if gpu:
            result["gpu"] = dict(samples=len(gpu), median_util_pct=median(row["util"] for row in gpu),
                                 max_temp_c=max(row["temp"] for row in gpu),
                                 median_watts=round(median(row["watts"] for row in gpu), 1),
                                 total_mib=gpu[0]["total_mib"],
                                 thermal_samples=sum(row["thermal"] for row in gpu),
                                 power_cap_samples=sum(row["power"] for row in gpu))
        return result
    finally:
        stop(job)


def start_production(run, envs, args, checkpoint):
    job = start(run, checkpoint, "--num-envs", envs, *args)
    try:
        for _ in range(120):
            if job.poll() is not None:
                raise RuntimeError(f"Trainer exited with code {job.returncode}")
            path = run / "status.json"
            if path.is_file():
                status = read(path)
                if status["state"] == "error":
                    raise RuntimeError(status["message"])
                if status.get("update", 0) >= 1:
                    verify(run, envs, 1)
                    return job
            time.sleep(2)
        raise TimeoutError(f"The {envs}-world production run did not start")
    except Exception:
        stop(job)
        raise


def hardware_limit(benchmarks, envs, sizes=HARDWARE_SIZES):
    if benchmarks[-1]["state"] != "complete":
        return f"The {envs}-world trial did not complete"
    if len(benchmarks) >= 3:
        newest = benchmarks[-1]["fps"]
        prior = benchmarks[-2]["fps"]
        older = max(row["fps"] for row in benchmarks[:-2])
        if newest <= prior * .94 or max(prior, newest) <= older * 1.07:
            return "Increasing parallelism stopped improving warmed throughput"
    if envs != sizes[-1]:
        latest = benchmarks[-1]
        gpu = latest.get("gpu")
        if gpu and len(benchmarks) >= 2:
            previous = benchmarks[-2]
            slope = max(0., (latest["peak_device_mib"] - previous["peak_device_mib"])
                        / (envs - previous["envs"]))
            next_envs = sizes[sizes.index(envs) + 1]
            estimate = latest["peak_device_mib"] + slope * (next_envs - envs)
            if estimate >= gpu["total_mib"] * .94:
                return f"The measured VRAM trend puts {next_envs} worlds near device capacity"
    return None


def main(pid, hardware=False):
    folder = HARDWARE if hardware else SCALE
    previous = read((SCALE if hardware else SWITCH) / "status.json")
    expected_state = "running" if hardware else "running_1024"
    if previous["state"] != expected_state:
        raise RuntimeError("The active training segment differs from the requested source")
    source = RUNS / previous["active_run"]
    old_envs = previous["envs"]
    folder.mkdir()
    checkpoint = folder / f"policy_{old_envs}.pt"
    status_path = folder / "status.json"
    info = {"state": "waiting_for_checkpoint", "benchmarks": []}
    write(status_path, info)
    try:
        current, live_throughput = checkpoint_and_stop(
            pid, run=source, envs=old_envs, budget=previous["remaining_budget_s"], checkpoint=checkpoint)
        segments = [*previous["segments"], current] if hardware else [previous["original"], current]
        elapsed = sum(segment["elapsed_s"] for segment in segments)
        remaining = math.ceil(BUDGET - elapsed)
        args = ("--stability-curriculum", "--contact-bank", RUNS / "six_hour_late_bank/contact_bank.pt",
                "--local-readiness", PROOF, "--resume-status", folder / "resume.json", "--seed", current["seed"])
        info.update(state="benchmarking", segments=segments, remaining_budget_s=remaining,
                    prior_envs=old_envs, prior_fps=live_throughput)
        for envs in (HARDWARE_SIZES if hardware else (1024, 2048, 5096)):
            info.update(probing_envs=envs)
            write(status_path, info)
            try:
                result = trial(envs, args, folder, checkpoint, hardware)
            except (KeyError, OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
                result = {"envs": envs, "state": "error", "reason": str(exc)}
            info["benchmarks"].append(result)
            if hardware:
                limit = hardware_limit(info["benchmarks"], envs)
                if limit:
                    info["limit_reason"] = limit
                    break
        tested = [row for row in info["benchmarks"] if row["state"] == "complete"]
        selected = max(tested, key=lambda row: row["fps"])["envs"] if tested else old_envs
        info.update(state="resuming", probing_envs=None, selected_envs=selected)
        production = (*args, "--local-budget-seconds", remaining)
        for envs in dict.fromkeys((selected, old_envs)):
            run = folder / f"train_{envs}"
            info.update(envs=envs, active_run=str(run.relative_to(RUNS)))
            write(status_path, info)
            try:
                job = start_production(run, envs, production, checkpoint)
            except (KeyError, OSError, RuntimeError, ValueError) as exc:
                if envs == old_envs:
                    raise
                info.update(fallback_reason=str(exc))
            else:
                break
        info["state"] = "running"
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


def cool_gpu():
    for _ in range(60):
        if gpu_sample()["temp"] <= 80:
            return
        time.sleep(3)
    raise RuntimeError("GPU temperature has not dropped to 80 C")


def monitor_temperature(job):
    hot_samples = 0
    while job.poll() is None:
        try:
            sample = gpu_sample()
            hot_samples = hot_samples + 1 if sample["temp"] >= 85 else 0
            if hot_samples >= 3:
                return True
        except (OSError, ValueError, subprocess.SubprocessError):
            hot_samples = 0
        time.sleep(5)
    require_exit(job)
    return False


def resume_cool():
    status_path = HARDWARE / "status.json"
    info = read(status_path)
    if info["state"] != "benchmarking":
        raise RuntimeError("Expected a stopped hardware sweep checkpoint")
    checkpoint = HARDWARE / "policy_5096.pt"
    info.update(interrupted_envs=info["probing_envs"], probing_envs=None, state="cooling",
                limit_reason="User stopped scaling to reduce heat",
                temperature_guard_c=85, selected_envs=2048)
    run_temperature_plan(info, status_path, checkpoint, (2048, 1024))


def reconfigure_thermal(pid):
    info = read(HARDWARE / "status.json")
    if info["state"] != "running" or info["envs"] != 2048:
        raise RuntimeError("Expected the active 2,048-world training segment")
    THERMAL.mkdir()
    status_path = THERMAL / "status.json"
    write(status_path, {"state": "waiting_for_checkpoint"})
    checkpoint = THERMAL / "policy_2048.pt"
    segment, _ = checkpoint_and_stop(pid, run=RUNS / info["active_run"], envs=2048,
                                      budget=info["remaining_budget_s"], checkpoint=checkpoint)
    segments = [*info["segments"], segment]
    info.update(state="cooling", active_run=None, segments=segments, limit_reason=None,
                selected_envs=5096, fallback_envs=2048,
                remaining_budget_s=math.ceil(BUDGET - sum(stage["elapsed_s"] for stage in segments)))
    run_temperature_plan(info, status_path, checkpoint, (5096, 2048))


def run_temperature_plan(info, status_path, checkpoint, sizes):
    write(status_path, info)
    try:
        for envs in sizes:
            cool_gpu()
            run = status_path.parent / f"train_cool_{envs}"
            stop_file = status_path.parent / f"stop_{envs}.request"
            info.update(state="resuming", envs=envs, active_run=str(run.relative_to(RUNS)))
            write(status_path, info)
            job = start_production(
                run, envs,
                ("--stability-curriculum", "--contact-bank", RUNS / "six_hour_late_bank/contact_bank.pt",
                 "--local-readiness", PROOF, "--resume-status", checkpoint.parent / "resume.json",
                 "--local-stop-file", stop_file,
                 "--seed", info["segments"][-1]["seed"], "--local-budget-seconds", info["remaining_budget_s"]),
                checkpoint)
            info["state"] = "running"
            write(status_path, info)
            if monitor_temperature(job):
                info["state"] = "saving_for_temperature"
                write(status_path, info)
                stop_file.touch(exist_ok=False)
                require_exit(job)
            segment = read(run / "status.json")
            if segment["state"] == "complete":
                info["state"] = "validating"
                write(status_path, info)
                evaluate(run)
                info["state"] = "complete"
                write(status_path, info)
                return

            if segment["state"] != "paused":
                raise RuntimeError(f"Unexpected temperature stop status: {segment['state']}")
            checkpoint = run / "policy.pt"
            write(run / "resume.json", {"kind": "saved_torque_ppo", "sha256": sha(checkpoint.read_bytes()),
                                       "source": str(run), "source_status": segment})
            info["segments"].append(segment)
            remaining = math.ceil(BUDGET - sum(segment["elapsed_s"] for segment in info["segments"]))
            info.update(state="cooling", remaining_budget_s=remaining, active_run=None,
                        limit_reason=f"{envs} worlds reached 85 C on three consecutive samples")
            write(status_path, info)
        info["state"] = "paused_temperature"
        write(status_path, info)
    except Exception as exc:
        info.update(state="error", reason=str(exc))
        write(status_path, info)
        raise


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    if sys.argv[1] == "--resume-cool":
        resume_cool()
    elif sys.argv[1] == "--reconfigure-thermal":
        reconfigure_thermal(int(sys.argv[2]))
    else:
        main(int(sys.argv[1]), hardware="--hardware" in sys.argv[2:])
