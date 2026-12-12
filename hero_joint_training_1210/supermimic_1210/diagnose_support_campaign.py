"""Read the pulse experiment's synchronized commands, effort and wheel support."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


def mean(values):
    return float(np.mean(values)) if values else None


def median(values):
    return float(np.median(values)) if values else None


def first_load_loss(samples):
    t, active, guard, _, belly, other, gap_r, gap_l, load_r, load_l = samples[:, :10].T
    carry = ((active > 0) & (guard == 0) & (belly == 0) & (other == 0)
             & (gap_r <= 8.) & (gap_l <= 8.) & (load_r >= .12) & (load_l >= .12) & (load_r+load_l >= .55))
    losses = np.flatnonzero(carry[:-1] & ~carry[1:]) + 1
    if not len(losses):
        return None
    index = int(losses[0])
    loads = samples[index, 8:10]
    gaps = samples[index, 6:8]
    if guard[index]:
        reason = "protection"
    elif belly[index] or other[index]:
        reason = "body_or_other_contact"
    elif max(gaps) > 8.:
        reason = "wheel_gap"
    elif min(loads) < .12:
        reason = "one_wheel_below_12pct" if max(loads) >= .12 else "both_wheels_below_12pct"
    else:
        reason = "total_load_below_55pct"
    return dict(index=index, elapsed_from_snapshot_ms=int(t[index]-t[0]), category=reason,
                weak_at_loss=int(np.argmin(loads)), loads_bw=loads.tolist(), gaps_mm=gaps.tolist())


def response_before_loss(motor, loss_index):
    base = motor[:2].mean(0)
    points = min(motor.shape[1], loss_index)
    change = np.abs(motor[2:, :points] - base[None, :points])
    target = change[..., :6].max(axis=-1)
    request = change[..., 6:12].max(axis=-1)
    effort = change[..., 12:18].max(axis=-1)
    target_set = (target >= .015).any(axis=1)
    effect = (effort >= .020).any(axis=1)
    request_set = (request >= .020).any(axis=1)
    lag = []
    for target_row, effect_row in zip(target, effort, strict=True):
        start = np.flatnonzero(target_row >= .015)
        reached = np.flatnonzero(effect_row >= .020)
        if len(start) and len(reached):
            after = reached[reached >= start[0]]
            if len(after):
                lag.append(int(after[0]-start[0])*10)
    return dict(pulses=len(motor)-2, reached_target=int(target_set.sum()),
                reached_submitted=int((target_set & request_set).sum()),
                reached_executed=int((target_set & effect).sum()), lag_ms=lag)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("probe", type=Path)
    args = cli.parse_args()
    report = json.loads((args.probe / "probe_result.json").read_text())
    cases = report["captures"]
    offset = 0
    rows = []
    by_phase = {}
    for directory in sorted(args.probe.glob("probe_[0-9][0-9]")):
        trace_path, = directory.glob("seed_*.npz")
        with np.load(trace_path) as trace, np.load(directory / "motor.npz") as motor:
            samples = trace["samples"]
            dynamics = motor["measured"]
        if len(samples) % 26 or len(samples) != len(dynamics):
            raise ValueError(f"The paired traces disagree in {directory}")
        for index in range(0, len(samples), 26):
            setup = cases[offset]
            offset += 1
            found = first_load_loss(samples[index])
            if found is None:
                continue
            response = response_before_loss(dynamics[index:index+26], found["index"])
            rows.append(dict(phase=setup["phase"], seed=setup["seed"], case=setup["case"], seat=setup["seat"],
                             initial_height_mm=setup["height_mm"], identified_weak=setup["weak_side"],
                             source=directory.name, first_loss=found, response=response))
    if offset != len(cases):
        raise ValueError("Diagnosis did not consume every recorded state group")
    for phase in ("low", "pre_loss"):
        group = [row for row in rows if row["phase"] == phase]
        events = [row["first_loss"] for row in group]
        signals = [row["response"] for row in group]
        by_phase[phase] = dict(states=len(group),
                               first_loss_from_start_median_ms=median([row["elapsed_from_snapshot_ms"] for row in events]),
                               category=dict(Counter(row["category"] for row in events)),
                               mean_weaker_load_at_loss_bw=mean([min(row["loads_bw"]) for row in events]),
                               pulses=sum(row["pulses"] for row in signals),
                               changed_target=sum(row["reached_target"] for row in signals),
                               changed_request_before_loss=sum(row["reached_submitted"] for row in signals),
                               changed_effort_before_loss=sum(row["reached_executed"] for row in signals),
                               command_to_effort_median_ms=median([v for row in signals for v in row["lag_ms"]]))
    result = dict(physical_control_period_ms=10, starts_analyzed=len(rows), phases=by_phase,
                  repeated_confirmed=report["confirmed"], cases=rows)
    (args.probe / "loss_diagnosis.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(by_phase, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
