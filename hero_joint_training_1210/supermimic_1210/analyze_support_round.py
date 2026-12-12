"""Summarize post-contact failure timing and quiet support from saved blind-test traces."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


def streak(time, mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    if not len(edges):
        return 0, None, None
    begin, end = edges[::2], edges[1::2]
    intervals = time[end-1]-time[begin]
    index = intervals.argmax()
    return int(intervals[index]), int(begin[index]), int(end[index])


def episode(samples, skew, preparation_start_ms=None, measure_late_balance=False):
    t, on, guard, h, belly, other, gr, gl, fr, fl, roll, pitch, wr, wp, upright = samples.T
    valid = (on > 0) & (guard == 0) & (belly == 0) & (other == 0)
    came_off = np.maximum.accumulate((on>0) & (((gr>8.) & (fr<.06)) | ((gl>8.) & (fl<.06))))
    carrying = valid & (gr<=8.) & (gl<=8.) & (fr>=.12) & (fl>=.12) & (fr+fl>=.55)
    strict = carrying & ~came_off
    transition = np.flatnonzero(strict & (h>=35.))
    settled = (np.maximum(abs(roll), abs(pitch)) <= np.deg2rad(8.)) & (np.maximum(abs(wr), abs(wp))<=.5)
    controlled = (abs(pitch) <= np.deg2rad(10.)) & (abs(wp)<=2.)
    high = strict & (h>=80.)
    high_ms, start, end = streak(t, high)
    stand_ms, stand_begin, _ = streak(t, high & settled & (upright > 0))
    first_35 = t[transition[0]] if len(transition) else None
    lift_window = (t > first_35) & (t <= first_35+150.) if first_35 is not None else np.zeros(len(t), bool)
    unload = bool((lift_window & valid & (np.maximum(fr, fl)<.02) & (np.minimum(gr, gl)>.5)).any())
    event = None
    if end is not None and end < len(t):
        i = end
        flags = []
        if guard[i]:
            flags.append("guard")
        if belly[i] or other[i]:
            flags.append("body_contact")
        if h[i] < 80.:
            flags.append("height_below_80mm")
        if min(fr[i], fl[i]) < .12 or fr[i]+fl[i] < .55 or max(gr[i], gl[i]) > 8.:
            flags.append("wheel_support")
        event = dict(flags=flags, time_ms=int(t[i]), height_mm=float(h[i]), pitch_deg=float(np.rad2deg(pitch[i])),
                     pitch_rate_rad_s=float(wp[i]), wheel_load_bw=[float(fr[i]), float(fl[i])],
                     wheel_skew_mm=float(skew[i]), guard=int(guard[i]))
    result = dict(reaches_35=first_35 is not None, reaches_80=bool(high.any()), dual_unload_after_35=unload,
                  high_ms=high_ms, controlled_high_ms=streak(t, high & controlled)[0],
                  quiet_high_ms=streak(t, high & settled)[0], strict_stand_ms=stand_ms,
                  strict_stand_start_ms=int(t[stand_begin]) if stand_begin is not None else None, high_failure=event,
                  start_ms=int(t[start]) if start is not None else None)
    if preparation_start_ms is not None:
        entry = (t>=preparation_start_ms) & (t<=1500.) & strict
        catches = np.flatnonzero(entry & (h>=15.))
        loaded_approach = entry & (h>=47.) & (h<=105.)
        controlled_entry = (loaded_approach & (np.maximum(abs(roll), abs(pitch))<=.28)
                            & (np.maximum(abs(wr), abs(wp))<=1.60))
        result["preparation"] = dict(first_load_ms=int(t[catches[0]]) if len(catches) else None,
                                     pitch_rate_at_first_load=float(wp[catches[0]]) if len(catches) else None,
                                     controlled_entry_ms=streak(t,controlled_entry)[0],
                                     hip_limit_stop=bool((guard.astype(np.int64)&1).any()))
    if measure_late_balance:
        loaded = high & (h<=160.)
        same_episode = np.r_[False,np.diff(t)>0.]
        speed = np.divide(np.diff(h,prepend=h[0]),np.diff(t,prepend=t[0]),
                          out=np.zeros_like(h),where=same_episode)
        biased = (np.minimum(fr,fl)<.32*np.maximum(fr+fl,.01)) & loaded
        result["late_balance"] = dict(loaded_ticks=int(loaded.sum()),
                                      weak_share_ticks=int(biased.sum()),
                                      rapid_biased_ticks=int((biased & (speed>.18)).sum()),
                                      balanced_high_ms=streak(t,loaded & ~biased)[0])
    return result


def reconstruct_handoffs(samples):
    """Reapply the simulator gate to the recorded policy ticks."""
    import torch
    from train_support_handoff import StandingHandoff, handoff_readiness
    from train_support_reward_ab import blend_support

    torch.set_num_threads(1)
    series = torch.from_numpy(samples)
    rows, ticks, _ = series.shape
    ids = torch.arange(rows)
    gate = StandingHandoff(ids)
    hold, blend = torch.zeros_like(ids), torch.zeros_like(ids)
    first = torch.full_like(ids, -1)
    streak, longest = torch.zeros_like(ids), torch.zeros_like(ids)
    readiness_peak = torch.zeros_like(ids, dtype=series.dtype)
    late_loaded = torch.zeros_like(ids, dtype=torch.bool)
    for j in range(ticks):
        raw = series[:, j]
        live = (raw[:, 1]>0) & (raw[:, 2]==0)
        features = raw.new_zeros((rows, 16))
        features[:, :2] = raw[:, 8:10]
        features[:, 3] = raw[:, 3]*.01
        features[:, 4:6] = raw[:, 6:8]*.01
        features[:, 6:8] = raw[:, 4:6]
        features[:, 8:10] = raw[:, 10:12]
        features[:, 13:15] = raw[:, 12:14]*.10
        features[:, 15] = raw[:, 0]*.001
        hold, blend = blend_support(features, live, hold, blend)
        readiness_peak = torch.maximum(readiness_peak, handoff_readiness(features)*(blend>0)*live)
        late_loaded |= (raw[:, 0]>=1050.) & (raw[:, 3]>=110.) & (raw[:, 8:10].amin(-1)>=.12) & live & (blend>0)
        gate.scale(features, live & (blend>0))
        first = torch.where((first<0) & gate.latched, raw[:, 0].long(), first)
        streak = (streak + 1)*gate.latched
        longest = torch.maximum(longest, streak)
    return [dict(first_ms=int(start), longest_ms=int(length), peak_readiness=float(ready), late_loaded_110mm=bool(loaded))
            for start, length, ready, loaded in zip(first, (longest-1).clamp_min(0)*10, readiness_peak, late_loaded, strict=True)]


def analyze(directory):
    source = json.loads((directory / "result.json").read_text(encoding="utf-8"))
    track_handoffs = "handoff_confirmation_ticks" in source["settings"]
    early_ms = source["settings"].get("preparation_start_ms")
    track_late_balance = source["settings"].get("late_load_balance",False)
    names = tuple(source["evaluation"][0]["groups"])
    pooled, skew_frames, matched = ({name: [] for name in names} for _ in range(3))
    for batch in source["evaluation"]:
        seed = batch["seed"]
        folder = directory / f"review_{seed}"
        with np.load(folder / f"seed_{seed}.npz") as capture, np.load(folder / "sync.npz") as sync:
            samples, seats, skew = capture["samples"], capture["seats"], sync["skew_mm"]
        per_group = {}
        size = batch["groups"][names[0]]["n"]
        for group, name in enumerate(names):
            take = slice(group*size, (group+1)*size)
            rows = [dict(seed=seed, case=index+1, seat=int(seat)+1,
                         **episode(trace, centers, early_ms, track_late_balance))
                    for index, (trace, seat, centers) in enumerate(zip(samples[take], seats[take], skew[take], strict=True))]
            if track_handoffs and group>=3:
                for row, result in zip(rows, reconstruct_handoffs(samples[take]), strict=True):
                    row["handoff"] = result
            per_group[name] = rows
            pooled[name].extend(rows)
            s = samples[take]
            valid = ((s[:,:,1]>0) & (s[:,:,2]==0) & (s[:,:,3]>=35.) & (s[:,:,4:6].max(-1)==0.) &
                     (s[:,:,6:8].max(-1)<=8.) & (s[:,:,8:10].min(-1)>=.12) & (s[:,:,8:10].sum(-1)>=.55))
            skew_frames[name].extend(skew[take][valid].tolist())
        comparable = [i for i in range(size) if all(per_group[n][i]["reaches_35"] for n in names[2:])]
        for name in names:
            matched[name].extend([per_group[name][i] for i in comparable])
    outcome = {}
    for name, rows in pooled.items():
        batches = [batch["groups"][name] for batch in source["evaluation"]]
        batch_seeds = [batch["seed"] for batch in source["evaluation"]]
        peak = sorted((r for r in rows if r["reaches_80"]), key=lambda r: (r["high_ms"], r["controlled_high_ms"]), reverse=True)
        stand_examples = [{key:r[key] for key in ("seed", "case", "seat", "strict_stand_ms", "strict_stand_start_ms")}
                          for r in rows if r["strict_stand_ms"]>=1000]
        strict_stand_1s = [sum(r["seed"] == seed for r in stand_examples) for seed in batch_seeds]
        strict_stand_10s = [sum(r["seed"] == seed and r["strict_stand_ms"]>=10000 for r in stand_examples)
                            for seed in batch_seeds]
        retained_low = all(g["retained"] >= .9*b["common_parent_low100"]
                           for g,b in zip(batches,source["evaluation"],strict=True))
        flags = Counter(flag for row in peak if row["high_failure"] for flag in row["high_failure"]["flags"])
        q = np.quantile(skew_frames[name], [.5,.9]).tolist() if skew_frames[name] else [None,None]
        outcome[name] = dict(trials=len(rows), low100=sum(g["low100"] for g in batches),
                             retained_by_batch=[g["retained"] for g in batches], reach35=sum(r["reaches_35"] for r in rows),
                             reach80=len(peak), longest_high_ms=max(r["high_ms"] for r in rows),
                             longest_controlled_high_ms=max(r["controlled_high_ms"] for r in rows),
                             longest_quiet_high_ms=max(r["quiet_high_ms"] for r in rows),
                             high120_by_batch=[g["high120"] for g in batches], stand10s_by_batch=[g["stand10s"] for g in batches],
                             longest_strict_stand_ms=max(r["strict_stand_ms"] for r in rows),
                             strict_stand1s_by_batch=strict_stand_1s, strict_stand10s_by_batch=strict_stand_10s,
                             strict_stand_examples=stand_examples,
                             full_parameter_candidate=(len(strict_stand_1s)==2 and all(strict_stand_1s) and retained_low
                                                       and len({r["seat"] for r in stand_examples})>=2),
                             skew_median_p90_mm=q, matched_35=len(matched[name]),
                             matched_dual_unloads=sum(r["dual_unload_after_35"] for r in matched[name]),
                             high_failure_flags=dict(flags), best=peak[:3])
        if early_ms is not None:
            entry = [r["preparation"] for r in rows]
            loads = [q["first_load_ms"] for q in entry if q["first_load_ms"] is not None]
            pitch_rates = [abs(q["pitch_rate_at_first_load"]) for q in entry if q["pitch_rate_at_first_load"] is not None]
            outcome[name]["preparation"] = dict(loaded_cases=len(loads),
                                               median_first_load_ms=float(np.median(loads)) if loads else None,
                                               median_abs_pitch_rate_at_first_load=float(np.median(pitch_rates)) if pitch_rates else None,
                                               controlled_entry20=sum(q["controlled_entry_ms"]>=20 for q in entry),
                                               longest_controlled_entry_ms=max(q["controlled_entry_ms"] for q in entry),
                                               hip_limit_stops=sum(q["hip_limit_stop"] for q in entry))
        if track_late_balance:
            late = [r["late_balance"] for r in rows]
            outcome[name]["late_balance"] = dict(cases_reaching_band=sum(q["loaded_ticks"]>0 for q in late),
                                                 loaded_ticks=sum(q["loaded_ticks"] for q in late),
                                                 weak_share_ticks=sum(q["weak_share_ticks"] for q in late),
                                                 rapid_biased_ticks=sum(q["rapid_biased_ticks"] for q in late),
                                                 longest_balanced_high_ms=max(q["balanced_high_ms"] for q in late))
        if track_handoffs and "handoff" in rows[0]:
            completed = [dict(seed=r["seed"], case=r["case"], seat=r["seat"], **r["handoff"])
                         for r in rows if r["handoff"]["first_ms"]>=0]
            outcome[name].update(reconstructed_handoffs=len(completed),
                                 handoff_1s=sum(r["longest_ms"]>=1000 for r in completed), examples=completed,
                                 peak_readiness=max(r["handoff"]["peak_readiness"] for r in rows),
                                 late_loaded_110mm=sum(r["handoff"]["late_loaded_110mm"] for r in rows))
    return dict(net_seconds=source["net_seconds"], qualified=source["qualified"],
                repeatable_parent_low_by_batch=[b["common_parent_low100"] for b in source["evaluation"]], models=outcome)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    metrics = analyze(args.directory)
    (args.directory / "transition_analysis.json").write_text(json.dumps(metrics, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({name: {k: v for k, v in model.items() if k != "best"}
                      for name, model in metrics["models"].items()}, indent=2))
