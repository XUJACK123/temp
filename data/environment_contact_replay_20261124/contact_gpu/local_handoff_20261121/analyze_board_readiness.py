"""Summarize the first lost readiness sample in already captured trajectories."""
import argparse
from collections import Counter
from pathlib import Path

import torch

from transfer_recovery import save_json


GATES = ("tilt", "left_right_height_spread", "height_error", "angular_rate",
         "forward_speed", "leg_posture", "observer_confidence", "observer_valid")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    trace = torch.load(args.trace, weights_only=True)
    counts, starts, reached = Counter(), [], 0
    for case, frames in zip(trace["cases"], trace["frames"].transpose(0, 1)):
        active = frames[:, 27].bool()
        ready = (frames[:, :8] <= 1).all(1) & active
        first = (ready & frames[:, 28].bool()).nonzero().flatten()
        if first.numel() == 0:
            continue
        start = int(first[0])
        interrupts = (~ready[start:]).nonzero().flatten()
        end = start + int(interrupts[0]) if len(interrupts) else len(ready)
        if end - start >= 100:
            reached += 1
        blockers = []
        if end < len(ready) and end - start < 100:
            blockers = [name for i, name in enumerate(GATES) if frames[end, i] > 1]
            if not active[end]:
                blockers.append("stop_or_reset")
            counts.update(blockers)
        window = []
        for tick in range(max(0, start-5), min(len(frames), end+3)):
            values = frames[tick].tolist()
            window.append(dict(tick=tick, board_ready=bool(ready[tick]), gate_ratio=dict(zip(GATES, values[:8])),
                               gyro_rad_s=values[8:11], forward_m_s=values[11],
                               wheels_rad_s=values[12:14], prior_motor_nm=values[14:20],
                               action=values[20:26], prior_dwell_ticks=int(values[26]),
                               dual_support=bool(values[28])))
        starts.append(dict(case=case, first_tick=start, first_dwell_ticks=end-start,
                           first_blockers=blockers, frames=window))
    save_json(args.output, dict(source=str(args.trace), worlds=len(trace["cases"]), first_ready=len(starts),
                               first_streak_reached_1s=reached, blockers=dict(counts),
                               tick_seconds=trace["tick_seconds"], cases=starts))
    print(f"{len(starts)}/{len(trace['cases'])} reached readiness; first streak >=1 s: {reached}; {dict(counts)}")


if __name__ == "__main__":
    main()
