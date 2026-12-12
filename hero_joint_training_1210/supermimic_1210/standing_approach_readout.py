"""Analyze command, observed motion and support around Case 24 entry."""
import json
from pathlib import Path

import numpy as np


def readout(folder):
    rows = json.loads((folder/"rows.json").read_text())
    with np.load(folder/"board_action.npz") as captured, np.load(next(folder.glob("seed_*.npz"))) as physics:
        board, command, motors = captured["board"], captured["action"], captured["motor_nm"]
        samples = physics["samples"]
    baseline = {r["pair"]:r for r in rows if r["group"]==0}
    details = []
    for row in rows:
        lane = row["lane"]
        original = baseline[row["pair"]]
        origin = original["first_ms"] or original["trigger_ms"] or 2200
        timestamps = samples[lane,:,0]
        last = min(len(timestamps),board.shape[1])
        selection = (abs(timestamps[:last]-origin)<=300) & (samples[lane,:last,1]>0)
        if not selection.any():
            details.append(dict(pair=row["pair"],group=row["group"],no_live_samples=True))
            continue
        action = command[lane,:last][selection]
        state = board[lane,:last][selection]
        physical = samples[lane,:last][selection]
        drive = motors[lane,:last][selection]
        relative = (physical[:,0]-origin).astype(int)
        measured = {
            "relative_ms":relative.tolist(),
            "normalized_knee_targets":action[:,1][:,[1,4]].tolist(),
            "observed_knee_rad_s":(state[:,[14,17]]*20).tolist(),
            "normalized_wheel_targets":action[:,1][:,[2,5]].tolist(),
            "observed_pitch_rad_s":(state[:,1]*4).tolist(),
            "observed_wheel_rad_s":(state[:,[15,18]]*20).tolist(),
            "applied_hero_wheel_nm":drive[:,[5,4]].tolist(),
            "wheel_load_bw":physical[:,8:10].tolist(),
            "wheel_gap_mm":physical[:,6:8].tolist(),
        }
        load = physical[:,8:10].sum(1)
        post = relative>=0
        details.append(dict(pair=row["pair"], group=row["group"], native_route=row["native_route"],
            trigger_ms=row["trigger_ms"], first_ms=row["first_ms"], bounded_ms=row["bounded_ms"], guard=row["guard"],
            wheel_target_near_limit_frames=int((abs(action[:,1][:,[2,5]])>=.98).any(1).sum()),
            lowest_total_load_after_reference_entry=float(load[post].min()) if post.any() else None,
            peak_wheel_gap_after_reference_entry_mm=float(physical[post,6:8].max()) if post.any() else None,
            max_normalized_wheel_correction=float(abs(action[:,1][:,[2,5]]-action[:,0][:,[2,5]]).max()),
            max_normalized_knee_correction=float(abs(action[:,1][:,[1,4]]-action[:,0][:,[1,4]]).max()),
            trace=measured))
    result = dict(alignment="A group first strict entry, otherwise A gate or 2200 ms",
                  native_mismatch_pairs=[r["pair"] for r in rows if r["group"]==0 and r["native_route"]!=0],
                  details=details)
    target = folder/"entry_readout.json"
    temporary = target.with_suffix(".partial")
    temporary.write_text(json.dumps(result,indent=2))
    temporary.replace(target)
    for group in sorted({r["group"] for r in details}):
        cases = [r for r in details if r["group"]==group and not r.get("no_live_samples")]
        print(group, dict(n=len(cases), saturated=sum(r["wheel_target_near_limit_frames"]>0 for r in cases),
                          stand_ms=[r["bounded_ms"] for r in cases]))


if __name__ == "__main__":
    import sys

    readout(Path(sys.argv[1]))
