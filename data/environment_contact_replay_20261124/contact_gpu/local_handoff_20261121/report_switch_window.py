"""Describe first threshold losses, switch windows, and native firmware replay."""
import argparse
import json
from pathlib import Path
import subprocess

import torch

from transfer_recovery import save_json

GATES = ("tilt", "wheel_height_spread", "clearance", "angular_velocity", "forward_velocity",
         "leg_pose", "confidence", "valid")


def frame_summary(row):
    return dict(ready_ratios=dict(zip(GATES, row[:8])), pre_gyro=row[8:11], pre_physical=row[11:14],
                pre_wheels=row[14:16], pre_velocity=row[16], dwell_before=int(row[18]),
                post_gyro=row[19:22], post_physical=row[22:25], motor_request=row[25:31],
                delivered_motor=row[31:37], previous_request=row[37:43], board_latched=bool(row[43]),
                sim_phase=int(row[44]), sim_ready=bool(row[45]), done=bool(row[47]),
                wheel_loads=row[49:51], belly=bool(row[51]), other_contact=bool(row[52]))


def analyze_run(folder):
    status = json.loads((folder/"status.json").read_text())
    cases = json.loads((folder/"cases.json").read_text())["cases"]
    if status["state"] != "complete" or not all(cases["finished"]):
        raise ValueError(f"Incomplete run at {folder}")
    audit = json.loads((folder/"gate_audit.json").read_text())
    trace = torch.load(folder/"switch_trace.pt", weights_only=True)
    complete = [i for i,p in enumerate(cases["passed"]) if p and cases["board_ticks"][i]>=1000]
    detailed = {}
    motor_file = folder/"motor_samples.pt"
    motor_samples = torch.load(motor_file, weights_only=True) if motor_file.exists() else None
    for j,i in enumerate(trace["ids"]):
        frames = trace["frames"][:,j]
        frames = frames[frames[:,46].bool()]
        latched = frames[:,43].nonzero().flatten()
        switched = len(latched)>0
        if switched:
            anchor, event = int(latched[0]), "board_command"
        elif frames[:,18].max() > 0:
            anchor, event = int(frames[:,18].argmax()), "longest_dwell_before"
        else:
            cost = (frames[:,:8]-1).clamp_min(0).sum(1)
            available = (frames[:,49:51].amin(1)>=.15) & ~frames[:,51].bool()
            if available.any():
                cost[~available] = torch.inf
            anchor, event = int(cost.argmin()), "closest_to_readiness"
        info = dict(anchor_type=event,
                    anchor_tick=anchor, max_dwell=int(frames[:,18].max()), total_ticks=len(frames),
                    board_overlap_ticks=cases["board_ticks"][i], stand10=i in complete,
                    window={str((t-anchor)*10): frame_summary(frames[t].tolist())
                            for t in range(max(0,anchor-10), min(len(frames),anchor+31))})
        if motor_samples is not None:
            data = motor_samples[:,j].contiguous().numpy().astype("<f4",copy=False)
            native = subprocess.run([str(folder.parent/"replay_startup_samples")],
                                     input=data.tobytes(), capture_output=True,check=True)
            cols = ("enable_ms","handoff_ms","failed_ms","complete_ms","peak_ready_ms","last_observed_ms","failure")
            info["native_2ms"] = dict(zip(cols,map(int,native.stdout.split()),strict=True))
        detailed[str(i)] = info
    result = dict(sha=status["checkpoint_sha256"], worlds=status["envs"], passed=complete,
                nominal_latch=sum(cases["board_handoff"]), elapsed_1s_engaged=sum(audit["engaged"]),
                lost_after_1s=sum(audit["failed"]), historical_label_after_measured_gate_loss=[
                    i for i in complete if audit["failed"][i]], cases=detailed)
    if (folder/"native_cohort.json").exists():
        native=json.loads((folder/"native_cohort.json").read_text())
        result["native_2ms_cohort"]=dict(
            engaged=[i for i,r in enumerate(native) if r["handoff_ms"]>=0],
            completed=[i for i,r in enumerate(native) if r["complete_ms"]>=0],
            failed_after_handoff=[i for i,r in enumerate(native) if min(r["handoff_ms"],r["failed_ms"])>=0],
            censored_after_handoff=[i for i,r in enumerate(native)
                                    if r["handoff_ms"]>=0 and max(r["failed_ms"],r["complete_ms"])<0],
            dwell_100ms=sum(r["peak_ready_ms"]>=100 for r in native),
            dwell_500ms=sum(r["peak_ready_ms"]>=500 for r in native),
            max_dwell_ms=max(r["peak_ready_ms"] for r in native))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("names",nargs="+")
    args=p.parse_args()
    result={name:analyze_run(args.root/name) for name in args.names}
    save_json(args.root/"window_summary.json",result)
    for name,v in result.items():
        print(name,{k:x for k,x in v.items() if k!="cases"})
        for case,info in v["cases"].items():
            x=info["window"]["0"]
            print(case,info["anchor_type"],info["max_dwell"],info["board_overlap_ticks"],
                  "pre/post yaw",round(x["pre_gyro"][2],3),round(x["post_gyro"][2],3),
                  info.get("native_2ms",{}))
