"""Summarize per-state wins, losses and duplicate-control variability."""
from pathlib import Path
import json
import numpy as np
from hero_pair_capture import EXPERIMENT


def read(p):
    return json.loads(p.read_bytes())


def summarize(path):
    data=read(path)
    ids=np.array(data["case_id"])
    if len(set(ids))!=len(ids):
        raise ValueError("Duplicate case ID in captured batch")
    groups=data["arms"]
    rl=np.asarray(groups["rl"]["success"])
    sham=np.asarray(groups["sham"]["success"])
    report={"n":len(ids),"archived_successes":ids[data["archive_pass"]].tolist() if data["archive_pass"] is not None else None,"arms":{}}
    for name,row in groups.items():
        if not all(row["finished"]):
            raise ValueError("Paired branch did not terminate")
        yes=np.asarray(row["success"])
        ticks=np.asarray(row["post_hold"])
        post=5*sum(row["teacher_ticks"])
        report["arms"][name]=dict(board=sum(row["board"]),sim_handoff=sum(row["physical"]),stand10=int(yes.sum()),
            stand_ids=ids[yes].tolist(),new_vs_rl=ids[yes&~rl].tolist(),lost_vs_rl=ids[~yes&rl].tolist(),
            new_vs_both=ids[yes&~rl&~sham].tolist(),lost_vs_both=ids[~yes&rl&sham].tolist(),
            median_post_support_ms=float(10*np.median(ticks)),held700ms_after=int((ticks>=70).sum()),
            requested_cap_exceed_fraction=sum(row["clip_substeps"])/post if post else None,
            median_peak_request_nm=np.median(row["requested_peak"],axis=0).tolist())
        if "best_gate_ratios" in row:
            m=np.array(row["best_gate_ratios"])
            names=("tilt","wheel_height_spread","height_error","omega","speed","posture","confidence","invalid")
            report["arms"][name]["closest_supported_frame"]={key:dict(above=int((col>1).sum()),median_ratio=float(np.median(col))) for key,col in zip(names,m.T)}
            report["arms"][name]["some_frame_all_ready"]=int((m<=1).all(1).sum())
    return report


if __name__=="__main__":
    results={actor:{tag:summarize(EXPERIMENT/f"{actor}_{tag}.json") for tag in ("paired2","wheel")} for actor in ("initial","final")}
    results["closest"]=summarize(EXPERIMENT/"final_readiness.json")
    fresh=EXPERIMENT/"fresh_2026112381"
    results["fresh_seed"]=2026112381
    results["fresh"]={actor:summarize(fresh/f"{actor}_locked.json") for actor in ("initial","final")}
    (EXPERIMENT/"summary.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    for actor in ("initial","final"):
        print(actor,[(name,v["stand_ids"],v["board"]) for name,v in results[actor]["wheel"]["arms"].items()])
    print(results["closest"]["arms"]["rl"]["closest_supported_frame"])
