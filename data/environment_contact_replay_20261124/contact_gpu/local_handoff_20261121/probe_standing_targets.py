"""Compute standing references from the calibrated geometry, then replay frozen actors."""
from copy import deepcopy
from pathlib import Path
import argparse
import math
import numpy as np
import mujoco
from ablate_getup_contact import OUT, BASE, ACTOR, launch, read, save, build_model, gaps

ARCHIVE = BASE.with_name("wheelleg-rail-robust-probe-v1.json")

def height_at_pose(model, standing):
    m = build_model(model)
    d = mujoco.MjData(m)
    d.qpos[:7] = [0, 0, .35, 1, 0, 0, 0]
    d.qpos[7:] = standing
    s = gaps(m,d)
    return float(s[0]-min(s[1:]))

def variants():
    archive, base = read(ARCHIVE), read(BASE)
    data = {}
    model = base["models"]["nominal"]
    old = archive["models"]["nominal"]
    q = base["calibration"]["standing_default_rad"]
    old_height = old["standing_clearance_m"]
    computed_old = height_at_pose(old, q)
    computed_base = height_at_pose(model, q)
    offsets = base["rollout_geometry_source"]["hip_effective_offsets_deg"]
    q_comp = q.copy()
    for joint, offset in zip((0,3),offsets):
        q_comp[joint] -= math.radians(offset)
    computed_compensated = height_at_pose(model, q_comp)
    data["original"] = base
    for name, pose, h in (("target_height", q, computed_base),
                          ("target_height_hips", q_comp, computed_compensated)):
        candidate = deepcopy(base)
        candidate["models"]["nominal"]["standing_clearance_m"] = h + old_height-computed_old
        candidate["calibration"]["standing_default_rad"] = pose
        candidate["rollout_geometry_source"]["standing_target_experiment"] = name
        data[name] = candidate
    return data, dict(old_reference_m=old_height, old_geometry_m=computed_old, field_geometry_m=computed_base,
                      field_hip_compensated_m=computed_compensated, old_q=q, hip_compensated_q=q_comp)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="*", default=["target_height", "target_height_hips"])
    parser.add_argument("--worlds", type=int, default=48)
    parser.add_argument("--seed", type=int, default=97615061)
    parser.add_argument("--folder", type=Path, default=OUT/"standing_targets")
    args = parser.parse_args()
    path = args.folder
    path.mkdir(parents=True, exist_ok=True)
    inputs, heights = variants()
    save(path/"standing_geometry.json",heights)
    print("Geometric standing targets", heights, flush=True)
    for name in args.cases:
        bundle = path/(name+".json")
        save(bundle,inputs[name])
        status=launch(path,name,bundle,actor=ACTOR,seed=args.seed,n=args.worlds,ticks=None,
                      extras=("--handoff-signals",))
        print(name, {k:status[k] for k in ("supported_50ms","handoffs","completed_stand_10s","finished")},flush=True)
if __name__ == "__main__":
    main()
