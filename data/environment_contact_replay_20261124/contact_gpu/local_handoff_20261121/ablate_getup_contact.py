"""Matched GPU ablations of the seated contact bundle."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import mujoco
import numpy as np
from calibrate_seated_field import gaps
from portable_wheelleg import build_model

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs/getup_transfer_20261123"
ACTOR = HERE / "runs/remote_robust_1h_archive_20261122/runs/remote_robust_1h/train_guarded_196608_x16/policy.pt"
ACTOR_SHA = "95c1ecb34113f00d4c4e6849625d826428289cf9b94c770b801780ad7e230c35"
BASE = HERE / "inputs/wheelleg-field-rest-20261122.json"
REAR = HERE / "inputs/wheelleg-field-rear-20261122.json"
SEED = 97615047
VARIANTS = {
    "rest": (),
    "contour": ("contour",),
    "contour_solver": ("contour", "solver"),
    "contour_belly_slip": ("contour", "belly_slip"),
    "contour_surface": ("contour", "solver", "belly_slip", "floor_slip"),
    "floor_slip": ("floor_slip",),
    "joint_stiction": ("joint_stiction",),
    "chassis_com": ("chassis_com",),
    "rear": ("contour", "solver", "belly_slip", "floor_slip", "joint_stiction", "chassis_com"),
}
def read(path):
    return json.loads(path.read_bytes())

def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")

def bundle(factors):
    if not factors:
        return read(BASE)
    old, rear = read(BASE), read(REAR)
    current = deepcopy(old)
    default, target, model = (pack["models"]["nominal"] for pack in (old, rear, current))
    old_geoms = default["bodies"][0]["geoms"]
    if "contour" in factors:
        model["board_clearance_geoms"] = deepcopy(old_geoms)
        model["bodies"][0]["geoms"] = deepcopy(target["bodies"][0]["geoms"])
        for g, original in zip(model["bodies"][0]["geoms"], target["bodies"][0]["geoms"]):
            if "solver" not in factors:
                g.pop("contact_solref", None)
                g.pop("contact_priority", None)
            if "belly_slip" not in factors:
                g["friction"] = old_geoms[0]["friction"]
        if len(factors) == len(VARIANTS["rear"]):
            current["banks"] = rear["banks"]
        else:
            # Match the lowest initial gap across profiles, leaving angles and joint position identical.
            a, b = build_model(default), build_model(model)
            da, db = mujoco.MjData(a), mujoco.MjData(b)
            for rows in current["banks"]["nominal"].values():
                for q in rows:
                    da.qpos[:] = q
                    db.qpos[:] = q
                    q[2] += float(min(gaps(a, da)) - min(gaps(b, db)))
    if "floor_slip" in factors:
        model["floor_friction"] = target["floor_friction"]
    if "chassis_com" in factors:
        model["bodies"][0]["com"] = target["bodies"][0]["com"]
    if "joint_stiction" in factors:
        for j, t in zip(model["joints"], target["joints"], strict=True):
            j["static_friction_nm"] = t["static_friction_nm"]
        for key in ("hip_breakaway_nm", "knee_breakaway_nm"):
            model[key] = target[key]
    current["rollout_geometry_source"]["transfer_ablation_factors"] = list(factors)
    return current

def launch(folder, name, profile_path, actor=ACTOR, seed=SEED, n=96, ticks=349, telemetry=True, extras=()):
    target = folder / name
    argv = [sys.executable, "-u", "evaluate_getup_contact.py" if telemetry else "run_local_torque.py"]
    if telemetry:
        argv += ["--telemetry", str(folder / (name + ".npz")), "--telemetry-steps", str(ticks or 550)]
        if ticks:
            argv += ["--prefix-eval-steps", str(ticks)]
    provenance = read(profile_path).get("rollout_geometry_source", {})
    profile = "field-rest"
    if "wheel_contact_width" in provenance:
        profile = "field-rear-transfer"
    elif "rear_contact" in provenance or set(provenance.get("transfer_ablation_factors", ())) == set(VARIANTS["rear"]):
        profile = "field-rear"
    # Historical banks can have the old profile label. The runner still checks the exact bundle hash.
    if "--contact-bank" in extras:
        proof = Path(extras[extras.index("--contact-bank") + 1]).parent / "status.json"
        if proof.is_file():
            profile = read(proof).get("environment_profile", profile)
    argv += ["--environment", profile, "--model-bundle", str(profile_path), "--observation-mode", "board",
             "--num-envs", str(n), "--seed", str(seed), "--randomization-profile", "mixed", "--anchored",
             "--initial", str(actor), "--out", str(target), *extras]
    with (folder / (name + ".log")).open("x") as log:
        subprocess.run(argv, cwd=HERE, stdout=log, stderr=subprocess.STDOUT, check=True)
    return read(target / "status.json")

def statistics(trace):
    with np.load(trace) as data:
        z = data["frames"]
        i = {k: j for j, k in enumerate(data["columns"])}
    alive = np.cumsum(z[..., i["done"]], axis=0) - z[..., i["done"]] == 0
    def v(key): return z[..., i[key]]
    post = alive & (v("phase") > 0)
    lifted = post & (v("belly_N") <= 2) & (v("clearance_m") > .02)
    enabled = post.any(0)
    elapsed = (v("age") - 102) * 10
    first = np.where(lifted, elapsed, np.inf).min(0)
    latch = lambda offset: alive & (v("age") == 102 + offset // 10)
    windows = {}
    for ms in (0, 50, 100, 200, 300, 450, 600, 800, 1200):
        mask = latch(ms)
        keys = ["belly_N", "right_N", "left_N", "clearance_m", "pitch_deg", "pitch_rate_rad_s",
                "right_knee_pos_rad", "left_knee_pos_rad", "right_knee_delivered_Nm", "left_knee_delivered_Nm",
                "right_knee_effort_Nm", "left_knee_effort_Nm"]
        windows[str(ms)] = {"n": int(mask.sum()), **{k: float(np.median(v(k)[mask])) for k in keys if mask.any()}}
    return dict(enabled=int(enabled.sum()), lifted=int(np.isfinite(first).sum()),
                first_lift_median_ms=float(np.median(first[np.isfinite(first)])) if np.isfinite(first).any() else None,
                peak_dual_dwell_ms=int(np.where(alive, v("support_ticks"), 0).max() * 10),
                bad_start=int((latch(0) & v("done").astype(bool)).sum()), windows=windows)

def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("variants", nargs="*", default=list(VARIANTS))
    cli.add_argument("--output", type=Path, default=OUT)
    cli.add_argument("--seed", type=int, default=SEED)
    args = cli.parse_args()
    if hashlib.sha256(ACTOR.read_bytes()).hexdigest() != ACTOR_SHA:
        raise ValueError("The frozen actor differs from the field checkpoint")
    args.output.mkdir(parents=True, exist_ok=True)
    summary_path = args.output / "ablation.json"
    report = read(summary_path) if summary_path.exists() else {}
    for name in args.variants:
        model = args.output / (name + ".json")
        factors = tuple(p for p in VARIANTS["rear"] if p != name.removeprefix("rear_without_")) if name.startswith("rear_without_") else VARIANTS[name]
        save(model, bundle(factors))
        state = launch(args.output, name, model, seed=args.seed)
        results = statistics(args.output / (name + ".npz"))
        results.update(factors=factors, supported_50ms=state["supported_50ms"], seed=args.seed,
                       handoffs=state["handoffs"], stand10=state["completed_stand_10s"], finished=state["finished"])
        report[name] = results
        save(summary_path, report)
        print(name, {k: v for k, v in results.items() if k != "windows"}, flush=True)

if __name__ == "__main__":
    main()
