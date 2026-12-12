"""Test transferable bilateral wheel parameters against both encoders and the near-side camera."""
from copy import deepcopy
import hashlib
import itertools
import json

import mujoco
import numpy as np
import torch

from calibrate_supported_knee import audit, load_dense, replay
from contact_replay import build_model, BELLY_PARTS
from replay_leg_polarity import OUT
from screen_wheel_support_1128 import compare, until


def candidate(bundle, grip, inertia):
    result = deepcopy(bundle)
    spec = result["models"]["nominal"]
    for side in ("right", "left"):
        geom = next(b for b in spec["bodies"] if b["name"] == side + "_wheel")["geoms"][0]
        wheel = next(j for j in spec["joints"] if j["name"] == side[0] + "_wheel_Joint")
        geom["friction"][0] = grip
        wheel["armature"] = inertia
    return result


def video_windows(bundle, hw, sim):
    model = build_model(bundle["models"]["nominal"])
    data = mujoco.MjData(model)
    wheel, base = model.body("right_wheel").id, model.body("base_link").id
    radius = model.geom_size[model.body_geomadr[wheel], 0]
    axis_velocity = np.empty(6)
    hub, spin = [], []
    for i,(pos,vel) in enumerate(zip(sim["link_qpos"],sim["link_qvel"])):
        data.qpos[:] = pos
        data.qvel[:] = vel
        mujoco.mj_forward(model,data)
        if i == 0:
            forward = data.xmat[base].reshape(3,3)[:,0].copy()
            forward[2] = 0
            forward /= np.linalg.norm(forward)
            lateral = np.cross([0.,0.,1.],forward)
        mujoco.mj_objectVelocity(model,data,mujoco.mjtObj.mjOBJ_BODY,wheel,axis_velocity,0)
        hub.append(data.xpos[wheel] @ forward / radius)
        spin.append(axis_velocity[:3] @ lateral)
    total_spin = np.r_[0.,np.cumsum(.5 * (np.array(spin)[1:] + spin[:-1]) * np.diff(hw["ms"]) / 1000)]
    video = json.loads((OUT / "right_rolling.json").read_bytes())["results"]
    results = {}
    for key in ("32_40","40_46","46_52"):
        target = video[key]["0"]
        t = target["ms"]
        select = (sim["t_force"] >= t[0]) & (sim["t_force"] < t[1])
        dx = np.diff(np.interp(t,hw["ms"],hub)).item()
        da = np.diff(np.interp(t,hw["ms"],total_spin)).item()
        results[key] = dict(ms=t, hub_radii=dx, spin_rad=da, mismatch_rad=dx-da,
                            field_hub_radii=target["field_travel_over_radius"],
                            field_spin_rad=float(np.radians(target["field_world_spin_deg"])),
                            field_mismatch_rad=target["field_rolling_mismatch_rad"],
                            sim_right_wheel_Fz_mean_N=float(sim["fz"][select,3].mean()),
                            sim_right_wheel_Fx_mean_N=float(sim["fx"][select,3].mean()),
                            sim_front_guides_Fz_mean_N=float(sim["part_fz"][select,BELLY_PARTS.index("front_outer")].mean()))
    return results


def main():
    bundle = json.loads(audit.MODEL.read_bytes())
    hw = until(load_dense("222642"), 524)
    fit = []
    for mu,j in itertools.product((.12,.25,.45,.75),(.001,.0025,.0045,.007,.012)):
        row = compare(hw,replay(candidate(bundle,mu,j),hw,feedback=True))
        fit.append(dict(grip=mu,armature=j,**row))
    ref = next(r for r in fit if r["grip"] == .75 and r["armature"] == .0045)
    scale = np.maximum([*ref["rms"],*ref["knee_abs_error"]], [1.] * 7 + [3.] * 2)
    for row in fit:
        row["score"] = float((np.r_[row["rms"], row["knee_abs_error"]] / scale).mean())
    best = min((r for r in fit if not r["spring_excursions"]), key=lambda r:r["score"])
    print("Selected on first trial", best, flush=True)
    validation = {}
    hw = load_dense("223449")
    for label, row in (("baseline",ref),("selected",best)):
        b = candidate(bundle,row["grip"],row["armature"])
        sim = replay(b,hw,feedback=True,contact=True)
        detail = compare(until(hw,524), {**sim, "q":sim["q"][:263], "pitch":sim["pitch"][:263]})
        windows = video_windows(b,hw,sim)
        if label == "baseline":
            native = json.loads((OUT / "right_rolling.json").read_bytes())["results"]
            for key,w in windows.items():
                np.testing.assert_allclose(w["mismatch_rad"],native[key]["0"]["sim_rolling_mismatch_rad"],atol=.0001)
        validation[label] = dict(grip=row["grip"],armature=row["armature"],
                                 first_524_ms=detail,video=windows)
        print(label, "knees",detail["knee"],"R mismatch",
              [round(v["mismatch_rad"],3) for v in windows.values()],flush=True)
    payload = dict(model_sha=hashlib.sha256(audit.MODEL.read_bytes()).hexdigest(),fit=fit,
                   fit_trial="222642", validation_trial="223449", selected=best, validation=validation)
    (OUT / "wheel_inertia_grip.json").write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        main()
