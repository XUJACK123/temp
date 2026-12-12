"""Check whether pitch-axis angular momentum changes in the two selected field intervals."""
import json
from copy import deepcopy
from pathlib import Path

import mujoco
import numpy as np
import torch

from calibrate_supported_knee import audit, replay
from contact_replay import build_model
from register_support_camera_1128 import OUT, body_quaternions, link_angles
from replay_m3508_direct_1128 import CHECK, DEFAULT, FIT, build_profile, load_profile, prepare, read_capture


def slope(values, k, radius, dt=.002):
    times = np.arange(-radius, radius+1) * dt
    return times @ values[k-radius:k+radius+1] / (times @ times)


def momentum(model, pos, vel, lateral):
    d = mujoco.MjData(model)
    d.qpos[:] = pos
    d.qvel[:] = vel
    mujoco.mj_forward(model,d)
    mujoco.mj_subtreeVel(model,d)
    return d.subtree_angmom[model.body("base_link").id] @ lateral


def flat_axis(quat):
    lateral = audit.rotation(quat)[:,1].copy()
    lateral[2] = 0.
    return lateral / np.linalg.norm(lateral)


def check(b, hw, start):
    spec = b["models"]["nominal"]
    m = build_model(spec)
    sim = replay(b,hw,feedback=True,contact=True)
    kin = link_angles(hw,b)
    quat = body_quaternions(hw)
    samples=json.loads((Path(hw["tag"])/"high_frequency/result.json").read_bytes())["samples"]
    gyro=np.array([r["omega"] for r in samples if r["mode"]==3])
    np.testing.assert_array_equal(hw["ms"],np.arange(len(gyro))*2)
    assert np.array_equal(hw["ms"],np.arange(len(quat))*2)
    k, e = start//2, (start+50)//2
    indices = [k,e]
    axis = flat_axis(sim["link_qpos"][0,3:7])
    sim_h = [momentum(m,sim["link_qpos"][i],sim["link_qvel"][i],axis) for i in indices]
    impulses = sim["fixed_lateral_moment_Nm"][(sim["t_force"]>=start)&(sim["t_force"]<start+50)].sum(0) * m.opt.timestep
    dh = np.diff(sim_h).item()
    model_result = dict(change=dh,from_contacts_by_group=impulses.tolist(),closure_error=float(dh-impulses.sum()))
    field_axis = flat_axis(quat[0])
    rows = []
    for name, body_spec in (("direct",spec),("reference_v2",json.loads(audit.MODEL.read_bytes())["models"]["nominal"])):
        # Use the same body frames, change only rigid-body mass properties to check sensitivity.
        test = deepcopy(spec)
        assert [p["name"] for p in spec["bodies"]] == [p["name"] for p in body_spec["bodies"]]
        for p, src in zip(test["bodies"],body_spec["bodies"],strict=True):
            for key in ("mass","com","inertia","inertia_quat"):
                p[key] = src[key]
        mass_model = build_model(test)
        for radius in (2,4,6):
            for rate_source in ("field_gyro","orientation_difference"):
                values = []
                for i in indices:
                    v = np.r_[0.,0.,0.,gyro[i],slope(kin,i,radius)]
                    if rate_source == "orientation_difference":
                        rates=[]
                        for j in range(i-radius,i+radius):
                            pair = np.zeros(3)
                            mujoco.mju_subQuat(pair,quat[j+1],quat[j])
                            rates.append(pair/.002)
                        v[3:6] = np.mean(rates,axis=0)
                    pos=np.r_[0.,0.,.4,quat[i],kin[i]]
                    h = momentum(mass_model,pos,v,field_axis)
                    np.testing.assert_allclose(momentum(mass_model,pos,v+np.r_[.4,-.2,.6,np.zeros(9)],field_axis),h,atol=1e-9)
                    values.append(h)
                rows.append(dict(masses=name,half_window_ms=radius*2,body_rate_source=rate_source,
                                 start=values[0],end=values[1],change=values[1]-values[0]))
    print(hw["ms"][-1],"free sim closure",model_result,"field",[r["change"] for r in rows],flush=True)
    return dict(trace_sha256=hw["trace_sha"],window_ms=[int(hw["ms"][k]),int(hw["ms"][e])],sim=model_result,field=rows)


def main():
    config=json.loads((OUT/"m3508_direct_profile.json").read_bytes())
    profile=build_profile(json.loads(DEFAULT.read_bytes()),config)
    scale=json.loads((OUT/"m3508_visible_slow_arcs.json").read_bytes())["archive_angle_divisor"]
    with load_profile(profile) as b:
        tests={tag:check(b,prepare(read_capture(tag),config["shaft_kt_nm_per_a"],archive_angle_divisor=scale),start)
               for tag,start in ((FIT,450),(CHECK,620))}
    doc=dict(trials=tests, unit="N m s about the whole system COM along the initial horizontal pitch axis",
             contact_groups=["rear chassis","front chassis","middle chassis","right wheel","left wheel","other"],
             scope="Rigid-body COM angular momentum estimated from recorded IMU and encoder motion. Angular momentum of unmodelled spinning parts cannot be measured. Nonzero net impulse cannot locate an individual contact.")
    (OUT/"m3508_swing_external_impulse.json").write_text(json.dumps(doc,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        main()
