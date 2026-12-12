"""Reconstruct hip-relative hub motion and isolate leg and wheel currents in free direct-drive replay."""
import json

import mujoco
import numpy as np
import torch

from calibrate_supported_knee import replay
from contact_replay import build_model
from register_support_camera_1128 import OUT, link_angles
from replay_m3508_direct_1128 import CHECK, DEFAULT, FIT, W, build_profile, load_profile, prepare, read_capture

LEGS = [0,1,3,4]


class HubGeometry:
    def __init__(self, model):
        self.model = model
        self.data = mujoco.MjData(model)
        names = (("rf0_Joint","r_wheel_Joint"),("lf0_Joint","l_wheel_Joint"))
        self.joints = np.array([[model.joint(x).id for x in pair] for pair in names])

    def body_x(self, joints):
        # Body frame +X points forward. The hip and wheel hinge axes locate the two joint centres.
        d = self.data
        d.qpos[:7] = [0,0,0,1,0,0,0]
        d.qpos[7:] = joints
        mujoco.mj_kinematics(self.model,d)
        return 1000*(d.xanchor[self.joints[:,1],0]-d.xanchor[self.joints[:,0],0])

    def decompose(self, trace):
        # Exact symmetric attribution of the two finite angle changes in each 2 ms step:
        # average both orders of moving hip and knee. Wheel angle is checked independently.
        pos = np.array([self.body_x(q) for q in trace])
        phase_test = trace.copy()
        phase_test[:,W] += [1.71,-2.46]
        check = np.array([self.body_x(q) for q in phase_test])
        np.testing.assert_allclose(pos,check,rtol=0,atol=1e-9)
        hip_first, knee_first = trace[:-1].copy(), trace[:-1].copy()
        hip_first[:,[0,3]] = trace[1:,[0,3]]
        knee_first[:,[1,4]] = trace[1:,[1,4]]
        h = np.array([self.body_x(q) for q in hip_first])
        k = np.array([self.body_x(q) for q in knee_first])
        hip = .5*(h-pos[:-1]+pos[1:]-k)
        knee = .5*(k-pos[:-1]+pos[1:]-h)
        np.testing.assert_allclose(hip+knee,np.diff(pos,axis=0),rtol=0,atol=1e-8)
        return pos,hip,knee


def run_currents(bundle, hw, keep_legs, keep_wheels):
    curr = hw["current"].copy()
    if not keep_legs:
        curr[:,LEGS] = 0
    if not keep_wheels:
        curr[:,W] = 0
    return replay(bundle,dict(hw,current=curr),feedback=True,contact=True)


def rms(x):
    return np.sqrt(np.mean(x**2,axis=0))


def compare(geom, hw, field_x, hip, knee, replays):
    t = hw["ms"]
    x = {k:np.array([geom.body_x(q[7:]) for q in s["link_qpos"]]) for k,s in replays.items()}
    active = replays["legs_and_wheels"]
    data = {}
    end = int(t[-1])
    for a,b in [(0,200),(200,350),(350,450),(450,end),(0,end)]:
        lo,hi = np.searchsorted(t,[a,b])
        idx = slice(lo,hi+1)
        field_delta = field_x[hi]-field_x[lo]
        win = dict(ms=[a,b],field_delta_mm=field_delta.tolist(),field_span_mm=np.ptp(field_x[idx],axis=0).tolist(),
                   field_hip_contribution_mm=hip[lo:hi].sum(0).tolist(),field_knee_contribution_mm=knee[lo:hi].sum(0).tolist(),
                   field_avg_abs_hip_step_mm=np.mean(abs(hip[lo:hi]),axis=0).tolist(),
                   field_avg_abs_knee_step_mm=np.mean(abs(knee[lo:hi]),axis=0).tolist(),branches={})
        for name,s in replays.items():
            motion = x[name][idx]
            force_t = (s["t_force"]>=a)&(s["t_force"]<b)
            win["branches"][name] = dict(net_mm=(motion[-1]-motion[0]).tolist(),
                body_relative_x_vs_field_rmse_mm=rms(motion-field_x[idx]).tolist(),
                x_max_difference_from_all_mm=np.max(abs(motion-x["legs_and_wheels"][idx]),axis=0).tolist(),
                x_rms_difference_from_all_mm=rms(motion-x["legs_and_wheels"][idx]).tolist(),
                body_pitch_difference_from_all_rms_deg=rms(s["pitch"][idx]-active["pitch"][idx]).item(),
                mean_wheel_load_N=np.mean(s["fz"][force_t,3:5],axis=0).tolist(),
                field_hip_knee_R_then_L_rmse_deg=np.degrees(rms(s["q"][idx][:,LEGS]-hw["q"][idx][:,LEGS])).tolist())
        data[f"{a}_{b}"] = win
    return data


def main():
    cfg = json.loads((OUT/"m3508_direct_profile.json").read_bytes())
    profile = build_profile(json.loads(DEFAULT.read_bytes()),cfg)
    scale = json.loads((OUT/"m3508_visible_slow_arcs.json").read_bytes())["archive_angle_divisor"]
    result = {}
    for tag in (FIT,CHECK):
        hw = prepare(read_capture(tag),cfg["shaft_kt_nm_per_a"],archive_angle_divisor=scale)
        with load_profile(profile) as b:
            geom = HubGeometry(build_model(b["models"]["nominal"]))
            q = link_angles(hw,b)
            pos,hip,knee = geom.decompose(q)
            runs = {n:run_currents(b,hw,l,w) for n,l,w in (
                ("legs_and_wheels",True,True),("legs_only",True,False),
                ("wheels_only",False,True),("passive",False,False))}
            result[tag] = compare(geom,hw,pos,hip,knee,runs)
        for k in ("200_350","350_450",f"0_{int(hw['ms'][-1])}"):
            item = result[tag][k]
            print(tag,k,"observed",item["field_delta_mm"],"hip",item["field_hip_contribution_mm"],
                  "knee",item["field_knee_contribution_mm"],"rms diff legs-only / wheels-only",
                  [item["branches"][n]["x_rms_difference_from_all_mm"] for n in ("legs_only","wheels_only")],flush=True)
    out=dict(order=["right","left"],frame="wheel hinge centre minus hip hinge centre, projected onto body-fixed +X (forward)",
             method="Field angle reconstruction with encoder deflection removed. Hip/knee incremental attribution averages both orders. Free-dynamics ablation uses the same real start and playback; springs, gravity, lateral mass, wheel inertia and floor contacts remain active in every branch.",
             trials=result)
    (OUT/"m3508_leg_swing_drives.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        main()
