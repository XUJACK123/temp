"""Single-shaft trajectory constraint and camera-based initial free-base state diagnostics."""
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from calibrate_supported_knee import audit, load_dense
from contact_replay import Plant, as_tensor, build_model
from localize_loaded_response_1128 import causal_rate, surfaces
from register_support_camera_1128 import (FRAME, OUT, PIXELS, at_frames, body_quaternions,
                                          geometry, link_angles, render)


def shafts(q):
    sign = np.array([1.,-1.])
    hip = q[..., [0,3]]*sign
    theta = q[..., [1,4]]*sign + np.pi/2
    half = np.arctan2(np.sin(theta),.84 + np.cos(theta))
    return np.stack([hip,hip+2*half],axis=-1).reshape(q.shape[:-1]+(4,))


def observed_state(hw, bundle):
    q = link_angles(hw,bundle)
    quats = body_quaternions(hw)
    pos = np.c_[np.zeros((len(q),3)),quats,q]
    m = build_model(bundle["models"]["nominal"])
    floor = surfaces(m,bundle["models"]["nominal"],pos)
    pos[:,2] = [r[0] for r in floor]
    rows = json.loads((Path(hw["tag"])/"high_frequency/result.json").read_bytes())["samples"]
    rate = np.array([r["omega"] for r in rows if r["mode"] == 3])
    return pos,rate


def free_segment(model, plant, hw, pos, omega, motor, start, shaft, kp, root=None):
    k = start//2
    dt = model.opt.timestep
    count = round(.002/dt)
    target = shafts(pos[k:k+31,7:])
    d = mujoco.MjData(model)
    d.qpos[:] = pos[k]
    d.qvel[:] = np.r_[0,0,causal_rate(pos[:,2],k,7),omega[k],causal_rate(pos[:,7:],k,7)]
    if root is not None:
        d.qpos[2] = root[0]
        d.qvel[:3] = root[1]
    mujoco.mj_forward(model,d)
    # Both shafts use the motor-side coordinate, before simulated encoder flexure.
    kd = 2*np.sqrt(kp*.045)
    corrections, observations = [], []
    for j in range(31):
        obs = plant.encoder_positions(as_tensor(d.qpos[7:]),as_tensor(motor[k+j-1]))[0].numpy().copy()
        observations.append(obs)
        if j == 30:
            break
        eff,invalid = plant.effort(as_tensor(d.qpos[7:]),as_tensor(d.qvel[6:]),as_tensor(motor[k+j]))
        if invalid.item():
            return {"spring_table_exceeded":True}
        base = eff[0].numpy().copy()
        target_rate = (target[j+1]-target[j])/.002
        for sub in range(count):
            d.qfrc_applied[6:] = base
            if shaft is not None:
                # J^T times a virtual motor-shaft torque (Nm). The right hip is direct;
                # the second motor is mounted on the chassis and drives both coordinates.
                grad = np.array([1., 0.])
                if shaft == 1:
                    grad[1] = 1./plant.linkage(as_tensor(d.qpos[7:]))[0,0].item()
                angle = shafts(d.qpos[7:])[shaft]
                request = kp*(target[j,shaft]+target_rate[shaft]*sub*dt-angle)
                request += kd*(target_rate[shaft]-grad@d.qvel[6:8])
                d.qfrc_applied[6:8] += request*grad
                corrections.append(request)
            mujoco.mj_step(model,d)
    obs = np.array(observations)
    field = hw["q"][k:k+31]
    residual = np.degrees((obs-obs[0])-(field-field[0]))
    motor_error = np.degrees((shafts(obs)-shafts(obs[0]))-(shafts(field)-shafts(field[0])))
    return dict(shaft_error_rms_deg=np.sqrt((motor_error**2).mean(0)).tolist(),
                shaft_error_final_deg=motor_error[-1].tolist(),
                joint_error_rms_deg=np.sqrt((residual**2).mean(0)).tolist(),
                sim_delta_deg=np.degrees(obs[-1]-obs[0]).tolist(),
                field_delta_deg=np.degrees(field[-1]-field[0]).tolist(),
                extra_torque_median_nm=float(np.median(corrections)) if corrections else 0.,
                extra_torque_abs_p95_nm=float(np.percentile(abs(np.array(corrections)),95)) if corrections else 0.)


def camera_tracks(hw, bundle, pos):
    reg = json.loads((OUT/"registration.json").read_bytes())
    points,axis,_ = geometry(bundle["models"]["nominal"],pos[:,3:7],pos[:,7:])
    clock0 = FRAME[0]/60-reg["frame_time_ms"][0]/1000
    for cfg in reg["trials"]:
        cap = cfg["cap_m"]
        offsets = np.array([0.,0.,cap,cap*.4,cap*.5])
        clock = clock0 + cfg["clock_shift_frames"]/60
        pts = at_frames(points+axis[:,None,:]*offsets[None,:,None],hw["ms"],clock)
        _, xyz = render(pts,PIXELS[:,:3],np.radians(cfg["camera_deg"]),cfg["focal"])
        np.testing.assert_allclose((xyz[:,2]-xyz[0,2])*1000,cfg["field_root_z_change_mm"],atol=1e-5)
        times = FRAME/60-clock
        xyz = xyz-xyz[0]
        xyz[:,2] += pos[0,2]
        yield {k:cfg[k] for k in ("focal","cap_m","clock_shift_frames")},times,xyz


def camera_roots(hw, bundle, pos, starts):
    for cfg,times,xyz in camera_tracks(hw,bundle,pos):
        roots = {}
        for ms in starts:
            i = np.searchsorted(times,ms/1000)-1
            assert 0 <= i < len(times)-1
            vel = (xyz[i+1]-xyz[i])/(times[i+1]-times[i])
            z = xyz[i,2]+vel[2]*(ms/1000-times[i])
            roots[ms] = z,vel
        yield cfg,roots


def main():
    bundle = json.loads(audit.MODEL.read_bytes())
    spec = bundle["models"]["nominal"]
    assert spec["linkage_ratio"] == .84
    model = build_model(spec)
    plant = Plant(spec,bundle["calibration"],"cpu")
    out = {}
    for tag in ("222642","223449"):
        hw = load_dense(tag)
        pos,omega = observed_state(hw,bundle)
        motor = hw["current"]*bundle["nominal_nm_per_feedback_amp"]
        starts = (350,380,398,430)
        windows = {}
        out[tag] = dict(trace_sha256=hw["trace_sha"], shaft_windows=windows)
        for start in starts:
            windows[start] = variants = {}
            for label,axis,kp in (("free",None,0.),("hip",0,1200.),("knee_motor",1,1200.),
                                  ("hip_stiffer",0,3000.),("knee_motor_stiffer",1,3000.)):
                variants[label] = free_segment(model,plant,hw,pos,omega,motor,start,axis,kp)
            if start==380:
                print(tag,[(k,round(r["sim_delta_deg"][1],2),round(r["extra_torque_abs_p95_nm"],1)) for k,r in variants.items()],flush=True)
        if tag == "223449":
            rows = []
            for cfg,roots in camera_roots(hw,bundle,pos,starts):
                group = {}
                for start,(z,v) in roots.items():
                    group[start] = dict(z_offset_from_nominal_mm=float((z-pos[start//2,2])*1000),
                                        velocity_m_s=v.tolist(),free=free_segment(model,plant,hw,pos,omega,motor,start,None,0.,(z,v)))
                rows.append(dict(camera=cfg,windows=group))
            out[tag]["camera_starts"] = rows
    (OUT/"loaded_shaft_constraint.json").write_text(json.dumps(out,allow_nan=False)+"\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        main()
