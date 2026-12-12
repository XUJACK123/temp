"""Compare unconstrained replays to synchronized hub/guide image tracks and board attitude."""
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

import calibrate_knee_release_1128 as barrier
import isolate_bilateral_release_1128 as iso
from calibrate_supported_knee import audit, digest, load_dense, replay
from compare_right_wheel_video import wheel_image
from register_support_camera_1128 import (
    CENTRE, FRAME, OUT, PIXELS, PRIOR, VIDEO, at_frames, body_quaternions,
    camera_basis, geometry, link_angles, render,
)


def configure():
    base = barrier.BASE = iso.BASE = json.loads(audit.MODEL.read_bytes())
    _, iso.ANCHORS = barrier.old_anchors()
    calibration = json.loads((OUT / "bilateral_bench_generalization.json").read_bytes())["bench_fit"]
    iso.Q0 = np.asarray(calibration["signed_q0_rad"])
    iso.TORQUE = np.asarray(calibration["known_net_in_extension_nm"])
    iso.STIFF = calibration["stiffness"]
    return base


def rgb_frames():
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(VIDEO), "-frames:v", "67",
                                   "-vf", "scale=960:540", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    return np.frombuffer(raw, np.uint8).reshape(67, 540, 960, 3)


def track_guide(rgb, historic):
    # Circle contrast independent of encoder, gyro and simulated camera projection.
    anchors = np.vstack((historic, [[690, 416], [720, 416], [748, 414], [785, 410]]))
    anchor_ids = np.r_[np.arange(len(historic)), [60, 62, 64, 66]]
    query = np.arange(len(rgb))
    seeds = np.stack([np.interp(query, anchor_ids, col) for col in anchors.T], axis=1)
    dy, dx = np.mgrid[-13:14,-13:14]
    theta = np.linspace(0., 2*np.pi, 24, endpoint=False)
    rays = np.stack((np.cos(theta), np.sin(theta)), axis=1)
    found = []
    for frame, seed in zip(rgb, seeds):
        centres = np.rint(seed + np.c_[dx.ravel(), dy.ravel()]).astype(int)
        def ring(radius):
            xy = centres[:,None,:] + np.rint(radius*rays).astype(int)
            samples = frame[xy[:,:,1], xy[:,:,0]].astype(float)
            return np.minimum(samples[:,:,0],samples[:,:,1])-samples[:,:,2], samples.mean(axis=2)
        color, light = ring(10)
        rim, _ = ring(17)
        _, dark = ring(3)
        found.append(centres[np.argmax((color-rim+.35*(light-dark)).mean(axis=1))])
    return np.array(found)


def background_translation(gray):
    # Median shifts of stationary textured patches, only used to remove camera jitter.
    corners = [(65,35), (800,73), (883,127), (820,447), (63,475)]
    all_shifts = []
    for frame in gray:
        shifts = []
        for x, y in corners:
            patch = gray[12, y:y+24, x:x+24].astype(float)
            region = frame[y-5:y+29,x-5:x+29].astype(float)
            windows = np.lib.stride_tricks.sliding_window_view(region, (24,24))
            dy, dx = np.unravel_index(np.argmin(np.mean((windows-patch)**2, axis=(-2,-1))), (11,11))
            shifts.append([dx-5,dy-5])
        all_shifts.append(shifts)
    return np.array(all_shifts)


def points_world(b, sim, cap):
    pos = sim["link_qpos"]
    pts, axis, _ = geometry(b["models"]["nominal"], pos[:,3:7], pos[:,7:])
    offsets = np.array([0.,0.,cap,.4*cap,.5*cap])
    yaw0 = np.arctan2(*audit.rotation(pos[0,3:7])[[1,0],0])
    c, s = np.cos(yaw0), np.sin(yaw0)
    return (pts+axis[:,None]*offsets[None,:,None]+pos[:,None,:3]) @ np.array([[c,-s,0],[s,c,0],[0,0,1]])


def image_prediction(hw,b,sim,cfg,clock,frames):
    focal, cap = cfg["focal"], cfg["cap_m"]
    angles = np.radians(cfg["camera_deg"])
    pts, axis, _ = geometry(b["models"]["nominal"], body_quaternions(hw), link_angles(hw,b))
    offsets = np.array([0.,0.,cap,.4*cap,.5*cap])
    anchors = at_frames(pts+axis[:,None]*offsets[None,:,None], hw["ms"], clock)
    _, origins = render(anchors, PIXELS[:,:3], angles, focal)
    world = points_world(b,sim,cap)
    translation = origins[0]+anchors[0,2]-world[0,2]
    camera = (world+translation) @ camera_basis(angles).T
    assert camera[:,:,2].min()>0
    screen = CENTRE + focal*camera[:,:,:2]/camera[:,:,2,None]
    t = 1000*(frames/60.-clock)
    assert t.min()>=0 and t.max()<=hw["ms"][-1]
    return np.stack([np.interp(t,hw["ms"],x) for x in screen.reshape(len(screen),-1).T],axis=1).reshape(len(t),5,2)


def attitude(q):
    w,x,y,z=q.T
    yaw=np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
    return np.degrees(np.stack((np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y)),
                                np.arcsin(np.clip(2*(w*y-x*z),-1.,1.)), yaw),axis=1))


def attitude_field(hw):
    packet=json.loads((Path(hw["tag"])/"episode.json").read_bytes())["samples"]
    ticks={r["tick_ms"]:r["quaternion_wxyz"] for r in packet}
    if all(int(t+hw["origin"]) in ticks for t in hw["ms"]):
        return attitude(np.array([ticks[int(t+hw["origin"])] for t in hw["ms"]])),"recorded quaternion"
    return attitude(body_quaternions(hw)),"gravity plus integrated yaw rate"


def main():
    b=configure()
    hw=load_dense("223449")
    field_att,att_src=attitude_field(hw)
    registered=json.loads((OUT/"registration.json").read_bytes())
    clock=json.loads((PRIOR/"right_video.json").read_bytes())["zero_s_on_camera"]
    rgb=rgb_frames()
    gray=np.rint(rgb @ np.array([.299,.587,.114])).astype(np.uint8)
    hub=wheel_image(gray)
    guide=track_guide(rgb, registered["front_track_px"])
    shift=background_translation(gray)
    corrected=np.stack((guide, hub),axis=1)-np.median(shift,axis=1)[:,None,:]
    checks=np.array([58,60,62,64,66])
    # Separately read wheel centres from half-scale video montage, to about 2 original pixels.
    manual_hub=2*np.array([[133,207],[139,207],[146,208],[153,208],[161,210]])
    compare=np.linalg.norm(hub[checks]-manual_hub,axis=1)
    assert max(compare)<6, (hub[checks],compare)
    frames=np.arange(40,64)
    metrics={}
    series={"field":corrected[frames].tolist()}
    config=registered["central"]
    for name,params in (("V2",None),("right_resistance",(16.,"R",1.,.75,.002,.65)),
                        ("bilateral_resistance",(16.,"RL",1.,.75,.002,.65))):
        if params is None:
            s=replay(b,hw,feedback=True,contact=True)
        else:
            with iso.plant(params) as plant:
                s=replay(plant,hw,feedback=True,contact=True)
        predicted_att=attitude(s["link_qpos"][:,3:7])
        attitude_err=(predicted_att-predicted_att[0])-(field_att-field_att[0])
        prediction=image_prediction(hw,b,s,config,clock,frames)[:,[1,4]]
        series[name]=prediction.tolist()
        times=1000*(frames/60-clock)
        cases={}
        for fi,fj in ((40,46),(46,52),(52,55),(55,58),(58,61),(61,63)):
            ids=np.array([fi,fj])-frames[0]
            a,z=times[ids]
            m=(s["t_force"]>=a)&(s["t_force"]<z)
            begin,end=np.rint(np.array([a,z])/2).astype(int)
            observed=corrected[fj]-corrected[fi]
            pred=np.diff(prediction[ids],axis=0)[0]
            cases[f"{fi}-{fj}"]=dict(time_ms=[a,z],camera_delta_px=observed.tolist(),
                    sim_delta_px=pred.tolist(),attitude_error_deg=attitude_err[end].tolist(),
                    field_attitude_delta_deg=(field_att[end]-field_att[begin]).tolist(),
                    sim_attitude_delta_deg=(predicted_att[end]-predicted_att[begin]).tolist(),
                    sim_load_right_left_frontguide_N=[*s["fz"][m,3:5].mean(axis=0),s["part_fz"][m,5].mean()])
        metrics[name]=cases
    out=dict(field_sha=hw["trace_sha"], video_sha=digest(VIDEO), clock_s=clock, attitude_source=att_src,
             frames=frames.tolist(), times_ms=times.tolist(),image_columns=["visible front guide xy","right wheel hub xy"],
             attitude_columns=["roll","pitch","yaw"],late_manual_hub_errors_px=compare.tolist(),
             guide_anchor_errors_px=np.linalg.norm(guide[FRAME]-PIXELS[:,1],axis=1).tolist(),
             fixed_background_shifts_px=shift.tolist(), image_positions_px=series,windows=metrics)
    (OUT/"late_image_support.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    for window,row in metrics["right_resistance"].items():
        print(window,"field/sim delta xy",np.round([row["camera_delta_px"],row["sim_delta_px"]],1).tolist(),
              "RPY err",np.round(row["attitude_error_deg"],1), "loads",np.round(row["sim_load_right_left_frontguide_N"],1),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():main()
