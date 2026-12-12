"""Estimate side-camera projection from chassis landmarks; test the independently observed leg."""
import json
import subprocess
from pathlib import Path

import mujoco
import numpy as np
import torch

from calibrate_supported_knee import audit, load_dense, replay
from compare_right_wheel_video import MARKS, VIDEO
from contact_replay import Plant, build_model


OUT = audit.HERE / "results/support_camera_1128"
PRIOR = audit.HERE / "results/leg_polarity_1128"
FRAME = np.array(list(MARKS))
HIPS = np.array([[489,340],[486,340],[466,296],[467,261],[485,262],[524,287]])
PIXELS = np.concatenate((np.array(list(MARKS.values()))[:,:2],HIPS[:,None],
                         np.array(list(MARKS.values()))[:,2:]),axis=1)
CENTRE = np.array([480.,270.])
ORDER = ["rear_guide","front_guide","hip","knee","wheel"]


def body_quaternions(hw):
    packet = json.loads((Path(hw["tag"])/"high_frequency/result.json").read_bytes())["samples"]
    use = [r for r in packet if r["mode"] == 3]
    np.testing.assert_array_equal([r["tick"]-hw["origin"] for r in use],hw["ms"])
    g = np.asarray([r["gravity"] for r in use])
    g /= np.linalg.norm(g,axis=1)[:,None]
    p = np.arcsin(g[:,0])
    r = np.arctan2(-g[:,1],-g[:,2])
    omega = np.array([row["omega"] for row in use])
    yaw_rate = (np.sin(r)*omega[:,1] + np.cos(r)*omega[:,2])/np.cos(p)
    yaw = np.r_[0.,np.cumsum(.5*(yaw_rate[:-1]+yaw_rate[1:])*np.diff(hw["ms"])/1000)]
    cr,cp,cy = np.cos(np.array([r,p,yaw])/2)
    sr,sp,sy = np.sin(np.array([r,p,yaw])/2)
    return np.column_stack((cr*cp*cy+sr*sp*sy,sr*cp*cy-cr*sp*sy,
                            cr*sp*cy+sr*cp*sy,cr*cp*sy-sr*sp*cy))


def link_angles(hw,bundle):
    spec = bundle["models"]["nominal"]
    motor = hw["current"] * bundle["nominal_nm_per_feedback_amp"]
    # The replay samples the encoder just before applying the new 2 ms current.
    motor = np.vstack([np.zeros(6),motor[:-1]])
    shift = motor * spec["encoder_deflection_rad_per_nm"]
    sign = np.array([1.,-1.])
    ratio = spec["linkage_ratio"]
    q = hw["q"].copy()
    bend = q[:,[1,4]]*sign + np.pi/2
    half = np.arctan2(np.sin(bend),ratio+np.cos(bend))
    half -= .5*(shift[:,[1,4]]-shift[:,[0,3]])
    q[:,[0,3]] -= sign*shift[:,[0,3]]
    q[:,[1,4]] = sign*(half + np.arcsin(ratio*np.sin(half))-np.pi/2)
    plant = Plant(spec,bundle["calibration"],"cpu")
    rebuilt = plant.encoder_positions(torch.tensor(q,dtype=torch.float32),
                                      torch.tensor(motor,dtype=torch.float32)).numpy()
    np.testing.assert_allclose(rebuilt,hw["q"],atol=3e-6,rtol=0)
    return q


def geometry(spec,quats,q):
    model = build_model(spec)
    d = mujoco.MjData(model)
    guides = {g["name"]:model.geom(f"base_link_{i}").id for i,g in enumerate(spec["bodies"][0]["geoms"])
              if g["name"].startswith("outer_guide")}
    ids = [guides[f"outer_guide_right_{suffix}"] for suffix in ("-291","291")]
    joints = [model.joint(name).id for name in ("rf0_Joint","rf1_Joint","r_wheel_Joint")]
    gid = model.geom("right_wheel_0").id
    points, side_axis, gaps = [], [], []
    for quat,position in zip(quats,q,strict=True):
        d.qpos[:3] = [0.,0.,0.]
        d.qpos[3:7] = quat
        d.qpos[7:] = position
        mujoco.mj_kinematics(model,d)
        points.append(np.vstack((d.geom_xpos[ids],d.xanchor[joints])))
        side_axis.append(d.xmat[model.body("base_link").id].reshape(3,3)[:,1].copy())
        wz = d.geom_xmat[gid].reshape(3,3)[2,2]
        wheel_low = d.geom_xpos[gid,2] - np.hypot(wz,0)*model.geom_size[gid,1] - np.sqrt(1-wz*wz)*model.geom_size[gid,0]
        gaps.append(1000*(wheel_low - (d.geom_xpos[ids[1],2]-model.geom_size[ids[1],0])))
    return np.asarray(points),np.asarray(side_axis),np.asarray(gaps)


def camera_basis(params):
    heading,elev,roll = params
    across = np.array([np.cos(heading),-np.sin(heading),0.])
    ray = np.array([np.sin(heading)*np.cos(elev),np.cos(heading)*np.cos(elev),-np.sin(elev)])
    down = np.cross(ray,across)
    return np.array([across*np.cos(roll)+down*np.sin(roll),down*np.cos(roll)-across*np.sin(roll),ray])


def render(points,background,angles,focal):
    # Solve frame translations from the three body points alone. Knee and wheel remain unseen.
    rot = camera_basis(angles)
    oriented = points @ rot.T
    uv = (background-CENTRE)/focal
    origins = []
    for local,image in zip(oriented[:,:3],uv,strict=True):
        a = np.zeros((len(image),2,3))
        a[:,0,0] = a[:,1,1] = 1.
        a[:,:,2] = -image
        b = image*local[:,2,None]-local[:,:2]
        t = np.linalg.lstsq(a.reshape(-1,3),b.ravel(),rcond=None)[0]
        origins.append(t)
    cam = oriented + np.array(origins)[:,None]
    return CENTRE+focal*cam[:,:,:2]/cam[:,:,2,None], np.array(origins) @ rot


def fit(points,focal,mask):
    x = np.radians([0.,19.,0.])
    def residual(x):
        pred,_ = render(points[mask],PIXELS[mask,:3],x,focal)
        return (pred[:,:3] - PIXELS[mask,:3]).ravel()
    for _ in range(30):
        err = residual(x)
        jac = np.stack([(residual(x+dx)-err)/1e-5 for dx in np.eye(3)*1.e-5],axis=1)
        delta = np.linalg.lstsq(jac,err,rcond=None)[0]
        for scale in (1.,.5,.25,.125,.0625):
            new = x-scale*delta
            if np.linalg.norm(residual(new)) < np.linalg.norm(err):
                x = new
                break
        else:
            break
    return x


def at_frames(v,ms,clock):
    times = 1000*(FRAME/60-clock)
    flat = v.reshape(len(ms),-1)
    out = np.array([np.interp(times,ms,x) for x in flat.T]).T
    return out.reshape((len(FRAME),)+v.shape[1:])


def guide_track():
    images = subprocess.check_output(["ffmpeg","-v","error","-i",str(VIDEO),"-frames:v","59",
                                      "-vf","scale=960:540","-f","rawvideo","-pix_fmt","rgb24","-"])
    frames = np.frombuffer(images,np.uint8).reshape((-1,540,960,3)).astype(np.float32)
    # The yellow-green roller has a dark hub. Score circular colour contrast in a local window.
    anchors = PIXELS[:,1]
    xy = np.column_stack([np.interp(np.arange(len(frames)),FRAME,anchors[:,j]) for j in (0,1)])
    theta = np.linspace(0,2*np.pi,24,endpoint=False)
    directions = np.array([np.cos(theta),np.sin(theta)])
    results = []
    for image,seed in zip(frames,xy,strict=True):
        dy,dx = np.mgrid[-20:21,-20:21]
        points = np.round(seed + np.c_[dx.ravel(),dy.ravel()]).astype(int)
        def ring(r):
            loc = points[:,:,None] + np.round(directions*r).astype(int)
            rgb = image[loc[:,1],loc[:,0]]
            return np.minimum(rgb[:,:,0],rgb[:,:,1])-rgb[:,:,2], rgb.mean(axis=2)
        color,lum = ring(10)
        exterior,_ = ring(17)
        _,hub = ring(3)
        score = (color-exterior+.35*(lum-hub)).mean(axis=1)
        results.append(points[np.argmax(score)])
    tracked = np.array(results)
    return tracked,np.linalg.norm(tracked[FRAME]-anchors,axis=1)


def main():
    bundle = json.loads(audit.MODEL.read_bytes())
    spec = bundle["models"]["nominal"]
    hw = load_dense("223449")
    q = link_angles(hw,bundle)
    quat = body_quaternions(hw)
    points,axis,gap = geometry(spec,quat,q)
    _,_,old_gap = geometry(spec,quat,hw["q"])
    sim = replay(bundle,hw,feedback=True,contact=True)
    raw = sim["link_qpos"]
    free_pts,free_axis,_ = geometry(spec,raw[:,3:7],raw[:,7:])
    # Pin only the trunk attitude to the measured one to isolate leg motion errors.
    free_leg,_,_ = geometry(spec,quat,raw[:,7:])
    video = json.loads((PRIOR/"right_video.json").read_bytes())
    clock = video["zero_s_on_camera"]
    front,anchor_err = guide_track()
    trials = []
    fit_frames = np.array([True,False,True,True,False,False])
    for focal in (640,850,1150,1500):
        for cap in (0.,-.025,-.05):
            for shift in (-1,0,1):
                t = clock + shift/60
                # Cap depth profiles account for near faces vs CAD centers. Positive y points away.
                offsets = np.array([0.,0.,cap,cap*.4,cap*.5])
                pts = at_frames(points + axis[:,None,:]*offsets[None,:,None],hw["ms"],t)
                angles = fit(pts,focal,fit_frames)
                projected,origins = render(pts,PIXELS[:,:3],angles,focal)
                rms = np.sqrt(np.mean(np.sum((projected-PIXELS)**2,axis=2),axis=0))
                free = at_frames(free_leg + axis[:,None,:]*offsets[None,:,None],hw["ms"],t)
                free_screen,_ = render(free,PIXELS[:,:3],angles,focal)
                leg_rms = np.sqrt(np.mean(np.sum((free_screen[:,3:]-PIXELS[:,3:])**2,axis=2),axis=0))
                fixed_pose = at_frames(free_pts + free_axis[:,None,:]*offsets[None,:,None] +
                                       raw[:,None,:3],hw["ms"],t)
                # Remove initial yaw so the independent sim root and recorded camera body axes agree.
                yaw0=np.arctan2(audit.rotation(raw[0,3:7])[1,0],audit.rotation(raw[0,3:7])[0,0])
                rz=np.array([[np.cos(yaw0),-np.sin(yaw0),0],[np.sin(yaw0),np.cos(yaw0),0],[0,0,1]])
                fixed_pose = fixed_pose @ rz
                translation = origins[0] + pts[0,2] - fixed_pose[0,2]
                cam = (fixed_pose+translation) @ camera_basis(angles).T
                fixed_projection = CENTRE + focal*cam[:,:,:2]/cam[:,:,2,None]
                trials.append(dict(focal=focal,cap_m=cap,clock_shift_frames=shift,camera_deg=np.degrees(angles).tolist(),
                                   body_fit_px=float(np.sqrt(np.mean((projected[fit_frames,:3]-PIXELS[fit_frames,:3])**2))),
                                   heldout_body_px=float(np.sqrt(np.mean((projected[~fit_frames,:3]-PIXELS[~fit_frames,:3])**2))),
                                   point_rms_px=rms.tolist(),leg_rms_free_at_field_body_px=leg_rms.tolist(),
                                   field_projection_px=projected.tolist(),free_projection_px=fixed_projection.tolist(),
                                   field_root_z_change_mm=((origins[:,2]-origins[0,2])*1000).tolist()))
    central = next(v for v in trials if v["focal"]==850 and v["cap_m"]==-.025 and not v["clock_shift_frames"])
    mask = (hw["ms"]>=398)&(hw["ms"]<=524)
    load = sim["part_fz"][:,5]
    sustained = np.convolve((load>3).astype(int),np.ones(10,dtype=int),"valid")
    out = dict(order=ORDER,frames=FRAME.tolist(),target_px=PIXELS.tolist(),fit_frames=FRAME[fit_frames].tolist(),
               front_track_px=front.tolist(),front_track_anchor_distance_px=anchor_err.tolist(),
               frame_time_ms=(1000*(FRAME/60-clock)).tolist(),
               front_vertical_range_40_52_px=float(np.ptp(front[40:53,1])),
               front_vertical_delta_32_40_px=int(front[40,1]-front[32,1]),
               geometry_right_wheel_minus_near_front_guide_mm=dict(
                   raw_board=float(np.median(old_gap[mask])),deflection_corrected=float(np.median(gap[mask]))),
               simulated_front_guides_onset_ms=float(sim["t_force"][np.flatnonzero(sustained==10)[0]]),
               onset_definition="sum of two front guides >3 N for 10 consecutive native substeps",
               substep_ms=float(np.diff(sim["t_force"])[0]),central=central,trials=trials)
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"registration.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print("front track error",anchor_err.round(1),"guide delta",out["front_vertical_delta_32_40_px"],"plateau range",out["front_vertical_range_40_52_px"])
    print("Near guide geometry",out["geometry_right_wheel_minus_near_front_guide_mm"],"sim onset",out["simulated_front_guides_onset_ms"])
    print("central camera",np.round(central["camera_deg"],1),"landmark errors",np.round(central["point_rms_px"],1),"free leg",np.round(central["leg_rms_free_at_field_body_px"],1))
    print("framewise field vs free wheel",np.rint(np.array(central["field_projection_px"])[:,4]),np.rint(np.array(central["free_projection_px"])[:,4]))


if __name__ == "__main__":
    with torch.inference_mode():
        main()
