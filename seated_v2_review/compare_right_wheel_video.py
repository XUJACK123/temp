"""Test two wheel encoder directions against rim texture in the 27 Nov right camera."""
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

from calibrate_supported_knee import audit, load_dense


OUT = audit.HERE / "results/leg_polarity_1128"
VIDEO = audit.PROJECT/"experiment_video/27-11-2026/second_try_right.mp4"
# 960 x 540 side view. Rear guide, front guide, knee bore, and wheel hub.
MARKS = {
    12: [[308,381],[694,391],[338,294],[214,412]],
    32: [[304,377],[689,392],[336,294],[213,412]],
    40: [[267,282],[635,414],[315,279],[210,411]],
    46: [[265,204],[601,412],[313,265],[229,411]],
    52: [[279,199],[612,415],[331,265],[244,414]],
    58: [[311,239],[666,415],[366,272],[268,413]],
}


def angle(vector):
    return np.rad2deg(np.arctan2(vector[...,1],vector[...,0]))


def sample(image,x,y):
    i,j=np.floor(x).astype(int),np.floor(y).astype(int)
    fx,fy=x-i,y-j
    return ((1-fy)*((1-fx)*image[j,i]+fx*image[j,i+1])+
            fy*((1-fx)*image[j+1,i]+fx*image[j+1,i+1]))


def wheel_image(frames):
    # Track tyre silhouette before reading rim texture. The lower/left boundary is clear.
    az=np.radians(np.arange(7,229,4))
    ux,uy=np.cos(az),np.sin(az)
    prev=np.array([214.,411.])
    centers=[]
    for image in frames:
        dy,dx,dr=np.mgrid[-7:8,-9:10,-3:4]
        x,y=(prev[0]+dx.reshape(-1,1)),(prev[1]+dy.reshape(-1,1))
        radius=41.+dr.reshape(-1,1)
        # Slight camera tilt; exclude upper right where the leg crosses the tyre.
        outer=sample(image,x+(radius+2)*ux,y+(radius+2)*uy)
        inner=sample(image,x+(radius-2)*ux,y+(radius-2)*uy)
        score=np.clip(outer-inner,-85,85).mean(1)
        ii=np.argmax(score-.012*(dx.ravel()**2+dy.ravel()**2))
        prev=np.array([x[ii,0],y[ii,0]])
        centers.append(prev)
    return np.array(centers)


def texture_comparison(frames, centers, arm_angle, ticks, wheel_deg, origin_s, lag):
    angles=np.radians(np.arange(360))
    # Sample the spinning disc inside the rubber tyre, from the visible (near) face.
    radius=np.arange(21,36,2)[:,None]
    per_frame=[]
    for image,(x,y) in zip(frames,centers):
        band=sample(image,x+radius*np.cos(angles),y+radius*.95*np.sin(angles))
        per_frame.append(band)
    arm=np.interp(np.arange(len(frames)),list(MARKS),arm_angle)
    ms=1000*(np.arange(len(frames))/60-origin_s)
    wheel=np.interp(ms,ticks,wheel_deg)
    scores=[]
    for frame in range(26,58-lag+1):
        end=frame+lag
        if ms[frame]<0 or ms[end]>ticks[-1]:
            continue
        dq=wheel[end]-wheel[frame]
        if abs(dq)<7 or abs(dq)>90:
            continue
        row={"frame":frame,"delta_q_deg":dq}
        for label,sign in (("v2",-1),("reversed",1),("fixed_to_leg",0)):
            turn=arm[end]-arm[frame]+sign*dq
            # Normalized comparison across small subpixel/projection errors, same rule for all.
            scores_e=[]
            for err in (-2,0,2):
                shift=turn+err
                idx=(np.arange(360)+shift)%360
                lower=np.floor(idx).astype(int)
                w=idx-lower
                b=per_frame[end][:,lower]*(1-w)+per_frame[end][:,(lower+1)%360]*w
                a=per_frame[frame]
                # Compare only lower half: exclude cradle, wires and background above the rim.
                mask=(np.sin(angles)>.18)&(np.sin(angles+np.deg2rad(shift))>.18)
                av=a[:,mask]-a[:,mask].mean(1,keepdims=True)
                bv=b[:,mask]-b[:,mask].mean(1,keepdims=True)
                scores_e.append(float((av*bv).sum()/max(1.,np.linalg.norm(av)*np.linalg.norm(bv))))
            row[label]=max(scores_e)
        scores.append(row)
    labels=("v2","reversed","fixed_to_leg")
    return dict(n=len(scores),mean={k:float(np.mean([r[k] for r in scores])) for k in labels},
                wins_over_reversed=sum(r["v2"]>r["reversed"] for r in scores),pairs=scores)


def main():
    src=subprocess.check_output(["ffmpeg","-v","error","-i",str(VIDEO),"-frames:v","60",
                                 "-vf","scale=960:540","-f","rawvideo","-pix_fmt","gray","-"])
    frames=np.frombuffer(src,np.uint8).reshape((-1,540,960))
    hw=load_dense("223449")
    mf=np.array(list(MARKS))
    a=np.array(list(MARKS.values()))
    pitch=angle(a[:,1]-a[:,0])
    shank=angle(a[:,3]-a[:,2])
    # Fit clock solely to the pitch of the rigid line through two guides before inspecting wheel motion.
    fits=[]
    for t in np.arange(.23,.43,.001):
        p=np.interp((mf/60-t)*1000,hw["ms"],hw["pitch"])
        slope,intercept=np.polyfit(p,pitch,1)
        rms=float(np.mean((p*slope+intercept-pitch)**2)**.5)
        if .65<slope<1.15:
            fits.append((rms,float(t),float(slope)))
    rms,zero,slope=min(fits)
    centers=wheel_image(frames)
    err=np.linalg.norm(centers[mf]-a[:,3],axis=1)
    ring={}
    for dt in (-1/60,0,1/60):
        for lag in (1,2,3):
            ring[f"offset_frames_{round(dt*60)}_separation_{lag}"]=texture_comparison(
                frames,centers,shank,hw["ms"],np.degrees(hw["q"][:,2]),zero+dt,lag)
    # Body-relative thigh rotation gives an independent sign check for a mirrored hip.
    hips=np.array([[489,340],[486,340],[466,296],[467,261],[485,262],[524,287]])
    thigh=np.rad2deg(np.unwrap(np.deg2rad(angle(a[:,2]-hips))))
    rel=(thigh-thigh[0])-(pitch-pitch[0])
    qhip=np.interp((mf/60-zero)*1000,hw["ms"],np.degrees(hw["q"][:,0]-hw["q"][0,0]))
    result=dict(video_sha256=hashlib.sha256(VIDEO.read_bytes()).hexdigest(),frame_landmarks=MARKS,
                zero_s_on_camera=zero,rms_projected_guide_deg=rms,pitch_projection_slope=slope,
                wheel_center_error_px=err.tolist(),center_xy=centers.tolist(),
                thigh_relative_change_image_deg=rel.tolist(),right_hip_board_change_deg=qhip.tolist(),ring=ring)
    (OUT/"right_video.json").write_text(json.dumps(result,indent=2)+"\n")
    print("clock, residual:",zero,rms,"hub tracking errors:",err.round(1),"thigh vs board:",rel.round(1),qhip.round(1))
    for label,values in ring.items():
        print(label,values["n"],values["wins_over_reversed"],{k:round(v,3) for k,v in values["mean"].items()})


if __name__=="__main__":
    main()
