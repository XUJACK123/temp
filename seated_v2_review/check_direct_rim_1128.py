"""Score predicted rim texture at its actual circular angle, including multi-turn motion."""
import json
import subprocess

import numpy as np

from calibrate_supported_knee import audit, digest
from check_left_rim_1128 import MARKS as LEFT_MARKS, shape
from compare_right_wheel_video import MARKS as RIGHT_MARKS, VIDEO, angle, sample
from register_support_camera_1128 import OUT, PRIOR
from replay_m3508_direct_1128 import read_capture


def frames(path, count):
    info = subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
                                    "-show_entries","frame=best_effort_timestamp_time",
                                    "-of","json",str(path)])
    pts = np.array([float(f["best_effort_timestamp_time"]) for f in json.loads(info)["frames"]][:count])
    buf = subprocess.check_output(["ffmpeg","-v","error","-i",str(path),"-frames:v",str(count),
                                   "-vf","scale=960:540","-f","rawvideo","-pix_fmt","gray","-"])
    images = np.frombuffer(buf,np.uint8).reshape(-1,540,960)
    assert len(pts) == len(images) == count and (np.diff(pts) > 0).all()
    return pts-pts[0], images


def camera(side, az):
    if side == "right":
        saved = json.loads((PRIOR / "right_video.json").read_bytes())
        pts, images = frames(VIDEO,59)
        centers = np.array(saved["center_xy"])[:len(images)]
        marks = np.array(list(RIGHT_MARKS.values()))
        arms = np.interp(np.arange(len(pts)),list(RIGHT_MARKS),angle(marks[:,3]-marks[:,2]))
        return (VIDEO, pts,images,centers,np.cos(az),.95*np.sin(az),arms,saved["zero_s_on_camera"],
                np.arange(26,58),(np.sin(az) > -.35),np.arange(21,36,2))
    path = audit.PROJECT/"experiment_video/27-11-2026/first_try_left.mp4"
    saved = json.loads((OUT/"left_rim.json").read_bytes())
    pts, images = frames(path,33)
    centers = np.array(saved["cases"]["(0.76, 20, True)"]["centers"])
    marks = np.array(list(LEFT_MARKS.values()))
    knee = np.column_stack([np.interp(np.arange(len(pts)),list(LEFT_MARKS),marks[:,1,k]) for k in (0,1)])
    dx,dy = (centers-knee).T
    a = np.deg2rad(20)
    arms = np.degrees(np.unwrap(np.arctan2(-np.sin(a)*dx+np.cos(a)*dy,(np.cos(a)*dx+np.sin(a)*dy)/.76)))
    ux,uy = shape(20,.76,az)
    return path,pts,images,centers,ux,uy,arms,saved["zero_s"],np.arange(0,32),abs(np.sin(az))>.25,np.arange(30,40)


def evaluate(tag, side):
    az = np.radians(np.arange(360))
    path,pts,images,centers,x,y,arms,origin,pairs,mask,radii = camera(side,az)
    bands = []
    for im, c in zip(images,centers):
        b = sample(im,c[0]+radii[:,None]*x,c[1]+radii[:,None]*y)
        bands.append(b - np.mean([np.roll(b,k,axis=1) for k in range(-14,15,2)],axis=0))
    hw, q, _, _, _ = read_capture(tag)
    data = {}
    for i in pairs:
        corrs = []
        for shift in range(360):
            take = mask & np.roll(mask,-shift)
            a = bands[i][:,take]
            b = np.roll(bands[i+1],-shift,axis=1)[:,take]
            a = a - a.mean(1, keepdims=True)
            b = b - b.mean(1, keepdims=True)
            corrs.append(float((a*b).sum()/max(1.,np.linalg.norm(a)*np.linalg.norm(b))))
        data[i] = np.array(corrs)
    curves = {}
    dt = np.median(np.diff(pts))
    nominal_time = (pts-origin)*1000
    paired_frames = np.array([i for i in pairs if nominal_time[i]-dt*1000 >= 0
                              and nominal_time[i+1]+dt*1000 <= hw["ms"][-1]])
    np.savez_compressed(OUT/f"m3508_rim_texture_{tag}.npz",frames=paired_frames,
                        corr=np.stack([data[i] for i in paired_frames]),time_ms=nominal_time,
                        arm_deg=arms,frame_ms=dt*1000)
    shaft = np.degrees(q[:,0 if side=="right" else 1])
    used = [i for i in pairs if nominal_time[i]-dt*1000 >= 0 and nominal_time[i+1]+dt*1000 <= hw["ms"][-1]
            and max(data[i]) >= .40
            and abs(np.diff(np.interp(nominal_time[i:i+2],hw["ms"],shaft)).item()) >= 10]
    if len(used) < 3:
        raise ValueError("Too few moving, textured frame pairs")
    # Use the same frame pairs at all ratios, polarities and time offsets. No dependence
    # on where optical correlation peaks, pooled across radii with shank masks in both frames.
    examples = []
    def scores(position, lag):
        rotor = np.interp(nominal_time-lag*1000*dt,hw["ms"],position)
        results = {}
        for ratio in (1.,7.,15.88,3591/187,np.inf):
            for sign in ((1,) if np.isinf(ratio) else (-1,1)):
                score = []
                for i in used:
                    expected = np.diff(arms[i:i+2]).item()+sign*np.diff(rotor[i:i+2]).item()/ratio
                    score.append(np.interp(expected%360,np.arange(360),data[i],period=360))
                results[f"{ratio:.4g}/{sign:+d}"] = dict(mean=float(np.mean(score)),median=float(np.median(score)),
                                                          per_frame=np.round(score,5).tolist())
        return results
    opposite = np.degrees(q[:,1 if side=="right" else 0])
    crossed = {}
    for lag in (-1,0,1):
        curves[str(lag)] = scores(shaft,lag)
        crossed[str(lag)] = scores(opposite,lag)
    # Illustrative frames where the direct prediction itself is below half a turn.
    # Both possible camera signs are scored; an example is descriptive, never a fit target.
    rel = np.interp(nominal_time,hw["ms"],shaft)
    for i in used:
        da = float(rel[i+1]-rel[i])
        if 20 <= abs(da) <= 150:
            turn = int(np.argmax(data[i]))
            peak = (turn + 180) % 360 - 180
            shank = float(arms[i+1]-arms[i])
            # Difference to best remaining peak in either angular direction.
            outside = abs((np.arange(360)-turn+180)%360-180)>7
            examples.append(dict(frame=int(i), time_ms=round(float(nominal_time[i]),2),
                                 encoder_delta_deg=round(da,2),shank_delta_deg=round(shank,2),
                                 optical_peak_world_deg=peak,peak_correlation=round(float(data[i][turn]),4),
                                 peak_margin=round(float(data[i][turn]-data[i][outside].max()),4)))
    return dict(video_sha256=digest(path), video=path.name, frames_included=[int(i) for i in used],
                thresholds=dict(minimum_best_texture_correlation=.4,minimum_absolute_rotor_change_deg=10),
                zero_s=origin,frame_period_s=float(dt),scores=curves,swapped_channel_scores=crossed,
                sub_half_turn_examples=sorted(examples,key=lambda row:-row["peak_margin"])[:4],
                clock_offsets_in_video_frames=[-1,0,1],rpm_source="signed decoded H723 raw encoder increments",
                scope="Texture similarity per frame pair, full periodic angular shifts, independent camera clocks from body landmarks. Repeated patterns and blur can alias.")


if __name__ == "__main__":
    report = {side:evaluate(tag,side) for tag,side in (("222642","left"),("223449","right"))}
    (OUT/"m3508_direct_camera.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for side,row in report.items():
        print(side, len(row["frames_included"]), {k:round(v["mean"],3) for k,v in row["scores"]["0"].items()})
