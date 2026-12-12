"""Compare mirrored wheel hypotheses with shared hardware parameters and independent rim motion."""
import hashlib
import itertools
import json
import multiprocessing
from copy import deepcopy
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np
import torch

from calibrate_supported_knee import audit, load_dense, replay
from compare_right_wheel_video import VIDEO, MARKS, angle, sample
from fit_guide_and_spring_1128 import older_cases
from fit_wheel_response_1128 import candidate, video_windows
from replay_leg_polarity import LEG
from register_support_camera_1128 import OUT, PRIOR
from screen_wheel_support_1128 import compare, until


def raw_encoder(hw):
    rows = json.loads((Path(hw["tag"])/"high_frequency/result.json").read_bytes())["samples"]
    active = [r for r in rows if r["mode"]==3]
    np.testing.assert_array_equal([r["tick"]-hw["origin"] for r in active],hw["ms"])
    raw = np.array([r["raw"] for r in active])[:,[2,5]]
    delta = (np.diff(raw,axis=0)+4096)%8192-4096
    shaft = np.vstack([np.zeros(2),np.cumsum(delta*2*np.pi/8192,axis=0)])
    q = shaft * [-1.,1.] /15.88
    b = hw["q"][:,[2,5]]-hw["q"][0,[2,5]]
    copied = np.array([r["motor_tick"] for r in active])[:,[2,5]]
    return shaft,dict(n=len(raw),max_abs_modular_increment=np.max(abs(delta),axis=0).tolist(),
                      largest_motor_timestamp_gap_ms=np.diff(copied,axis=0).max(0).tolist(),
                      max_abs_board_delta_error_deg=np.degrees(np.max(abs(q-b),axis=0)).tolist(),
                      wheel_travel_range_deg=np.degrees(np.ptp(q,axis=0)).tolist(),
                      end_signed_wheel_travel_deg=np.degrees(q[-1]).tolist())


def optical(hw,raw_shaft):
    # Select peaks from video alone before looking at rotor displacement.
    buf = subprocess.check_output(["ffmpeg","-v","error","-i",str(VIDEO),"-frames:v","60",
                                   "-vf","scale=960:540","-f","rawvideo","-pix_fmt","gray","-"])
    images = np.frombuffer(buf,np.uint8).reshape(-1,540,960)
    prev = json.loads((PRIOR/"right_video.json").read_bytes())
    centers = np.array(prev["center_xy"])
    az = np.radians(np.arange(360))
    radii = np.arange(18,36,2)[:,None]
    bands = [sample(im,c[0]+radii*np.cos(az),c[1]+.95*radii*np.sin(az)) for im,c in zip(images,centers)]
    marks = np.array(list(MARKS.values()))
    shank = np.interp(np.arange(60),list(MARKS),angle(marks[:,3]-marks[:,2]))
    pairs = []
    for i in range(26,58):
        scores = []
        shifts = np.arange(-75,76)
        for roll in shifts:
            take = (np.sin(az)>.18)&(np.sin(az+np.radians(roll))>.18)
            a = bands[i][:,take]
            b = np.roll(bands[i+1],-roll,axis=1)[:,take]
            a = a-a.mean(axis=1,keepdims=True)
            b = b-b.mean(axis=1,keepdims=True)
            scores.append((a*b).sum()/max(1.,np.linalg.norm(a)*np.linalg.norm(b)))
        scores=np.array(scores)
        shift=int(shifts[scores.argmax()])
        other=float(scores[abs(shifts-shift)>5].max())
        rel=shift-(shank[i+1]-shank[i])
        pairs.append(dict(frame=i,world_deg=shift,relative_deg=float(rel),
                          corr=float(scores.max()),margin=float(scores.max()-other)))
    filtered = [r for r in pairs if r["corr"]>=.65 and r["margin"]>=.035 and abs(r["relative_deg"])>=5]
    if not filtered:
        raise ValueError("No unambiguous moving wheel texture")
    cases = {}
    for clock_shift in (-1,0,1):
        field,cam=[],[]
        for r in filtered:
            t=1000*((np.arange(2)+r["frame"]-clock_shift)/60-prev["zero_s_on_camera"])
            raw_delta = np.diff(np.interp(t,hw["ms"],np.degrees(raw_shaft[:,0]))).item()
            field.append(raw_delta);cam.append(r["relative_deg"])
        field,cam = np.array(field),np.array(cam)
        # Positive raw rotor angle predicts clockwise image motion in the right-side view.
        gain = (field@cam)/(field@field)
        cases[str(clock_shift)]=dict(frames=len(cam),signed_effective_ratio=float(1/gain),
                  sign_agreement=int((np.sign(cam)==np.sign(field)).sum()),
                  rmse_nominal_deg=float(np.mean((cam-field/15.88)**2)**.5),
                  rmse_reversed_deg=float(np.mean((cam+field/15.88)**2)**.5),
                  evidence_frames=[r["frame"] for r in filtered])
    return dict(clock_s=prev["zero_s_on_camera"],pairs=pairs,results=cases)


def make(params):
    sign,mu,rotor,radius,gain = params
    b = candidate(BASE,mu,rotor)
    for body in b["models"]["nominal"]["bodies"]:
        if body["name"] in ("right_wheel","left_wheel"):
            body["geoms"][0]["size"][0] = radius
    return b


def simulate(b,hw,p,feedback=True,contact=False):
    # Apply alternative wheel effectiveness after the motor model. Encoder angles and all leg torques stay in original convention.
    from contact_replay import Plant
    original = Plant.effort
    gain = torch.tensor([1.,1.,p[0]*p[4],1.,1.,p[4]],dtype=torch.float32)
    def effort(self,q,qd,motor,**kwargs):
        return original(self,q,qd,motor*gain,**kwargs)
    with patch.object(Plant,"effort",effort):
        return replay(b,hw,feedback=feedback,contact=contact)


def screen(p):
    with torch.inference_mode():
        try:
            row=compare(FIT,simulate(make(p),FIT,p))
        except ArithmeticError as e:
            return dict(params=p,warning=str(e))
        measures=np.r_[row["rms"],row["knee_abs_error"]]
        return dict(params=p,score=float((measures/SCALE).mean()),**row)


def equivalent_basis(hw):
    b=deepcopy(BASE)
    joint=b["models"]["nominal"]["joints"][2]
    joint["axis"]=(-np.array(joint["axis"])).tolist()
    signed=np.array([1.,1.,-1.,1.,1.,1.])
    first=dict(hw["first"])
    for key in ("q_rad","qd_rad_s"):
        first[key]=(np.array(first[key])*signed).tolist()
    moved=dict(hw,first=first,current=hw["current"]*signed)
    normal=replay(BASE,hw,feedback=True)
    transformed=replay(b,moved,feedback=True)
    return dict(max_angle_deg=float(np.max(np.degrees(abs(transformed["q"]*signed-normal["q"])))),
                max_pitch_deg=float(np.max(abs(transformed["pitch"]-normal["pitch"]))))


def main():
    global BASE,FIT,SCALE
    BASE=json.loads(audit.MODEL.read_bytes())
    FIT=until(load_dense("222642"),524)
    check=load_dense("223449")
    raw={}
    for tag in ("222642","223449"):
        shaft,raw[tag]=raw_encoder(load_dense(tag))
    vision=optical(check,shaft)
    print("independent raw wheel",raw, "optical",vision["results"]["0"],flush=True)
    radius=next(v for v in BASE["models"]["nominal"]["bodies"] if v["name"]=="right_wheel")["geoms"][0]["size"][0]
    nominal=(1,.75,.0045,radius,1.)
    r=compare(FIT,replay(BASE,FIT,feedback=True))
    SCALE=np.maximum(np.r_[r["rms"],r["knee_abs_error"]],[1.]*7+[3.]*2)
    grid=list(itertools.product((-1,1),(.12,.35,.75),(.002,.0045,.008,.012),(radius,.0575),(.65,1.,1.35)))
    with multiprocessing.get_context("fork").Pool(4) as pool:
        rows=list(pool.imap_unordered(screen,grid))
    rows.sort(key=lambda r:r["params"])
    good=[r for r in rows if "score" in r and not r["spring_excursions"]]
    arms={"nominal":nominal,"right_reversed":(-1,*nominal[1:])}
    for s,label in ((1,"same"),(-1,"reversed")):
        group=[r for r in good if r["params"][0]==s]
        best=min(group,key=lambda r:r["score"])
        arms[label+"_fit"]=best["params"]
        arms[label+"_wheel_fit"]=min(group,key=lambda r:r["rms"][5])["params"]
    for name in ("same_fit","reversed_fit"):
        p=arms[name]
        arms[name+"_paired"]=(-p[0],*p[1:])
    out=dict(fit_sha=FIT["trace_sha"],check_sha=check["trace_sha"],model_sha=hashlib.sha256(audit.MODEL.read_bytes()).hexdigest(),
             params=["right_torque_relative_sign","bilateral_tire_grip","bilateral_armature","bilateral_radius_m","bilateral_wheel_effort_scale"],
             raw=raw,vision=vision,basis_control=equivalent_basis(until(check,524)),arms=arms,fit=rows)
    (OUT/"wheel_model_selection.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print("Frozen",arms,flush=True)
    cache={}
    for p in arms.values():
        if p in cache:
            continue
        b=make(p)
        sim=simulate(b,check,p,contact=True)
        common=compare(until(check,524),{**sim,"q":sim["q"][:263],"pitch":sim["pitch"][:263]})
        sim_r=np.unwrap(sim["q"][:,2])-sim["q"][0,2]
        field_r=np.unwrap(check["q"][:,2])-check["q"][0,2]
        old={}
        for tag,hw in older_cases():
            s=simulate(b,hw,p,feedback=False)
            err=np.degrees(np.unwrap(s["q"]-s["q"][0],axis=0)-np.unwrap(hw["q"]-hw["q"][0],axis=0))
            residual=np.column_stack([err[:,LEG],s["h723_pitch_deg"]-hw["pitch"],err[:,[2,5]]])
            old[tag]=np.sqrt(np.mean(residual**2,axis=0)).tolist()
        cache[p]=dict(common=common,video=video_windows(b,check,sim),older=old,
                      older_mean=np.mean(list(old.values()),axis=0).tolist(),
                      wheel_angles_deg_at_524=[float(np.degrees(x[262])) for x in (field_r,sim_r)])
        print("check",p,"rk/lk",np.round(common["knee"],1),"pitch/rw",np.round(common["rms"][4:6],1),
              "old rw",round(cache[p]["older_mean"][5],1),flush=True)
    checks={k:cache[p] for k,p in arms.items()}
    (OUT/"wheel_model_validation.json").write_text(json.dumps(checks,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        main()
