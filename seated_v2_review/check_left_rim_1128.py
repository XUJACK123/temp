"""Read the left rim independently of the H723. Compare only synchronized moving frames."""
import json
import subprocess

import numpy as np

from calibrate_supported_knee import audit, load_dense
from compare_right_wheel_video import angle, sample
from register_support_camera_1128 import OUT


# Visible face of hub, knee bore, front guide, hip cap, rear guide, at 960 x 540.
MARKS = {
    0: [(730,296),(616,194),(219,354),(475,257),(623,282)],
    6: [(733,295),(618,193),(224,355),(478,257),(628,278)],
    10: [(736,294),(626,187),(248,361),(488,242),(641,246)],
    14: [(731,295),(636,171),(291,369),(493,211),(656,171)],
    18: [(716,291),(640,149),(325,361),(495,179),(663,105)],
    22: [(689,299),(640,131),(341,359),(503,166),(659,78)],
    24: [(665,306),(636,128),(339,359),(497,166),(656,75)],
    28: [(639,308),(609,129),(301,357),(461,160),(632,88)],
    32: [(676,303),(583,153),(258,356),(430,160),(613,108)],
}


def clock(hw, marks, frames, end_frame):
    # Hold all clock candidates to the same optical anchors in the active interval.
    idx = frames <= end_frame
    fr = frames[idx]
    result = []
    for col in (3,4):
        line = angle(marks[idx,col] - marks[idx,2])
        candidates = []
        for origin in np.arange(-.20,.001,.001):
            t = (fr/60 - origin)*1000
            if t[0]<0 or t[-1]>hw["ms"][-1]:
                continue
            field = np.interp(t,hw["ms"],hw["pitch"])
            slope, intercept = np.polyfit(field,line,1)
            if -.001 > slope > -2:
                err = np.mean((field*slope+intercept-line)**2)**.5
                candidates.append((float(err),float(origin),float(slope)))
        result.append(min(candidates))
    return result


def shape(theta, ratio, azimuth):
    a = np.radians(theta)
    short, long = ratio*np.cos(azimuth), np.sin(azimuth)
    return np.array([np.cos(a)*short-np.sin(a)*long, np.sin(a)*short+np.cos(a)*long])


def extract(images, guess, knee, ratio, tilt, rim_detail=False):
    # Localize each near face on the right edge. Ignore the shank, tyre's far edge and floor shadow.
    azimuth = np.radians(np.r_[np.arange(-76,40,4),np.arange(43,77,4)])
    ux,uy = shape(tilt,ratio,azimuth)
    dx,dy,dr = np.mgrid[-5:6,-6:7,-3:4].reshape(3,-1,1)
    radius = 42. + dr
    full = np.radians(np.arange(360))
    ex,ey = shape(tilt,ratio,full)
    bands, arms, centers = [],[],[]
    for im,g,k in zip(images,guess,knee):
        x,y = g[0]+dx,g[1]+dy
        contrast = sample(im,x+(radius+2)*ux,y+(radius+2)*uy) - sample(im,x+(radius-2)*ux,y+(radius-2)*uy)
        score = np.clip(contrast,-85,85).mean(1)-.14*(dx[:,0]**2+dy[:,0]**2)-.35*dr[:,0]**2
        best = score.argmax()
        center = np.array([x[best,0],y[best,0]])
        radii = np.arange(.72,.94,.02) if rim_detail else np.array([.52,.58,.64,.70,.76,.80,.84,.87,.90])
        rad = radius[best,0]*radii[:,None]
        bands.append(sample(im,center[0]+rad*ex,center[1]+rad*ey))
        # Deproject the in-plane shank angle in the same ellipse basis as the texture.
        a = np.radians(tilt)
        sx,sy = center-k
        arms.append(np.degrees(np.arctan2(-np.sin(a)*sx+np.cos(a)*sy,(np.cos(a)*sx+np.sin(a)*sy)/ratio)))
        centers.append(center.tolist())
    arms=np.degrees(np.unwrap(np.radians(arms)))
    if rim_detail:
        # Suppress slowly varying ground brightness visible through the moving cutouts.
        bands=[b - np.mean([np.roll(b,d,axis=1) for d in range(-14,15,2)],axis=0) for b in bands]
    shifts=np.arange(-75,76)
    rows=[]
    for i,(a,b) in enumerate(zip(bands,bands[1:])):
        scores=[]
        for shift in shifts:
            if rim_detail:
                valid = (np.abs(np.sin(full)) > .25) & (np.abs(np.sin(full+np.radians(shift))) > .25)
            else:
                valid = (np.sin(full) > -.28) & (np.sin(full+np.radians(shift)) > -.28)
            a0=a[:,valid]; b0=np.roll(b,-shift,axis=1)[:,valid]
            a0=a0-a0.mean(1,keepdims=True); b0=b0-b0.mean(1,keepdims=True)
            scores.append(float((a0*b0).sum()/max(1.,np.linalg.norm(a0)*np.linalg.norm(b0))))
        scores=np.array(scores)
        best=scores.argmax()
        shift=int(shifts[best])
        rows.append(dict(frame=i,world_deg=shift,rel_deg=float(shift-np.diff(arms)[i]),corr=float(scores[best]),
                         margin=float(scores[best]-scores[abs(shifts-shift)>5].max())))
    return centers,rows


def match(hw,raw_shaft,rows,origin):
    cam,field,frames=[],[],[]
    for r in rows:
        ts=1000*((r["frame"]+np.arange(2))/60-origin)
        if ts[0]<0 or ts[-1]>hw["ms"][-1] or r["corr"]<.65 or r["margin"]<.035 or abs(r["rel_deg"])<5:
            continue
        frames.append(r["frame"]);cam.append(r["rel_deg"])
        field.append(np.diff(np.interp(ts,hw["ms"],raw_shaft)).item())
    c,f=np.array(cam),np.array(field)
    if len(c)<2 or np.linalg.norm(f)<1:
        return dict(pairs=len(c),frames=frames)
    return dict(pairs=len(c),frames=frames,sign_agree=int((np.sign(c)==np.sign(f)).sum()),
                effective_ratio=float((f@f)/(c@f)) if abs(c@f)>1 else None,
                normal_rmse_deg=float(np.mean((c-f/15.88)**2)**.5),
                inverted_rmse_deg=float(np.mean((c+f/15.88)**2)**.5))


def main():
    video=audit.PROJECT/"experiment_video/27-11-2026/first_try_left.mp4"
    buf=subprocess.check_output(["ffmpeg","-v","error","-i",str(video),"-frames:v","33",
                                 "-vf","scale=960:540","-f","rawvideo","-pix_fmt","gray","-"])
    images=np.frombuffer(buf,np.uint8).reshape(-1,540,960)
    hw=load_dense("222642")
    from test_right_wheel_revision_1128 import raw_encoder
    shaft,_=raw_encoder(hw)
    fr=np.array(list(MARKS));m=np.array(list(MARKS.values()))
    clocks={end:clock(hw,m,fr,end) for end in (18,22)}
    origin=clocks[22][0][1]
    traces=[np.column_stack([np.interp(np.arange(len(images)),fr,m[:,j,k]) for k in (0,1)]) for j in (0,1)]
    cases={}
    for ratio,tilt,detail in ((.76,20,False),(.80,20,False),(.72,20,False),(.76,14,False),(.76,26,False),
                              (.76,20,True),(.72,20,True),(.80,20,True)):
        centers,rows=extract(images,*traces,ratio,tilt,detail)
        result={str(dt):match(hw,np.degrees(shaft[:,1]),rows,origin+dt/60) for dt in (-1,0,1)}
        early=match(hw,np.degrees(shaft[:,1]),[r for r in rows if r["frame"]<16],origin)
        cases[str((ratio,tilt,detail))]=dict(centers=centers,pairs=rows,results=result,early=early)
        print(ratio,tilt,detail,result["0"],early)
    print("clock",clocks)
    (OUT/"left_rim.json").write_text(json.dumps(dict(landmarks=MARKS,clocks=clocks,zero_s=origin,cases=cases),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
