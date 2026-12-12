"""Track two groups of rigid chassis features against the same first frame."""
from calibrate_rear_recontact import ROOT,FIELD
import numpy as np,subprocess,json
from pathlib import Path
source=FIELD.parents[2]/'experiment_video/22-11-2026/third_time.mp4'
buf=subprocess.check_output(['ffmpeg','-v','error','-i',str(source),'-vf','scale=800:450','-f','rawvideo','-pix_fmt','gray','-'])
im=np.frombuffer(buf,dtype=np.uint8).reshape(-1,450,800).astype(float)
groups={'front_panels':[(112,171,193,199),(124,145,176,172),(126,198,184,265),(173,129,250,148),(259,114,279,130),(145,272,193,290)],
'fixed_features':[(107,258,125,284),(132,224,149,246),(194,153,269,173),(203,187,222,226),(235,239,254,255),(278,153,295,176),(314,224,330,236),(409,246,432,259)],
'background':[(573,2,621,159),(632,78,692,121),(406,63,443,94),(31,4,80,34)]}
def samples(a,x,y):
    ix=np.clip(x.astype(int),0,a.shape[1]-2);iy=np.clip(y.astype(int),0,a.shape[0]-2)
    u=x-ix;v=y-iy
    return (1-v)*((1-u)*a[iy,ix]+u*a[iy,ix+1])+v*((1-u)*a[iy+1,ix]+u*a[iy+1,ix+1])
# A fluorescent hip collar is fixed in translation to the chassis. Re-detect it
# in each frame for a coarse translation seed during the fast roll-away.
rgb=np.frombuffer(subprocess.check_output(['ffmpeg','-v','error','-i',str(source),'-vf','scale=800:450','-f','rawvideo','-pix_fmt','rgb24','-']),np.uint8).reshape(-1,450,800,3)
anchor=[]
cx,cy=318,185
for frame in rgb:
    red,green,blue=np.moveaxis(frame.astype(float),-1,0)
    yy,xx=np.ogrid[:450,:800]
    yy0,xx0=np.nonzero((abs(xx-cx)<40)&(abs(yy-cy)<38)&(green>red*1.4)&(green>blue*1.06)&(green>70))
    if len(xx0)>15:cx,cy=np.median(xx0),np.median(yy0)
    anchor.append((cx,cy))
def track(rect,body):
    mask=np.zeros(im.shape[1:],bool)
    for x,y,X,Y in rect:mask[y:Y,x:X]=True
    y,x=np.nonzero(mask);x=x.astype(float);y=y.astype(float)
    x0=x.mean();y0=y.mean();a=x-x0;b=y-y0
    ref=im[0,y.astype(int),x.astype(int)]
    state=np.array([0.,0.,1.,0.]);vel=np.zeros(4);out=[]
    for idx,frame in enumerate(im):
        gy,gx=np.gradient(frame)
        best=None
        inits=[state+vel,state]
        if body:
            ax,ay=anchor[0];bx,by=anchor[idx]; coarse=[]
            for angle in np.deg2rad(np.arange(-20,22,2)):
                for scale in (.98,1.,1.02):
                    u=scale*np.cos(angle);v=scale*np.sin(angle)
                    dx0=bx-x0-u*(ax-x0)+v*(ay-y0);dy0=by-y0-v*(ax-x0)-u*(ay-y0)
                    X=x0+dx0+u*a[::8]-v*b[::8];Y=y0+dy0+v*a[::8]+u*b[::8]
                    e=samples(frame,X,Y)-ref[::8]
                    score=np.mean(np.minimum(e*e,50**2))
                    coarse.append((score,[dx0,dy0,u,v]))
            inits.extend(np.array(k[1]) for k in sorted(coarse)[:3])
        for init in inits:
            p=init.copy()
            for _ in range(35):
                X=x0+p[0]+p[2]*a-p[3]*b;Y=y0+p[1]+p[3]*a+p[2]*b
                err=samples(frame,X,Y)-ref;dx=samples(gx,X,Y);dy=samples(gy,X,Y)
                J=np.column_stack((dx,dy,dx*a+dy*b,dy*a-dx*b))
                weight=1/(1+(err/12)**2)
                delta=np.linalg.lstsq(J*weight[:,None],-err*weight,rcond=None)[0]
                p+=delta
                if np.max(abs(delta[:2]))<.003 and np.max(abs(delta[2:]))<.00008:break
            X=x0+p[0]+p[2]*a-p[3]*b;Y=y0+p[1]+p[3]*a+p[2]*b
            err=samples(frame,X,Y)-ref;cost=np.mean(np.minimum(err*err,50**2))
            if best is None or cost<best[0]:best=(cost,p,float(np.mean(abs(err)<12)))
        vel=best[1]-state;state=best[1]
        out.append([float(np.degrees(np.arctan2(-state[3],state[2]))),float(np.hypot(*state[2:])),best[2],*state[:2].tolist()])
    return out
series={key:track(val,key!="background") for key,val in groups.items()}
info=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','frame=best_effort_timestamp_time','-print_format','json',str(source)]))['frames']
t=[float(z['best_effort_timestamp_time']) for z in info]
assert len(t)==len(im)
(ROOT/'third_projected_motion.json').write_text(json.dumps({'source':str(source),'rectangles_800x450':groups,'video_pts_s':t,'columns':['image_rotation_deg_rear_up','scale','inlier_fraction_abs12','dx_px','dy_px'],'tracks':series,'reference':'Frame zero, projections only; no board trigger or measured contact force.'},indent=2))
for i in range(len(im)):print(i,round(t[i],3),[(k,round(r[i][0],2),round(r[i][1],3)) for k,r in series.items()])
