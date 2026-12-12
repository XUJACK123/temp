"""Monocular right tyre height change from its silhouette, independent of hip/knee positions."""
import hashlib
import json
import subprocess

import numpy as np
from calibrate_supported_knee import audit, load_dense
from compare_right_wheel_video import VIDEO, sample
from register_support_camera_1128 import OUT, PRIOR, CENTRE, camera_basis, body_quaternions


def silhouette(image,seed):
    angles=np.arange(-2.,266.,2.)
    directions=np.column_stack((np.cos(np.radians(angles)),np.sin(np.radians(angles))))
    radii=np.arange(34.,50.,.25)
    coords=seed+directions[:,None,:]*radii[None,:,None]
    x,y=coords.transpose(2,0,1)
    brightness=sample(image,x,y)
    # Score bright outside and dark inside, without allowing a second, more distant shadow edge.
    contrast=brightness[:,8:]-brightness[:,:-8]
    active=(brightness[:,:-8]<125)&(contrast>18)
    quality=np.where(active,contrast,-1000)
    idx=quality.argmax(1)
    good=quality[np.arange(len(idx)),idx]>18
    return angles[good],coords[np.arange(len(idx)),idx+4][good]


def support_lines(angles,points,seed,exclude_bottom):
    lines=[]
    for theta in np.arange(10,250,4):
        if exclude_bottom and 55<theta<125: continue
        valid=abs(angles-theta)<13
        if valid.sum()<5: continue
        normal=np.array([np.cos(np.radians(theta)),np.sin(np.radians(theta))])
        # Quantile of adjacent boundary-point projections reduces outliers at floor texture.
        distance=np.quantile((points[valid]-seed)@normal,.75)
        lines.append([*normal,(seed-CENTRE)@normal+distance])
    if len(lines)<15: raise ValueError("Insufficient visible tyre arc")
    return np.array(lines)


def fit_center(lines,focal,axis,radius,halfwidth):
    # Each image tangent back-projects to a plane through the camera. Its signed
    # distance to the hub equals the support radius of a tilted, finite-width wheel.
    plane=np.c_[lines[:,:2],-lines[:,2]/focal]
    axial=plane@axis
    span=halfwidth*abs(axial)+radius*np.sqrt(np.maximum(0,(plane**2).sum(1)-axial**2))
    weights=np.ones(len(plane))
    for _ in range(6):
        xyz=np.linalg.lstsq(plane*weights[:,None],-span*weights,rcond=None)[0]
        error=(plane@xyz+span)*focal/xyz[2]
        weights=np.sqrt(np.minimum(1.,.7/np.maximum(abs(error),1e-8)))
    if xyz[2]<=0: raise ValueError("wheel behind camera")
    return xyz,float(np.median(abs(error)))


def warp_checks(image,seed,axis,basis,focal,radius,halfwidth):
    angle, contour=silhouette(image,seed)
    pos,_=fit_center(support_lines(angle,contour,seed,False),focal,basis@axis,radius,halfwidth)
    patch_y,patch_x=np.mgrid[315:490,115:322]
    xy=np.stack([patch_x,patch_y],axis=-1)
    results=[]
    for height,depth in ((0.,0.),(0.,.025),(.005,0.),(.02,-.025),(.02,.025)):
        shift=basis@np.array([.02,depth,height])
        scale=pos[2]/(pos[2]+shift[2])
        centre=CENTRE+focal*shift[:2]/(pos[2]+shift[2])
        old_xy=(xy-centre)/scale+CENTRE
        synthetic=image.copy()
        synthetic[patch_y,patch_x]=sample(image,old_xy[...,0],old_xy[...,1])
        moved=(seed-CENTRE)*scale+centre
        a,p=silhouette(synthetic,moved)
        estimates=[]
        for omit in (False,True):
            ref,_=fit_center(support_lines(angle,contour,seed,omit),focal,basis@axis,radius,halfwidth)
            est,_=fit_center(support_lines(a,p,moved,omit),focal,basis@axis,radius,halfwidth)
            estimates.append(float(1000*((est-ref)@basis)[2]))
        results.append(dict(input_height_mm=height*1000,depth_translation_mm=depth*1000,recovered_mm=estimates))
    return results


def main():
    raw=subprocess.check_output(["ffmpeg","-v","error","-i",str(VIDEO),"-frames:v","59",
                                 "-vf","scale=960:540","-f","rawvideo","-pix_fmt","gray","-"])
    frames=np.frombuffer(raw,np.uint8).reshape(-1,540,960)
    clocks=json.loads((PRIOR/"right_video.json").read_bytes())
    hz=60.
    geometry=json.loads((OUT/"registration.json").read_bytes())
    hw=load_dense("223449")
    quat=body_quaternions(hw)
    axes=np.array([audit.rotation(q)[:,1] for q in quat])
    static=np.arange(6,18)
    seeds=np.array(clocks["center_xy"])[:len(frames)]
    arcs=[silhouette(frame,seed) for frame,seed in zip(frames,seeds,strict=True)]
    boundaries={drop:[support_lines(a,p,s,drop) for (a,p),s in zip(arcs,seeds,strict=True)]
                for drop in (False,True)}
    cases=[]
    for reg in geometry["trials"]:
        if reg["cap_m"]!=-.025:continue
        focal=reg["focal"]
        basis=camera_basis(np.radians(reg["camera_deg"]))
        time=1000*(np.arange(len(frames))/hz-clocks["zero_s_on_camera"]-reg["clock_shift_frames"]/hz)
        axis_world=np.column_stack([np.interp(time,hw["ms"],arr) for arr in axes.T])
        axis_world/=np.linalg.norm(axis_world,axis=1)[:,None]
        for halfwidth in (.0075,.013):
            radius=.0575
            if focal==850 and not reg["clock_shift_frames"] and halfwidth==.0075:
                synthetic=warp_checks(frames[12],seeds[12],axis_world[12],basis,focal,radius,halfwidth)
            # Vary occlusion assumptions explicitly; floor-adjacent edges can include shadows.
            for exclude in (False,True):
                positions=[];error=[]
                for line,axis in zip(boundaries[exclude],axis_world,strict=True):
                    xyz,e=fit_center(line,focal,basis@axis,radius,halfwidth)
                    positions.append(xyz@basis)
                    error.append(e)
                height=np.array(positions)[:,2]
                lowest=height-halfwidth*abs(axis_world[:,2])-radius*np.sqrt(1-axis_world[:,2]**2)
                vertical_mm=1000*(lowest-np.median(lowest[static]))
                cases.append(dict(focal=focal,halfwidth_m=halfwidth,omit_bottom=exclude,
                    clock_shift_frames=reg["clock_shift_frames"],max_static_change_mm=max(abs(vertical_mm[static])),
                    median_edge_error_px=float(np.median(error)),delta_height_mm=vertical_mm.tolist(),
                    window_mm=np.interp([350,380,400,420,440,460,500],time,vertical_mm).tolist()))
    out=dict(video_sha256=hashlib.sha256(VIDEO.read_bytes()).hexdigest(),window_ms=[350,380,400,420,440,460,500],
             method="height above stationary pre-command tyre silhouette, not a measured normal force",
             reference_frames=static.tolist(),settings=cases,synthetic_translation_check=synthetic)
    for drop in (False,True):
        subset=[r for r in cases if r["omit_bottom"]==drop]
        estimates=np.array([r["window_mm"] for r in subset])
        print("omit_bottom",drop,"mm range",np.round(estimates.min(0),1),np.round(estimates.max(0),1),
              "max static excursion",round(max(r["max_static_change_mm"] for r in subset),2),flush=True)
    (OUT/"wheel_optical_clearance.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
