"""Relative wheel heights from bilateral field encoders and trunk attitude; no field force inference."""
import json
import itertools

import mujoco
import numpy as np
import torch

import calibrate_knee_release_1128 as barrier
import verify_release_and_wheels_1128 as select
from calibrate_supported_knee import audit,load_dense,replay
from contact_replay import build_model
from register_support_camera_1128 import OUT,body_quaternions,link_angles


def geom_trace(m,d,quats,joints):
    ids=[m.geom(side+"_wheel_0").id for side in ("right","left")]
    floor=m.geom("floor").id
    basegeoms=np.flatnonzero(m.geom_bodyid==m.body("base_link").id)
    trace=[]
    for rot,q in zip(quats,joints):
        d.qpos[:3]=[0,0,.3]
        d.qpos[3:7]=rot
        d.qpos[7:]=q
        mujoco.mj_kinematics(m,d)
        # Exact z support of a finite cylinder with arbitrary axle orientation.
        axle=d.geom_xmat[ids,8]
        bottom=d.geom_xpos[ids,2]-np.abs(axle)*m.geom_size[ids,1]-np.sqrt(np.clip(1-axle**2,0,1))*m.geom_size[ids,0]
        # All chassis contact geometries are spheres in this V2.
        assert np.all(m.geom_type[basegeoms]==mujoco.mjtGeom.mjGEOM_SPHERE)
        bellybase=np.min(d.geom_xpos[basegeoms,2]-m.geom_size[basegeoms,0])
        trace.append([bottom[0]-bellybase,bottom[1]-bellybase,bottom[1]-bottom[0]])
    return np.asarray(trace)*1000


def tilt(quats,rad):
    rot=np.array([np.cos(.5*rad),np.sin(.5*rad),0.,0.])
    out=np.empty_like(quats)
    for i,q in enumerate(quats):
        mujoco.mju_mulQuat(out[i],q,rot)
    return out


def main():
    b=select.BASE=barrier.BASE=json.loads(audit.MODEL.read_bytes())
    _,select.ANCHORS=barrier.old_anchors()
    h=load_dense("223449")
    quats=body_quaternions(h)
    model=build_model(b["models"]["nominal"])
    data=mujoco.MjData(model)
    for side in ("right","left"):
        assert model.geom_type[model.geom(side+"_wheel_0").id]==mujoco.mjtGeom.mjGEOM_CYLINDER
    records=json.loads((OUT/"optical_joint_datums.json").read_bytes())
    offsets={"nominal":np.zeros(6),"seat_adjusted":records["checks"]["photo_and_seat"]["offset_deg"]}
    for r,l in itertools.product(range(3),repeat=2):
        # Rows are quantiles of camera variants, not independent extra observations.
        offsets[f"camera_{r}_{l}"]=records["camera"]["right"]["summary"]["angle_quantiles_deg"][r]+[0.]+records["camera"]["left"]["summary"]["angle_quantiles_deg"][l]+[0.]
    cases={}
    for enc,q in (("as_reported",h["q"]),("model_flex_removed",link_angles(h,b))):
        for name,off in offsets.items():
            for roll in (-2.,0.,2.):
                zz=geom_trace(model,data,tilt(quats,np.radians(roll)),q+np.radians(off))
                cases[f"{enc}_{name}_{roll}"]=zz
    windows=(350,380,398,440,480,524,550,598,630,670,698,730,744)
    observed={}
    # The operator reported the belly and both wheels on the same level floor at the start.
    # Screen on that independent initial condition only, never on which dynamic result it supports.
    seat_families={d:[key for key,x in cases.items() if max(abs(x[0,:2]))<=d and abs(x[0,2])<=d]
                   for d in (2,5,10)}
    for t in windows:
        groups=np.array([zz[t//2] for zz in cases.values()])
        after=np.array([zz[t//2]-zz[0] for zz in cases.values()])
        conditioned={}
        for tol,keys in seat_families.items():
            if keys:
                sub=np.array([cases[k][t//2]-cases[k][0] for k in keys])
                conditioned[tol]=np.stack([sub.min(0),sub.max(0)]).tolist()
        observed[t]=dict(nominal_mm=cases["model_flex_removed_nominal_0.0"][t//2].tolist(),
                          nominal_seat_corrected_mm=(cases["model_flex_removed_nominal_0.0"][t//2]-cases["model_flex_removed_nominal_0.0"][0]).tolist(),
                          absolute_range_mm=np.stack([groups.min(0),groups.max(0)]).tolist(),
                          change_from_seat_range_mm=np.stack([after.min(0),after.max(0)]).tolist(),
                          same_ground_filtered_change_mm=conditioned)
    selection=json.loads((OUT/"release_wheel_validation.json").read_bytes())["screen"]
    pred={}
    for n in ("v2","balanced","knees"):
        with select.plant(selection[n]["params"]) as v:
            s=replay(v,h,feedback=True,contact=True)
        zz=geom_trace(model,data,s["link_qpos"][:,3:7],s["link_qpos"][:,7:])
        pred[n]={t:dict(gaps_mm=zz[t//2].tolist(),change_from_seat_mm=(zz[t//2]-zz[0]).tolist(),
                          force_N=s["fz"][(s["t_force"]>=t-10)&(s["t_force"]<t+2),3:5].mean(0).tolist()) for t in windows}
    ms=h["ms"]
    np.savez_compressed(OUT/"wheel_height_geometry.npz",ms=ms,**cases)
    payload=dict(field_sha=h["trace_sha"],variant_count=len(cases),seat_tolerance_families_mm=seat_families,
        columns=["right_wheel_minus_lowest_body","left_wheel_minus_lowest_body","left_minus_right_wheel"],
        assumption="The changes in separation can indicate relative wheel height if both began on a flat floor. Unknown tyre squish, surface, frame compliance and optical depths remain.",
        field_inferred=observed,models=pred)
    (OUT/"wheel_height_geometry.json").write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
    for t in (398,524,598,630,698,744):
        r=observed[t]
        print(t,"range left-right change",np.round(np.array(r["change_from_seat_range_mm"])[:,-1],1),"sim",
              [round(pred[n][t]["change_from_seat_mm"][-1],1) for n in pred],flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.inference_mode(): main()
