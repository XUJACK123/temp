"""Reproduce the November 22 seated field calibration on the native CPU solver."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from portable_wheelleg import build_model, Plant, MotorResponse

HERE = Path(__file__).resolve().parent
BASE = HERE / "inputs/wheelleg-rail-robust-probe-v1.json"
FIELD = HERE.parents[1] / "ref_document/chassis_ref_new/real_data_collection"
FIT, CHECK = "152653", "152130"
KI = [1, 4]
torch.set_num_threads(1)

def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def dataset(tail):
    folder = FIELD / ("history_getup_supported_20261122_" + tail)
    ep = read(folder / "episode.json")["samples"]
    if tail == FIT:
        rows = read(folder / "coherent_trace/result.json")["samples"]
        assert rows[0]["tick"] == ep[0]["tick_ms"] and rows[-1]["tick"] == next(r["tick_ms"] for r in ep if r["inhibit"] == 32)
    else:
        rows = [dict(tick=r["tick_ms"], q=r["q_rad"], torque=r["limited_motor_nm"], feedback=r["feedback_drive_a"],
                     omega=r["omega_rad_s"], gravity=[2*(r["quaternion_wxyz"][0]*r["quaternion_wxyz"][2]-r["quaternion_wxyz"][1]*r["quaternion_wxyz"][3]),0,0],
                     qd=r["qd_rad_s"]) for r in ep if r["tick_ms"]-ep[0]["tick_ms"] <= 400]
    assert all(b["tick"]-a["tick"]==2 for a,b in zip(rows,rows[1:]))
    return ep[0], rows

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def hip_geometry(original, offsets):
    spec = deepcopy(original)
    for idx,offset in zip((1,4),offsets):
        body=spec["bodies"][idx]
        joint=spec["joints"][idx-1]
        assert np.allclose(joint["pos"],0) and joint["body"]==body["name"]
        dq=np.empty(4)
        mujoco.mju_axisAngle2Quat(dq,np.array(joint["axis"]),offset)
        quat=np.empty(4)
        mujoco.mju_mulQuat(quat,np.array(body["quat"]),dq)
        body["quat"]=quat.tolist()
    return spec

def gaps(m,d):
    mujoco.mj_forward(m,d)
    def dist(name):
        return mujoco.mj_geomDistance(m,d,m.geom("floor").id,m.geom(name).id,1.,None)
    return np.array([min(dist(m.geom(i).name) for i in range(m.ngeom) if m.geom_bodyid[i]==m.body("base_link").id),dist("right_wheel_0"),dist("left_wheel_0")])

def seated(m,first):
    d=mujoco.MjData(m)
    d.qpos[:3]=[0,0,.2]
    d.qpos[3:7]=first["quaternion_wxyz"]
    d.qpos[7:]=first["q_rad"]
    d.qpos[2]-=min(gaps(m,d))
    return d

def static(spec,first):
    m=build_model(spec)
    return gaps(m,seated(m,first))*1000

def simulate(spec,bundle,session,eff=1.,spring=1.,kind="feedback",rest_ms=0,series=False):
    first,rows=session
    m=build_model(spec)
    if "diagnostic_contact_solref" in spec:
        for i in range(m.ngeom):
            if m.geom_bodyid[i] in (0,m.body("base_link").id):
                m.geom_solref[i]=spec["diagnostic_contact_solref"]
    d=seated(m,first)
    plant=Plant(spec,bundle["calibration"],"cpu")
    response=MotorResponse(bundle["motor_response"],1,.002,"cpu")
    def tensor(a): return torch.as_tensor(a,dtype=torch.float32).reshape(1,6)
    zero=torch.zeros((1,6))
    hip,knee=(eff,eff) if np.isscalar(eff) else eff
    mult=tensor([hip,knee,1,hip,knee,1])
    for j in (0,3):
        m.dof_frictionloss[6+j]=spec.get("hip_breakaway_nm",0.)
    for j in KI:
        m.dof_frictionloss[6+j]=spec.get("knee_breakaway_nm",0.)
    targets=spec.get("diagnostic_tracked_joints",[])
    target_row=None
    def advance(motor):
        force,invalid=plant.effort(tensor(d.qpos[7:]),tensor(d.qvel[6:]),motor,spring_scale=spring)
        d.qfrc_applied[6:]=force[0].numpy()
        if targets and target_row is not None:
            observe=plant.encoder_positions(tensor(d.qpos[7:]),motor)[0].numpy()
            delta=np.asarray(target_row["q"])[targets]-observe[targets]
            speed=np.asarray(target_row["qd"])[targets]-d.qvel[6:][targets]
            # Offline diagnostic virtual servo. Never part of the identified model.
            d.qfrc_applied[6+np.asarray(targets)]+=np.clip(550.*delta+8.*speed,-40.,40.)
        mujoco.mj_step(m,d,nstep=4)
        return bool(invalid.item())
    for _ in range(rest_ms//2): advance(zero)
    initial_gaps=(1000*gaps(m,d)).tolist()
    motor=zero
    hist=[]
    physical=[]
    invalid_count=0
    for i,row in enumerate(rows):
        reported=plant.encoder_positions(tensor(d.qpos[7:]),motor)[0].numpy()
        physical.append(d.qpos[7:].copy())
        w,x,y,z=d.qpos[3:7]
        pitch=np.rad2deg(np.arcsin(np.clip(2*(w*y-x*z),-1,1)))
        hist.append([*reported.tolist(),pitch,d.qvel[4],d.qvel[8],d.qvel[11]])
        if i<len(rows)-1:
            if kind=="command":
                motor=response.update(tensor(row["torque"]))*mult
            else:
                motor=tensor(np.multiply(row["feedback"],bundle["nominal_nm_per_feedback_amp"]))*mult
            target_row=row
            invalid_count+=int(advance(motor))
    a=np.array(hist)
    f=np.asarray([r["q"] for r in rows])
    t=np.arange(len(rows))*2
    def window(lo,hi):
        ix=(t>=lo)&(t<=hi)
        e=np.rad2deg(a[ix,:6]-a[0,:6]-f[ix]+f[0])
        return {"knee_span":np.ptp(np.rad2deg(a[ix][:,KI]),axis=0).tolist(),
                "field_span":np.ptp(np.rad2deg(f[ix][:,KI]),axis=0).tolist(),
                "joint_rmse":np.sqrt((e[:,[0,1,3,4]]**2).mean(axis=0)).tolist()}
    fp=np.rad2deg(np.arcsin(np.clip([r["gravity"][0] for r in rows],-1,1)))
    gyro_field=np.array([row["omega"][1] for row in rows]); check_indices=[i for i in (0,100,150,200,250,299,300,306,307,308,309) if i<len(rows)]
    phys=np.array(physical)
    summaries=[dict(ms=int(t[i]),pitch=[float(a[i,6]),float(fp[i])],gyro=[float(a[i,7]),float(gyro_field[i])],wheel=[a[i,8:].tolist(),[rows[i]["qd"][j] for j in [2,5]]]) for i in check_indices]
    wheel_err=a[:,8:]-np.array([[r["qd"][2],r["qd"][5]] for r in rows]); before=t<=600
    events={}
    for k,v in (("sim",a[:,7]),("field",gyro_field)):
        events[k+"_positive_peak_ms"]=int(t[np.argmax(v)])
        events[k+"_positive_peak_rad_s"]=float(np.max(v))
    for k,v in (("sim",a[:,6]),("field",fp)):
        events[k+"_max_pitch_deg"]=float(np.max(v[t<=600]))
        events[k+"_max_pitch_ms"]=int(t[np.argmax(v[t<=600])])
    detail={"time_ms":t.tolist(),"sim_joint_rad":a[:,:6].tolist(),"pitch_deg":a[:,6].tolist(),"pitch_rate_rad_s":a[:,7].tolist(),"wheel_speed_rad_s":a[:,8:].tolist()} if series else {}
    return dict(**detail,events=events,wheel_rmse=np.sqrt((wheel_err[before]**2).mean(axis=0)).tolist(),gyro_rmse=float(np.sqrt(np.mean((a[before,7]-gyro_field[before])**2))), samples=summaries,rest_gap_mm=initial_gaps, true_knee_span_deg=np.ptp(np.rad2deg(phys[:,KI]),axis=0).tolist(), early=window(0,400), high=window(400,600) if t[-1]>=600 else None,
                pitch_rmse=float(np.sqrt(np.mean((a[:,6]-fp)**2))),final_wheel_sim=a[-1,8:].tolist(),
                final_wheel_field=[rows[-1]["qd"][i] for i in [2,5]],peak_gyro=np.max(np.abs(a[:,7])).item(),
                field_peak_gyro=max(abs(row["omega"][1]) for row in rows),invalid=invalid_count,
                initial_gaps=initial_gaps,initial_pose_drift_deg=np.rad2deg(a[0,:6]-f[0]).tolist())

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    bundle=read(BASE)
    original=bundle["models"]["nominal"]
    first,second=dataset(CHECK),dataset(FIT)
    def residual(x):
        gap=static(hip_geometry(original,x),second[0])
        return gap[1:]-gap[0]
    delta=np.zeros(2)
    for _ in range(8):
        err=residual(delta)
        if np.max(np.abs(err))<1.e-6: break
        jac=np.column_stack([(residual(delta+v)-err)/1e-5 for v in 1.e-5*np.eye(2)])
        delta+=np.linalg.solve(jac,-err)
    assert np.max(np.abs(delta))<.35 and max(abs(residual(delta)))<.01
    spec=hip_geometry(original,delta)
    report={"source":sha(BASE),"hip_effective_offsets_deg":np.rad2deg(delta).tolist(),"static":{},"trials":{}}
    for tag,ses in (("fit",second),("check",first)):
        report["static"][tag]=[static(original,ses[0]).tolist(),static(spec,ses[0]).tolist()]
    print("GEOMETRY",report["hip_effective_offsets_deg"],report["static"],flush=True)
    def save():
        tmp=args.out/"results.tmp"
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        tmp.replace(args.out/"results.json")
    save()
    for eff in [1.,.96,.92,.88,.84,.80,.75]:
        for spring in [.9,1.,1.01]:
            k=f"gain{eff}_spring{spring}"
            a=simulate(spec,bundle,second,eff,spring)
            report["trials"][k]={"eff":eff,"spring":spring,"fit":a}
            print(k,np.round(a["high"]["knee_span"],2),np.round(a["early"]["joint_rmse"],2),round(a["pitch_rmse"],2),flush=True)
    save()
    refine(args.out,bundle,original,spec,first,second,report,save)

def refine(out,bundle,original,spec,first,second,report,save):
    search=[]
    for threshold in (0.,-.045,-.08):
        for drag in (0.,2.,4.,6.,8.):
            for knee in (.88,1.):
                case=deepcopy(spec)
                case["knee_breakaway_nm"]=drag
                case["knee_contact"]["signed_threshold_rad"]=[v+threshold for v in spec["knee_contact"]["signed_threshold_rad"]]
                m=simulate(case,bundle,second,(1.,knee))
                # Score all joints and pitch as well as the high-load knee.
                ang=np.array(m["early"]["joint_rmse"])
                span=np.array(m["high"]["knee_span"])
                score=np.mean(ang)+.45*m["pitch_rmse"]+np.mean(abs(span-m["high"]["field_span"]))
                search.append(dict(score=float(score),threshold=threshold,drag=drag,knee=knee,m=m))
    search.sort(key=lambda v:v["score"])
    report["refine"]=search
    for row in search[:6]:
        print("SHORTLIST",row["threshold"],row["drag"],row["knee"],np.round(row["m"]["high"]["knee_span"],2),np.round(row["m"]["early"]["joint_rmse"],2),round(row["m"]["pitch_rmse"],2),flush=True)
    save()

if __name__=="__main__":
    main()
