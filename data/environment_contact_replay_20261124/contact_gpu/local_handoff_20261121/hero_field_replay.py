"""Audit axes and replay HERO enable on the submitted portion of two H723 records."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import numpy as np
import torch
from hero_pair_control import geometry,offset_from_cad


class PID:
    def __init__(self,kp,ki,kd,maximum,integral):
        self.kp,self.ki,self.kd=kp,ki,kd
        self.maximum,self.limit=maximum,integral
        self.old=np.zeros(2)
        self.total=np.zeros(2)

    def __call__(self,error):
        self.total=np.clip(self.total+self.ki*error,-self.limit,self.limit)
        v=self.kp*error+self.total+self.kd*(error-self.old)
        self.old=error.copy()
        return np.clip(v,-self.maximum,self.maximum)


def analyze(directory,spec,ramp,extended=False):
    path=directory/"episode.json"
    raw=json.loads(path.read_bytes())
    rows=raw["samples"]
    ticks=np.array([r["tick_ms"] for r in rows])
    times=ticks-ticks[0]
    keep=times<=400
    r=[v for v,k in zip(rows,keep) if k]
    assert all(v["submitted_mask"]==3 for v in r[1:]) and np.all(np.diff(ticks[keep])==2)
    quat=np.asarray([x["quaternion_wxyz"] for x in r])
    quat=quat/np.linalg.norm(quat,axis=1,keepdims=True)
    a,b=quat[:-1],quat[1:]
    v=a[:,0:1]*b[:,1:]-b[:,0:1]*a[:,1:]-np.cross(a[:,1:],b[:,1:])
    c=(a*b).sum(1)
    v*=np.where(c<0,-1,1)[:,None]
    norm=np.linalg.norm(v,axis=1)
    body=v*(2*np.arctan2(norm,abs(c))/np.maximum(norm,1e-15)/.002)[:,None]
    qw,qx,qy,qz=quat.T
    rpy=np.stack((np.arctan2(2*(qw*qx+qy*qz),1-2*(qx*qx+qy*qy)),
                  np.arcsin(np.clip(2*(qw*qy-qz*qx),-1,1)),
                  np.arctan2(2*(qw*qz+qx*qy),1-2*(qy*qy+qz*qz))),1)
    w=np.array([v["omega_rad_s"] for v in r])
    body_rmse=np.sqrt(np.mean((body-w[1:])**2,axis=0))
    flipped_rmse=np.sqrt(np.mean((body+w[1:])**2,axis=0))
    pitch=rpy[:,1]
    trace=directory/"coherent_trace/result.json"
    if extended:
        all_rows=json.loads(trace.read_bytes())["samples"]
        active=[all_rows[0],*[row for row in all_rows[1:] if row["mode"]==3 and row["inhibit"]==0]]
        assert all(b["tick"]-a["tick"]==2 for a,b in zip(active,active[1:]))
        pitch=np.arcsin(np.clip([v["gravity"][0] for v in active],-1,1))
        r=[dict(tick_ms=v["tick"],q_rad=v["q"],qd_rad_s=v["qd"],limited_motor_nm=v["torque"],
                feedback_drive_a=v["feedback"]) for v in active]
    q=torch.tensor([v["q_rad"] for v in r],dtype=torch.float64)
    qd=torch.tensor([v["qd_rad_s"] for v in r],dtype=torch.float64)
    g=geometry(q,qd,spec["linkage_ratio"],q.new_tensor(offset_from_cad(spec)))
    length,ang,rate,dldb,cal_length,cal_angle=g[:6]
    geom={}
    for key,var in (("hero_m",length),("calibrated_m",cal_length),("hero_angle_deg",ang.rad2deg()),("calibrated_deg",cal_angle.rad2deg())):
        geom[key]=var[0].tolist()
    raw_error=None
    if trace.exists():
        rows2=json.loads(trace.read_bytes())["samples"][:len(r)]
        assert [v["tick"] for v in rows2]==[v["tick_ms"] for v in r]
        enc=np.asarray([v["raw"] for v in rows2])[:,[0,1,3,4]]*2*np.pi/8192
        enc=enc*np.array([-1,-1,1,1])-np.array([3.16460252+.326551102675,2.19359255-.755553032325,.638136029-.755553032325,2.46894217+.326551102675])
        back=enc[:,[1,2]]%(2*np.pi); front=enc[:,[0,3]]%(2*np.pi)
        half=(back-front)%(2*np.pi)/2
        direct=.21*np.cos(half)+np.sqrt(.25**2-(.21*np.sin(half))**2)
        raw_error=float(np.max(abs(direct-length.numpy()))*1000)
    # Each file starts with STOP. Here we ask what a newly enabled HERO would
    # request on exactly these recorded states (open-loop counterfactual).
    angle_pid=PID(5,.1,0,4,2); velocity_pid=PID(10,.1,40,40,0)
    length_pid=PID(2400,5,36000,300,150); wheel_pid=PID(.5,0,.1,3,0)
    stage="catch_up"; stages=[]; predicted=[]
    height=np.array([.15,.15]); complete=np.zeros(2,dtype=bool)
    for i in range(1,len(r)):
        al=ang[i].numpy()%(2*np.pi); le=length[i].numpy()
        if stage=="catch_up" and abs(np.arctan2(np.sin(al[1]-al[0]),np.cos(al[1]-al[0])))<.15:
            stage="rotate"
        elif stage=="rotate":
            complete|=(abs(al-np.pi/4)<.1)&(abs(pitch[i])<.5236)
            if complete.all():
                stage="contract";complete[:]=False
        elif stage=="contract" and (abs(le-.15)<.03).all():
            raise RuntimeError("Trace reached balance; enable-only replay must be extended")
        if stage=="catch_up":
            dist=(al-np.pi/4)%(2*np.pi)
            lead=1 if dist[1]<dist[0] else 0
            target=np.full(2,al[lead]);target-=2*np.pi*(target>al)
        elif stage=="rotate":
            target=np.pi/4-2*np.pi*((al<np.pi/4)&~complete)
        else:
            target=np.full(2,np.pi/4)
        # set_high writes both desired lengths in the same 2 ms cycle.
        height+=np.clip((.15 if stage=="contract" else .4)-height,-.0008,.0008)
        horizontal=velocity_pid(angle_pid(target-al)-rate[i].numpy())
        force=length_pid(height-le)-450*.04863*le/(.21*.25)
        b=np.clip(np.clip(force*dldb[i].numpy(),-44,44)+.5*horizontal,-44,44)
        f=np.clip(np.clip(-force*dldb[i].numpy(),-44,44)+.5*horizontal,-44,44)
        wh=-wheel_pid(.06*qd[i,[2,5]].numpy())
        v=np.array([f[0],b[0],wh[0],b[1],f[1],wh[1]])
        ratio=g[-1][i].numpy()
        vel=qd[i].numpy().copy()
        vel[[0,3]]*=np.array([1,-1])
        vel[[1,4]]=(qd[i,[0,3]].numpy()+qd[i,[1,4]].numpy()/ratio)*np.array([1,-1])
        free=np.asarray(spec["controller"]["free"]);rated=np.asarray(spec["controller"]["rated"]);cap=np.array([20,20,2]*2)
        v=np.clip(v,-cap*np.clip((free+vel)/(free-rated),0,1),cap*np.clip((free-vel)/(free-rated),0,1))
        predicted.append(v*min(1.,i*.002/ramp));stages.append(stage)
    pred=np.array(predicted)
    cmd=np.array([v["limited_motor_nm"] for v in r[1:]])
    current=np.array([v["feedback_drive_a"] for v in r[1:]])*np.array([-1,-1,-1,1,1,1])
    threshold=np.array([.5,.5,.1]*2)
    valid=(abs(cmd)>=threshold)&(abs(pred)>=threshold)
    same=(np.sign(cmd)==np.sign(pred))&valid
    return dict(source_sha256=hashlib.sha256((trace if extended else path).read_bytes()).hexdigest(),order=raw["order"],window_ms=[2,(len(r)-1)*2],imu_window_ms=[2,400],
                n=len(pred),geometry_at_seat=geom,raw_encoder_crosscheck_max_mm=raw_error,
                gyro_rms=np.sqrt(np.mean(w[1:]**2,axis=0)).tolist(),quat_rate_gyro_rmse=body_rmse.tolist(),
                quat_rate_negated_gyro_rmse=flipped_rmse.tolist(),rpy_span_deg=np.ptp(np.rad2deg(rpy),axis=0).tolist(),
                mode_counts={s:stages.count(s) for s in set(stages)},same_sign_count=same.sum(0).tolist(),eligible_sign_count=valid.sum(0).tolist(),
                command_rms_difference_nm=np.sqrt(np.mean((cmd-pred)**2,axis=0)).tolist(),at_220ms=dict(actual_cmd_nm=cmd[109].tolist(),
                    hero_limited_nm=pred[109].tolist(),canonical_feedback_A=current[109].tolist()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    b=json.loads((Path(__file__).parent/"inputs/wheelleg-field-rear-transfer-20261123.json").read_bytes())
    result={s:analyze(args.data/f"history_getup_supported_20261122_{s}",b["models"]["nominal"],b["startup_ramp_s"]) for s in ("152130","152653")}
    result["152653_full_active"]=analyze(args.data/"history_getup_supported_20261122_152653",b["models"]["nominal"],b["startup_ramp_s"],extended=True)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,allow_nan=False))
