"""CPU-only fixed-base replay of the unloaded paired trial and its preceding idle interval."""
import hashlib
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import torch

import diagnose_update21_closed_loop as audit
sys.path.insert(0, str(audit.REPLAY))
from contact_replay import Plant, as_tensor
from native_model import model_tree


def board_q(r):
    raw = np.array(r["q"])
    enc = [float.fromhex(x) for x in ("0x1.032e6fd4ff110p-1","0x1.c13f6c8242a61p-3")] + [.1742633086] + [
        float.fromhex(x) for x in ("0x1.a13e2674f3d4ap+1","0x1.4622f7637cb13p+2")] + [.127847832]
    armref = [float.fromhex(x) for x in ("0x1.99fcd133b57acp+1","0x1.08e5465580df4p+1")] + [0.] + [
        float.fromhex(x) for x in ("0x1.9c47dcc878cb0p+1","0x1.0ec05ff44bdb8p+1")] + [0.]
    arm = np.asarray(armref) + np.array([-1,-1,-1,1,1,1])*(raw-enc)
    q = arm.copy()
    for h, sign in ((0,1),(3,-1)):
        half = (arm[h+1]-arm[h])/2
        assert -math.pi < half < 0
        q[h] = sign*arm[h]
        q[h+1] = sign*(half+math.asin(.84*math.sin(half))-math.pi/2)
    return q


def replay(model, plant, rows, amp_factor, use_feedback):
    data = mujoco.MjData(model)
    data.qpos[:] = board_q(rows[0])
    mujoco.mj_forward(model,data)
    start = data.qpos.copy()
    substeps = round(.002/model.opt.timestep)
    assert abs(substeps*model.opt.timestep-.002)<1e-9
    result={}
    for i,r in enumerate(rows):
        assert r["tick"]-rows[0]["tick"] == i*2
        # No delay model on measured feedback. The disabled four axes have zero drive.
        motor = np.zeros(6)
        if use_feedback:
            motor[:2] = np.array(r["feedback"][:2])*amp_factor[:2]
        q,qd,applied=as_tensor(data.qpos),as_tensor(data.qvel),as_tensor(motor)
        effort,bad=plant.effort(q,qd,applied)
        if bad.item() or data.ncon:
            result["invalid_at_ms"]=2*i
            break
        if i in (0,10,25,50,100,150,200,250,300):
            observed=plant.encoder_positions(q,applied)[0].numpy()
            result[str(2*i)]=dict(field_hip_knee_deg=np.degrees(board_q(r)-start)[:2].tolist(),
                                  sim_encoder_hip_knee_deg=np.degrees(observed-start)[:2].tolist(),
                                  sim_joint_hip_knee_deg=np.degrees(data.qpos-start)[:2].tolist())
        if i+1<len(rows):
            data.qfrc_applied[:]=effort[0].numpy()
            mujoco.mj_step(model,data,nstep=substeps)
    return result


def fixture_model(spec, gravity):
    tree=model_tree(spec)
    body=tree.find("./worldbody/body")
    body.remove(body.find("freejoint"))
    body.set("pos","0 0 1")
    g=np.array(gravity,dtype=float)
    g/=np.linalg.norm(g)
    down=np.array([0.,0.,-1.])
    quat=np.r_[1+g@down,np.cross(g,down)]
    quat/=np.linalg.norm(quat)
    body.set("quat"," ".join(map(str,quat)))
    model=mujoco.MjModel.from_xml_string(ET.tostring(tree,encoding="unicode"))
    rot=np.zeros(9)
    mujoco.mju_quat2Mat(rot,quat)
    np.testing.assert_allclose(rot.reshape(3,3).T@down,g,atol=1e-6)
    assert [model.joint(j["name"]).dofadr[0] for j in spec["joints"]]==list(range(6))
    return model


def main(path):
    bundle=json.loads(audit.MODEL.read_bytes())
    spec=bundle["models"]["nominal"]
    rows=json.loads((path/"trial.json").read_bytes())["samples"]
    t0=next(r["tick"] for r in rows if r["mode"]==3)
    model=fixture_model(spec,next(r["gravity"] for r in rows if r["tick"]==t0))
    plant=Plant(spec,bundle["calibration"],"cpu")
    gain=np.array(bundle["nominal_nm_per_feedback_amp"])
    ref=json.loads((audit.HERE/"results/unloaded_bench_20261127_235440_947846/samples.json").read_bytes())[-1]
    np.testing.assert_allclose(board_q(rows[0])[[0,1,3,4]],np.array(ref["q"])[[0,1,3,4]],atol=.005)
    report=dict(model_sha256=hashlib.sha256(audit.MODEL.read_bytes()).hexdigest(),
                setup="Rigid base, no wheel/leg fixture contact, IMU gravity, zero initial speed. Logged current is converted using nominal Kt. This is an offline fixture hypothesis.")
    for name,begin,end,drive in (("idle",-100,0,False),("measured_current",0,600,True),("zero_counterfactual",0,600,False)):
        segment=[r for r in rows if t0+begin<=r["tick"]<=t0+end]
        report[name]=replay(model,plant,segment,gain,drive)
    (path/"fixed_base_replay.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report))


if __name__=="__main__":
    with torch.inference_mode():
        main(Path(sys.argv[1]))
