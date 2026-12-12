"""Isolate contact geometry and traction without reversing any motor or encoder."""
from copy import deepcopy
import itertools
import json
import numpy as np
import torch

from calibrate_supported_knee import audit, hardware, load_dense, replay, RUNS
from replay_leg_polarity import LEG, OUT


def change(bundle, mu, guide, mirror):
    b=deepcopy(bundle)
    spec=b["models"]["nominal"]
    for body in spec["bodies"]:
        if body["name"] in ("right_wheel","left_wheel"):
            g=body["geoms"][0]
            g["friction"][0]=mu[body["name"]=="left_wheel"]
    guides=[g for g in spec["bodies"][0]["geoms"] if g["name"].startswith("outer_guide_")]
    assert len(guides)==4
    for front in (True,False):
        pair=[g for g in guides if (g["pos"][0]>0)==front]
        assert len(pair)==2
        if mirror:
            z=np.mean([g["pos"][2] for g in pair])
            for g in pair:
                g["pos"][2]=float(z)
        if guide is not None:
            for g in pair:
                g["friction"][0]=guide
    return b


def compare(hw,sim):
    def travel(q):
        return np.degrees(np.unwrap(q,axis=0)-q[0])
    err=travel(sim["q"])-travel(hw["q"])
    pitch=sim["pitch"]-hw["pitch"]
    m=np.sqrt(np.mean(np.column_stack((err[:,LEG],pitch,err[:,[2,5]]))**2,axis=0))
    d=np.degrees(sim["q"][262,[1,4]]-sim["q"][199,[1,4]])
    d_phys=np.degrees(hw["q"][262,[1,4]]-hw["q"][199,[1,4]])
    return dict(rms=m.tolist(),knee=d.tolist(),knee_abs_error=abs(d-d_phys).tolist(),
                spring_excursions=int(sim["spring_invalid_steps"]))


def until(hw,ms):
    return {k:(v[:ms//2+1] if isinstance(v,np.ndarray) and v.ndim and len(v)==len(hw["ms"]) else v)
            for k,v in hw.items()}


def main():
    bundle=json.loads(audit.MODEL.read_bytes())
    baseline=((.75,.75),None,False)
    possibilities=list(itertools.product([(.75,.75),(.45,.45),(.25,.25),(.45,.75),(.25,.75),
                                           (.75,.45),(.75,.25),(.12,.75),(.75,.12),(.12,.12)],
                                          [None,.02,.30], [False,True]))
    cases={}
    hw=until(load_dense("222642"),524)
    for params in possibilities:
        r=compare(hw,replay(change(bundle,*params),hw,feedback=True))
        cases[str(params)]=dict(params=params,**r)
    ref=np.maximum(cases[str(baseline)]["rms"],1)
    def rank(x):
        # Equal weight for each of four leg joints, body pitch and two wheel rotations,
        # each normalized to that channel's original RMSE. Add two critical-window endpoints.
        return float(np.mean([*(np.array(x["rms"])/ref),
                              *(np.array(x["knee_abs_error"])/np.maximum(cases[str(baseline)]["knee_abs_error"],3))]))
    eligible=[x for x in cases.values() if not x["spring_excursions"]]
    selected=min(eligible,key=rank)
    symmetric=min((x for x in eligible if x["params"][0][0]==x["params"][0][1]),key=rank)
    out=dict(model_sha=__import__("hashlib").sha256(audit.MODEL.read_bytes()).hexdigest(),
             fit=cases,selected=selected["params"],best_equal_grip=symmetric["params"])
    (OUT/"support_fit.json").write_text(json.dumps(out,indent=2)+"\n")
    print("fit",selected["params"],round(rank(selected),3),selected["rms"],selected["knee"],flush=True)
    hw=load_dense("223449")
    validation={}
    for label,p in (("baseline",baseline),("selected",selected["params"]),("equal_grip",symmetric["params"])):
        b=change(bundle,*p)
        v=validation[label]={}
        sim=replay(b,hw,feedback=True)
        for ms in (524,746):
            v[ms]=compare(until(hw,ms),{k:(a[:ms//2+1] if k in ("q","pitch") else a) for k,a in sim.items()})
        early=[]
        archive=json.loads((audit.HERE/"runs/field_policy_audit_1127/field_replay.json").read_bytes())
        for name,old in archive["runs"].items():
            if "joints_rh_rk_lh_lk_deg" not in old:
                continue
            path=RUNS/name if name!="baseline_seated_trial" else audit.HERE/"runs/posture_balance_local_1125/field_candidate_1125"/name
            previous=hardware(str(path))
            assert previous["command_sha256"]==old["commands_sha"]
            s=replay(b,previous)
            err=np.degrees(np.unwrap(s["q"]-s["q"][0],axis=0)-np.unwrap(previous["q"]-previous["q"][0],axis=0))
            errors=np.column_stack([err[:,LEG],s["h723_pitch_deg"]-previous["pitch"],err[:,[2,5]]])
            early.append(np.sqrt((errors**2).mean(0)).tolist())
        v["earlier_trial_order"]=[name for name,r in archive["runs"].items() if "joints_rh_rk_lh_lk_deg" in r]
        v["older_eight"]=early
        print(label,"check",np.round(v[524]["rms"],2),np.round(v[524]["knee"],2),
              "old",np.round(np.mean(early,axis=0),2),flush=True)
    (OUT/"support_validation.json").write_text(json.dumps(validation,indent=2)+"\n")


if __name__=="__main__":
    with torch.inference_mode():
        main()
