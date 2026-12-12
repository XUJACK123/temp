"""Select contact and mass-distribution hypotheses on the first trial; test on other dates."""
import itertools
import json
import multiprocessing
from copy import deepcopy

import numpy as np
import torch

import isolate_bilateral_release_1128 as iso
from calibrate_supported_knee import audit, digest, load_dense, replay
from check_complete_release_1128 import stats
from check_support_transfer_1128 import attitude, attitude_field, configure
from register_support_camera_1128 import OUT
from screen_wheel_support_1128 import until
from verify_release_and_wheels_1128 import historic_current


BASE_PARAMS=(16., "R", 1., .75, .002, .65)


def environment(bundle, parameters):
    """Keep joint mapping, drive, stops, gas springs, masses and tyre directions fixed."""
    x_mm, inertia, guide_dz, time_s, rounded, radius_mm = parameters
    candidate=deepcopy(bundle)
    spec=candidate["models"]["nominal"]
    chassis=spec["bodies"][0]
    chassis["com"][0]+=x_mm/1000.
    chassis["inertia"]=(np.array(chassis["inertia"])*inertia).tolist()
    for g in chassis["geoms"]:
        if g["name"].startswith("outer_guide") and g["pos"][0]>0:
            g["pos"][2]+=guide_dz/1000.
            g["contact_solref"][0]=time_s
    for body in spec["bodies"]:
        if body["name"] in ("right_wheel","left_wheel"):
            geom=body["geoms"][0]
            if radius_mm:
                geom["size"][0]=radius_mm/1000.
            if rounded:
                radius,width=geom["size"][:2]
                geom["kind"]="ellipsoid"
                geom["size"]=[radius,radius,width]
    return candidate


def metrics(sim,hw,field_att):
    angles=np.degrees((sim["q"]-sim["q"][0])-(hw["q"]-hw["q"][0]))
    att=attitude(sim["link_qpos"][:,3:7])
    att_error=(att-att[0])-(field_att-field_att[0])
    start=hw["ms"]>=350
    late=hw["ms"]>=398
    return dict(rms=np.sqrt(np.mean(angles**2,axis=0)).tolist(),
                rpy_rms=np.sqrt(np.mean(att_error[start]**2,axis=0)).tolist(),
                knees_peak=np.max(np.abs(angles[late][:,[1,4]]-angles[199,[1,4]]),axis=0).tolist(),
                invalid=int(sim["spring_invalid_steps"]))


def score(row,reference):
    # Quantities and scales fixed before the second-trial comparison.
    def components(r):
        return np.r_[r["knees_peak"],r["rms"],r["rpy_rms"]]
    ratios=components(row)/np.maximum(components(reference),[2,3,3,2,8,3,3,8,1,2,1])
    return float(.5*np.mean(ratios)+.5*np.max(ratios))


def run(case,hw,att):
    with iso.plant(BASE_PARAMS) as p:
        b=environment(p,case)
        sim=replay(b,hw,feedback=True,contact=True)
    return metrics(sim,hw,att),sim


def first(case):
    row,_=run(case,TRAIN,TRAIN_ATT)
    return dict(case=case,first=row,score=score(row,REFERENCE))


def second(item):
    case=item["case"]
    row,sim=run(case,SECOND,SECOND_ATT)
    full=stats(sim,SECOND)
    native=(sim["t_force"]>=650)&(sim["t_force"]<744)
    with iso.plant(BASE_PARAMS) as p:
        b=environment(p,case)
        old=historic_current(b,HIST[OLD],OLD)["measured"]
    return dict(**item,second=row,full=full,old_398_598_deg=old,
                front_guide_mean_650_744_N=float(sim["part_fz"][native,5].mean()),
                right_left_mean_650_744_N=sim["fz"][native,3:5].mean(0).tolist())


def main():
    global TRAIN,TRAIN_ATT,SECOND,SECOND_ATT,REFERENCE,HIST,OLD
    base=configure()
    TRAIN=until(load_dense("222642"),524)
    SECOND=load_dense("223449")
    TRAIN_ATT,_=attitude_field(load_dense("222642"))
    TRAIN_ATT=TRAIN_ATT[:len(TRAIN["ms"])]
    SECOND_ATT,_=attitude_field(SECOND)
    HIST=json.loads((OUT/"cross_date_seated_windows.json").read_bytes())["cases"]
    OLD=next(k for k in HIST if k.endswith("152653"))
    nominal=(0,1.,0,.05,False,0)
    REFERENCE,_=run(nominal,TRAIN,TRAIN_ATT)
    families={
        "mass_distribution":[(x,j,0,.05,False,0) for x,j in itertools.product((-40,-20,0,20,40),(.75,1.,1.35,1.75))],
        "front_guides":[(0,1.,z,t,False,0) for z,t in itertools.product((-6,0,6),(.015,.03,.05,.08))],
        "tyres":[(0,1.,0,.05,rounding,r) for rounding,r in itertools.product((False,True),(0,57.5))],
    }
    cases=sorted(set().union(*families.values()))
    with multiprocessing.get_context("fork").Pool(5) as pool:
        rows={tuple(r["case"]):r for r in pool.map(first,cases)}
        winners={n:min((rows[k] for k in v if not rows[k]["first"]["invalid"]),key=lambda r:r["score"])["case"]
                 for n,v in families.items()}
        winners["nominal"]=nominal
        x,j=winners["mass_distribution"][:2]
        z,t=winners["front_guides"][2:4]
        rounded,r=winners["tyres"][4:]
        combined=(x,j,z,t,rounded,r)
        if combined not in rows:
            rows[combined]=first(combined)
        winners["combined"]=combined
        # Full second-trial comparison of every arm makes tradeoffs visible. No selecting on it.
        tests=pool.map(second,rows.values())
    result=dict(model_sha=digest(audit.MODEL),train_sha=TRAIN["trace_sha"],check_sha=SECOND["trace_sha"],
                parameter_columns=["com_x_delta_mm","trunk_inertia_scale","two_front_guides_z_delta_mm",
                                   "front_guides_contact_time_s","ellipsoid_tyre","tyre_radius_mm_or_zero_for_original"],
                wheel_radius_mm_before=base["models"]["nominal"]["bodies"][3]["geoms"][0]["size"][0]*1000,
                first_trial="222642",cross_trial="223449, previously inspected",older_control=OLD,
                old_field=HIST[OLD]["late"]["travel_deg"],winners=winners,all=tests)
    (OUT/"transfer_geometry_comparison.json").write_text(json.dumps(result,allow_nan=False)+"\n")
    for name,choice in winners.items():
        r=next(v for v in tests if v["case"]==choice)
        print(name,choice,"score",round(r["score"],3),"knees to 744",np.round(np.array(r["full"]["delta_744"])[[1,4]],1),
              "RWheel RMS",round(r["second"]["rms"][2],1),"pitch RMS",round(r["second"]["rpy_rms"][1],1),
              "guide",round(r["front_guide_mean_650_744_N"],1),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():main()
