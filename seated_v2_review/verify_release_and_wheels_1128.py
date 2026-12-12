"""Screen passive knee and shared wheel parameters, then verify later motion and historical recordings."""
from contextlib import contextmanager
import hashlib
import itertools
import json
import multiprocessing

import numpy as np
import torch

import calibrate_knee_release_1128 as barrier
from calibrate_supported_knee import RUNS, audit, hardware, load_dense, replay
from calibrate_unloaded_both_knees_1128 import fixture
from fit_guide_and_spring_1128 import BENCH_DIR, older_cases
from fit_wheel_response_1128 import candidate, video_windows
from register_support_camera_1128 import OUT
from screen_wheel_support_1128 import compare, until


@contextmanager
def plant(par):
    peak,width,shift,split,mu,inertia,scale = par
    if peak:
        anchors=ANCHORS+np.radians([split/2,-split/2])
        b,c,sigma=barrier.config(BASE,anchors,("elastic",peak,width,shift,False))
    else:
        b,c,sigma=BASE,None,1.
    b=candidate(b,mu,inertia)
    factor=np.array([1.,1.,scale,1.,1.,scale])
    b["nominal_nm_per_feedback_amp"]=(np.asarray(b["nominal_nm_per_feedback_amp"])*factor).tolist()
    with barrier.release(c,sigma,"elastic",peak):
        yield b


def fit(par):
    with plant(par) as b:
        r=compare(FIRST,replay(b,FIRST,feedback=True))
    k=np.max(r["knee_abs_error"])
    rms=np.asarray(r["rms"])/REF
    # All selection is performed on the short field trial.
    return dict(params=par,score=float(k/6+.5*np.mean(rms)+
            np.max(np.maximum(rms[[4,5]]-1,0))), **r)


def output(sim, times):
    return {int(t):np.degrees(sim["q"][t//2]-sim["q"][199]).tolist() for t in times}


def historic_current(b,case,dir_name):
    hw=hardware(str(RUNS/dir_name))
    series={k:np.asarray(case["late"][k]) for k in ("feedback_drive_a","q_rad")}
    i0,i1=series["feedback_drive_a"]
    a=np.linspace(0,1,101)[:,None]
    hypothetical={"hold":np.repeat(i0[None],101,axis=0),"linear":(1-a)*i0+a*i1}
    if case["extra_dense_source_sha"]:
        if dir_name.endswith("223449"):
            hypothetical={"measured":load_dense("223449")["current"][199:300]}
        else:
            packet=json.loads((RUNS/dir_name/"coherent_trace/result.json").read_bytes())
            series=[r for r in packet["samples"] if 398<=r["tick"]-hw["origin"]<=598 and r["mode"]==3]
            np.testing.assert_array_equal([r["tick"]-hw["origin"] for r in series],np.arange(398,600,2))
            hypothetical={"measured":np.array([r["feedback"] for r in series])}
    result={}
    for name,amps in hypothetical.items():
        exp={**hw,"ms":np.arange(0,600,2),"current":np.vstack([hw["current"][:199],amps])}
        s=replay(b,exp,feedback=True)
        result[name]=output(s,[598])[598]
    return result


def validation(par):
    hw=load_dense("223449")
    with plant(par) as b:
        s=replay(b,hw,feedback=True,contact=True)
        row=compare(until(hw,524),{**s,"q":s["q"][:263],"pitch":s["pitch"][:263]})
        times=(440,480,524,598,698,744)
        row.update(params=par,travel=output(s,times),field_travel=output(hw,times),video=video_windows(b,hw,s))
        row["full_spring_excursions"]=s["spring_invalid_steps"]
        row["fixture"]=fixture(b,BENCH,T0)["600"]
        row["archived_current_endpoints"]={
            tag:historic_current(b,case,tag) for tag,case in HISTORY.items()}
        row["old"]={}
        for tag,h in older_cases():
            sh=replay(b,h)
            d=np.degrees(sh["q"]-sh["q"][0]-h["q"]+h["q"][0])
            cols=np.c_[d[:,[0,1,3,4]],sh["pitch"]-h["pitch"],d[:,[2,5]]]
            row["old"][tag]=np.sqrt(np.mean(cols**2,axis=0)).tolist()
    return row


def main():
    global BASE,FIRST,ANCHORS,REF,BENCH,T0,HISTORY
    BASE=barrier.BASE=json.loads(audit.MODEL.read_bytes())
    _,ANCHORS=barrier.old_anchors()
    FIRST=until(load_dense("222642"),524)
    REF=np.maximum(np.asarray(compare(FIRST,replay(BASE,FIRST,feedback=True))["rms"]),1.)
    nominal=(0.,2.5,-1.,4.,.75,.0045,1.)
    mechanics=[(16.,2.5,-1.,4.),(22.,2.5,-1.,4.),(18.,2.,-1.,3.),(22.,2.5,-1.,2.),(22.,2.5,-1.,6.)]
    grid=[(*m,mu,j,e) for m,(mu,j,e) in itertools.product(mechanics,itertools.product((.25,.50,.75,1.0),(.002,.0045,.008,.012),(.65,1.,1.25)))]
    with multiprocessing.get_context("fork").Pool(5) as pool:
        rows=pool.map(fit,[nominal]+grid)
    ok=[r for r in rows if not r["spring_excursions"] and r["params"][0]]
    screens={"balanced":min(ok,key=lambda r:r["score"])}
    for name,idx in (("pitch_wheel",[4,5]),("all_feedback",list(range(7)))):
        filt=[r for r in ok if np.max(np.asarray(r["rms"])[idx]/REF[idx])<=1.05]
        if filt:
            screens[name]=min(filt,key=lambda r:max(r["knee_abs_error"]))
    screens["knees"]=min(ok,key=lambda r:max(r["knee_abs_error"]))
    screens["v2"]=rows[0]
    HISTORY=json.loads((OUT/"cross_date_seated_windows.json").read_bytes())["cases"]
    assert sum(bool(v["extra_dense_source_sha"]) for v in HISTORY.values())>=2
    fixture_rows=json.loads((BENCH_DIR/"trial.json").read_bytes())["samples"]
    T0=next(r["tick"] for r in fixture_rows if r["mode"]==3)
    BENCH=[r for r in fixture_rows if T0-100<=r["tick"]<=T0+600]
    pars=sorted({r["params"] for r in screens.values()})
    with multiprocessing.get_context("fork").Pool(3) as pool:
        table=dict(zip(pars,pool.map(validation,pars)))
    check={name:table[r["params"]] for name,r in screens.items()}
    for name,row in check.items():
        print(name,row["params"],"knees 524/598",np.round(row["knee"],1),np.round(np.asarray(row["travel"][598])[[1,4]],1),
              "rms pitch/wheel",np.round(row["rms"][4:6],1),flush=True)
    r=dict(fit_sha=FIRST["trace_sha"],model_sha=hashlib.sha256(audit.MODEL.read_bytes()).hexdigest(),fit=rows,screen=screens,check=check)
    (OUT/"release_wheel_validation.json").write_text(json.dumps(r,allow_nan=False)+"\n")


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        main()
