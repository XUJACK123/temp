"""Fit the Hero output response without treating wrap-like telemetry as torque."""

import argparse
import json
from pathlib import Path

import numpy as np

from prepare_hero_fold_1207 import MOTORS, capture


def runs(source):
    first = next(source.glob("*225156"))
    second = next(source.glob("*225902"))
    video = next(source.glob("*224530"))
    groups = [
        [capture(path) for path in sorted(first.glob("run_*"))],
        [capture(path) for path in sorted(second.glob("run_*"))],
        [capture(video)],
    ]
    return [*groups[0], *groups[1], *groups[2]]


def observations(run, channel):
    rx=run["rx_us"][:,channel]
    tx=run["tx_us"][:,channel]
    measured=run["wire_torque"][:,channel]
    command=run["cmd"][:,channel]
    tagged=np.searchsorted(tx,rx,side="right").clip(1)-1
    command_at_feedback=command[tagged]
    use=np.r_[True,np.diff(rx)>0.] & (rx>=0.) & (rx<=run["balance_ms"]*1000.)
    # A discontinuity near the 16-bit signed current boundary, under an
    # unchanged high command polarity, is not calibrated force evidence.
    wrap_like=np.zeros_like(use)
    if channel < 4:
        opposite=(abs(measured)>29.) & (abs(command_at_feedback)>29.) & (measured*command_at_feedback<0.)
        near=np.flatnonzero(use & opposite)
        for i in near:
            close=(abs(rx-rx[i])<=12000.) & (abs(measured)>26.) & (measured*command_at_feedback[i]>0.)
            same_command=command_at_feedback*command_at_feedback[i]>0.
            wrap_like[i]=bool(np.count_nonzero(close & same_command & use)>=2)
    time=np.arange(-20000., (run["balance_ms"]+4.)*1000.,2000.)
    tx_index=np.maximum(0,np.searchsorted(tx,time,side="right")-1)
    rx_index=np.maximum(0,np.searchsorted(rx,time,side="right")-1)
    feedback_index=np.maximum(0,np.searchsorted(time,rx,side="right")-1)
    speed=run["axis_rate"][rx_index,channel]
    return dict(time=time,rx=rx,cmd=command[tx_index],speed=speed,observed=measured,include=use,
                wrap_like=wrap_like,idx=feedback_index,contract_ms=run["contract_ms"])


def predict(case, choice):
    u=case["cmd"]
    speed=case["speed"]
    shaft=u
    if choice["speed_slope"]:
        cap=(44.-choice["speed_slope"]*np.maximum(abs(speed)-choice["speed_onset"],0.)).clip(12.,44.)
        shaft=np.where(u*speed>0.,np.clip(u,-cap,cap),u)
    shaft=shaft[np.maximum(0,np.arange(len(u))-choice["delay_steps"])]
    tau=choice["tau_ms"]
    decay=np.exp(-2./tau) if tau else 0.
    response=np.empty(len(u))
    y=0.
    for i,sample in enumerate(shaft):
        y=decay*y+(1.-decay)*sample
        response[i]=y
    return response[case["idx"]]*choice["gain"]


def masked(case, phase, exclude):
    chosen=case["include"].copy()
    if exclude:
        chosen &= ~case["wrap_like"]
    if phase!="all":
        early=case["rx"]<case["contract_ms"]*1000.
        chosen &= early if phase=="rotate" else ~early
    return chosen


def score(cases, profile, phase="all", exclude=True):
    rows=[]
    for case in cases:
        chosen=masked(case,phase,exclude)
        rows.append((predict(case,profile)-case["observed"])[chosen])
    errors=np.concatenate(rows)
    return dict(rmse_nm=float(np.sqrt(np.mean(errors**2))),bias_nm=float(errors.mean()),
                n=len(errors),p95_nm=float(np.quantile(abs(errors),.95)))


def fit(cases, velocity):
    wanted=np.concatenate([c["observed"][masked(c,"all",True)] for c in cases])
    selections=[masked(c,"all",True) for c in cases]
    best=None
    envelope=[(0.,0.)]
    if velocity:
        envelope.extend((s,q) for s in (1.,2.,2.5,3.,3.5,4.,4.5) for q in (0.,2.,4.,6.))
    for slope,onset in envelope:
        for tau in (0.,2.,4.,6.,8.,10.,12.,16.,22.,28.):
            for delay in (0,1,2,3):
                parameters=dict(tau_ms=tau,delay_steps=delay,gain=1.,speed_slope=slope,speed_onset=onset)
                estimate=np.concatenate([predict(c, parameters)[take] for c,take in zip(cases,selections)])
                gain=float(np.clip(estimate@wanted/max(1.e-6,estimate@estimate),.70,1.15))
                loss=float(np.mean((gain*estimate-wanted)**2))
                if best is None or loss<best[0]:
                    best=(loss,dict(parameters,gain=gain))
    return best[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("source","frozen","out"):
        parser.add_argument(f"--{name}",required=True,type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    records=runs(args.source)
    source=json.loads((args.frozen/"wheel_plant.json").read_text())["hero_fold_profile"]
    result=dict(training_ids=[0,2,3,4,5],held_ids=list(range(6,12)),video_ids=[1,12],channels={})
    for j,motor in enumerate(MOTORS):
        archive=[observations(c,j) for c in records]
        train=[archive[i] for i in result["training_ids"]]
        held=[archive[i] for i in result["held_ids"]]
        videos=[archive[i] for i in result["video_ids"]]
        original=dict(tau_ms=1000*source["hero_time_constants_s"][j],
                      delay_steps=source["hero_delay_steps"][j],gain=source["hero_driver_gain"][j],
                      speed_slope=0.,speed_onset=0.)
        candidates=dict(frozen=original,linear=fit(train,False) if j<4 else original)
        candidates["speed_envelope"]=fit(train,True) if j<4 else original
        row=dict(flags_train=int(sum(c["wrap_like"].sum() for c in train)),
                 flags_held=int(sum(c["wrap_like"].sum() for c in held)),
                 flags_video=int(sum(c["wrap_like"].sum() for c in videos)),models={})
        for name, coeff in candidates.items():
            row["models"][name]=dict(parameters=coeff,train=score(train,coeff),
                 held_signed=score(held,coeff,exclude=False),
                 held={phase:score(held,coeff,phase) for phase in ("all","rotate","contract")},
                 videos=score(videos,coeff))
        result["channels"][motor]=row
        (args.out/"shaft_response_fit.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
        print(motor,"flagged",row["flags_held"],[(k,round(v["held"]["all"]["rmse_nm"],2),
              v["parameters"]) for k,v in row["models"].items()],flush=True)


if __name__=="__main__":
    main()
