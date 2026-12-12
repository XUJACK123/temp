"""Offline audit of two 6-run Hero collections plus one independent 2 ms record."""
import csv
import json
from math import isfinite, degrees
from pathlib import Path
from statistics import median, quantiles
import sys

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("D:/robomaster_material/electric_contol/zhongzhuang/experiment_video/7-12-2026")
MOTORS = ("LF","LB","RF","RB","LW","RW")
UNITS = (1.261575 * 41.0447612 / 16384,)*4 + (0.3 / (3591.0 / 187) * (46 * 77) / (14 * 17) * 20 / 16384,)*2
SIGNS = (1,1,-1,-1,-1,1)

def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def diff(x):
    return [b-a for a,b in zip(x,x[1:])]

def describe(x):
    return dict(min=min(x),median=median(x),max=max(x))

def audit(folder):
    control = read(folder/"control_imu_legs.csv")
    motors = read(folder/"six_motor_can.csv")
    start = next(i for i,r in enumerate(control) if r["startup_stage"]=="balance")
    end = next(i for i in range(start,len(control)) if control[i]["startup_stage"]!="balance")
    batch = control[start:end]
    t = [(float(r["control_us"])-float(batch[0]["control_us"]))/1000 for r in batch]
    nominal = [float(r["t_ms"])-float(batch[0]["t_ms"]) for r in batch]
    # Include samples at or before 200 ms on the corrected CPU clock, within 0.01 ms of boundary.
    n = sum(x<=200.010 for x in t)
    assert n>=2 and t[-1]>=200 and all(x>0 for x in diff(t))
    rows=batch[:n]
    packed=motors[6*start:6*(start+n)]
    assert len(motors)==6*len(control) and len(packed)==n*6
    assert all(b==1 for b in diff([int(r["sequence"]) for r in rows]))
    assert all(r["motor"]==MOTORS[i%6] and r["sequence"]==rows[i//6]["sequence"] and r["t_ms"]==rows[i//6]["t_ms"] for i,r in enumerate(packed))
    assert all(isfinite(float(r[k])) for k in ("tx_can_value","tx_sof_aligned_us","rx_sof_aligned_us","axis_rate_rad_s","axis_angle_rad","request_to_motor_Nm") for r in packed)
    assert all(isfinite(float(r[k])) for k in ("imu_drdy_us","pitch_rad","pitch_rate_rad_s","left_leg_length","right_leg_length") for r in rows)
    channel={}
    for i,name in enumerate(MOTORS):
        samples=packed[i::6]
        tx=[float(r["tx_sof_aligned_us"]) for r in samples]
        rx=[float(r["rx_sof_aligned_us"]) for r in samples]
        delta=[abs(float(r["tx_can_value"])*SIGNS[i]*UNITS[i]-float(r["request_to_motor_Nm"])) for r in samples]
        channel[name]=dict(tx_nonincreasing=sum(v<=0 for v in diff(tx)),rx_repeat=sum(v==0 for v in diff(rx)),
            rx_backward=sum(v<0 for v in diff(rx)),max_tx_gap_us=max(diff(tx)),max_rx_gap_us=max(diff(rx)),
            max_cmd_vs_request_Nm=max(delta),saturated=sum(int(r["torque_saturated"]) for r in samples))
    pitch=[degrees(float(r["pitch_rad"])) for r in rows]
    rate=[float(r["pitch_rate_rad_s"]) for r in rows]
    t0=float(rows[0]["control_us"])
    control_us=[float(r["control_us"]) for r in rows]
    events=[r for i,r in enumerate(packed) if i%6 in (0,4)]
    skew_us=[float(r["tx_sof_aligned_us"])-float(r["tx_submit_us"]) for r in events]
    return dict(run=str(folder.relative_to(ROOT)),balance_start_nominal_ms=int(batch[0]["t_ms"]),
        tx_events=len(events),events_before_submit=sum(v<0 for v in skew_us),tx_sof_minus_submit_us=describe(skew_us),
        stop_nominal_ms=int(control[end]["t_ms"]),balance_total_cycles=len(batch),last_balance_sample_cpu_ms=t[-1],
        first_100_intervals_cpu_ms=t[100],control_period_us=describe(diff(control_us)),
        nominal_samples_through_200ms=sum(x<=200 for x in nominal),window_samples=n,window_last_cpu_ms=t[n-1],
        first_after_window_cpu_ms=t[n],wheel_and_joint_tx_start_gap_us=describe([float(packed[i+4]["tx_sof_aligned_us"])-float(packed[i]["tx_sof_aligned_us"]) for i in range(0,len(packed),6)]),
        imu_not_ready=sum(int(r["imu_ready"])!=1 for r in rows),imu_clock_nonincreasing=sum(v<=0 for v in diff([float(r["imu_drdy_us"]) for r in rows])),
        imu_age_us=describe([float(r["control_us"])-float(r["imu_drdy_us"]) for r in rows]),
        rc_fault=sum(int(r["rc_fault"]) for r in rows),unconfirmed_tx_rows=sum(r["tx_status"]!="sent_sof" for r in packed),
        support_flag=sum(int(r["software_both_supported"]) for r in rows),pitch_deg=describe(pitch),pitch_entry_deg=pitch[0],pitch_last_deg=pitch[-1],
        pitch_rate_rad_s=describe(rate),peak_abs_pitch_rate=max(map(abs,rate)),
        leg_mm={name:describe([1000*float(r[name+"_leg_length"]) for r in rows]) for name in ["left","right"]},
        channel=channel,tx_sof_before_submit=sum(float(r["tx_sof_aligned_us"])<float(r["tx_submit_us"]) for r in packed),
        first_joint_tx_vs_cpu_us=float(packed[0]["tx_sof_aligned_us"])-t0)

def main():
    paths=[p for batch in ("225156","225902") for p in sorted(next(ROOT.glob("*"+batch)).glob("run_*"))]+[next(ROOT.glob("*224530"))]
    assert len(paths)==13
    data=[audit(p) for p in paths]
    fields=("window_samples","window_last_cpu_ms","first_100_intervals_cpu_ms","last_balance_sample_cpu_ms","pitch_entry_deg","pitch_last_deg","peak_abs_pitch_rate","support_flag")
    summary={k:describe([r[k] for r in data]) for k in fields}
    for k in ("pitch_deg","pitch_rate_rad_s","control_period_us","imu_age_us","wheel_and_joint_tx_start_gap_us","tx_sof_minus_submit_us"):
        summary[k]=dict(min=min(r[k]["min"] for r in data),median_of_run_medians=median(r[k]["median"] for r in data),max=max(r[k]["max"] for r in data))
    for k in ("imu_not_ready","imu_clock_nonincreasing","rc_fault","unconfirmed_tx_rows","tx_sof_before_submit","support_flag","window_samples","tx_events","events_before_submit"):
        summary["total_"+k]=sum(r[k] for r in data)
    channels=[ch for r in data for ch in r["channel"].values()]
    for k in ("tx_nonincreasing","rx_repeat","rx_backward","saturated"):
        summary["total_"+k]=sum(ch[k] for ch in channels)
    for k in ("max_tx_gap_us","max_rx_gap_us","max_cmd_vs_request_Nm"):
        summary[k]=max(ch[k] for ch in channels)
    summary["motor_rows"]=6*summary["total_window_samples"]
    outliers={}
    for key in ("pitch_entry_deg","pitch_last_deg","peak_abs_pitch_rate"):
        q1,_,q3=quantiles([r[key] for r in data],method="inclusive")
        bound=1.5*(q3-q1)
        outliers[key]=[r["run"] for r in data if r[key]<q1-bound or r[key]>q3+bound]
    output=dict(source=str(ROOT),window="control_us relative to first balance row, [0,200ms] with 10us boundary tolerance, no interpolation",scope="Physical recordings only. Support is a firmware flag, not a force measurement. Use tx_can_value with its frame SOF and check CAN/CPU timing bias.",summary=summary,descriptive_tukey_flags=outliers,runs=data)
    Path(__file__).with_name("result.json").write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))
    print(json.dumps(outliers))

if __name__=="__main__":
    main()
