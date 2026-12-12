from validate_settled_field import *
from math import degrees,asin
rec=FIELD/"history_getup_supported_20261122_152653"
ep=read(rec/"episode.json")["samples"]
start,rows=dataset(FIT); joined=rows.copy()
for item in ep:
    if item["tick_ms"]<=rows[-1]["tick"]:continue
    if item["tick_ms"]!=joined[-1]["tick"]+2:break
    w,x,y,z=item["quaternion_wxyz"]
    joined.append(dict(tick=item["tick_ms"],q=item["q_rad"],qd=item["qd_rad_s"],omega=item["omega_rad_s"],feedback=item["feedback_drive_a"],torque=item["limited_motor_nm"],gravity=[2*(w*y-x*z),0,0]))
assert len(joined)>len(rows)+50
best=read(out/"settled_contact_search.json")[0]['par']
metrics=simulate(trial(best),bundle,(start,joined),(1,best[-1]),rest_ms=1020,series=True)
post=slice(len(rows),None);full=np.array(metrics['pitch_deg'])
def bounds(arr):return [float(np.min(arr)),float(np.max(arr))]
record=dict(stop_ms=618,last_ms=metrics['time_ms'][-1],max_abs_submitted_nm_after_stop=max(abs(x) for s in joined[post] for x in s['torque']),
    real_pitch_deg=bounds([degrees(asin(s['gravity'][0])) for s in joined[post]]),sim_pitch_deg=bounds(full[post]),
    real_gyro_rad_s=bounds([s['omega'][1] for s in joined[post]]),sim_gyro_rad_s=bounds(metrics['pitch_rate_rad_s'][post]))
(out/'post_stop.json').write_text(json.dumps(record,indent=2));print(record)
