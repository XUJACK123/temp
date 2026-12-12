"""Count each readiness blocker at the closest approach to the handoff."""
import argparse
from pathlib import Path

import numpy as np
from ablate_getup_contact import save
from compare_getup_ablation import load

PHYSICS = dict(roll_pitch_rad=np.deg2rad(8), real_height_error_m=.02,
               real_gyro_max_rad_s=.5, observed_speed_m_s=.08, real_posture_error_rad=.15)
BOARD = dict(roll_pitch_rad=np.deg2rad(8), board_height_error_m=.02, board_wheel_spread_m=.03,
             board_gyro_max_rad_s=.5, observed_speed_m_s=.08, board_posture_error_rad=.15)

def assess(path):
    z,alive = load(path)
    loaded = alive & (z["phase"]>0) & (z["support_ticks"]>=5)
    report={}
    for label,criteria in (("physics",PHYSICS),("board",BOARD)):
        names = [*criteria, "observer_confidence"]
        errors = np.stack([z[k]/v for k,v in criteria.items()]+[.5/np.maximum(z["observer_confidence"],1e-6)],axis=-1)
        distances = np.maximum(errors-1,0).sum(-1)
        reached = loaded.any(0)
        best=np.where(loaded,distances,np.inf).argmin(0)
        i=np.where(reached)[0]
        bottlenecks=errors[best[i],i]
        cumulative_bad={k:int((bottlenecks[:,j]>1).sum()) for j,k in enumerate(names)}
        med={k:round(float(np.median(bottlenecks[:,j])),3) for j,k in enumerate(names)} if len(i) else {}
        report[label]={"loaded_cases":len(i),"ever_all_ready":int(((distances<=1.e-6)&loaded).any(0).sum()),
                       "closest_state_failures":cumulative_bad,"median_closest_to_limit_ratio":med,
                       "max_ready_ms":int(np.where(alive,z["ready_ticks" if label=="physics" else "board_ready_ticks"],0).max()*10)}
    report["ever_parked_cases"]=int(((z["parked"]>0)&alive).any(0).sum())
    report["ever_standing_actor_cases"]=int(((z["board_latched"]>0)&alive).any(0).sum())
    entered = ((z["phase"]>=2)&alive).any(0)
    if "pre_reanchor_travel_m" in z:
        first=((z["phase"]>=2)&alive).argmax(0)
        cases=np.flatnonzero(entered)
        distances=z["pre_reanchor_travel_m"][first[cases],cases]
        report["entry_travel"]={"entered_in_trace":len(cases),
            "would_hit_old_30cm_limit":int(((distances>.30)&(distances<=.60)).sum()),
            "median_m":round(float(np.median(distances)),4) if len(cases) else None,
            "range_m":[round(float(distances.min()),4),round(float(distances.max()),4)] if len(cases) else []}

    failed = (z["done"]>0)&(z["phase"]>=2)&alive
    if failed.any():
        t,i=np.where(failed)
        failure_bits={k:int((z[k][t,i]>v).sum()) for k,v in PHYSICS.items()}
        failure_bits.update(
            wheel_contact=int((np.minimum(z["right_N"][t,i],z["left_N"][t,i])<4.3).sum()),
            belly_contact=int((z["belly_N"][t,i]>2).sum()),
            spring_limited=int(z["spring_limited"][t,i].sum()),
            forbidden_contact=int(z["forbidden_contact"][t,i].sum()),
            invalid_estimator=int((z["observer_valid"][t,i]==0).sum()),
            before_board_latched=int((z["board_latched"][t,i]==0).sum()),
        )
        entry=((z["phase"]>=2)&alive).argmax(0)
        report["handoff_failures"]={"seen_entering":int(entered.sum()),"ended_in_trace":len(i),
            "median_time_after_entry_ms":int(10*np.median(t-entry[i])), "failure_bits":failure_bits}

    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("paths",nargs="+",type=Path)
    for f in p.parse_args().paths:
        result=assess(f)
        save(f.with_suffix(".gates.json"),result)
        print(f.stem,result,flush=True)

if __name__=="__main__":
    main()
