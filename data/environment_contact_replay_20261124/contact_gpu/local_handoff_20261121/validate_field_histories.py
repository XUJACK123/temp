from identify_seated_contact import *
from copy import deepcopy
def november19(name):
    d=FIELD/("supported_getup_field_20261119_"+name)
    ep=read(d/"episode.json")["samples"]
    by_tick={i["tick"]:i for i in read(d/"coherent_trace/result.json")["samples"]}
    if ep[0]["tick_ms"] in by_tick:
        rows=[]
        for tick in range(ep[0]["tick_ms"],ep[-1]["tick_ms"]+1,2):
            if tick not in by_tick:break
            row=by_tick[tick]
            if rows and row["mode"]!=3:break
            rows.append(row)
        if len(rows)>20:return ep[0],rows,"coherent"
    rows=[]
    for v in ep:
        if rows and (v["tick_ms"]-rows[-1]['tick']!=2 or v['mode']!=3):break
        w,x,y,z=v['quaternion_wxyz']
        q=np.array(v["q_rad"])
        vel=(q-np.array(rows[-1]['q']))/.002 if rows else np.zeros(6)
        rows.append(dict(tick=v["tick_ms"],q=list(q),qd=vel.tolist(),feedback=v["feedback_drive_a"],torque=v["limited_motor_nm"],gravity=[2*(w*y-x*z),0,0],omega=v.get("omega_rad_s",[0,0,0])))
    return ep[0],rows,"episode; differentiated encoder velocities; no gyro if unavailable"
result={}
for tail in ('195423','200319'):
    ep,rows,source=november19(tail)
    result[tail]={'count':len(rows),'source':source}
    for name,case in [('base',original),('cal',model([.160578057,0,0,0,.75,6]))]:
        met=simulate(case,bundle,(ep,rows))
        if 'omega_rad_s' not in ep and source.startswith('episode'):
            met['field_peak_gyro']=None
            met['gyro_rmse']=None
            for k in list(met['events']):
                if k.startswith('field_positive_peak'): met['events'][k]=None
            for comparison in met['samples']:comparison['gyro'][1]=None
        result[tail][name]=met
        print('NOV19',tail,source,len(rows),name,np.round(met['early']['joint_rmse'],2),round(met['pitch_rmse'],2),np.round(met['initial_gaps'],2),flush=True)
for indices in [[],[0,3],[1,4],[0,1,3,4]]:
    v=model([.160578057,0,0,0,.75,6]);v['diagnostic_tracked_joints']=indices
    a=simulate(v,bundle,second);result[str(indices)]=a
    print('CONDITIONAL',indices,np.round(a['early']['joint_rmse'],2),round(a['pitch_rmse'],2),np.round(a['wheel_rmse'],2),'600ms',a['samples'][6],round(a['peak_gyro'],2),flush=True)
(out/'extra_validation.json').write_text(json.dumps(result,allow_nan=False,indent=2))
