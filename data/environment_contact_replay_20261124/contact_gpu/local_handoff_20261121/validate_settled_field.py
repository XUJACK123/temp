"""Validate sustained sitting and loaded dynamics in the order used by rollout."""
from identify_belly_contact import *
def trial(par):
    mu,crown,comz,hipdrag,knee=par
    v=make((mu,crown,4.,knee,-.025,comz))
    v["hip_breakaway_nm"]=hipdrag
    return v
def analyze(par):
    v=trial(par)
    a=simulate(v,bundle,second,(1.,par[-1]),rest_ms=1020)
    b=a['samples'][6];ev=a['events']
    g=a['initial_gaps']; drift=np.max(abs(np.array(a['initial_pose_drift_deg'])[[0,1,3,4]]))
    score=(.8*a['pitch_rmse']+.5*np.mean(a['wheel_rmse'])+np.mean(abs(np.array(a['high']['knee_span'])-a['high']['field_span']))
        +.4*abs(b['pitch'][0]-b['pitch'][1])+.12*np.mean(abs(np.array(b['wheel'][0])-b['wheel'][1]))
        +.35*np.mean(a['early']['joint_rmse'])+.02*abs(ev['sim_max_pitch_ms']-ev['field_max_pitch_ms'])
        +.14*np.mean([abs(i['gyro'][0]-i['gyro'][1]) for i in a['samples'] if i['ms']>=614])
        +max(0,np.max(g)-3)+max(0,drift-3)+a['invalid'])
    return {'par':list(par),'fit':a,'score':float(score)}
if __name__=='__main__':
    pars=list(itertools.product((.08,.32,.75),(0,.012,.026),(0.,.035),(0.,2.,5.),(.8,.9,1.)))
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex: rows=list(ex.map(analyze,pars,chunksize=3))
    rows.sort(key=lambda r:r['score'])
    for row in rows[:5]:
        par=row['par'];v=trial(par)
        for name,ds,kind in [('check',first,'feedback'),('command',second,'command')]:
            row[name]=simulate(v,bundle,ds,(1,par[-1]),kind=kind,rest_ms=1020)
        a=row['fit'];print('SETTLED',par,round(row['score'],2),round(a['pitch_rmse'],2),np.round(a['high']['knee_span'],2),np.round(a['initial_gaps'],2),a['samples'][6],a['events'],flush=True)
    (out/'settled_contact_search.json').write_text(json.dumps(rows,allow_nan=False))
