"""Search physically bounded relative motor delivery; validate against separate runs."""
from identify_seated_contact import *
import concurrent.futures
spec=read(BASE.with_name("wheelleg-field-seat-20261122.json"))["models"]["nominal"]
def one(par):
    hip,knee,drag,wheel_j=par
    trial=deepcopy(spec)
    trial["knee_breakaway_nm"]=drag
    for j in (2,5):trial['joints'][j]['armature']*=wheel_j
    a=simulate(trial,bundle,second,(hip,knee))
    sample=a['samples'];ev=a['events']
    pitch600=sample[6]['pitch'];wv=sample[6]['wheel']
    loss=(a['pitch_rmse']*.8+.32*np.mean(a['early']['joint_rmse'])+.42*np.mean(a['wheel_rmse'])
        +np.mean(abs(np.array(a['high']['knee_span'])-a['high']['field_span']))+.3*abs(pitch600[0]-pitch600[1])
        +.15*np.mean(abs(np.array(wv[0])-wv[1]))+.018*abs(ev['sim_max_pitch_ms']-ev['field_max_pitch_ms'])
        +.08*max(0.,ev['field_positive_peak_rad_s']-ev['sim_positive_peak_rad_s']))
    return dict(parameters=list(par),fit=a,score=float(loss))
if __name__=="__main__":
    pars=list(itertools.product((.94,1.),(.66,.72,.78,.84,.90), (1.5,4.,7.), (1.,4.,9.)))
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool: records=list(pool.map(one,pars,chunksize=4))
    records.sort(key=lambda a:a['score'])
    for row in records[:4]:
        hip,knee,drag,wheel_j=row['parameters'];v=deepcopy(spec)
        v['knee_breakaway_nm']=drag
        for j in (2,5):v['joints'][j]['armature']*=wheel_j
        for name,session,kind,rest in [('check',first,'feedback',0),('cmd',second,'command',0),('rest',second,'feedback',1020)]:
            row[name]=simulate(v,bundle,session,(hip,knee),kind=kind,rest_ms=rest)
        a=row['fit'];print('RESULT',row['parameters'],round(row['score'],2),round(a['pitch_rmse'],2),a['samples'][6],a['events'],flush=True)
    (out/'bounded_drive.json').write_text(json.dumps(records,allow_nan=False))
