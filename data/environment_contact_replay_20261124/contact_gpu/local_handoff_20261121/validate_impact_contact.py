from validate_settled_field import *
def compare(cfg):
    par,tc,damping=cfg
    v=trial(par)
    v['diagnostic_contact_solref']=[tc,damping]
    a=simulate(v,bundle,second,(1,par[-1]),rest_ms=1020)
    tail=[z for z in a['samples'] if z['ms'] in (614,616)]
    peak_res=np.mean([abs(z['gyro'][0]-z['gyro'][1]) for z in tail])
    b=a['samples'][6]
    loss=(np.mean(a['early']['joint_rmse'])+.8*a['pitch_rmse']+.6*np.mean(a['wheel_rmse'])
      +np.mean(abs(np.array(a['high']['knee_span'])-a['high']['field_span']))+.65*peak_res
      +.22*np.mean(abs(np.array(b['wheel'][0])-b['wheel'][1]))+.5*abs(b['pitch'][0]-b['pitch'][1])
      +max(0,max(a['initial_gaps'])-3)+a['invalid'])
    return dict(par=par,tc=tc,damping=damping,fit=a,score=float(loss),tail_gyro_error=float(peak_res))
if __name__=='__main__':
    grid=[(row['par'],tc,d) for row in read(out/'settled_contact_search.json')[:6] for tc,d in itertools.product((.0015,.003,.008,.014),(.18,.4,.7,1.))]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex: rows=list(ex.map(compare,grid,chunksize=2))
    rows.sort(key=lambda r:r['score'])
    for row in rows[:3]:
        a=row['fit'];print('IMPACT',row['par'],row['tc'],row['damping'],round(a['pitch_rmse'],2),round(row['tail_gyro_error'],2),[round(z['gyro'][0],2) for z in a['samples'][-3:]],a['events'],flush=True)
    (out/'impact_contact_search.json').write_text(json.dumps(rows,allow_nan=False))
