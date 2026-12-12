"""Offline sensitivity test for rolling belly contact; hold joint torque limits fixed."""
from bounded_drive_field import *
def make(par):
    mu,crown,drag,knee,cdx,cz=par
    v=deepcopy(spec)
    v['knee_breakaway_nm']=drag
    v['floor_friction']=min(mu,.75)
    b=v['bodies'][0]
    b['com'][0]+=cdx;b['com'][2]+=cz
    for rail in b['geoms']:rail['friction'][0]=mu
    if crown:
        rails=list(b['geoms'])
        for r in rails:
            length=r['size'][0]
            r['size'][0]-=.060
            radius=.010
            edge=r['size'][0]
            for sign in [-1,1]:
                for idx in (1,2,3,4):
                    t=idx/4
                    pos=r['pos'].copy()
                    pos[0]+=sign*(edge+(length-radius-edge)*t)
                    pos[2]+=radius-r['size'][2]+crown*t*t
                    b['geoms'].append(dict(name=r['name']+f'_{sign}_{idx}',kind='sphere',pos=pos,quat=[1,0,0,0],size=[radius],friction=r['friction']))
    return v
def run(par):
    v=make(par);a=simulate(v,bundle,second,(1,par[3]));ev=a['events'];s=a['samples']
    delta=abs(np.array(s[6]['wheel'][0])-s[6]['wheel'][1])
    loss=(np.mean(a['early']['joint_rmse'])*.35+.55*a['pitch_rmse']+.48*np.mean(a['wheel_rmse'])+.12*delta.mean()
       +np.mean(abs(np.array(a['high']['knee_span'])-a['high']['field_span']))+.36*abs(s[6]['pitch'][0]-s[6]['pitch'][1])
       +.014*abs(ev['sim_max_pitch_ms']-ev['field_max_pitch_ms'])
       +.12*np.mean([abs(i['gyro'][0]-i['gyro'][1]) for i in s if i['ms']>=614]))
    return dict(par=list(par),fit=a,score=float(loss))
if __name__=='__main__':
    pars=list(itertools.product((.08,.32,.75),(0,.012,.026),(4.,7.),(.82,.9,1.),(-.025,.0),(0,.035)))
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool: rows=list(pool.map(run,pars,chunksize=4))
    rows.sort(key=lambda r:r['score'])
    for row in rows[:4]:
        par=row['par'];v=make(par)
        for name,ds,kind,rest in [('check',first,'feedback',0),('cmd',second,'command',0),('settle',second,'feedback',1020)]:
            row[name]=simulate(v,bundle,ds,(1,par[3]),kind=kind,rest_ms=rest)
        a=row['fit'];print('BELLY',par,round(row['score'],2),round(a['pitch_rmse'],2),a['events'],a['samples'][6],flush=True)
    (out/'belly_contact_search.json').write_text(json.dumps(rows,allow_nan=False))
