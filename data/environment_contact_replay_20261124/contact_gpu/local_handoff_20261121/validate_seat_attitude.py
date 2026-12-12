from calibrate_rest_attitude import *
def fit_plane(spec):
    pose=POSE["152653"]
    rr,pp=-angles(pose['quaternion_wxyz'])
    # Preserve the previous survey's belly-to-wheel height at the reference orientation.
    ref=build_model(PLAIN)
    old=gaps(ref,seated(ref,pose))
    def err(depth):
        m=build_model(surface(spec,rr,pp,depth))
        g=gaps(m,seated(m,pose))
        return (g[0]-min(g[1:]))-(old[0]-min(old[1:]))
    dz=-err(0.)/(err(.001)-err(0.))*.001
    return surface(spec,rr,pp,dz),[rr,pp,dz]
def validate(cfg):
    name,key,sec=cfg; parent=(PLAIN if name=='plain' else LOADED);v,par=fit_plane(parent)
    return name,key,sec,rest(v,POSE[key],sec)
if __name__=='__main__':
    results={'parameters':{},'rest':{},'replay':{}}
    with ProcessPoolExecutor(4) as ex:
        for n,k,t,a in ex.map(validate,product(('plain','loaded'),POSE,(1.02,3.))):
            results['rest'][f'{n}/{k}/{t}']=a
            print(n,k,t,np.round(a['angles'],2),np.round(a['target'],2),np.round(a['gaps_mm'],1),np.round(a['start_gaps_mm'],2),np.round(list(a['loads_n'].values()),1),flush=True)
    for name,spec in [('plain',PLAIN),('loaded',LOADED)]:
        v,par=fit_plane(spec)
        results['parameters'][name]=par
        for key in ('152653','152130'):
            for kind in ('feedback','command'):
                a=simulate(v,BUNDLE,dataset(key),kind=kind,rest_ms=1020,series=True)
                results['replay'][f'{name}/{key}/{kind}']=a
                print(name,key,kind,'initial',np.round(a['samples'][0]['pitch'],2),'peak',a['events'],'gyro-end',np.round(a['pitch_rate_rad_s'][-4:],2),flush=True)
    (OUT/'settled_attitude_validation.json').write_text(json.dumps(results,allow_nan=False))
