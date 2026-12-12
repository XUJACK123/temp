from verify_rear_recontact import *
def check(case):
    label,kind,n=case
    cfg=read(ROOT/((CAND if label=='candidate' else 'curved')+'_'+kind+'.json'))['cfg']
    name='convergence_'+label+'_'+kind+'_'+str(n)
    torch.set_num_threads(1);r=replay(cfg,kind,name,n)
    # Detect sustained re-loading on the native simulator grid as well.
    a=np.load(ROOT/(name+'_native.npz'))['trace'];dt=2/n;t=a[:,0]
    mask=a[:,4:7].sum(axis=1)<=5;ids=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int)))
    air=[]
    for i,j in ids.reshape(-1,2):
        if t[i]<r['peak_ms'] or j==len(t) or (j-i)*dt<5:continue
        regions=[key for key,x in zip(('rear','front','middle'),a[j,4:7]) if x>5]
        air.append([t[j],(j-i)*dt,regions])
    r['air_then_contact_native']=air
    print(name, np.round([r['rest_pitch'],r['swing'],r['peak_ms'],r['return']['ms'],r['return']['rise50_deg'],r['gyro616']],2),air[:1],flush=True)
    return name,r
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex:
        out=dict(ex.map(check,product(['candidate','original'],['feedback','command'],[8,16])))
    (ROOT/'physics_step_check.json').write_text(json.dumps(out,allow_nan=False,indent=2))
