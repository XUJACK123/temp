"""Measure end-specific contact force and pitch-rate reversal in the seated field replay."""
from validate_seat_attitude import fit_plane
from calibrate_rest_attitude import BUNDLE, OUT, FIELD, PLAIN, LOADED, read, sha, build_model, seated, gaps, angles, Plant
from calibrate_seated_field import dataset, MotorResponse
import argparse,csv,json
from copy import deepcopy
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import numpy as np
import mujoco,torch
ROOT=OUT/'rear_recontact'
ROOT.mkdir(exist_ok=True)
def history():
    start,rows=dataset('152653')
    for r in read(FIELD/'history_getup_supported_20261122_152653/episode.json')['samples']:
        if r['tick_ms']<=rows[-1]['tick']:continue
        assert r['tick_ms']==rows[-1]['tick']+2
        w,x,y,z=r['quaternion_wxyz']
        rows.append(dict(tick=r['tick_ms'],q=r['q_rad'],qd=r['qd_rad_s'],omega=r['omega_rad_s'],feedback=r['feedback_drive_a'],torque=r['limited_motor_nm'],gravity=[2*(w*y-x*z),0,0]))
    return start,rows
def configuration(style,change_mm=0,tc=.008,zeta=1,front_lift=0):
    v=fit_plane(PLAIN if style=='flat' else LOADED)[0]
    geoms=v['bodies'][0]['geoms']
    for g in geoms:
        if g['pos'][0]<-.102 and g['kind']=='sphere':
            g['pos'][2]-=change_mm*.001
    if style=='split':
        # Divide only the two support strips; keep both original outer edges at zero lift.
        # Tilt the forward half up from the centre; preserve the common lower seam.
        original_count=len(geoms)
        for g in geoms[:original_count]:
            if g['kind']=='sphere' and g['pos'][0]>0:
                g['pos'][2]+=front_lift*.001
            if g['kind']!='box':continue
            l,_,z=g['size']; pos=np.array(g['pos']);quat=np.array(g['quat'])
            mat=np.zeros(9);mujoco.mju_quat2Mat(mat,quat);mat=mat.reshape(3,3)
            front=deepcopy(g);front['name']+='_front'
            g['name']+='_rear';g['size'][0]=l/2;g['pos']=(pos-mat[:,0]*l/2).tolist()
            alpha=np.arctan2(front_lift*.001,l)
            rot=np.array([np.cos(alpha/2),0.,-np.sin(alpha/2),0.])
            q=np.zeros(4);mujoco.mju_mulQuat(q,quat,rot)
            newmat=np.zeros(9);mujoco.mju_quat2Mat(newmat,q);newmat=newmat.reshape(3,3)
            front['size'][0]=l/(2*np.cos(alpha))
            front['pos']=(pos-mat[:,2]*z+newmat[:,0]*front['size'][0]+newmat[:,2]*z).tolist()
            front['quat']=q.tolist();geoms.append(front)
    m=build_model(v);rear=[]
    for i,g in enumerate(geoms):
        if (g['kind']=='sphere' and g['pos'][0]<-.102) or g['name'].endswith('_rear'):
            idx=m.geom('base_link_'+str(i)).id
            m.geom_solref[idx]=[tc,zeta]
            # Give the rear material its specified response rather than averaging with floor.
            if (tc,zeta)!=(.008,1):m.geom_priority[idx]=1
            rear.append(idx)
    for j in (0,3):m.dof_frictionloss[6+j]=v.get('hip_breakaway_nm',0)
    for j in (1,4):m.dof_frictionloss[6+j]=v.get('knee_breakaway_nm',0)
    return v,m
COL=['ms','pitch','wy_before','wy_after','rear_n','front_n','middle_n','wheel_r_n','wheel_l_n','min_loaded_x','max_loaded_x','whole_body_delta_wy']
def replay(cfg,kind='feedback',save=None,physics_substeps=4,*,bundle=None):
    if physics_substeps not in (4,8,16):raise ValueError('Expected 4, 8 or 16 physics steps per 2 ms motor sample')
    if bundle is None:
        v,m=configuration(*cfg)
        bundle=BUNDLE
    else:
        v=bundle['models']['nominal']
        m=build_model(v)
    m.opt.timestep=.002/physics_substeps
    start,rows=history();d=seated(m,start)
    plant=Plant(v,bundle['calibration'],'cpu'); response=MotorResponse(bundle['motor_response'],1,.002,'cpu')
    def tensor(a):return torch.as_tensor(a,dtype=torch.float32)[None,:]
    zero=tensor([0.]*6)
    def apply(motor):
        f,invalid=plant.effort(tensor(d.qpos[7:]),tensor(d.qvel[6:]),motor);d.qfrc_applied[6:]=f[0].numpy()
        return invalid.item()
    for i in range(510):
        apply(zero);mujoco.mj_step(m,d,nstep=physics_substeps)
    restgap=gaps(m,d)*1000
    base=m.body('base_link').id; rw=m.body('right_wheel').id;lw=m.body('left_wheel').id;floor=m.geom('floor').id
    wheel_x=[float(((d.xpos[bid]-d.xpos[base])@d.xmat[base].reshape(3,3))[0]) for bid in [rw,lw]]
    assert max(wheel_x)<-.15
    trace=[];points=[];bad=0; wheels600=[]
    for i,row in enumerate(rows[:-1]):
        motor=(response.update(tensor(row['torque'])) if kind=='command' else tensor(np.array(row['feedback'])*bundle['nominal_nm_per_feedback_amp']))
        bad+=apply(motor)
        if i==300:wheels600=d.qvel[[8,11]].tolist()
        for sub in range(physics_substeps):
            t=i*2+2*sub/physics_substeps;wy=d.qvel[4];p=angles(d.qpos[3:7])[1]
            mujoco.mj_step(m,d)
            # Contact geometry and solver force correspond to the pre-integration state of this substep.
            buckets=np.zeros(5);lo=1.;hi=-1.;wrench=np.zeros(6)
            for k in range(d.ncon):
                c=d.contact[k];g1,g2=c.geom1,c.geom2
                if c.efc_address<0 or floor not in (g1,g2):continue
                other=g2 if g1==floor else g1;bid=m.geom_bodyid[other]
                mujoco.mj_contactForce(m,d,k,wrench)
                world=c.frame.reshape(3,3).T@wrench[:3]
                force=float(world[2]*(1 if g1==floor else -1))
                if bid==base:
                    x=float(((c.pos-d.xpos[base])@d.xmat[base].reshape(3,3))[0])
                    buckets[0 if x<=-.060 else 1 if x>=.060 else 2]+=force
                    if force>1:lo=min(x,lo);hi=max(x,hi)
                    if save and force>.03:points.append([t,x,force,int(other)])
                elif bid==rw:buckets[3]+=force
                elif bid==lw:buckets[4]+=force
            trace.append([t,p,wy,d.qvel[4],*buckets,lo,hi,d.qvel[4]-wy])
    full=np.array(trace)
    if save and physics_substeps!=4:
        np.savez_compressed(ROOT/(save+'_native.npz'),trace=full,columns=COL)
    # Compare every variant on the same 0.5 ms observation grid.
    a=full[::physics_substeps//4];t=a[:,0]
    if save:
        np.savez_compressed(ROOT/(save+'.npz'),trace=a,columns=COL,points=np.asarray(points),point_columns=['ms','local_x_m','vertical_force_n','geom_id'])
    r=summarize(a)
    # Search the first rear landing after all belly regions simultaneously unloaded.
    peak_ms=r['peak_ms']; start=np.searchsorted(t,peak_ms)
    for threshold in (1,5,10):
        f=a[:,4:7]
        off=(f.sum(axis=1)<=threshold)
        ids=np.flatnonzero(np.diff(np.r_[False,off,False].astype(int)))
        intervals=[]
        for left,right in ids.reshape(-1,2):
            if left<start or right>=len(a):continue
            region='+'.join(key for key,value in zip(('rear','front','middle'),f[right]) if value>threshold) or 'distributed'
            intervals.append((float(t[right]-t[left]),float(t[right]),region,float(f[right,0]),float(f[right,1])))
        r.setdefault('belly_airborne',{})[str(threshold)]={'longest':max(intervals,default=None),'after_5ms':[e for e in intervals if e[0]>=5]}
    rr=r.get('return',{}).get('ms')
    if rr:
        marker=int(2*rr); end=min(marker+101,len(a))
        low=marker+int(np.argmin(a[marker:end,1])); after=a[low:end,1]
        r['return'].update(front_at_n=float(a[marker,5]),front_pre20ms_mean_n=float(np.mean(a[max(0,marker-40):marker,5])),rise50_deg=float(after.max()-after[0]),falling_min_deg=float(a[low,1]),gyro_out50=float(a[marker:end,2].max()))
    times=np.arange(0, len(rows)*2,2);fieldw=np.array([row['omega'][1] for row in rows])
    for lo,hi in [(0,400),(590,650),(620,818)]:
        take=(times>=lo)&(times<=hi)&(times<=t[-1])
        r['gyro_rmse_%d_%d'%(lo,hi)]=float(np.sqrt(np.mean((np.interp(times[take],t,a[:,2])-fieldw[take])**2)))
    r['pitch600_rel']=float(a[int(600*2),1]-a[0,1])
    r.update(cfg=list(cfg),physics_step_ms=2/physics_substeps,input=kind,restgaps_mm=restgap.tolist(),wheel_x_m=wheel_x,invalid=int(bad),wheel600=wheels600)
    return r
def summarize(a):
    t,p,w=a[:,:3].T
    peak=np.argmax(p[t<=600]);before=t[peak]
    result={'rest_pitch':p[0],'peak_ms':before,'swing':float(p[peak]-p[0]),'events':{}}
    for thr in (1.,5.,10.):
        groups={}
        for label,col in [('rear',4),('front',5),('middle',6),('all',None)]:
            f=a[:,4:7].sum(axis=1) if col is None else a[:,col]
            on=f>thr; events=[]
            i=0;last=0
            while i<len(t):
                if not on[i]:
                    i+=1;continue
                j=i
                while j<len(t) and on[j]:j+=1
                if t[i]>=before and i-last>=20 and j-i>=2:events.append(float(t[i]))
                last=j;i=j
            groups[label]=events
        result['events'][str(thr)]=groups
    ret=result['events']['5.0']['rear']
    if ret:
        i=int(ret[0]*2);l=max(i-20,0);j=min(i+41,len(t))
        result['return']={'ms':t[i],'x_extrema':[float(x) for x in (a[i,9],a[i,10])],'rear_force_max20ms':a[i:j,4].max(),'wy_in_min10ms':w[l:i].min(),'wy_out_max20ms':w[i:j].max(),'pitch_subsequent_rise20ms':max(p[k]-min(p[i:k+1]) for k in range(i,j))}
    result['gyro616']=w[t==616][0];result['postgyro']=[w[t>618].min(),w[t>618].max()]
    result['rest_region_forces_n']=a[0,4:7].tolist();result['p600']=p[t==600][0]
    return result
if __name__=='__main__':
    runs={}
    for style in ('flat','curved'):
        for kind in ('feedback','command'):
            label=style+'_'+kind
            runs[label]=replay((style,0,.008,1.),kind,label)
            print(label,json.dumps(runs[label]),flush=True)
    (ROOT/'baseline.json').write_text(json.dumps(runs,indent=2,allow_nan=False))
