"""Static and dynamic decision for rear-contact identification, without policy updates."""
from calibrate_rear_recontact import *
from calibrate_rest_attitude import POSE
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
CAND='fine_0.5_0_4_70'
def rest_check(pose):
    v,m=configuration('split',0,.004,.7,.5);d=seated(m,pose)
    plant=Plant(v,BUNDLE['calibration'],'cpu')
    z=torch.zeros(1,6);invalid=0
    for i in range(1500):
        q=torch.Tensor(d.qpos[7:])[None,:];qd=torch.Tensor(d.qvel[6:])[None,:]
        f,bad=plant.effort(q,qd,z);invalid+=int(bad.item());d.qfrc_applied[6:]=f[0].numpy()
        mujoco.mj_step(m,d,nstep=4)
        if i==509:early=angles(d.qpos[3:7]).tolist()
    return dict(target=angles(pose['quaternion_wxyz']).tolist(),rpy_1s=early,rpy_3s=angles(d.qpos[3:7]).tolist(),gaps_3s_mm=(gaps(m,d)*1000).tolist(),invalid=invalid)
def states(trace,when,thr):
    active=trace[int(2*when),4:7]>thr
    return [k for k,b in zip(['rear','front','middle'],active) if b]
def main():
    sel={}
    for base in ['curved',CAND]:
        for kind in ['feedback','command']:
            key=base+'_'+kind; r=read(ROOT/(key+'.json'));trace=np.load(ROOT/(key+'.npz'))['trace']
            first=r['return']['ms'];ts=trace[:,0];t1=int(first*2)
            # First drop in whole-body angle after recontact and the following positive increments.
            angle=trace[:,1];ups=np.diff(angle)>0;firstup=None
            for i in range(t1,min(t1+100,len(ups)-6)):
                if ups[i:i+6].all():firstup=ts[i];break
            touchdown=r['belly_airborne']['5']['after_5ms']
            first_air=next(iter(touchdown),None)
            r['first_angle_rise_sustained3ms']=firstup
            r['regions_at_first_rear']={str(k):states(trace,first,k) for k in [1,5,10]}
            r['regions_at_first_return_after5ms_off']=states(trace,first_air[1],5) if first_air else None
            sel[key]=r
    sw=[read(p) for p in ROOT.glob('split*.json')]+[read(p) for p in ROOT.glob('fine*.json') if p.stem.endswith('feedback')];assert len(sw)==46
    start,rows=history();field_t=np.array([r['tick']-rows[0]['tick'] for r in rows],float)
    assert np.array_equal(field_t,2*np.arange(len(rows)))
    w=np.array([r['omega'][1] for r in rows]);p=np.degrees(np.arcsin([r['gravity'][0] for r in rows]))
    compare_time=(field_t>=590)&(field_t<=650)
    part=(field_t>=600)&(field_t<=626)
    low=np.flatnonzero(part)[np.argmin(p[part])];peak=low+np.argmax(p[low:np.flatnonzero(part)[-1]+1])
    out={'source_window':'Second test hardware timestamps, elapsed since first active sample. Third video has a separate clock.','decision':'retain as offline diagnostic only; first contact after complete unloading depends on replay input; impulsive response underpredicted','nominal':sel,'static':{k:rest_check(v) for k,v in POSE.items()},'comparison':{'configured_variants':len(sw),'fine_command_crosschecks':len(list(ROOT.glob('fine*_command.json'))),'second_board_rate616':w[308],'second_board_excursion_deg':p[peak]-p[low],'excursion_ms':[field_t[low],field_t[peak]],'second_board_pitch_range_early_deg':p[:201].max()-p[0],'rmse590_650_range':[min(r['gyro_rmse_590_650'] for r in sw), max(r['gyro_rmse_590_650'] for r in sw)]}}
    (ROOT/'decision.json').write_text(json.dumps(out,allow_nan=False,indent=2))
    fig,ax=plt.subplots(3,1,figsize=(10,8),constrained_layout=True)
    for key,color in [('curved_feedback','#888888'),(CAND+'_feedback','#007a76'),(CAND+'_command','#7c3d94')]:
        a=np.load(ROOT/(key+'.npz'))['trace']; label={'curved_feedback':'Previous contact model',CAND+'_feedback':'Revised contour / measured current',CAND+'_command':'Revised contour / drive command'}[key]
        ax[0].plot(a[:,0],a[:,1]-a[0,1],color=color,label=label,lw=1.5);ax[2].plot(a[:,0],a[:,2],color=color,label=label,lw=1.25)
    ax[0].plot(field_t,p-p[0],color='#23282c',lw=1.3,label='Trial 2 / onboard attitude');ax[2].plot(field_t,w,color='#23282c',lw=1.4,label='Trial 2 / gyro')
    a=np.load(ROOT/(CAND+'_feedback.npz'))['trace']
    for j,label,color in [(5,'Front','#4776a2'),(6,'Middle','#8b9299'),(4,'Rear','#cf592c')]:ax[1].plot(a[:,0],a[:,j],color=color,lw=1.55,label=label)
    ax[1].axvline(598,color='#cc633c',lw=.9,ls='--');ax[1].axvline(621,color='#cc633c',lw=.9,ls=':')
    ax[0].set(xlim=(0,815),ylabel='Pitch change (deg)',title='Tilt from seated start');ax[1].set(xlim=(578,640),ylabel='Simulated vertical force (N)',title='First rear impact and subsequent recontact',yscale='symlog',ylim=(-.1,5000))
    ax[2].set(xlim=(540,740),ylabel='Body pitch rate (rad/s)',title='Return and rebound (recorded drive input)')
    for axis in ax:axis.grid(alpha=.2);axis.legend(loc='upper left',fontsize=8,ncol=2);axis.set_xlabel('ms from board enable / trial 2')
    fig.savefig(ROOT/'recontact_comparison.png',dpi=145);plt.close(fig)
    print(out['comparison'],out['static'],[r['first_angle_rise_sustained3ms'] for r in sel.values()])
if __name__=='__main__':main()
