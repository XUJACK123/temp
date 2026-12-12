from validate_seat_attitude import *
from calibrate_seated_field import simulate, dataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def check(arg):
    r,p=arg
    start=deepcopy(POSE['152653'])
    q=np.empty(4);new=np.empty(4)
    mujoco.mju_euler2Quat(q,np.radians([r,p,0.]),'xyz')
    mujoco.mju_mulQuat(new,np.asarray(start['quaternion_wxyz']),q)
    start['quaternion_wxyz']=new.tolist()
    val=rest(fit_plane(LOADED)[0],start)
    return {'reset_change_deg':[r,p],'result':val}
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex: perturb=list(ex.map(check,product((-1.,0.,1.),(-1.,0.,1.))))
    res=read(OUT/'settled_attitude_validation.json')
    rr=read(OUT/'second_time_video.json')
    o,real=dataset('152653')
    start,rows=dataset('152653')
    t0=rows[0]['tick']
    for item in read(FIELD/'history_getup_supported_20261122_152653/episode.json')['samples']:
        if item['tick_ms']<=rows[-1]['tick']:continue
        assert item['tick_ms']==rows[-1]['tick']+2
        w,x,y,z=item['quaternion_wxyz']
        rows.append(dict(tick=item['tick_ms'],q=item['q_rad'],qd=item['qd_rad_s'],omega=item['omega_rad_s'],feedback=item['feedback_drive_a'],torque=item['limited_motor_nm'],gravity=[2*(w*y-x*z),0,0]))
    fig,axes=plt.subplots(2,1,sharex=True,figsize=(8.4,5.5))
    t=np.array([r['tick']-t0 for r in rows])
    pitch=np.degrees(np.arcsin([r['gravity'][0] for r in rows]));omega=np.array([r['omega'][1] for r in rows])
    obs_time=(np.arange(rr['frame_count'])/rr['fps']-rr['estimated_enable_video_s'])*1000
    axes[0].scatter(obs_time,rr['image_angle_deg'],s=11,color='k',label='Video, projected change')
    axes[0].plot(t,pitch-pitch[0],label='Board')
    axes[1].plot(t,omega,label='Board')
    metrics={}
    for name,spec in [('previous',LOADED),('corrected',fit_plane(LOADED)[0])]:
        a=simulate(spec,BUNDLE,(start,rows),rest_ms=1020,series=True)
        ap=np.array(a['pitch_deg']);ag=np.array(a['pitch_rate_rad_s'])
        axes[0].plot(t,ap-ap[0],label=name);axes[1].plot(t,ag,label=name)
        metrics[name]={'rest_pitch':ap[0],'swing_to_600':max(ap[t<=600])-ap[0],'swing_to_600_field':max(pitch[t<=600])-pitch[0],'gyro_at_616':ag[t==616][0],'roll_pitch_after_stop_gyro_range':[min(ag[t>618]),max(ag[t>618])],'field_after_stop_gyro_range':[min(omega[t>618]),max(omega[t>618])],'wheels_at_600':a['samples'][6]['wheel']}
    for ax in axes:ax.legend(fontsize=8);ax.axvspan(604,618,alpha=.12,color='red');ax.grid(alpha=.2)
    axes[0].set_ylabel('Pitch from initial pose (deg)');axes[1].set(xlabel='Time from enable (ms)',ylabel='Pitch rate (rad/s)',xlim=(-15,818))
    fig.tight_layout();fig.savefig(OUT/'rest_attitude_replay.png',dpi=150)
    (OUT/'rest_attitude_decision.json').write_text(json.dumps({'perturb':perturb,'metrics':metrics},indent=2,allow_nan=False))
    print(metrics)
    print('perturbed endpoints',[(x['reset_change_deg'],np.round(x['result']['angles'],2).tolist(),round(max(x['result']['gaps_mm']),2)) for x in perturb])
