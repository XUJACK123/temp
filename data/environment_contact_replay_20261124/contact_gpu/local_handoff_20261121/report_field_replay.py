"""Publish the comparison plots and the replay provenance without altering the deployed controller."""
from validate_settled_field import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mujoco
par=read(out/'settled_contact_search.json')[0]['par']
v=trial(par); target=read(BASE.with_name("wheelleg-field-seat-20261122.json"))
_,real=second
a=simulate(v,bundle,second,(1,par[-1]),rest_ms=1020,series=True)
t=np.array(a['time_ms'])
b=simulate(target["models"]["nominal"],bundle,second,rest_ms=1020,series=True)
fig,axes=plt.subplots(3,2,figsize=(11,7),sharex=True)
for ax,j,field,nom,sim,title in (
  (axes[0,0],0,[np.degrees(np.arcsin(r['gravity'][0])) for r in real],b['pitch_deg'],a['pitch_deg'],'Body pitch (deg)'),
  (axes[0,1],0,[r['omega'][1] for r in real],b['pitch_rate_rad_s'],a['pitch_rate_rad_s'],'Body pitch rate (rad/s)'),
  *[(axes[1,k],j,np.rad2deg([r['q'][j] for r in real]),np.rad2deg(np.array(b['sim_joint_rad'])[:,j]),np.rad2deg(np.array(a['sim_joint_rad'])[:,j]),tag+' knee encoder angle (deg)') for k,(j,tag) in enumerate([(1,'Right'),(4,'Left')])],
  *[(axes[2,k],j,[r['qd'][j] for r in real],np.array(b['wheel_speed_rad_s'])[:,k],np.array(a['wheel_speed_rad_s'])[:,k],tag+' wheel speed (rad/s)') for k,(j,tag) in enumerate([(2,'Right'),(5,'Left')])]):
    ax.plot(t,field,color='#18242c',label='Field',lw=1.6)
    ax.plot(t,nom,color='#adb4be',label='Revised geometry only',lw=1.2)
    ax.plot(t,sim,color='#167896',label='Loaded contact candidate',lw=1.4)
    ax.axvspan(604,618,color='#ed891e',alpha=.20)
    ax.set_title(title,fontsize=11);ax.grid(alpha=.22)
for ax in axes[-1]:ax.set_xlabel('Milliseconds after enable')
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False)
fig.tight_layout(rect=[0,0,1,.95]);fig.savefig(out/'field_replay.png',dpi=150);plt.close(fig)
keys=('events','early','high','samples','initial_gaps','initial_pose_drift_deg','gyro_rmse','pitch_rmse','wheel_rmse')
result={'environment_sha256':sha(BASE.with_name("wheelleg-field-seat-20261122.json")),'mujoco':mujoco.__version__,
'field_records':{str(f.relative_to(FIELD)):sha(f) for f in [FIELD/'history_getup_supported_20261122_152653/coherent_trace/result.json',FIELD/'history_getup_supported_20261122_152653/episode.json',FIELD/'history_getup_supported_20261122_152130/episode.json']},
'fixture_observation':'Operator reports slack during both attempts. Sim applies zero fixture wrench.',
'calibrated_scope':'Initial relative contact geometry. Dynamic candidate is diagnostic only and does not qualify physical deployment or PPO.',
'candidate':{'belly_mu':par[0],'end_rise_m':par[1],'com_dz_m':par[2],'com_dx_m':-.025,'hip_drag_nm':par[3],'knee_drag_nm':4,'knee_gain':par[-1]},
'current_replay':{k:a[k] for k in keys},'geometry_only':{k:b[k] for k in keys},'training_started':False}
(out/'field_replay.json').write_text(json.dumps(result,indent=2,allow_nan=False))
print('verified independent fit scope and plot',result['environment_sha256'])
