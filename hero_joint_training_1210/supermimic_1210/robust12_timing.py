"""Evaluate empirical shaft timing on the *same* one-ms damping branch and actual-clock CAN tapes."""
from pathlib import Path
import sys
B=Path(__file__).resolve().parent
D=B/'repeatability_1211/balance_tail_audit_1212/segment_check'
sys.path.insert(0,str(D))
from prefix400 import rc,model,refresh1,np,mujoco,patch,metrics
R=B/'whole_seated_prefix_audit_cuda/standing_campaign/recovery12/confirmRobustReal1'
raw=np.load(rc.root/'calibration/measured_prefix.npz')
rec=np.load(R/'native.npz')
prior=rc.read(B/'repeatability_1211/real_replay/timing_trial.json')['shaft']
base=rc.read(R/'audit.json')['records']
data={}
for i in range(13):
    key=f'run{i:02d}_'
    t,token=rc.archived_case(raw,i,400.)
    assert np.array_equal(token['command'],rec[key+'command'])
    for name in ('rpy','hub'):token[name]=rec[key+name]
    data[i]=(token,rec[key+'q'],rec[key+'pred'])
def run(alpha,i):
    p=[]
    for j,name in enumerate(['LF','LB','RF','RB','LW','RW']):
        a=prior[name]['baseline'].copy()
        a['tau_ms']+=alpha*(prior[name]['candidate']['tau_ms']-a['tau_ms'])
        p.append(a)
    driver=rc.actuator_rows(p)
    real,q,reference=data[i]
    with patch.object(mujoco,'mj_step',refresh1):
        pred,gaps,bad=model.forward(real,q,np.zeros_like(q),t,'can_hero_response',driver,online_geometry=True)
    if alpha==0:
        assert np.max(abs(pred-reference))<1e-7
    stats=metrics(t,real,pred,0,400)
    def event(h):
        ix=np.flatnonzero(np.linalg.norm(h,axis=2).max(1)<=.20)
        return float(t[ix[0]]) if ix.size else 1.e3
    hubs=pred[:,:4].reshape(-1,2,2)
    reach=event(hubs)-event(real['hub'])
    bias=(np.linalg.norm(real['hub'],axis=2)-np.linalg.norm(hubs,axis=2))*1000
    wr=np.gradient(np.unwrap(pred[:,[10,13]],axis=0),.002,axis=0)
    measured=-np.gradient(np.unwrap(real['axis'][:,[5,4]],axis=0),.002,axis=0)
    return dict(case=i,alpha=alpha,bad=int(bad),error=stats['axle_mm'],reach=reach,
                pitch=stats['pitch_deg'],speed_rmse=np.sqrt(((wr-measured)**2).mean(0)).tolist(),
                bias_mm=bias[[5,10,15,20,25,35,50]].tolist(),
                real_mm=(np.linalg.norm(real['hub'][0],axis=1)-np.linalg.norm(real['hub'][[5,10,15,20,25,35,50]],axis=2)).__mul__(1000).tolist())
def summarize(a):
    return dict(mean=float(np.mean([r['error'] for r in a])),worst=max(r['error'] for r in a),
                mean_abs_reach_ms=float(np.mean([abs(r['reach']) for r in a])),pitch=float(np.mean([r['pitch'] for r in a])),
                bad=sum(r['bad'] for r in a))
grid=[0.,.125,.25,.5,.75,1.]
train={k:[run(k,i) for i in rc.TUNE] for k in grid}
score={a:summarize(r) for a,r in train.items()}
best=min(grid[1:],key=lambda a:score[a]['mean']+.05*score[a]['mean_abs_reach_ms']+100*score[a]['bad'])
held={a:[run(a,i) for i in rc.HELD] for a in (0.,best)}
vid={a:[run(a,i) for i in rc.VIDEOS] for a in (0.,best)}
baseline=held[0.]
delta=np.asarray([r['error'] for r in baseline])-np.asarray([r['error'] for r in held[best]])
bias=np.asarray([r['bias_mm'] for r in baseline])
spread=np.ptp([r['real_mm'] for r in baseline],axis=0)
consistent=(np.abs(np.median(bias,0))>spread)&((bias.min(0)>0)|(bias.max(0)<0))
improved=int((delta>0).sum())
videos_ok=all(b['error']<=a['error']*1.05 for a,b in zip(vid[0.],vid[best]))
candidate=(improved>=5 and videos_ok and consistent.any() and summarize(held[best])['bad']==0
           and summarize(held[best])['mean']<summarize(baseline)['mean']
           and summarize(held[best])['mean_abs_reach_ms']<=summarize(baseline)['mean_abs_reach_ms'])
result=dict(physics=rc.digest,tune=score,selected_alpha=best,held={a:summarize(u) for a,u in held.items()},
            held_improved=improved,videos_ok=videos_ok,baseline_bias_consistent=consistent.tolist(),
            video=vid,train=train,regression=held,needs_gpu_confirmation=bool(candidate))
rc.write(R/'motor_timing_1ms.json',result)
print(result['tune'],best,result['held'],improved,videos_ok,candidate)
