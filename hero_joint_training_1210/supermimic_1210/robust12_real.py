"""Reconstruct historical seated support geometry and prepare matched CAN input tapes."""
import sys,json,hashlib
from pathlib import Path
B=Path(__file__).resolve().parent
D=B/'repeatability_1211/balance_tail_audit_1212/segment_check'
sys.path.insert(0,str(D))
from prefix400 import prepare,rc,model,np,replay,metrics
out=B/'whole_seated_prefix_audit_cuda/standing_campaign/recovery12/confirmRobustReal1'
out.mkdir(exist_ok=True)
def solve(q,imu):
    # Same two contact constraints and +/-7deg limits as the frozen replay.
    # Damped Newton with multiple initial rolls to handle the absolute-value cusp.
    def gaps(a):
        return model.set_start(q,np.r_[a,imu[2]],np.zeros(6),np.zeros(3))
    def f(a):
        g=gaps(a)
        return g[1:]-g[0]
    candidates=[]
    for roll in [0.,.01,-.01,.04,-.04]:
        x=imu[:2].copy()
        x[0]=roll
        for _ in range(12):
            residual=f(x)
            if abs(residual).max()<1e-8: break
            jac=np.column_stack([(f(x+d)-residual)*1e5 for d in 1e-5*np.eye(2)])
            step=np.linalg.lstsq(jac,-residual,rcond=None)[0]
            opts=[x+step*u for u in (1.,.5,.25,.125,0.)]
            x=min(opts,key=lambda z:np.linalg.norm(f(z)))
        if np.max(abs(x-imu[:2]))<np.deg2rad(7) and np.max(abs(f(x)))<1e-6: candidates.append(x)
    if not candidates: return None
    return np.r_[min(candidates,key=lambda z:np.linalg.norm(z-imu[:2])),imu[2]]
header=rc.read(rc.root/'calibration/measured_prefix.json')
paths=[Path(r['path']) for r in header['train']+header['held']+[header['left_video_case']]]
prior=rc.read(D.parent/'clock_replay.json')['cases']
src=rc.read(B/'repeatability_1211/real_replay/matched_input_audit.json')
hist={r['case']:r for r in src}
result=[]; tapes={}
with np.load(rc.root/'calibration/measured_prefix.npz') as raw:
    for i,path in enumerate(paths):
        d=prepare(path,i,raw,prior[i])
        q=d['q'][0]
        key=f'run{i:02d}_'
        k=np.flatnonzero(abs(raw[key+'cmd'][:,:4]).max(1)>.25)[0]
        imu=raw[key+'imu'][k,:3]
        initial=d['token']['rpy'][0,:3].copy()
        before=model.set_start(q,initial,np.zeros(6),np.zeros(3))*1000
        target=solve(q,imu)
        print(i,imu[:2],initial[:2],before,target,flush=True)
        if target is None:
            raise ArithmeticError('unresolved initial contacts '+str(i))
        after=model.set_start(q,target,np.zeros(6),np.zeros(3))*1000
        assert abs(after).max()<.001
        theta=np.r_[target[0],-target[1],q[[0,1,3,4]]]
        stationary=raw[key+'time']
        ix=(stationary<0)&(stationary>=-100)
        if not ix.any(): ix=stationary==0
        v=-raw[key+'axis_rate'][ix][:,[5,4]]
        gyro=raw[key+'imu'][ix,3:]*[1,-1,-1]
        row=dict(case=i,subset='fit' if i in rc.TUNE else 'video' if i in rc.VIDEOS else 'held',
                 raw=imu.tolist(),prior=initial.tolist(),adjusted=target.tolist(),angles=theta.tolist(),
                 before_mm=before.tolist(),after_mm=after.tolist(),pre_n=len(v),speed=v.tolist(),gyro=gyro.tolist(),
                 delta_deg=np.rad2deg(target-imu).tolist())
        for version in ['original','contact']:
            if version=='contact': d['token']['rpy'][:,:3]+=target-initial
            pred,gaps,bad=replay(d,1.,400)
            token={k:x[:201] for k,x in d['token'].items()}
            stats=metrics(d['t'][:201],token,pred,0,400)
            row[version]=dict(metrics=stats,bad=int(bad))
        tapes[key+'q']=d['q'][:201]
        tapes[key+'pred']=pred
        for field in ('command','rpy','hub'): tapes[key+field]=token[field]
        result.append(row)
        rc.write(out/'progress.json',dict(completed=i+1))
report=dict(physics=rc.digest,records=result,source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
for version in ['original','contact']:
    a=np.asarray([r[version]['metrics']['axle_mm'] for r in result if r['subset']!='fit'])
    report[version]=dict(mean=float(a.mean()),worst=float(a.max()))
np.savez(out/'native.npz',**tapes)
rc.write(out/'audit.json',report)
print(report['original'],report['contact'])
