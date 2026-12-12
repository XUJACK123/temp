"""Read-only trajectory audit. Recompute the standing return at a fixed six-second horizon."""
import json
from pathlib import Path
import math
import numpy as np
import mujoco as mj

ROOT=Path(__file__).resolve().parent/"whole_seated_prefix_audit_cuda/standing_campaign"
review=ROOT/"case7_ascent_3h_1212/physical_review"
out=ROOT/"feedback_probe_1212"

def read(path):
    return json.loads(path.read_text())

def first(t,ok):
    return int(t[ok][0]) if ok.any() else 99999

def inspect(row,s):
    t,on,guard,h,belly,other,g0,g1,f0,f1,roll,pitch,wr,wp,upright=s.T
    lost=(on>0)&(((g0>8)&(f0<.06))|((g1>8)&(f1<.06)))
    disq=first(t,lost|(guard!=0))
    touch=first(t,(t>=900)&(belly>0)&(on>0))
    return dict(arm=row["arm"],pose=row["pose"],guard=row["guard"],passed=row["bounded_ms"]>=10000,
                fail=disq,touch=touch,near_unloaded=bool(((t>=900)&(t<=1000)&(f0<.06)&(f1<.06)&(on>0)).any()),
                **{f'w{i}':float(wp[i]) for i in [100,103,120]},h120=float(h[120]),h150=float(h[150]))

def evaluate(s,q,model,data):
    # Rollout rewards are scored after stepping, so tick 86 uses sample 87.
    s=s[:601]
    t,on,g,h,b,o,g0,g1,f0,f1,r,p,wr,wp,u=s.T
    valid=(on>0)&(g==0)
    carry=valid&(b==0)&(o==0)&(f0>=.12)&(f1>=.12)&(f0+f1>=.55)&(g0<=8)&(g1<=8)
    carry[0]=False
    tilt=np.maximum(abs(r),abs(p))
    rate=np.maximum(abs(wr),abs(wp))
    stand=carry&(h>=80)&(u>0)&(tilt<=np.deg2rad(8))&(rate<=.5)
    high=np.maximum.accumulate(np.where(carry,np.clip(h/1000,0,.18),0.))
    streak=np.zeros(len(s),dtype=int)
    skew=np.zeros(len(s))
    seen=False
    for i in range(1,len(s)):
        if not valid[i]:
            break
        seen=seen or carry[i]
        streak[i]=streak[i-1]+1 if seen and not carry[i] else 0
        data.qpos[:]=q[i]
        mj.mj_kinematics(model,data)
        # Wheel joint and cylinder center coincide; both virtual hip anchors are at their joints.
        hubs=(data.xanchor[[3,6]]-data.xanchor[[1,4]])@data.xmat[1].reshape(3,3)
        skew[i]=abs(hubs[0,0]-hubs[1,0])
    reward=.01*stand+.2*np.diff(high,prepend=0.)-valid*(.001*(tilt/.3).clip(0,2)+
            .0005*(rate/2).clip(0,2)+.003*(streak/8).clip(0,1)+.001*(skew/.12).clip(0,2))
    original=float(reward[87:].sum())
    stop=first(t,g!=0)
    future=max(0,261-max(87,stop//10)) if stop!=99999 else 0
    return dict(original=original,guard_tail=original-.005*future,stop=stop)

def load(folder,seed,previous):
    rows=read(folder/'rows.json')
    with np.load(folder/'trace'/f'seed_{seed}.npz') as z:
        samples=z['samples']
    if seed==564809:
        m=mj.MjModel.from_binary_path(str(folder/'visual.mjb'))
        assert list(m.jnt_qposadr)==[0,7,8,9,10,11,12]
        assert 'wheel' in m.joint(3).name and 'wheel' in m.joint(6).name
        d=mj.MjData(m)
        q=np.load(folder/'motion.npy',mmap_mode='r')
    result=[]
    for row in rows:
        if previous and row['arm']!='m110':
            continue
        i=row['lane']
        item=inspect(row,samples[i])
        if seed==564809:
            item.update(evaluate(samples[i],q[i],m,d))
        result.append(item)
    return result

def summary(rows):
    med=lambda k:float(np.median([x[k] for x in rows]))
    return dict(n=len(rows),belly_by1300=sum(r['touch']<=1300 for r in rows),
                belly_by1400=sum(r['touch']<=1400 for r in rows),belly_by1500=sum(r['touch']<=1500 for r in rows),
                first_belly_median_ms=float(np.median([r['touch'] for r in rows if r['touch']<=1500])) if any(r['touch']<=1500 for r in rows) else None,
                low_both=sum(r['near_unloaded'] for r in rows),w100_positive=sum(r['w100']>.5 for r in rows),
                w103_negative=sum(r['w103']<-.5 for r in rows),w120_positive=sum(r['w120']>.5 for r in rows),
                w120_small=sum(abs(r['w120'])<=.5 for r in rows),median_w120=med('w120'),
                median_h120=med('h120'),median_h150=med('h150'))

def policies(rows):
    result={}
    arms=sorted(set(r['arm'] for r in rows))
    for label in arms:
        group=[r for r in rows if r['arm']==label]
        vals=dict(n=len(group),passed=sum(r['passed'] for r in group),guards=sum(r['guard']!=0 for r in group),
                  belly_by1500=sum(r['touch']<=1500 for r in group),hip_flag=sum(bool(r['guard']&1) for r in group),
                  eligible={str(t):sum(r['fail']>t for r in group) for t in (860,1000,1200,1500,1800,2600)})
        for base in ('base','repeat'):
            ref={r['pose']:r['passed'] for r in rows if r['arm']==base}
            win=sum(r['passed'] and not ref[r['pose']] for r in group)
            loss=sum(not r['passed'] and ref[r['pose']] for r in group)
            n=win+loss
            p=min(1.,2*sum(math.comb(n,i) for i in range(min(win,loss)+1))/2**n)
            vals['vs_'+base]=dict(win=win,loss=loss,exact_two_sided_descriptive=p)
        result[label]=vals
    return result

def main():
    rows=load(review/'paired_564787',564787,True)+load(review/'video_564809',564809,True)
    groups=dict(early=[r for r in rows if 1000<r['fail']<=1200],late=[r for r in rows if 1500<r['fail']<=1800],
                success=[r for r in rows if r['passed']])
    table={k:summary(v) for k,v in groups.items()}
    rewards={}
    for name,group in groups.items():
        subset=[r for r in group if 'original' in r]
        rewards[name]=dict(n=len(subset),**{k:float(np.median([r[k] for r in subset])) for k in ['original','guard_tail']})
    data=dict(history=table,hip_range_flag=sum(bool(r['guard']&1) for r in rows),
              reward_reconstruction=dict(seed=564809,physics='archived video qpos and trace, inferred wheel centers from MuJoCo kinematics',
                  horizon_ms=6000,start_action_ms=860,guard_tail='subtract .005 per missing 10ms step after protection through 2.60s inclusive, candidate only',medians=rewards))
    for name,seed in [('pilot',565101),('confirm',565187)]:
        if (out/name/'rows.json').exists():
            batch=load(out/name,seed,False)
            data[name]=policies(batch)
    (out/'failure_audit.json').write_text(json.dumps(data,indent=2)+'\n')
    print(table,rewards)
    print(data.get('confirm',{}))

if __name__=='__main__':
    main()
