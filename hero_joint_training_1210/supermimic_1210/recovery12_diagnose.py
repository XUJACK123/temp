"""Where did the target actually fail? The auxiliary relaxation never feeds selection."""
import json
import numpy as np
from pathlib import Path


def first(mask):
    return np.where(mask.any(1),mask.argmax(1),mask.shape[1])


def best_strict(z,xy,ignore_until=0):
    t,on,g,h,b,o,gr,gl,fr,fl,roll,pitch,wr,wp,up=z.transpose(2,0,1)
    i=np.arange(len(t[0]))
    off=(on>0)&(((gr>8)&(fr<.06))|((gl>8)&(fl<.06)))
    lost=np.maximum.accumulate(off&(i>=ignore_until),axis=1)
    valid=(g==0)&(on>0)&~lost
    valid&=(b==0)&(o==0)&(gr<=8)&(gl<=8)&(fr>=.12)&(fl>=.12)&(fr+fl>=.55)
    valid&=(h>=80)&(up>0)&(np.maximum(abs(wr),abs(wp))<=.5)&(np.maximum(abs(roll),abs(pitch))<=np.deg2rad(8))
    start=np.maximum.accumulate(np.where(valid,0,i+1),axis=1).clip(max=len(i)-1)
    dx=np.linalg.norm(xy-xy[np.arange(len(xy))[:,None],start],axis=2)
    far=np.maximum.accumulate(np.where(valid&(dx>.30),i+1,0),axis=1)>start
    length=np.where(valid&~far,i-start,0)
    return length.max(1),first(off),first(g>0),length


def analyze(out):
    a=np.load(out/'motion.npz')
    s=a['s']; xy=a['xy']
    commands=np.load(out/'actuation.npz')
    raw,applied,allowed=commands['pre'],commands['post'],commands['allowed']
    rows=json.loads((out/'rows.json').read_text())
    labels=list(json.loads((out/'manifest.json').read_text())['arms'])
    result={}
    for seat in range(3):
        table={}
        for arm in labels:
            ids=np.array([j for j,r in enumerate(rows) if r['arm']==arm and r['seat']==seat])
            if not len(ids): continue
            z=s[ids]
            best,off,guard,length=best_strict(z,xy[ids])
            assert (best*10==[rows[j]['ms'] for j in ids]).all()
            aux=best_strict(z,xy[ids],90)[0]
            end=np.minimum(off,guard)
            success=best>=1000
            reaches=first(length>=1000)
            rise=(reaches[success]-1000)*10
            rates={}
            for name,lo,hi in [('before90',0,90),('90_99',90,100),('100_119',100,120),
                               ('120_149',120,150),('150_199',150,200),('200_399',200,400),
                               ('after400',400,z.shape[1]),('no_event',z.shape[1],z.shape[1]+1)]:
                sel=(end>=lo)&(end<hi)&~success
                rates[name]=int(sel.sum())
            assert sum(rates.values())+int(success.sum())==len(ids)
            belly=first((z[:,:,1]>0)&(z[:,:,4]>0)&(np.arange(z.shape[1])>=95))
            counts=dict(total=len(ids),success=int(success.sum()),failures=rates,
                    route_1=sum(rows[j]['route']==1 for j in ids),
                    early_hard_loss=int((off<90).sum()),
                    long_hold_disqualified_only_by_early_loss=int(((aux>=1000)&~success).sum()),
                    first_belly_before_1500=int((belly<150).sum()),
                    first_loss_before_guard=int((off<guard).sum()),
                    guard_before_loss=int((guard<off).sum()),
                    guard_codes={str(code):sum(rows[j]['guard']==code for j in ids) for code in sorted(set(rows[j]['guard'] for j in ids))},
                    rise_to_long_segment_ms_p50_p90=np.percentile(rise,[50,90]).tolist() if len(rise) else None)
            d=np.abs(applied[ids]-raw[ids])
            hit=(np.abs(applied[ids])>=.9999999)&(d>1e-6)
            counts['allowed']=int(allowed[ids].sum())
            counts['applied']=int((d.max(axis=(1,2))>1e-6).sum())
            counts['changed_target_saturations_by_channel']=hit.sum(axis=(0,1)).tolist()
            counts['peak_abs_adjustment']=d.max(axis=(0,1)).tolist()
            counts['knees_reaching_limit']=int(hit[:,:,[1,4]].any((1,2)).sum())
            table[arm]=counts
        result['seat_'+str(seat)]=table
    (out/'failure_analysis.json').write_text(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    import sys
    analyze(Path(sys.argv[1]))
