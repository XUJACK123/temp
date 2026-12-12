"""Scoring only. No true plant quantity reaches controller.step."""
from pathlib import Path
import numpy as np
import json

def evaluate(s,xy,cmd=None,hubs=None):
    t,on,g,h,b,o,gr,gl,fr,fl,r,p,wr,wp,up=s.transpose(2,0,1)
    steps=np.arange(s.shape[1])[None]
    enabled=on>0
    hard=np.maximum.accumulate(enabled&(((gr>8)&(fr<.06))|((gl>8)&(fl<.06))),axis=1)
    valid=enabled&(g==0)&~hard
    support=(gr<=8)&(gl<=8)&(fr>=.12)&(fl>=.12)&(fr+fl>=.55)
    carried=valid&(b==0)&(o==0)&support
    theta=np.maximum(abs(r),abs(p))
    omega=np.maximum(abs(wr),abs(wp))
    strict=carried&(h>=80)&(up>0)&(theta<=np.deg2rad(8))&(omega<=.5)
    start=np.maximum.accumulate(np.where(strict,0,steps+1),axis=1).clip(max=s.shape[1]-1)
    drift=np.linalg.norm(xy-xy[np.arange(len(xy))[:,None],start],axis=2)
    too_far=np.maximum.accumulate(np.where(strict&(drift>.30),steps+1,0),axis=1)>start
    span=np.where(strict&~too_far,steps-start,0).max(1)
    reached=(span>0)
    terminal=(g!=0).any(1)|hard[:,-1]|~enabled[:,-1]
    # No termination bonus. A loss disqualifies all further positive credit.
    height=np.where(carried,h,0).max(1)
    terms=dict(hold=.01*np.minimum(span,500),entry=.10*reached,progress=.30*np.clip(height/150.,0,1),
               terminal=-.50*terminal)
    ramp=np.clip((steps-70)/40.,0,1)
    mask=valid*ramp
    def penalty(k,v,weight,window=300):
        # Limit the time exposed to dense shaping, including after early failure.
        terms[k]=-weight*(mask[:,:window]*np.clip(v[:,:window],0,1)).sum(1)
    penalty('angle',(theta-np.deg2rad(5))/np.deg2rad(20),.003)
    penalty('rate',(omega-.5)/5.,.003)
    shortage=np.maximum((.12-np.minimum(fr,fl))/.12,(.55-fr-fl)/.55).clip(0,1)
    age=steps-np.maximum.accumulate(np.where(shortage<=0,steps,0),axis=1)
    penalty('load',shortage*np.clip(age/6.,0,1),.005)
    if hubs is not None:
        # Difference along vertical and forward axes; remove the initial offset.
        d=hubs[:,:,0]-hubs[:,:,1]
        sync=np.linalg.norm((d-d[:,:1])[:,:,[0,2]],axis=2)
        penalty('hubs',(sync-.015)/.075,.002,min(len(d[0]),300))
    if cmd is not None:
        da=np.abs(np.diff(cmd,axis=1,prepend=cmd[:,:1])).mean(2)
        penalty('jump',(da-.05)/.35,.001,min(len(da[0]),300))
    # Equivalent remaining failure budget excludes incentives for falling earlier.
    terms['missing']=-.009*((~valid[:,:300])*ramp[:,:300]).sum(1)
    return sum(terms.values()),span,terms

def check(out):
    from standing_baseline import metrics
    f=np.load(out.parent/'confirmRobustPack1/replay.npz')
    s,xy,cmd=f['s'],f['xy'],f['cmd']
    scores,span,terms=evaluate(s,xy,cmd)
    assert np.all(span*10==[metrics(z,x)['bounded_ms'] for z,x in zip(s,xy)])
    i=np.argmax(span)
    k=metrics(s[i],xy[i])['first_ms']//10
    report={'frames':int(s.shape[1]),'actual':{},'controls':{},'historical':[]}
    for name,use in [('long',span>=500),('failed',span<100)]:
        assert use.any()
        report['actual'][name]=dict(n=int(use.sum()),mean=float(scores[use].mean()),min=float(scores[use].min()),max=float(scores[use].max()))
    assert scores[span>=500].min()>scores[span<100].max()
    for name,count in [('5s',500),('3s',300),('1s',100)]:
        value,hold,_=evaluate(s[i:i+1,:k+count+1],xy[i:i+1,:k+count+1],cmd[i:i+1,:k+count+1])
        assert int(hold[0])==count
        report['controls'][name]=float(value[0])
    # Identical synthetic traces differing only in maximum useful height, repetition or loss.
    for name in ['near','low','cycle','launch','abort','long_low','drift']:
        z=np.zeros((1,850,15))
        z[0,:,0]=np.arange(850)*10
        z[:,:,1]=1
        z[:,:,8:10]=.45
        z[:,:,3]=45
        pos=np.zeros((1,850,2))
        if name=='near': z[:,:,3]=125
        if name=='cycle': z[:,:,3]=np.tile([0,45],425)
        if name=='launch':
            z[:,110:,3]=200;z[:,110:,6:8]=50;z[:,110:,8:10]=0
        if name=='abort': z[:,100:,2]=1;z[:,100:,1]=0
        if name=='long_low': z=z[:,:400];pos=pos[:,:400]
        if name=='drift':
            z[:,:,3]=150;z[:,:,14]=1;pos[:,50:,0]=.31
        score,hold,parts=evaluate(z,pos)
        assert int(hold[0])==(49 if name=='drift' else 0)
        report['controls'][name]=float(score[0])
    a=report['controls']
    assert a['5s']>a['3s']>a['1s']>a['near']>a['low']>max(a['launch'],a['abort'])
    assert a['cycle']==a['low']==a['long_low']
    for d in sorted(out.parent.parent.glob('known_*/position.npz')):
        root=d.parent
        a=np.load(root/'seed_515013.npz')['samples'][[7,24]]
        x=np.load(d)['xy'][[7,24]]
        v,span,_=evaluate(a,x)
        assert np.all(span*10==[metrics(z,p)['bounded_ms'] for z,p in zip(a,x)])
        report['historical'].append([root.name,span.tolist(),v.tolist()])
    for folder in out.parent.glob('confirmRobust*/motion.npz'):
        if not (folder.parent/'scores.json').exists(): continue
        f=np.load(folder)
        if 'hubs' not in f: continue
        rows=json.loads((folder.parent/'rows.json').read_text())
        s=f['s'];x=f['xy'];u=f['cmd'];h=f['hubs']
        values=[];holds=[]
        for i in range(0,len(s),128):
            sl=slice(i,i+128)
            v,span,parts=evaluate(s[sl],x[sl],u[sl],h[sl])
            assert np.all(span*10==[r['ms'] for r in rows[sl]])
            values.extend(v.tolist());holds.extend(span.tolist())
        vals=np.array(values);holds=np.array(holds)
        groups={}
        for k,lo,hi in [('fail',0,1),('short',1,100),('1s',100,300),('3s',300,500),('5s',500,1501)]:
            arr=vals[(holds>=lo)&(holds<hi)]
            if len(arr): groups[k]=[len(arr),float(np.median(arr)),float(arr.min()),float(arr.max())]
        report[folder.parent.name]=groups
    (out/'reward.json').write_text(json.dumps(report,indent=2))
    print(report['actual'],report['controls'])
if __name__=='__main__':
    out=Path(__file__).parent/'whole_seated_prefix_audit_cuda/standing_campaign/recovery12/confirmRobustReward1'
    out.mkdir(exist_ok=True)
    check(out)
