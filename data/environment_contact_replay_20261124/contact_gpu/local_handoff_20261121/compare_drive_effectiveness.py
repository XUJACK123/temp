from identify_seated_contact import *
items=[]
def metric(a):
    s=a["samples"]
    target=np.mean([abs(v["pitch"][0]-v["pitch"][1]) for v in s if v["ms"] in (500,600)])
    return score(a)+.5*target
for hip,knee,drag in itertools.product((.9,1.,1.1,1.2,1.35,1.5),(.5,.65,.8,.9,1.),(0.,3.,6.)):
    v=model([.160578057,0,0,0,.75,drag])
    a=simulate(v,bundle,second,(hip,knee))
    items.append(dict(hip=hip,knee=knee,drag=drag,fit=a,score=metric(a)))
items.sort(key=lambda row:row["score"])
for row in items[:4]:
    v=model([.160578057,0,0,0,.75,row['drag']])
    eff=(row['hip'],row['knee'])
    row['check']=simulate(v,bundle,first,eff)
    row['cmd']=simulate(v,bundle,second,eff,kind='command')
    print('DRIVE',eff,row['drag'],round(row['score'],2),'pitch',round(row['fit']['pitch_rmse'],2),'knee',np.round(row['fit']['high']['knee_span'],2),'wheel',np.round(row['fit']['wheel_rmse'],2),'600',row['fit']['samples'][6],flush=True)
(out/'drive_search.json').write_text(json.dumps(items,allow_nan=False))
