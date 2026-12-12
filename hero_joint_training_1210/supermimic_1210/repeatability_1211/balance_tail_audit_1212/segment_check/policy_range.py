"""Check whether saved policy motion entered the same region, without running any model."""
from mapping import HERE,lengths,model,np,rc

def main():
    root=HERE.parents[2]/"whole_seated_prefix_audit_cuda/standing_campaign/case7_ascent_3h_1212/physical_review/video_564809"
    rows=rc.read(root/"rows.json")
    manifest=rc.read(root/"manifest.json")
    assert manifest["physics"]==rc.digest
    pos=np.load(root/"motion.npy",mmap_mode="r")
    assert len(rows)==len(pos) and pos.shape[-1]==13
    assert all(row["lane"]==i for i,row in enumerate(rows))
    min_b=np.asarray(rc.read(HERE/"mapping.json")["all13"]["mapping_min_median_max"]["at_balance_mm"][2])
    qthreshold=np.abs(model.inverse(np.stack((0*min_b,-min_b),axis=-1)[None]*.001,limit=False)[0,[1,4]])
    groups={}
    for label in ("initial","m110","m180"):
        for success in (None,True,False):
            ids=[i for i,r in enumerate(rows) if r["arm"]==label and (success is None or success==(r["strict_ms"]>=10000))]
            if not ids:
                continue
            q=pos[ids,:151,:][:,:,[8,11]].astype(float)
            live=np.array([(np.arange(151)*10<(rows[i]["first_guard_ms"] or 1600)) for i in ids])
            q=np.where(live[:,:,None],q,np.nan)
            maximum=np.nanmax(np.abs(q),axis=1)
            timing=np.nanargmax(np.abs(q),axis=1)*10
            lengths_min=np.nanmin(lengths(q),axis=1)
            stats=dict(n=len(ids),guard2=sum(1 for i in ids if (rows[i]["guard"] or 0)&2),
                 peak_abs_knee_rad=np.percentile(maximum,[0,50,100],0).tolist(),
                 peak_time_ms=np.percentile(timing,[0,50,100],0).tolist(),
                 min_leg_mm=np.percentile(lengths_min,[0,50,100],0).tolist(),
                 peak_beyond_b=int(np.sum((maximum>=qthreshold).any(1))),
                 per_threshold={str(z):int(np.sum((maximum>=z).any(1))) for z in (3.4,3.7,3.86,3.90,3.95)})
            groups[f"{label}_{success}"]=stats
    info=dict(source=str(root),shape=pos.shape,knee_threshold_at_balance=qthreshold.tolist(),
        method="Independent saved motion at 10 ms cadence, t=0..1500 ms exclusive of first guard. Success here strict_ms >=10000. Same poses across policy arms. An instantaneous peak or brief work sign change between frames is unobservable.",groups=groups)
    rc.write(HERE/"policy_range.json",info)
    print({k:v for k,v in groups.items() if k.startswith("m110")},flush=True)

if __name__=="__main__":
    main()
