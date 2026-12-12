from verify_rear_recontact import *
def main_report():
    for path in sorted(ROOT.glob('*.npz')):
        if path.stem.startswith('convergence_'):continue
        a=np.load(path)['trace']; target=path.with_suffix('.json'); data=read(target)
        for thr,stats in data['belly_airborne'].items():
            arr=stats['after_5ms']+[stats['longest']]
            for row in arr:
                if row is not None:
                    mask=states(a,row[1],float(thr))
                    row[2]='+'.join(mask) or 'distributed'
        target.write_text(json.dumps(data,indent=2,allow_nan=False))
    orig={k:read(ROOT/(k+'.json')) for k in ('flat_feedback','flat_command','curved_feedback','curved_command')}
    (ROOT/'baseline.json').write_text(json.dumps(orig,indent=2,allow_nan=False))
    main()
    video=read(ROOT/'third_projected_motion.json'); tracks=video['tracks'];t=np.array(video['video_pts_s'])
    fig,ax=plt.subplots(figsize=(8,3.6),constrained_layout=True)
    for k,color,lab in [('front_panels','#077d77','Chassis panels'),('fixed_features','#ab582c','Second chassis region'),('background','#999999','Stationary background')]:
        ax.plot(t,np.array(tracks[k])[:,0],'.-',markersize=3,lw=1.2,color=color,label=lab)
    ax.axvspan(t[24],t[26],color='#a6c4de',alpha=.3,label='Visible reversal')
    ax.grid(alpha=.2);ax.set(xlabel='Time in third video (s)',ylabel='Projected angle change (deg)',title='Third trial: chassis rotation from two feature groups')
    ax.legend(fontsize=8);fig.savefig(ROOT/'third_chassis_angle.png',dpi=150);plt.close(fig)
    out=read(ROOT/'decision.json')
    out['video']={'frame_pair':[24,26],'times_s':[t[24],t[26]],'image_rotation_change_deg':{k:tracks[k][26][0]-tracks[k][24][0] for k in tracks},'peak_tilt_deg':{k:max(s[0] for s in tracks[k]) for k in tracks},'clock':'third trial, separate from the second board trace'}
    (ROOT/'decision.json').write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main_report()
