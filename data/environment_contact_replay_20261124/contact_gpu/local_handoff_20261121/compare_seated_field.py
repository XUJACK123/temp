"""Compare one fitted replay with the other measured trajectory and zero-input settling."""
from calibrate_seated_field import *
p=HERE/"runs/field_calibration_20261122"
r=read(p/"results.json")
bundle=read(BASE)
ori=bundle["models"]["nominal"]
spec=hip_geometry(ori,np.deg2rad(r["hip_effective_offsets_deg"]))
first,second=dataset(CHECK),dataset(FIT)
for name,case in [('original',ori),('geometry',spec),('friction',deepcopy(spec)),('threshold_friction',deepcopy(spec))]:
    if 'friction' in name:
        case['knee_breakaway_nm']=6.
    if 'threshold' in name:
        case['knee_contact']['signed_threshold_rad']=[v-.045 for v in case['knee_contact']['signed_threshold_rad']]
    for label,session,kind,rest in [('fit',second,'feedback',0),('check',first,'feedback',0),('cmd_fit',second,'command',0),('rest_fit',second,'feedback',1020),('rest_check',first,'feedback',1020)]:
        a=simulate(case,bundle,session,kind=kind,rest_ms=rest)
        print(name,label,'pitch',round(a['pitch_rmse'],2),'gyro',round(a['peak_gyro'],2), 'err',np.round(a['early']['joint_rmse'],2),'span',np.round(a['high']['knee_span'],2) if a['high'] else None,'physical',np.round(a['true_knee_span_deg'],2),'drift',np.round(a['initial_pose_drift_deg'],1),'gap',np.round(a['rest_gap_mm'],1),'invalid',a['invalid'],flush=True)
        if label=='fit':
            for item in a['samples'][::2]:print(item)
        r.setdefault('paired',{}).setdefault(name,{})[label]=a
(p/'paired.json').write_text(json.dumps(r['paired'],indent=2,allow_nan=False))
