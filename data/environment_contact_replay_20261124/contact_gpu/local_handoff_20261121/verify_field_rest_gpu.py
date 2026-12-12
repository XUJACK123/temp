"""Observe the first 102 control steps of an ordinary frozen GPU rollout."""
import sys,json
from pathlib import Path
import numpy as np
from run_local_torque import main,WheelLegEnv
from calibrate_rest_attitude import angles
original=WheelLegEnv.step
record={}
outdir=Path(sys.argv[sys.argv.index('--out')+1])
count=0
def probe(env,action):
    global count
    count+=1
    if count==1:
        record['initial']=env.qpos.detach().cpu().tolist()
    result=original(env,action)
    if count<=102:
        record['peak_sampled_drive_nm']=max(record.get('peak_sampled_drive_nm',0.),env.drive.abs().max().item())
    if count in (100,101,102,103):
        record[str(count)]={'angles_deg':[angles(q).tolist() for q in env.qpos[:,3:7].detach().cpu().numpy()],
         'phase':env.phase.tolist(),'age':env.age.tolist(),'wheel_load_fraction':env._contact_values()[0].tolist(),
         'belly_contact':env._contact_values()[1].tolist(),'last_drive_max':env.drive.abs().max().item()}
        (outdir/'rest_capture.json').write_text(json.dumps(record,indent=2))
    return result
if __name__=='__main__':
    WheelLegEnv.step=probe
    try:main()
    finally:WheelLegEnv.step=original
