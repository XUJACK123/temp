"""Package the loaded rear-contact candidate for the standard MuJoCo Warp trainer."""
from calibrate_rear_recontact import configuration,ROOT
from calibrate_rest_attitude import BUNDLE,gaps,build_model,sha,read,PARENT
from copy import deepcopy
import numpy as np,mujoco,json
def export():
    decision=read(ROOT/'decision.json')
    cfg=decision['nominal']['fine_0.5_0_4_70_feedback']['cfg']
    model,reference=configuration(*cfg)
    for i,g in enumerate(model['bodies'][0]['geoms']):
        index=reference.geom('base_link_'+str(i)).id
        g['contact_priority']=int(reference.geom_priority[index])
        g['contact_solref']=reference.geom_solref[index].tolist()
    for i,j in enumerate(model['joints']):
        j['static_friction_nm']=float(reference.dof_frictionloss[6+i])
    path=PARENT.with_name('wheelleg-field-rest-20261122.json')
    old_bundle=read(path); old=build_model(old_bundle['models']['nominal'])
    model['board_clearance_geoms']=deepcopy(old_bundle['models']['nominal']['bodies'][0]['geoms'])
    rebuilt=build_model(model)
    for attr in ('body_mass','body_ipos','geom_pos','geom_quat','geom_size','geom_priority','geom_solref','geom_friction','dof_frictionloss','jnt_range'):
        np.testing.assert_allclose(getattr(reference,attr),getattr(rebuilt,attr),atol=1e-10)
    bundle=deepcopy(old_bundle);bundle['models']['nominal']=model
    for rows in bundle['banks']['nominal'].values():
        for row in rows:
            a=mujoco.MjData(old); b=mujoco.MjData(rebuilt);a.qpos[:]=row;b.qpos[:]=row
            row[2]+=float(min(gaps(old,a))-min(gaps(rebuilt,b)))
    bundle['rollout_geometry_source']['rear_contact']={'source':'operator marked rear belly roller area as first contact; effective strips and rounded ends approximate the contour, with no measured individual roller coordinate','offline_cfg':cfg,'parent_sha256':sha(path),'diagnostic':'second trial, feedback and command replays disagree on recontact order; physical rebound underpredicted'}
    path=PARENT.with_name('wheelleg-field-rear-20261122.json')
    raw=(json.dumps(bundle,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode()
    if path.exists() and path.read_bytes()!=raw:raise RuntimeError('Existing profile content differs')
    if not path.exists():path.write_bytes(raw)
    print(sha(path),[j['static_friction_nm'] for j in model['joints']],len(model['bodies'][0]['geoms']))
if __name__=='__main__':export()
