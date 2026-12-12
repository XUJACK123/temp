"""Export the static posture correction, keeping archived environment metadata intact."""
from validate_seat_attitude import fit_plane
from calibrate_rest_attitude import *
import hashlib
def export():
    v,correction=fit_plane(PLAIN)
    new=deepcopy(BUNDLE)
    new['models']['nominal']=v
    old_m,new_m=build_model(PLAIN),build_model(v)
    # Preserve the clearance of each stored world without injecting angular constraints.
    for rows in new['banks']['nominal'].values():
        for row in rows:
            prev=mujoco.MjData(old_m);prev.qpos[:]=row
            cur=mujoco.MjData(new_m);cur.qpos[:]=row
            row[2]+=float(min(gaps(old_m,prev))-min(gaps(new_m,cur)))
    new['rollout_geometry_source']['rest_attitude']={
        'parent_sha256':sha(PARENT),'fit_record':'20261122_152653',
        'support_rotation_xyz_deg':[correction[0],correction[1],0.],
        'support_z_shift_m':correction[2],
        'meaning':'Effective seated support-plane orientation relative to the reported chassis frame. Board mounting offset and rail orientation have not been measured separately.'}
    p=PARENT.with_name('wheelleg-field-rest-20261122.json')
    raw=(json.dumps(new,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode()
    if p.exists() and p.read_bytes()!=raw:raise ValueError('Existing version differs')
    if not p.exists():p.write_bytes(raw)
    print(p.name,sha(p),correction)
if __name__=='__main__':export()
