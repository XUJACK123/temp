"""Build the site geometry from the two November 22 starts and verify other starts."""
from calibrate_seated_field import *
import sys
out=HERE/"runs/field_calibration_20261122"
if sha(BASE)!="9405092be87092273e4bfbac727ac247be794ba86f0592776819cb84e7faaad1":
    raise ValueError("Unexpected source geometry")
bundle=read(BASE); base=bundle["models"]["nominal"]
poses=[dataset(CHECK)[0],dataset(FIT)[0]]
third=read(FIELD/"supported_getup_field_20261119_200319"/"episode.json")["samples"][0]
fit_poses=[*poses,third]
def rel(x):
    m=build_model(hip_geometry(base,x))
    sep=[gaps(m,seated(m,p)) for p in fit_poses]
    errors=np.array([g[1:]-g[0] for g in sep])
    return .5*(errors.min(axis=0)+errors.max(axis=0))
x=np.zeros(2)
for _ in range(8):
    y=rel(x)
    if max(abs(y))<1.e-10:break
    h=1.e-5
    x-=np.linalg.solve(np.column_stack([(rel(x+step)-y)/h for step in h*np.eye(2)]),y)
new=hip_geometry(base,x)
model=build_model(new);old_model=build_model(base)
def floor_gaps(model,q):
    d=mujoco.MjData(model);d.qpos[:]=q
    return gaps(model,d)
def reproject(q):
    state=np.array(q); state[2]+=min(floor_gaps(old_model,q))-min(floor_gaps(model,q));return state.tolist()
banks=bundle["banks"]["nominal"]
for stage in ("balance","recovery"):
    banks[stage]=[reproject(row) for row in banks[stage]]
banks["seated"]=[seated(model,v).qpos.tolist() for v in poses]
bundle["models"]["nominal"]=new
bundle["rollout_geometry_source"]={"parent_sha256":sha(BASE),"calibration":"Two November 22 and November 19 200319 measured start orientations and encoders with belly and rear wheels grounded; effective hip geometry offsets, no measured motor zeros changed.","hip_effective_offsets_deg":np.rad2deg(x).tolist(),"seated_bank":["20261122_152130","20261122_152653"],"support":"Operator reports anti-tip support slack throughout both attempts; no fixture wrench in this calibration.","dynamic_status":"Nominal dynamic parameters retained; axle resistance and transient actuator matching remain experimental."}
target=BASE.with_name("wheelleg-field-seat-20261122.json")
target.write_text(json.dumps(bundle,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n",encoding="utf-8")
verification={}
for day,tail,p in [("22",CHECK,poses[0]),("22",FIT,poses[1])]+[("19",t,read(FIELD/("supported_getup_field_20261119_"+t)/"episode.json")["samples"][0]) for t in ("195423","200319")]:
    before=static(base,p);after=static(new,p)
    verification[day+"_"+tail]={"before_mm":before.tolist(),"after_mm":after.tolist(),"spread_mm":float(np.ptp(after)),"role":"fit" if day=="22" or tail=="200319" else "check_only"}
for tail in [CHECK,FIT]:
    m=simulate(new,bundle,dataset(tail),rest_ms=1020)
    verification["22_"+tail]["after_settle_mm"]=m["initial_gaps"]
    verification["22_"+tail]["hip_knee_settle_drift_deg"]=[m["initial_pose_drift_deg"][i] for i in (0,1,3,4)]
result={"bundle":target.name,"sha256":sha(target),"offsets_deg":np.rad2deg(x).tolist(),"geometry":verification}
(out/"field_geometry.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
print(json.dumps(result,indent=2))
