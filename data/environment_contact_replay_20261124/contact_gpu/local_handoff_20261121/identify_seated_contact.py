"""Identify which contact hypotheses can explain pitch and wheel motion simultaneously."""
from calibrate_seated_field import *
import itertools
out=HERE/"runs/field_calibration_20261122"
s=read(out/"results.json");bundle=read(BASE); original=bundle["models"]["nominal"]
spec=hip_geometry(original,np.deg2rad(s["hip_effective_offsets_deg"]))
first,second=dataset(CHECK),dataset(FIT)
def model(par):
    v=deepcopy(spec)
    length,offset,com_x,com_z,wheel_mu,drag=par
    body=v["bodies"][0]
    for rail in body["geoms"]:
        rail["pos"][0]+=offset
        rail["size"][0]=length
    body["com"][0]+=com_x
    body["com"][2]+=com_z
    # MuJoCo combines horizontal friction with max() for the two surfaces.
    v["floor_friction"]=min(v["floor_friction"],wheel_mu)
    for body in v["bodies"]:
        if "wheel" in body["name"]:
            for g in body["geoms"]: g["friction"][0]=wheel_mu
    v["knee_breakaway_nm"]=drag
    return v
def score(a):
    return float(.4*np.mean(a["early"]["joint_rmse"])+.65*a["pitch_rmse"]+.55*np.mean(a["wheel_rmse"])+.6*a["gyro_rmse"]+np.mean(abs(np.array(a["high"]["knee_span"])-a["high"]["field_span"])))
def assess(pars):
    result=[]
    for par in pars:
        v=model(par); a=simulate(v,bundle,second)
        result.append(dict(par=list(par),score=score(a),fit=a))
    return result
def summarize(items):
    for row in items[:3]:
        a=row["fit"]
        print("TEST",row["par"],round(row["score"],2),np.round(a["high"]["knee_span"],1),np.round(a["wheel_rmse"],1),round(a["pitch_rmse"],1),round(a["peak_gyro"],1),flush=True)
if __name__=="__main__":
    items=assess(itertools.product((.10,.16),(-.05,0,.05),(-.04,.0,.04),(.0,.055),(.22,.75),(6.,)))
    items.sort(key=lambda a:a["score"]);summarize(items)
    allrows=items.copy()
    for row in items[:2]:
        length,offset,x,z,mu,drag=row["par"]
        allrows+=assess(itertools.product((length,),[offset-.015,offset+.015],(x,),[z],(max(.08,mu-.12),mu+.14),(4.,8.)))
    allrows.sort(key=lambda a:a["score"]);summarize(allrows)
    for row in allrows[:4]:
        v=model(row["par"])
        row["check"]=simulate(v,bundle,first)
        row["command"]=simulate(v,bundle,second,kind="command")
        row["settle"]=[simulate(v,bundle,t,rest_ms=1020) for t in (first,second)]
    (out/"contact_search.json").write_text(json.dumps(allrows,allow_nan=False))
