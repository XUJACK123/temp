"""Shared wheel traction that falls with contact slip; compare with held-constant friction."""
import itertools
import json
import multiprocessing
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import torch

from calibrate_supported_knee import audit, load_dense, replay
from fit_guide_and_spring_1128 import older_cases
from fit_wheel_response_1128 import video_windows
from register_support_camera_1128 import OUT
from screen_wheel_support_1128 import compare, until


def simulate(bundle,hw,params,current=True,trace=False,load_grip=None,grip_response_s=0.):
    sliding,transition = params
    # A new callback closure per episode keeps static restarts independent.
    native = mujoco.mj_step
    saved = None
    rows = []
    preceding_load = np.zeros(2)
    wrench = np.zeros(6)
    previous_grip = None
    def step(m,d,nstep=1):
        nonlocal saved, previous_grip
        if saved is None:
            ids = np.array([m.geom(side+"_wheel_0").id for side in ("right","left")])
            peak = m.geom_friction[ids,0].copy()
            assert m.geom("floor").id == 0 and min(peak) >= sliding >= m.geom_friction[0,0]
            saved = ids, peak
            previous_grip = peak.copy()
        ids,peak = saved
        for _ in range(nstep):
            effective_peak = peak
            if load_grip is not None:
                low, start_n, end_n = load_grip
                fraction = np.clip((preceding_load-start_n)/(end_n-start_n), 0., 1.)
                smooth = fraction*fraction*(3-2*fraction)
                effective_peak = low+(peak-low)*smooth
            # A constant friction control follows exactly the original numerical path.
            if transition > 0 and np.any(effective_peak != sliding):
                mujoco.mj_kinematics(m,d)
                mujoco.mj_comPos(m,d)
                slip = []
                for gid in ids:
                    axis = d.geom_xmat[gid].reshape(3,3)[:,2]
                    radial = np.array([0.,0.,-1.])+axis*axis[2]
                    radial /= np.linalg.norm(radial)
                    pt = d.geom_xpos[gid]+m.geom_size[gid,0]*radial
                    # The finite cylinder rests on its lower rim if cambered.
                    pt -= np.sign(axis[2])*m.geom_size[gid,1]*axis
                    jac = np.zeros((3,m.nv))
                    mujoco.mj_jac(m,d,jac,None,pt,m.geom_bodyid[gid])
                    vel = jac@d.qvel
                    slip.append(float(np.linalg.norm(vel[:2])))
                coeff = sliding+(effective_peak-sliding)*np.exp(-(np.asarray(slip)/transition)**2)
            else:
                coeff = np.full(2,sliding)
            if grip_response_s > 0.:
                fraction = -np.expm1(-m.opt.timestep / grip_response_s)
                previous_grip += fraction * (coeff - previous_grip)
                coeff = previous_grip
            m.geom_friction[ids,0] = coeff
            if trace:
                rows.append([d.time,*coeff])
            native(m,d)
            if load_grip is not None:
                preceding_load.fill(0.)
                for j, pair in enumerate(d.contact):
                    if pair.efc_address < 0 or pair.geom1 != 0:
                        continue
                    index = np.flatnonzero(ids==pair.geom2)
                    if len(index):
                        mujoco.mj_contactForce(m,d,j,wrench)
                        preceding_load[index[0]] += abs(pair.frame.reshape(3,3)[:,2] @ wrench[:3])
    with patch.object(mujoco,"mj_step",step):
        sim = replay(bundle,hw,feedback=current,contact=trace)
    if trace:
        history = np.array(rows)
        sim["mu_percentiles"] = np.percentile(history[:,1:],(10,50,90),axis=0).tolist()
    return sim


def features(row):
    return np.r_[row["rms"],row["knee_abs_error"]]


def trial(params):
    sim = simulate(BASE,FIRST,params)
    row = compare(FIRST,sim)
    return dict(params=params,score=float(np.mean(features(row)/SCALE)),**row)


def main():
    global BASE,FIRST,SCALE
    BASE = json.loads(audit.MODEL.read_bytes())
    FIRST = until(load_dense("222642"),524)
    ref = replay(BASE,FIRST,feedback=True)
    check = simulate(BASE,FIRST,(.75,.1))
    for k in ("q","pitch"):
        np.testing.assert_allclose(check[k],ref[k],atol=1e-7,rtol=0)
    SCALE = np.maximum(features(compare(FIRST,ref)),[1]*7+[3]*2)
    grid = list(itertools.product((.08,.2,.4),(.04,.15,.45,1.0)))
    controls = [(x,0.) for x in (.08,.2,.4,.75)]
    with multiprocessing.get_context("fork").Pool(4) as pool:
        results = pool.map(trial,grid+controls)
    selected = min((r for r in results if r["params"] in grid and not r["spring_excursions"]),key=lambda r:r["score"])
    const = min((r for r in results if r["params"] in controls and not r["spring_excursions"]),key=lambda r:r["score"])
    hw = load_dense("223449")
    second = {}
    for name,pars in (("v2",(.75,0.)),("dynamic",selected["params"]),("constant",const["params"])):
        sim = simulate(BASE,hw,pars,trace=True)
        row = compare(until(hw,524),{**sim,"q":sim["q"][:263],"pitch":sim["pitch"][:263]})
        row.update(windows=video_windows(BASE,hw,sim),mu_percentiles=sim["mu_percentiles"],params=pars)
        history = {}
        for tag,h in older_cases():
            s = simulate(BASE,h,pars,current=False)
            delta = np.degrees((s["q"]-s["q"][0])-(h["q"]-h["q"][0]))
            err = np.c_[delta[:,[0,1,3,4]],s["pitch"]-h["pitch"],delta[:,[2,5]]]
            history[tag] = np.sqrt(np.mean(err**2,axis=0)).tolist()
        row["archive_rmse_deg"] = history
        row["archive_mean_deg"] = np.mean(list(history.values()),axis=0).tolist()
        second[name] = row
        print(name,pars,"RK LK",np.round(row["knee"],2),"pitch/right wheel",np.round(row["rms"][4:6],2),flush=True)
    result=dict(hypothesis="Shared isotropic tyre friction versus horizontal contact-point slip speed in m/s",
                selection_axes=["RH","RK","LH","LK","pitch","RW","LW","RK travel","LK travel"],
                fit_sha=FIRST["trace_sha"],check_sha=hw["trace_sha"],fit=results,selected=selected["params"],
                constant_control=const["params"],second=second)
    (OUT/"speed_dependent_tyre.json").write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        main()
