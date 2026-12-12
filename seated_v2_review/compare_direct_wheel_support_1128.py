"""Cross-check free 1:1 dynamics against visible tyre heights and bilateral field geometry."""
import json
from itertools import product

import mujoco
import numpy as np
import torch

from calibrate_supported_knee import audit, replay
from check_direct_rim_1128 import camera
from compare_right_wheel_video import sample
from contact_replay import build_model
from measure_wheel_clearance_1128 import fit_center
from reconstruct_two_wheel_heights_1128 import geom_trace, tilt
from register_support_camera_1128 import CENTRE, OUT, body_quaternions, camera_basis, link_angles
from replay_m3508_direct_1128 import CHECK, DEFAULT, FIT, build_profile, load_profile, prepare, read_capture


def left_edge(image, centre, omit_bottom):
    # On the left clip the shank masks the upper-left arc. Use the outer dark-to-floor
    # edge along the other rays, allowing for a visibly narrow, oblique tyre silhouette.
    degrees = np.arange(-90, 216, 2)
    rays = np.column_stack((np.cos(np.radians(degrees)), np.sin(np.radians(degrees))))
    radii = np.arange(19., 62., .5)
    xy = centre + rays[:, None] * radii[None, :, None]
    intensity = sample(image, xy[:, :, 0], xy[:, :, 1])
    contrast = intensity[:, 6:] - intensity[:, :-6]
    valid = (intensity[:, :-6] < 115) & (intensity[:, 6:] > 95) & (contrast > 32)
    # Reject bright wheel cut-outs by checking that the next 5 px remain outside.
    valid[:, :-10] &= intensity[:, 16:] > 95
    valid[:, -10:] = False
    edge = np.where(valid, contrast, -1).argmax(1)
    ok = valid.any(1)
    points = xy[np.arange(len(degrees)), edge + 3] - CENTRE
    lines = []
    for theta in np.arange(-76, 201, 4):
        if omit_bottom and 60 <= theta <= 120:
            continue
        mask = ok & (abs(degrees - theta) <= 22)
        if mask.sum() < 6:
            continue
        normal = np.array([np.cos(np.radians(theta)), np.sin(np.radians(theta))])
        lines.append([*normal, np.quantile(points[mask] @ normal, .9)])
    if len(lines) < 18:
        raise ValueError("Insufficient left tyre silhouette")
    return np.array(lines)


def camera_shift(images):
    # Four stationary floor/background patches in this particular left view.
    patches = [(130, 408), (764, 462), (739, 343), (71, 195)]
    shifts = []
    for frame in images:
        observed = []
        for x, y in patches:
            ref = images[0, y:y+22, x:x+22].astype(float)
            region = frame[y-5:y+27, x-5:x+27].astype(float)
            scores = np.mean((np.lib.stride_tricks.sliding_window_view(region, (22, 22))-ref)**2, axis=(-2,-1))
            dy, dx = np.unravel_index(scores.argmin(), scores.shape)
            observed.append([dx-5, dy-5])
        shifts.append(np.median(observed, axis=0))
    return np.array(shifts)


def synthetic_left(image, centre, basis, axis, focal):
    """Translate one observed patch in camera coordinates, keeping its true pixel texture."""
    width, radius = .0075, .0575
    yy, xx = np.mgrid[210:390, 630:835]
    xy = np.stack([xx,yy],axis=-1)
    references = {omit:fit_center(left_edge(image, centre, omit), focal, basis@axis, radius, width)[0]
                  for omit in (False,True)}
    depth = references[False][2]
    output = []
    for height, dy in ((0.,.020),(.005,0.),(.015,-.020),(.015,.020)):
        delta = basis@np.array([.012,dy,height])
        scale = depth/(depth+delta[2])
        offset = CENTRE+focal*delta[:2]/(depth+delta[2])
        source = (xy-offset)/scale+CENTRE
        test = image.copy()
        test[yy,xx] = sample(image,source[...,0],source[...,1])
        seed = (centre-CENTRE)*scale+offset
        recovered = []
        for omit, ref in references.items():
            moved,_ = fit_center(left_edge(test,seed,omit),focal,basis@axis,radius,width)
            recovered.append(float(1000*((moved-ref)@basis)[2]))
        output.append(dict(input_z_mm=1000*height,input_depth_world_mm=1000*dy,recovered_mm=recovered))
    return output


def left_observations(hw, datums):
    _, pts, images, centres, _, _, _, origin, *_ = camera("left", np.arange(1))
    # Require the complete +/- one frame clock bracket to lie in the capture.
    count = np.count_nonzero(1000*(pts-origin+1/60) <= hw["ms"][-1])
    pts, images, centres = pts[:count], images[:count], centres[:count]
    shifts = camera_shift(images)
    axes = np.array([audit.rotation(q)[:, 1] for q in body_quaternions(hw)]) * [-1, -1, 1]
    edges = {}
    for omit in (False, True):
        edges[omit] = []
        for img, c, drift in zip(images, centres, shifts):
            line = left_edge(img, c, omit)
            line[:, 2] -= line[:, :2] @ drift
            edges[omit].append(line)
    variants = datums["camera"]["left"]["trials"]
    cutoff = np.quantile([r["body_held_px"] for r in variants], .25)
    rows, checks = [], {}
    for cfg in variants:
        if cfg["body_held_px"] > cutoff:
            continue
        basis = camera_basis(np.radians(cfg["camera_deg"]))
        ms = 1000*(pts-origin-cfg["shift"]/60)
        axle = np.array([np.interp(ms, hw["ms"], a) for a in axes.T]).T
        axle /= np.linalg.norm(axle, axis=1)[:, None]
        if cfg["focal"] not in checks:
            checks[cfg["focal"]] = synthetic_left(images[0],centres[0],basis,axle[0],cfg["focal"])
        for width, omit in product((.0075, .013), (False, True)):
            fits = [fit_center(line, cfg["focal"], basis@axis, .0575, width)
                    for line, axis in zip(edges[omit], axle)]
            z = (np.array([v[0] for v in fits])@basis)[:,2]
            z -= width*abs(axle[:,2])+.0575*np.sqrt(np.maximum(0., 1.-axle[:,2]**2))
            rows.append(dict(ms=ms.tolist(), frame0_relative_mm=(1000*(z-z[0])).tolist(),
                             median_edge_residual_px=float(np.median([v[1] for v in fits]))))
    return rows, np.max(abs(shifts), axis=0).tolist(), checks


def wheel_bottoms(model, sim):
    d = mujoco.MjData(model)
    ids = [model.geom(f"{side}_wheel_0").id for side in ("right", "left")]
    result = []
    for q in sim["link_qpos"]:
        d.qpos[:] = q
        mujoco.mj_kinematics(model, d)
        axle = d.geom_xmat[ids, 8]
        result.append(d.geom_xpos[ids, 2] - abs(axle)*model.geom_size[ids, 1]
                      - np.sqrt(np.clip(1.-axle**2, 0, 1))*model.geom_size[ids, 0])
    return 1000*np.array(result)


def range_at(values):
    return np.round(np.quantile(values, [0., .5, 1.], axis=0), 3).tolist()


def field_shapes(model, hw, bundle, datums):
    offset = [np.zeros(6), np.asarray(datums["checks"]["photo_and_seat"]["offset_deg"])]
    r, l = [datums["camera"][s]["summary"]["angle_quantiles_deg"] for s in ("right", "left")]
    offset.extend(np.array(a+[0]+b+[0]) for a,b in product(r, l))
    d = mujoco.MjData(model)
    quats = body_quaternions(hw)
    shapes = []
    for q, off, roll in product((hw["q"], link_angles(hw, bundle)), offset, (-2., 0., 2.)):
        z = geom_trace(model, d, tilt(quats,np.radians(roll)), q+np.radians(off))
        shapes.append(z)
    return np.array(shapes)


def first_sustained(ms, mask, width_ms):
    step = int(ms[1]-ms[0])
    # N samples span (N-1) intervals.
    count = int(np.ceil(width_ms/step))+1
    at = np.flatnonzero(np.convolve(mask.astype(int), np.ones(count, dtype=int), "valid") == count)
    return int(ms[at[0]]) if len(at) else None


def trial(tag, hw, bundle, datums):
    model = build_model(bundle["models"]["nominal"])
    sim = replay(bundle, hw, feedback=True, contact=True)
    z = field_shapes(model, hw, bundle, datums)
    close = np.max(abs(z[:,0,:]), axis=1)
    fz = sim["fz"][:,3:5]
    t = hw["ms"]
    sim_z = wheel_bottoms(model, sim)
    knee_err = np.degrees(sim["q"][:,[1,4]]-hw["q"][:,[1,4]])
    starts = {name:first_sustained(t, abs(knee_err[:,i])>3., 10)
              for i,name in enumerate(("right_knee_gt3deg","left_knee_gt3deg"))}
    starts["pitch_gt3deg"] = first_sustained(t, abs(sim["h723_pitch_deg"]-hw["pitch"])>3., 10)
    thresholds = {}
    for tol in (2., 5., 10.):
        good = z[close<=tol]
        if not len(good):
            continue
        # No ground-force inference from low/negative gaps. Any reliable positive gap
        # above a nonpenetrating part is a necessary lower bound on true floor clearance.
        left_above = np.maximum(good[:,:,1],good[:,:,2]).min(axis=0)
        thresholds[tol] = dict(n=len(good), earliest_all_left_above_other_parts_by_5mm=first_sustained(t,left_above>5,10),
                               earliest_all_left_above_other_parts_by_10mm=first_sustained(t,left_above>10,10))
    if tag == FIT:
        obs, drift, checks = left_observations(hw, datums)
    else:
        obs, drift, checks = None, None, None
    windows = []
    for a in range(0, int(t[-1]), 50):
        b = min(a+50,int(t[-1]))
        use = (t >= a)&(t < b)
        force = (sim["t_force"] >= a)&(sim["t_force"] < b)
        rows = z[close<=5][:,use]
        lower = np.maximum(rows[:,:,1],rows[:,:,2]) if len(rows) else None
        item = dict(ms=[a,b], sim_wheel_mean_N=fz[force].mean(0).round(3).tolist(),
                    sim_wheel_ge5N_fraction=(fz[force]>=5.).mean(0).round(3).tolist(),
                    sim_bottom_mm=range_at(sim_z[use]), knee_R_L_mean_abs_err_deg=abs(knee_err[use]).mean(0).round(3).tolist(),
                    field_left_unilateral_lower_bound_mm=range_at(lower.min(1)) if lower is not None else None)
        if len(rows):
            item["field_R_minus_body_L_minus_body_L_minus_R_mm"] = [
                rows.min(axis=(0,1)).round(2).tolist(), rows.max(axis=(0,1)).round(2).tolist()]
        if obs:
            mid = (a+b)/2
            if all(r["ms"][0]<=mid<=r["ms"][-1] for r in obs):
                est = [np.interp(mid, r["ms"], r["frame0_relative_mm"]) for r in obs]
                pred = [np.interp(mid,t,sim_z[:,1])-np.interp(r["ms"][0],t,sim_z[:,1]) for r in obs]
                item.update(left_image_midpoint_change_mm=range_at(est), sim_left_matched_change_mm=range_at(pred))
        windows.append(item)
    return dict(sha256=hw["trace_sha"], first_sustained_error_ms=starts, shape_screen=thresholds,
                sim_order=["right","left"], windows=windows, left_image_variants=obs,
                left_synthetic_calibration=checks, max_background_pixel_shift=drift)


def main():
    cfg = json.loads((OUT/"m3508_direct_profile.json").read_bytes())
    p = build_profile(json.loads(DEFAULT.read_bytes()),cfg)
    scale = json.loads((OUT/"m3508_visible_slow_arcs.json").read_bytes())["archive_angle_divisor"]
    datum = json.loads((OUT/"optical_joint_datums.json").read_bytes())
    results = {}
    for tag in (FIT, CHECK):
        hw = prepare(read_capture(tag),cfg["shaft_kt_nm_per_a"],archive_angle_divisor=scale)
        with load_profile(p) as bundle:
            results[tag] = trial(tag, hw, bundle, datum)
        r = results[tag]
        print(tag,r["first_sustained_error_ms"],r["shape_screen"],flush=True)
        for w in r["windows"]:
            print(w["ms"],"R/L N",w["sim_wheel_mean_N"],"field left bound",w["field_left_unilateral_lower_bound_mm"],
                  "film",w.get("left_image_midpoint_change_mm"),"sim",w.get("sim_left_matched_change_mm"),flush=True)
    out = dict(mechanical_ratio=1, description="Native measured-current replay. Simulated contact loads, field geometry only. Left film displacement is relative to its first recorded frame, already in motion.",
               envelope="Ranges cover tested camera/geometry alternatives. They are not statistical confidence bounds.",
               trials=results)
    (OUT/"m3508_support_timing.json").write_text(json.dumps(out,allow_nan=False)+"\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        main()
