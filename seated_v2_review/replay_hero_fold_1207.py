"""Native MuJoCo holdout of the Hero contraction under actual six-channel inputs."""
import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import torch

import full_env
from hero_fold_plant import motoring_envelope, source_axis_speed
from native_model import build_model
from plant import Plant
from wheel_brake_closed_loop import apply_chassis_contact_torsion, apply_wheel_geometry

TUNE = (0, 2, 3, 4, 5)
HELD = tuple(range(6, 12))
VIDEOS = (1, 12)
SIDE_JOINTS = ("rf0_Joint", "rf1_Joint", "r_wheel_Joint",
               "lf0_Joint", "lf1_Joint", "l_wheel_Joint")
LEGS = (0, 1, 3, 4)
AXES = (1, -1)
HERO_UPPER, HERO_LOWER = .21, .25
DT = .002


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def wrap(x):
    return np.arctan2(np.sin(x), np.cos(x))


def angle(vec):
    return np.arctan2(vec[..., 0], -vec[..., 1])


def rmse(a):
    return np.sqrt(np.mean(np.square(a), axis=0))


class Model:
    def __init__(self, spec, calibration, torsion):
        self.spec = spec
        self.model = m = build_model(spec)
        apply_chassis_contact_torsion(m, torsion)
        self.data = mujoco.MjData(m)
        self.work = mujoco.MjData(m)
        self.plant = Plant(spec, calibration, "cpu")
        self.hero_spring = None
        self.end_damping = None
        self.ids = np.array([m.joint(joint).id for joint in SIDE_JOINTS]).reshape(2, 3)
        self.floor = m.geom("floor").id
        self.belly = np.flatnonzero(m.geom_bodyid == m.body("base_link").id)
        self.wheels = np.array([m.geom("right_wheel_0").id, m.geom("left_wheel_0").id])
        self.body = m.body("base_link").id
        self.knee_bounds = np.array([spec["joints"][j]["range"] for j in (1, 4)])
        # Use a local calculation in the same calibrated MuJoCo linkage.
        ref = np.zeros(6)
        ref[[1, 4]] = self.knee_bounds.mean(1)
        upper, lower, axis = self.vectors(ref)
        self.ref = ref
        self.b0 = angle(upper)
        self.bend0 = wrap(angle(lower) - self.b0)
        self.u = np.linalg.norm(upper, axis=-1)
        self.v = np.linalg.norm(lower, axis=-1)
        self.axis_h, self.axis_k = -np.sign(axis[:, :2]).T
        self.steps = round(DT / m.opt.timestep)
        if not np.isclose(self.steps * m.opt.timestep, DT):
            raise ValueError("The Hero command cadence must be an integer number of integration steps")

    def vectors(self, q):
        d = self.work
        d.qpos[:] = np.r_[0., 0., 0., 1., 0., 0., 0., q]
        mujoco.mj_kinematics(self.model, d)
        anchors = d.xanchor[self.ids]
        upper, lower = tuple(np.diff(anchors[:, :, [0, 2]], axis=1).transpose(1, 0, 2))
        return upper, lower, d.xaxis[self.ids, 1].copy()

    def inverse(self, hub, limit=True):
        length = np.linalg.norm(hub, axis=-1)
        cos = (length**2 - self.u**2 - self.v**2) / (2. * self.u * self.v)
        bend = np.arccos(np.clip(cos, -1., 1.)) * np.sign(self.bend0)
        q = np.broadcast_to(self.ref, (len(hub), 6)).copy()
        knee = self.ref[[1, 4]] + (bend - self.bend0) / self.axis_k
        if limit:
            knee = np.clip(knee, *self.knee_bounds.T)
        q[:, (1, 4)] = knee
        bend = self.bend0 + (knee - self.ref[[1, 4]]) * self.axis_k
        offset = np.arctan2(self.v * np.sin(bend), self.u + self.v * np.cos(bend))
        q[:, (0, 3)] += wrap(angle(hub) - self.b0 - offset) / self.axis_h
        return q

    def drives(self, q, axial, polar, wheels):
        # Virtual work in (hip-to-axle distance, polar angle). This analytically
        # differentiates the two-link axle vector using the actual current pose.
        knee = q[[1, 4]]
        bend = self.bend0 + (knee - self.ref[[1, 4]]) * self.axis_k
        denom = self.u**2 + self.v**2 + 2. * self.u * self.v * np.cos(bend)
        dlen = -self.u * self.v * np.sin(bend) / np.sqrt(denom) * self.axis_k
        dpolar = self.v * (self.v + self.u * np.cos(bend)) / denom * self.axis_k
        h = self.axis_h * polar
        k = dlen * axial + dpolar * polar
        q_t = torch.as_tensor(q[None], dtype=torch.float32)
        ratio = self.plant.linkage(q_t).numpy()[0]
        motor_k = np.array(AXES) * ratio * k
        motor_h = np.array(AXES) * h - motor_k
        return np.column_stack((motor_h, motor_k, wheels)).reshape(-1)

    def shaft_rate(self, q, qd):
        bend=self.bend0+(q[[1,4]]-self.ref[[1,4]])*self.axis_k
        radius2=self.u**2+self.v**2+2*self.u*self.v*np.cos(bend)
        length=np.sqrt(radius2)
        dlen=-self.u*self.v*np.sin(bend)/length*self.axis_k
        dtheta=self.v*(self.v+self.u*np.cos(bend))/radius2*self.axis_k
        cos=np.clip((radius2+HERO_UPPER**2-HERO_LOWER**2)/(2*HERO_UPPER*length),-.999,.999)
        sin=np.sqrt(1.-cos**2)
        deriv=-HERO_UPPER*sin-HERO_UPPER**2*sin*cos/np.sqrt(HERO_LOWER**2-(HERO_UPPER*sin)**2)
        return source_axis_speed(*map(torch.as_tensor,(qd[None],dlen,dtheta,self.axis_h,deriv)))

    def gaps(self):
        m, d = self.model, self.data
        geom = np.r_[self.belly, self.wheels]
        sizes = m.geom_size[geom]
        types = m.geom_type[geom]
        axis_z = np.abs(d.geom_xmat[geom, :].reshape(-1,3,3)[:, 2])
        radial = sizes[:, 0]
        sphere = types == int(mujoco.mjtGeom.mjGEOM_SPHERE)
        cyl = types == int(mujoco.mjtGeom.mjGEOM_CYLINDER)
        capsule = types == int(mujoco.mjtGeom.mjGEOM_CAPSULE)
        box = types == int(mujoco.mjtGeom.mjGEOM_BOX)
        ellipsoid = types == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID)
        if not (sphere | cyl | capsule | box | ellipsoid).all():
            raise ValueError("Unsupported geometry in floor clearance")
        depth = np.select((sphere, cyl, capsule, box, ellipsoid),
            (radial, radial*np.sqrt(np.maximum(0.,1.-axis_z[:,2]**2)) + sizes[:,1]*axis_z[:,2],
             radial + sizes[:,1]*axis_z[:,2], (sizes*axis_z).sum(1),
             np.linalg.norm(sizes*axis_z,axis=1)))
        distance = d.geom_xpos[geom,2] - d.geom_xpos[self.floor,2] - depth
        return np.r_[distance[:-2].min(),distance[-2:]]
    def set_start(self, axes, rpy, v, gyro):
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[7:] = axes
        r, p, y = rpy
        rot = np.array([r, -p, -y])
        mujoco.mju_euler2Quat(d.qpos[3:7], rot, "xyz")
        mujoco.mj_kinematics(m, d)
        d.qpos[2] -= self.gaps().min()
        d.qvel[3:6] = gyro * np.array([1., -1., -1.])
        d.qvel[6:] = v
        mujoco.mj_forward(m, d)
        return self.gaps()

    def trace(self):
        m, d = self.model, self.data
        # Call kinematics at the integrated state; MjData contact forces read
        # below correspond to the previous physics substep.
        mujoco.mj_kinematics(m, d)
        rot = d.xmat[self.body].reshape(3, 3)
        a = d.xanchor[self.ids]
        wheels = (a[:, 2] - a[:, 0]) @ rot
        pitch = np.arcsin(np.clip(-rot[2, 0], -1, 1))
        return wheels[:, (0, 2)], pitch, self.gaps()

    def forward(self, token, q, qvel, time, mode, profile=None, online_geometry=False):
        d = self.data
        gaps = self.set_start(q[0], token["rpy"][0, :3], qvel[0], token["rpy"][0, 3:])
        actual = (mode == "feedback")
        src = (token["feedback"] if actual else token["command"]).copy()
        shaft = src.copy()
        if mode == "can_stock_ramp":
            shaft *= (time / 200.).clip(0, 1)[:, None]
        adaptive = mode.startswith("can") and "speed_slope" in profile
        if adaptive and not online_geometry:
            raise ValueError("Speed-dependent torque limits require the simulated axis state")
        if mode.startswith("can") and not adaptive:
            last = np.zeros(6)
            for i in range(len(time)):
                held = np.take_along_axis(shaft, np.maximum(0, i-profile["delay"])[None], 0)[0]
                last = last + profile["alpha"] * (profile["gain"] * held - last)
                src[i] = last
        lift_map = force_law(token["axis"], src)
        recorded = []
        warnings = []
        invalid = 0
        last = np.zeros(6)
        prev = mujoco.get_mju_user_warning()
        mujoco.set_mju_user_warning(warnings.append)
        try:
            for i, (axial, polar, wheels) in enumerate(lift_map):
                # The six Hero inputs are frozen. Only the transmission
                # moment arms are recalculated at each simulated state.
                axle, pitch, gap = self.trace()
                joints = d.qpos[7:].copy()
                recorded.append(np.r_[axle.ravel(), pitch, gap, joints])
                if adaptive:
                    rate=self.shaft_rate(joints,d.qvel[6:])
                    limited=motoring_envelope(torch.as_tensor(shaft[i][None]),rate,
                                              torch.as_tensor(profile["speed_slope"]),
                                              torch.as_tensor(profile["speed_onset"]))
                    shaft[i]=limited[0].numpy()
                    held=shaft[np.maximum(0,i-profile["delay"]),np.arange(6)]
                    last=last+profile["alpha"]*(profile["gain"]*held-last)
                    src[i]=last
                if online_geometry:
                    axial,polar,wheels = hero_forces_at_length(np.linalg.norm(axle,axis=-1),src[i])
                motor = self.drives(joints, axial, polar, wheels)
                x = torch.as_tensor(joints[None], dtype=torch.float32)
                vel = torch.as_tensor(d.qvel[None, 6:], dtype=torch.float32)
                torque = torch.as_tensor(motor[None], dtype=torch.float32)
                effort, exceeded = self.plant.effort(x, vel, torque, include_spring=self.hero_spring is None)
                if self.hero_spring is not None:
                    force_per_m, damping = self.hero_spring
                    bend = self.bend0 + (joints[[1,4]]-self.ref[[1,4]]) * self.axis_k
                    length = np.sqrt(self.u**2 + self.v**2 + 2*self.u*self.v*np.cos(bend))
                    derivative = -self.u*self.v*np.sin(bend)/length*self.axis_k
                    effort[0,[1,4]] += torch.tensor(derivative * (force_per_m*length
                        - damping*derivative*d.qvel[[7,10]]), dtype=effort.dtype)
                if self.end_damping is not None:
                    angle = np.abs(joints[[1,4]])
                    coefficient = np.zeros(2)
                    for onset,width,maximum in np.atleast_2d(self.end_damping):
                        activation = np.clip((angle-onset)/width,0.,1.)
                        coefficient += maximum * activation**2*(3.-2.*activation)
                    knee_rate = d.qvel[[7,10]]
                    # Dissipation here is a symmetric depth-dependent
                    # alternative, never a constant motor drag.
                    effort[0,[1,4]] -= torch.tensor(
                        coefficient*knee_rate,dtype=effort.dtype)
                invalid += int(exceeded.item())
                d.qfrc_applied[6:] = effort.numpy()[0]
                if i + 1 < len(time):
                    mujoco.mj_step(self.model, d, nstep=self.steps)
        finally:
            mujoco.set_mju_user_warning(prev)
        if warnings or not np.isfinite(recorded).all():
            raise ArithmeticError(f"Invalid roll-out: {warnings[:4]}")
        return np.asarray(recorded), gaps, invalid


def hero_forces_at_length(length, torque):
    # Invert the Hero linkage at the SIMULATED length. The logged six
    # currents stay the only time-varying actuation input.
    length = np.clip(length, abs(HERO_LOWER-HERO_UPPER)+.005, HERO_LOWER+HERO_UPPER-.001)
    c = np.clip((length**2+HERO_UPPER**2-HERO_LOWER**2)/(2*HERO_UPPER*length),-.999,.999)
    s = np.sqrt(1-c*c)
    derivative = -HERO_UPPER*s - HERO_UPPER**2*s*c/np.sqrt(HERO_LOWER**2-(HERO_UPPER*s)**2)
    front,back = torque[[2,0]],torque[[3,1]]
    return (back-front)/derivative, -(front+back), -torque[[5,4]]

def force_law(axes, torque):
    # Axis measurements and torques have already been put in the Hero
    # firmware sign convention. Reverse the angle and sides for board-field.
    front = axes[:, (2, 0)]
    back = axes[:, (3, 1)]
    half = .5 * ((back-front) % (2*np.pi))
    sin, cos = np.sin(half), np.cos(half)
    d_length = -HERO_UPPER*sin - HERO_UPPER**2*sin*cos / np.sqrt(HERO_LOWER**2 - (HERO_UPPER*sin)**2)
    if (abs(d_length) < .04).any():
        raise ValueError("Hero actuator mapping too close to leg-length singularity")
    f, b = torque[:, (2, 0)], torque[:, (3, 1)]
    axial = (b - f) / d_length
    polar = -(f + b)
    wheel = -torque[:, (5, 4)]
    # Verify energy conjugacy against both measured front/rear motor axes.
    # d(theta_sim)/d[q_front,q_back] = [-.5,-.5].
    np.testing.assert_allclose(-.5*polar - .5*d_length*axial, f, atol=1.e-7)
    np.testing.assert_allclose(-.5*polar + .5*d_length*axial, b, atol=1.e-7)
    return zip(axial, polar, wheel, strict=True)


def archived_case(data, i, end):
    def get(name):
        return data[f"run{i:02d}_{name}"]
    time = np.arange(0., end + .01, 2.)
    base = get("time")
    def linear(a):
        return np.stack([np.interp(time, base, x) for x in a.T], axis=1)
    def held(values, clock):
        result = []
        for x, t in zip(values.T, clock.T):
            ids = np.searchsorted(t, time * 1000., side="right") - 1
            result.append(x[ids.clip(0)])
        return np.stack(result, axis=1)
    # Fit only the prefix; neither CAN nor current is reconstructed from the
    # outcome. Shift both hardware clocks by the same measured TX origin.
    return time, dict(hub=linear(get("local")[:, ::-1].reshape(-1, 4)).reshape(-1,2,2),
                      rpy=linear(get("imu")), axis=linear(get("axis")),
                      command=held(get("cmd"), get("tx_us")),
                      feedback=held(get("current_torque"), get("rx_us")))


def actuator_profile(bundle, fit=None):
    # Convert from board-field motor order to Hero source motor order before
    # virtual-work conversion: LF, LB, RF, RB, LW, RW.
    if fit is None:
        order = [3,4,0,1,5,2]
        data = bundle["motor_response"]
        tau = np.asarray(data["time_constant_s"])[order]
        delay = np.asarray(data["delay_steps"])[order]
        gain = np.ones(6)
    else:
        axes = ("LF","LB","RF","RB","LW","RW")
        tau = np.array([fit[k]["response_tau_ms"] for k in axes]) / 1000.
        delay = np.array([round(fit[k]["delay_ms"]/2.) for k in axes])
        gain = np.array([fit[k]["gain"] for k in axes])
    return dict(alpha=-np.expm1(-DT/tau.clip(1.e-8)), delay=delay, gain=gain)


def compare(time, real, pred, start_gaps, invalid):
    measured, predicted = real["hub"], pred[:, :4].reshape(-1, 2, 2)
    err = 1000 * (predicted - measured)
    distance = np.linalg.norm(err, axis=-1)
    events = {}
    for length in (.32, .28, .255, .23, .20):
        def arrive(trace):
            rows = np.flatnonzero(np.linalg.norm(trace, axis=-1).max(1) <= length)
            return None if not len(rows) else float(time[rows[0]])
        events[str(round(length*1000))] = [arrive(measured),arrive(predicted)]
    over = np.flatnonzero((distance.max(1) > 30.)[:-4] &
        np.logical_and.reduce([(distance.max(1) > 30.)[i:i+len(time)-4] for i in range(1,5)]))
    return dict(axle_rmse_mm=rmse(distance).tolist(), xz_rmse_mm=rmse(err).tolist(),
                rotate_rmse_mm=rmse(distance[time<=220]).tolist(),
                contract_rmse_mm=rmse(distance[time>220]).tolist(),
                pitch_rmse_deg=float(rmse(np.rad2deg(pred[:, 4]+real["rpy"][:, 1]))),
                start_gaps_mm=(1000*start_gaps).tolist(), spring_invalid_steps=invalid,
                first_persistent_30mm_ms=None if not len(over) else float(time[over[0]]),
                reach_time_measured_sim_ms=events,
                final_leg_real_mm=(np.linalg.norm(measured[-1], axis=-1)*1000).tolist(),
                final_leg_sim_mm=(np.linalg.norm(predicted[-1], axis=-1)*1000).tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    raw = a.inputs/"wheel_plant.json"
    plant_cfg = read(raw)
    bundle = read(full_env.BUNDLE)
    spec = apply_wheel_geometry(deepcopy(bundle["models"]["nominal"]), plant_cfg)
    torque_estimates = read(a.reference/"measured_prefix.json")
    prefix = np.load(a.reference/"measured_prefix.npz")
    native = Model(spec, bundle["calibration"], plant_cfg["field_mechanics"].get("chassis_torsional_friction_m"))
    stock = actuator_profile(bundle)
    fit = actuator_profile(bundle, torque_estimates["can_response"])
    row_ids = [*TUNE, *HELD, *VIDEOS]
    report, data = {}, {}
    for i in row_ids:
        if i == 12:
            capture = torque_estimates["left_video_case"]
        else:
            capture = torque_estimates["train" if i < 6 else "held"][i % 6]
        time, case = archived_case(prefix, i, capture["balance_ms"])
        q = native.inverse(case["hub"])
        q_free = native.inverse(case["hub"], limit=False)
        q[:, (2,5)] = -(case["axis"][:, (5,4)] - case["axis"][0,(5,4)])
        qvel = np.gradient(q, DT, axis=0)
        qvel[0] = 0.
        direct_fk = np.array([sum(native.vectors(a)[:2]) for a in q])
        free_fk = np.array([sum(native.vectors(a)[:2]) for a in q_free])
        err = np.linalg.norm(direct_fk-case["hub"], axis=-1)
        free_err = np.linalg.norm(free_fk-case["hub"], axis=-1)
        item = dict(case=capture["path"], end_ms=float(time[-1]), same_pose_geometry_rmse_mm=(1000*rmse(err)).tolist(),
                    unrestricted_geometry_rmse_mm=(1000*rmse(free_err)).tolist(),
                    unrestricted_knee_mirror_max_rad=float(np.abs(q_free[:, (1,4)]).max()),
                    current_knee_bounds_rad=native.knee_bounds.tolist(), comparisons={})
        data[f"time_{i:02d}"] = time
        data[f"real_{i:02d}"] = case["hub"]
        for mode, profile in (("can_stock_ramp", stock), ("can_no_extra_ramp", stock),
                              ("can_hero_response", fit), ("feedback", None),
                              ("can_online_geometry", fit), ("feedback_online_geometry", None)):
            branch = mode.replace("_online_geometry", "")
            if branch == "can":
                branch = "can_hero_response"
            pred, gaps, invalid = native.forward(case, q, qvel, time, branch, profile,
                                                online_geometry=mode.endswith("online_geometry"))
            item["comparisons"][mode] = compare(time, case, pred, gaps, invalid)
            data[f"{mode}_{i:02d}"] = pred
        report[str(i)] = item
        print(i, [round(np.mean(v["axle_rmse_mm"]),1) for v in item["comparisons"].values()],
              "same-pose", np.round(item["same_pose_geometry_rmse_mm"],1).tolist(), flush=True)
    np.savez_compressed(a.out/"native_trace.npz", **data)
    write(a.out/"native_report.json", dict(baseline_sha=hashlib.sha256(raw.read_bytes()).hexdigest(),
          tune=TUNE, held=HELD, video=VIDEOS, axle_order=["R","L"], runs=report))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        main()







