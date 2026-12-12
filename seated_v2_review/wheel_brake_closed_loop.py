"""Install the measured wheel-plant candidates in the frozen standing evaluator."""

import hashlib
import json
from copy import deepcopy

import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

import full_env


WHEELS = (2, 5)
SIDES = ("right", "left")


def knee_loaded_fraction(motor, knee_gate_nm):
    low, high = knee_gate_nm
    return ((motor[:, 1] - low) / (high - low)).clamp(0., 1.)


def positive_hip_speed_band(loaded):
    band = loaded.get("hip_positive_speed_full_rad_s")
    if band is not None and (not np.isfinite(band) or band <= 0.):
        raise ValueError("Positive right-hip speed band must be finite and greater than zero")
    return band


def hip_damping_fraction(knee_fraction, hip_speed, band):
    # Evaluate the link velocity at the same 2 ms update as the applied knee torque.
    if band is None:
        return knee_fraction
    return knee_fraction * (hip_speed / band).clamp(0., 1.)


def right_forward_load_bonus(wheel_torque, low_gain, gain_scale, knee_fraction, onset_a=1.6):
    return (wheel_torque - onset_a * low_gain).clamp_min(0.) * (gain_scale - 1.) * knee_fraction


def field_motor_response(profile, config):
    """Allow a frozen field plant to separate right-hip drive delay from the CAN feedback fit."""
    steps = config.get("right_hip_drive_delay_steps")
    if steps is None:
        return profile
    if type(steps) is not int or steps < 0:
        raise ValueError("Right-hip drive delay must be a nonnegative number of actuator updates")
    delays = list(profile["delay_steps"])
    delays[0] = steps
    return dict(profile, delay_steps=delays)


def compressed_spring_profile(values):
    if values is None:
        return None
    if len(values) not in (3, 5):
        raise ValueError("Compressed-spring correction expects three values and an optional recovery band")
    onset, full, scale, *recovery = map(float, values)
    if not np.isfinite([onset, full, scale, *recovery]).all() or not (0. < onset < full and 0. < scale <= 1.):
        raise ValueError("Compressed-spring correction requires increasing angles and a positive scale at most one")
    if recovery and not (full <= recovery[0] < recovery[1]):
        raise ValueError("The recovery band must follow the compressed-spring ramp")
    return onset, full, scale, tuple(recovery)


def knee_spring_correction(plant, q, qd, profile, *, side):
    onset, full, scale, recovery = profile
    bend = -q[:, plant.knees[side]] * plant.sign[side]
    fraction = ((bend - onset) / (full - onset)).clamp(0., 1.)
    if recovery:
        start, end = recovery
        fraction *= ((end - bend) / (end - start)).clamp(0., 1.)
    spring, _ = plant.spring(q, qd)
    return spring[:, side] * fraction * (scale - 1.)


def left_spring_correction(plant, q, qd, profile):
    return knee_spring_correction(plant, q, qd, profile, side=1)


def knee_contact_relief_profile(field, tensor):
    values = field.get("knee_contact_relief")
    if values is None:
        return None
    peaks, centres = values["peaks_nm"], values["centres_rad"]
    width = float(values["width_rad"])
    soft_cap = values.get("soft_cap_nm")
    soft_onset = float(values.get("soft_onset_nm", 0.))
    soft_band = values.get("softening_bend_rad")
    if soft_cap is not None and (not np.isfinite(soft_cap) or soft_cap <= 0.):
        raise ValueError("Expected a positive knee contact softening moment")
    if not np.isfinite(soft_onset) or soft_onset < 0.:
        raise ValueError("Expected a nonnegative knee contact softening onset")
    if soft_band is not None:
        lower, upper = map(float, soft_band)
        if not np.isfinite([lower, upper]).all() or not 0. < lower < upper:
            raise ValueError("Expected increasing knee softening angles")
        soft_band = lower, upper
    if (len(peaks) != 2 or len(centres) != 2 or not np.isfinite([*peaks, *centres, width]).all()
            or min(peaks) < 0. or width <= 0. or field["knee_contact"]["friction"] != 0.):
        raise ValueError("Expected a finite nonnegative relief for normal knee contact")
    return tensor(peaks), tensor(centres), width, soft_cap, soft_onset, soft_band


def knee_contact_relief(plant, q, qd, profile):
    peaks, centres, width, soft_cap, soft_onset, soft_band = profile
    extension = q[:, plant.knees] * plant.sign
    speed = qd[:, plant.knees] * plant.sign
    depth = extension - plant.contact_threshold
    contact = plant.contact
    arm2 = contact["normal_arm_m"] ** 2
    moment = arm2 * (contact["normal_stiffness_n_m"] * depth
                     + contact["normal_damping_ns_m"] * speed).clamp_min(0.)
    moment = torch.where(depth > 0., moment, 0.)
    relief = peaks * torch.exp(-.5 * ((-extension - centres) / width).square())
    # Relief weakens compressive contact. Applying more would create tensile contact.
    if soft_cap is None:
        return plant.sign * torch.minimum(relief, moment)
    relieved = (moment - relief).clamp_min(0.)
    excess = (relieved - soft_onset).clamp_min(0.)
    softened = relieved - excess - soft_cap * torch.expm1(-excess / soft_cap)
    if soft_band is not None:
        lower, upper = soft_band
        weight = ((-extension - lower) / (upper - lower)).clamp(0., 1.)
        softened = torch.lerp(relieved, softened, weight)
    return plant.sign * (moment - softened)


def driven_knee_friction_profile(field):
    values = field.get("driven_knee_friction")
    if values is None:
        return None
    start, full, release, end = map(float, values["flexion_band_rad"])
    onset, maximum = map(float, values["shaft_flex_nm"])
    peak = float(values["peak_nm"])
    speed = float(values["speed_rad_s"])
    if (not np.isfinite([start, full, release, end, onset, maximum, peak, speed]).all()
            or not (0. < start < full <= release < end and 0. < onset < maximum
                    and peak >= 0. and speed > 0.)):
        raise ValueError("Invalid bilateral driven knee friction")
    return start, full, release, end, onset, maximum, peak, speed


def driven_knee_friction(plant, q, qd, motor, profile):
    start, full, release, end, onset, maximum, peak, speed = profile
    bend = -q[:, plant.knees] * plant.sign
    velocity = qd[:, plant.knees]
    band = ((bend-start)/(full-start)).clamp(0., 1.) * ((end-bend)/(end-release)).clamp(0., 1.)
    drive = ((-motor[:, plant.knees]-onset)/(maximum-onset)).clamp(0., 1.)
    drag = peak * band * drive * torch.exp(-.5 * (velocity/speed).square()) * (velocity/.03).tanh()
    # Apply the same dissipative law on each side only while the knee is flexing.
    return torch.where(velocity * plant.sign < 0., drag, 0.)


def reverse_knee_drag_profile(values):
    if values is None:
        return None
    start, full, release, end = map(float, values["joint_band_rad"])
    min_torque, max_torque = map(float, values["reverse_torque_nm"])
    damping = float(values["viscous_nm_s_per_rad"])
    if (not np.isfinite([start, full, release, end, min_torque, max_torque, damping]).all()
            or not (0. < start < full <= release < end and 0. <= min_torque < max_torque and damping >= 0.)):
        raise ValueError("Invalid left-knee reverse-load damping curve")
    return start, full, release, end, min_torque, max_torque, damping


def reverse_knee_drag(q, qd, wheel_forward_torque, profile, *, side=1):
    start, full, release, end, min_torque, max_torque, damping = profile
    index = (1, 4)[side]
    angle = -q[:, index] if side == 0 else q[:, index]
    rise = ((angle - start) / (full - start)).clamp(0., 1.)
    fall = ((end - angle) / (end - release)).clamp(0., 1.)
    load = ((-wheel_forward_torque - min_torque) / (max_torque - min_torque)).clamp(0., 1.)
    return damping * rise * fall * load * qd[:, index]


def reverse_taper_band(values):
    if values is None:
        return None
    low, high = values
    if not np.isfinite([low, high]).all() or not 0. <= low < high:
        raise ValueError("Reverse wheel speed taper needs increasing nonnegative limits")
    return float(low), float(high)


def reverse_torque_excess(forward_torque, forward_speed, low_gain, reverse_ratio, band=None, restore=None):
    excess = (forward_torque + low_gain).clamp_max(0.) * (reverse_ratio - 1.)
    if band is None:
        return excess
    low, high = band
    taper = ((high + forward_speed) / (high - low)).clamp(0., 1.)
    if restore is not None:
        low_a, high_a = restore
        high_current = ((-forward_torque / low_gain - low_a) / (high_a - low_a)).clamp(0., 1.)
        taper = torch.lerp(taper, torch.ones_like(taper), high_current)
    return excess * taper


def tyre_slip(rotation, centre, axle, anchors, axes, root, velocity, radii, widths):
    down = axle.new_tensor([0., 0., -1.])
    radial = down + axle * axle[..., 2:3]
    radial = radial / radial.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    point = centre + radii[:, None] * radial - widths[:, None] * axle[..., 2:3].sign() * axle
    omega = (rotation @ velocity[:, 3:6, None]).squeeze(-1)
    root_velocity = velocity[:, None, :3] + torch.linalg.cross(omega[:, None], point - root[:, None], dim=-1)
    joint_velocity = torch.linalg.cross(axes, point[:, :, None] - anchors, dim=-1)
    joint_velocity *= velocity[:, 6:].reshape(-1, 2, 3, 1)
    return (root_velocity + joint_velocity.sum(dim=2))[..., :2].norm(dim=-1)


def calibration(mode):
    from replay_measured_wheels_1128 import read
    from replay_unloaded_calibrated_wheels_1128 import CALIBRATION, FIELD_PROFILE, normalized
    from screen_converged_traction_1128 import configured

    folder = full_env.HERE / "results/wheel_unloaded_brake_20261128_field"
    brake = read(folder / "reverse_gain_field_check.json")
    raw_sha = hashlib.sha256((folder / "trial.json").read_bytes()).hexdigest()
    if raw_sha != brake["bench_sha256"]:
        raise ValueError("Suspended brake data fingerprint changed")
    field = read(FIELD_PROFILE)
    bench = normalized(read(CALIBRATION))
    profile, static, traction = configured(field, bench, (.002, .75, .08, .25))
    response = profile["wheel_bench_response_1128"]
    spec = profile["model"]["models"]["nominal"]
    obs = field["field_wheel_observation_1128"]
    forward = obs["native_axis_vs_physical_forward"]
    field_mechanics = mode == "board-field"
    reverse = mode.endswith("reverse") or field_mechanics
    ratio = [float(brake["estimates"][side]["new_slope"] / bench[0][i]) if reverse else 1.
             for i, side in enumerate(SIDES)]
    return dict(mode=mode, board_axes=mode.startswith(("axes-", "board-")),
                post_ramp_history=mode.startswith("board-"),
                calibrated_drive=mode not in ("axes-v2", "axes-tyre"),
                measured_tyre=mode!="axes-v2", bench_sha256=raw_sha,
                low_current_source=response["source_sha256"], reverse_curve=reverse,
                low_gain_nm_per_a=response["inferred_gain_nm_per_a"], reverse_gain_ratio=ratio,
                locked_inertia_kg_m2=response["locked_inertia_kg_m2"], forward=forward,
                board_encoder_ratio=[abs(value)/15.88 for value in obs["signed_can_revs_per_wheel_rev"]],
                measured_tyre_mm=[117, 25], peak_friction=.75, traction=list(traction),
                static_friction_nm=static.tolist(), static_transition_rad_s=response["static_transition_rad_s"],
                field_mechanics=dict(com=spec["bodies"][0]["com"], knee_contact=spec["knee_contact"],
                                     knee_peaks_nm=profile["knee_peaks_nm"],
                                     knee_centres_rad=profile["knee_centres_rad"],
                                     knee_width_rad=profile["knee_width_rad"]) if field_mechanics else None,
                wheel_joint=[{key: spec["joints"][i][key] for key in ("name", "armature", "friction_loss", "damping")}
                             for i in WHEELS], contact_update_ms=2)


def apply_chassis_contact_torsion(model, coefficient):
    """Give the supporting chassis geoms a dissipative ground-normal moment."""
    if coefficient is None:
        return
    coefficient = float(coefficient)
    if not np.isfinite(coefficient) or not .005 <= coefficient <= .03:
        raise ValueError("Expected a chassis contact torsional coefficient in metres")
    base = model.geom_bodyid == model.body("base_link").id
    model.geom_condim[base] = 4
    model.geom_friction[base, 1] = coefficient


def apply_wheel_geometry(model, config):
    if not config["measured_tyre"]:
        return model
    model = full_env.wheel_tyre_model(model, *(mm / 1000 for mm in config["measured_tyre_mm"]))
    field = config["field_mechanics"]
    if field:
        if model["bodies"][0]["name"] != "base_link":
            raise ValueError("Chassis body order changed")
        model["bodies"][0]["com"] = list(field["com"])
        model["knee_contact"] = deepcopy(field["knee_contact"])
        if reach := field.get("mirrored_knee_flexion_rad"):
            right, left = (model["joints"][index]["range"] for index in (1, 4))
            if not np.isfinite(reach) or not 3.6 <= reach <= 3.8:
                raise ValueError("Unexpected common knee flexion limit")
            right[0], left[1] = -reach, reach
        if field.get("mirror_left_passive_knee"):
            left_spring = model["springs"][1]
            table = left_spring["geometry"]
            step = left_spring["q_step"]
            model["springs"][0] = dict(left_spring, q_min=-(left_spring["q_min"] + (len(table)-1)*step),
                                       geometry=[[length, -derivative] for length, derivative in reversed(table)])
            right_knee, left_knee = (model["joints"][i] for i in (1, 4))
            for key in ("damping", "friction_loss", "static_friction_nm"):
                right_knee[key] = left_knee[key]
        support = field.get("chassis_support_time_scale")
        if support is not None:
            if (set(support) != {"rear_support", "front_rollers", "front_guides"}
                    or not np.isfinite(list(support.values())).all() or min(support.values()) <= 0.):
                raise ValueError("Expected positive contact time scales for the three chassis support groups")
            for geom in model["bodies"][0]["geoms"]:
                x = geom["pos"][0]
                if x <= 0.:
                    group = "rear_support"
                elif geom["name"].startswith("outer_guide_"):
                    group = "front_guides"
                else:
                    group = "front_rollers"
                time, damping = geom["contact_solref"]
                if time <= 0.:
                    raise ValueError("Chassis support scaling requires the positive solref format")
                geom["contact_solref"] = [time * support[group], damping]
        guide_grip = field.get("front_guide_friction")
        if guide_grip is not None:
            guides = [geom for geom in model["bodies"][0]["geoms"]
                      if geom["name"].startswith("outer_guide") and geom["pos"][0] > 0.]
            if len(guides) != 2 or not 0. < guide_grip <= 1.:
                raise ValueError("Expected two front guides and a positive friction coefficient")
            for geom in guides:
                geom["friction"][0] = guide_grip
                geom["contact_priority"] = max(1, geom.get("contact_priority", 0))
        support_roll = field.get("chassis_support_roll_trim_deg")
        support_pitch = field.get("chassis_support_pitch_trim_deg")
        if support_roll is not None or support_pitch is not None:
            angles = np.array([support_roll or 0., support_pitch or 0.])
            if not np.isfinite(angles).all() or np.any(np.abs(angles) > 2.):
                raise ValueError("Expected chassis support angle trims within two degrees")
            if any(g["kind"] != "sphere" for g in model["bodies"][0]["geoms"]):
                raise ValueError("Chassis support trims expect spherical contact geoms")
            roll, pitch = np.deg2rad(angles)
            cr, sr, cp, sp = map(float, (np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch)))
            for geom in model["bodies"][0]["geoms"]:
                x, y, z = geom["pos"]
                yr, zr = cr*y-sr*z, sr*y+cr*z
                geom["pos"] = [cp*x+sp*zr, yr, -sp*x+cp*zr]
    if not config["calibrated_drive"]:
        return model
    for idx, values in zip(WHEELS, config["wheel_joint"], strict=True):
        joint = model["joints"][idx]
        if joint["name"] != values["name"]:
            raise ValueError("Wheel joint order changed")
        joint.update(values)
    if config.get("hero_fold_profile"):
        from hero_fold_plant import resolve_model
        model = resolve_model(model, config["hero_fold_profile"])
    return model


class WheelPlant:
    def __init__(self, env, config):
        self.env = env
        self.hero_profile = config.get("hero_fold_profile")
        self.hero_dynamics = None
        phase_ms = config.get("h723_estimator_phase_ms", 0)
        if type(phase_ms) is not int or not 0 <= phase_ms < 5:
            raise ValueError("Expected an integer estimator phase within the 5 ms period")
        self.estimator_phase_steps = phase_ms * 2  # physics uses 0.5 ms steps
        feedback_ms = config.get("h723_estimator_feedback_age_ms", 0)
        if type(feedback_ms) is not int or not 0 <= feedback_ms <= phase_ms:
            raise ValueError("Expected an integer feedback age no greater than the estimator phase")
        self.feedback_age_steps = feedback_ms * 2
        self.delayed_feedback = None
        self.actor_encoder_sample_indices = ()
        offset = config.get("imu_position_body_m")
        self.imu_offset = None
        if offset is not None:
            if np.shape(offset) != (3,) or not np.isfinite(offset).all():
                raise ValueError("Expected a finite IMU position in body coordinates (metres)")
            self.imu_offset = env.tensor(offset)
        scale = config.get("h723_support_impact_gain_scale")
        if scale is not None:
            if not np.isfinite(scale) or not 0. <= scale <= 1.:
                raise ValueError("Expected an IMU contact impact gain scale between zero and one")
            env.v2_sensor = dict(env.v2_sensor, gain=env.v2_sensor["gain"] * scale)
        self.board_axes = config["board_axes"]
        self.calibrated_drive = config["calibrated_drive"]
        self.low_gain = env.tensor(config["low_gain_nm_per_a"])
        self.reverse_ratio = env.tensor(config["reverse_gain_ratio"])
        self.reverse_speed_band = reverse_taper_band(config.get("reverse_speed_taper_rad_s"))
        self.reverse_current_restore = reverse_taper_band(config.get("reverse_high_current_restore_a"))
        if self.reverse_current_restore is not None and self.reverse_speed_band is None:
            raise ValueError("Current-dependent restoration requires a reverse speed taper")
        self.forward = env.tensor(config["forward"])
        self.encoder_scale = self.forward * env.tensor(config["board_encoder_ratio"])
        self.knee_loaded = config.get("right_knee_loaded_response")
        self.left_compressed_spring = compressed_spring_profile(config.get("left_knee_compressed_spring"))
        self.left_reverse_knee_drag = reverse_knee_drag_profile(config.get("left_knee_reverse_drag"))
        self.right_compressed_spring = compressed_spring_profile(config.get("right_knee_compressed_spring"))
        self.right_reverse_knee_drag = reverse_knee_drag_profile(config.get("right_knee_reverse_drag"))
        self.loaded_hip_damping = None
        if not self.calibrated_drive:
            return
        self.traction_scale = None
        self.stiction_options = config.get("wheel_stiction")
        self.stiction = None
        self.static = env.tensor(config["static_friction_nm"])
        self.static_speed = config["static_transition_rad_s"]
        self.peak = config["peak_friction"]
        self.sliding, self.slip_speed = config["traction"]
        model, data = env.mj, env.data
        self.base = model.body("base_link").id
        self.wheels = [model.geom(f"{side}_wheel_0").id for side in SIDES]
        self.joints = [model.joint(joint["name"]).id for joint in env.model["joints"]]
        np.testing.assert_array_equal(model.jnt_dofadr[self.joints], np.arange(6, 12))
        self.radii, self.widths = env.tensor(model.geom_size[self.wheels, :2].T).unbind(0)
        self.xpos, self.xmat = wp.to_torch(data.xpos), wp.to_torch(data.xmat)
        self.geom_pos, self.geom_mat = wp.to_torch(data.geom_xpos), wp.to_torch(data.geom_xmat)
        self.anchors, self.axes = wp.to_torch(data.xanchor), wp.to_torch(data.xaxis)
        self.breakaway = wp.to_torch(env.wmodel.dof_frictionloss).expand(env.num_envs, -1).contiguous().clone()
        env.wmodel.dof_frictionloss = wp.from_torch(self.breakaway, dtype=wp.float32)
        if self.knee_loaded:
            gate = self.knee_loaded["knee_gate_nm"]
            hip = self.knee_loaded["hip_viscous_nm_s"]
            self.hip_speed_band = positive_hip_speed_band(self.knee_loaded)
            forward_gain = self.knee_loaded["right_forward_gain_scale"]
            if not np.isfinite([*gate, hip, forward_gain]).all() or not (0 <= gate[0] < gate[1] and hip >= 0 and forward_gain >= 1.):
                raise ValueError("Invalid right-knee loaded response")
            self.loaded_damping = wp.to_torch(env.wmodel.dof_damping).expand(env.num_envs, -1).contiguous().clone()
            env.wmodel.dof_damping = wp.from_torch(self.loaded_damping, dtype=wp.float32)
            self.loaded_hip_damping = self.loaded_damping[:, 6]
            self.nominal_hip_damping = self.loaded_hip_damping.clone()
        field = config["field_mechanics"]
        if field:
            self.knee_peaks = env.tensor(field["knee_peaks_nm"])
            self.knee_centres = env.tensor(field["knee_centres_rad"])
            self.knee_width = field["knee_width_rad"]
            self.knee_relief = knee_contact_relief_profile(field, env.tensor)
            self.knee_friction = driven_knee_friction_profile(field)

    def hero_port(self):
        if self.hero_dynamics is None:
            from hero_fold_plant import HeroDynamics
            self.hero_dynamics = HeroDynamics(self.env, self.hero_profile, {"forward":self.forward})
        return self.hero_dynamics

    def field_effort(self, effort, q, motor=None):
        if self.hero_profile is not None:
            return self.hero_port().effort(effort, q)
        plant = self.env.plant
        qd = self.env.qvel[:, 6:]
        separation = -plant.sign * q[:, plant.knees] - self.knee_centres
        effort[:, plant.knees] += plant.sign * self.knee_peaks * torch.exp(-.5 * (separation / self.knee_width).square())
        if self.knee_relief is not None:
            effort[:, plant.knees] += knee_contact_relief(plant, q, qd, self.knee_relief)
        if self.knee_friction is not None:
            if motor is None:
                raise ValueError("Driven knee friction requires applied motor torque")
            effort[:, plant.knees] -= driven_knee_friction(plant, q, qd, motor, self.knee_friction)
        if self.left_compressed_spring is not None:
            correction = left_spring_correction(plant, q, qd, self.left_compressed_spring)
            effort[:, 4] += correction * self.env.spring_force_scale[:, 0]
        if self.right_compressed_spring is not None:
            correction = knee_spring_correction(plant, q, qd, self.right_compressed_spring, side=0)
            effort[:, 1] += correction * self.env.spring_force_scale[:, 0]
        if self.left_reverse_knee_drag is not None:
            if motor is None:
                raise ValueError("Left-knee reverse-load damping requires applied motor torque")
            effort[:, 4] -= reverse_knee_drag(q, qd, motor[:, 5] * self.forward[1], self.left_reverse_knee_drag)
        if self.right_reverse_knee_drag is not None:
            if motor is None:
                raise ValueError("Right-knee reverse-load damping requires applied motor torque")
            effort[:, 1] -= reverse_knee_drag(q, qd, motor[:, 2] * self.forward[0], self.right_reverse_knee_drag, side=0)
        return effort

    def set_actor_encoder_clock(self, age_ms):
        # A policy decision follows 20 physics substeps (0.5 ms each). Both
        # positions must be captured on the physical clock, even with CUDA graphs.
        early = 10 - 2 * age_ms
        self.actor_encoder_sample_indices = (early, early + 10)
        self.actor_encoder_previous = torch.zeros_like(self.env.observer.qd)
        self.actor_encoder_velocity = torch.zeros_like(self.env.observer.qd)

    def sample_estimator_feedback(self, index):
        if hasattr(self, "actor_encoder_velocity") and index in self.actor_encoder_sample_indices:
            e = self.env
            q = e._reported_positions(e.qpos[:, 7:])
            if index == self.actor_encoder_sample_indices[0]:
                self.actor_encoder_previous.copy_(q)
            else:
                from observer import wrap
                delta = q - self.actor_encoder_previous
                delta[:, [0, 3]] = wrap(delta[:, [0, 3]])
                self.actor_encoder_velocity.copy_(delta / .005)
        if not self.feedback_age_steps or index % 10 != self.estimator_phase_steps - self.feedback_age_steps:
            return
        e = self.env
        q = e.robot.data.joint_pos[:, e.ids]
        qd = self.board_view(e.robot.data.joint_vel[:, e.ids])
        measured = e._reported_positions(q)
        self.delayed_feedback = (q, qd, measured)

    def imu_velocity_world(self, velocity):
        if self.imu_offset is None:
            return velocity
        from observer import rotation
        angular = self.env.qvel[:, 3:6]
        tangential = torch.cross(angular, self.imu_offset.expand_as(angular), dim=1)
        return velocity + torch.bmm(rotation(self.env.qpos[:, 3:7]), tangential[:, :, None]).squeeze(-1)

    def board_view(self, state):
        reported = state.clone()
        reported[:, 2::3] *= self.encoder_scale
        return reported

    def update(self, request):
        if self.hero_profile is not None:
            return self.hero_port().update(request)
        env = self.env
        if self.board_axes:
            request = request.clone()
            request[:, 2::3] *= self.forward
        if not self.calibrated_drive:
            return env.motor_response.update(request)
        input_torque = full_env.wheel_current_command(request, self.low_gain)
        return self.apply_drive(env.motor_response.update(input_torque))

    def apply_drive(self, motor_torque):
        env = self.env
        applied = motor_torque.clone()
        forward = applied[:, 2::3] * self.forward
        speed = env.qvel[:, 8::3] * self.forward if self.reverse_speed_band is not None else None
        applied[:, 2::3] += self.forward * reverse_torque_excess(
            forward, speed, self.low_gain, self.reverse_ratio, self.reverse_speed_band, self.reverse_current_restore)
        if self.knee_loaded:
            gate = knee_loaded_fraction(applied, self.knee_loaded["knee_gate_nm"])
            hip_fraction = hip_damping_fraction(gate, env.qvel[:, 6], self.hip_speed_band)
            self.loaded_hip_damping.copy_(self.nominal_hip_damping + self.knee_loaded["hip_viscous_nm_s"] * hip_fraction)
            applied[:, 2] += self.forward[0] * right_forward_load_bonus(
                forward[:, 0], self.low_gain[0], self.knee_loaded["right_forward_gain_scale"], gate)

        wheel_speed = env.qvel[:, 8::3].abs()
        breakaway = self.static * (1. - wheel_speed / self.static_speed).clamp(0., 1.)
        if self.stiction is not None:
            breakaway *= self.stiction.scale
            breakaway += self.stiction.active_extra * (1. - wheel_speed / .5).clamp(0., 1.)
        self.breakaway[:, [8, 11]] = breakaway
        mjw.kinematics(env.wmodel, env.data)
        n = env.num_envs
        slip = tyre_slip(self.xmat[:, self.base], self.geom_pos[:, self.wheels], self.geom_mat[:, self.wheels, :, 2],
                              self.anchors[:, self.joints].reshape(n, 2, 3, 3),
                              self.axes[:, self.joints].reshape(n, 2, 3, 3), self.xpos[:, self.base], env.qvel,
                              self.radii, self.widths)
        friction = wp.to_torch(env.wmodel.geom_friction)
        if friction.shape[0] != n:
            raise ValueError("Paired wheel assessment requires per-world friction storage")
        grip = self.sliding + (self.peak - self.sliding) * torch.exp(-(slip / self.slip_speed).square())
        friction[:, self.wheels, 0] = grip if self.traction_scale is None else grip * self.traction_scale[:, None]
        return applied


def install(mode, output, *, frozen=None):
    config = calibration(mode) if frozen is None else json.loads(frozen.read_bytes())
    if config["mode"] != mode:
        raise ValueError(f"Expected frozen {mode} physics")
    payload = json.dumps(config, indent=2, allow_nan=False)
    (output / "wheel_plant.json").write_text(payload + "\n")
    original = full_env.generated

    def generate(name, source):
        if name == "physx_task.py":
            source = full_env.replace(source, '        self.model = model = bundle["models"][geometry]',
                                      f'        self.model = model = apply_wheel_geometry(bundle["models"][geometry], {config!r})')
            anchor = '        self.motor_response = MotorResponse(bundle["motor_response"], num_envs, model["pd_dt_s"], self.device)'
            motor_init = anchor
            if "right_hip_drive_delay_steps" in config:
                timing = {"right_hip_drive_delay_steps": config["right_hip_drive_delay_steps"]}
                motor_init = anchor.replace('bundle["motor_response"]', f'field_motor_response(bundle["motor_response"], {timing!r})')
            source = full_env.replace(source, anchor, motor_init + f"\n        self.wheel_plant = WheelPlant(self, {config!r})")
            source = full_env.replace(source, "self.motor_response.update(self.drive)", "self.wheel_plant.update(self.drive)")
            if config.get("hero_fold_profile"):
                # The legacy limits apply to the previous motor basis.
                # The Hero drive clips both physical shafts after conversion.
                source = full_env.replace(source, "motor.clamp(lower, upper) * ramp[:, None]",
                                           "motor * ramp[:, None]")
                reset = "        self.motor_response.reset(env_ids)"
                source = full_env.replace(source, reset, reset +
                    "\n        self.wheel_plant.hero_port().driver.reset(env_ids)")
            source = full_env.replace(source, "            v = self.robot.data.root_lin_vel_w",
                                      "            v = self.wheel_plant.imu_velocity_world(self.robot.data.root_lin_vel_w)")
            if config["field_mechanics"]:
                anchor = "        self.robot.set_joint_effort_target(effort, joint_ids=self.ids)"
                source = full_env.replace(source, anchor,
                    "        effort = self.wheel_plant.field_effort(effort, true_q, applied)\n" + anchor)
            if config["board_axes"]:
                anchor = "        index = (self._sim_step_counter - 1) % 20"
                source = full_env.replace(source, anchor,
                    anchor + "\n        self.wheel_plant.sample_estimator_feedback(index)")
                source = full_env.replace(source, "        if self.plant.encoder_deflection is None:\n            return q",
                                          "        if self.plant.encoder_deflection is None:\n            return self.wheel_plant.board_view(q)")
                anchor = "        return self.plant.encoder_positions(q, motor)"
                source = full_env.replace(source, anchor, "        return self.wheel_plant.board_view(self.plant.encoder_positions(q, motor))")
                source = full_env.replace(source, "            measured = self._reported_positions(q)",
                    "            measured = self._reported_positions(q)\n"
                    "            qd = self.wheel_plant.board_view(qd)\n"
                    "            if self.wheel_plant.delayed_feedback is not None:\n"
                    "                q, qd, measured = self.wheel_plant.delayed_feedback")
                source = full_env.replace(source, "                deflection = measured - q",
                                          "                deflection = measured - self.wheel_plant.board_view(q)")
                source = full_env.replace(source, "self.observer.last_q[env_ids] = states[:, 7:]",
                                          "self.observer.last_q[env_ids] = self.wheel_plant.board_view(states[:, 7:])")
                source = full_env.replace(source, "self.observer.qd[env_ids] = qd",
                                          "self.observer.qd[env_ids] = self.wheel_plant.board_view(qd)")
        if name == "portable_wheelleg.py":
            anchor = "from __future__ import annotations"
            source = full_env.replace(source, anchor, anchor +
                "\nfrom wheel_brake_closed_loop import WheelPlant, apply_chassis_contact_torsion, apply_wheel_geometry, field_motor_response")
            if config["field_mechanics"]:
                anchor = "        self.mj = build_model(self.model)"
                source = full_env.replace(source, anchor,
                    anchor + "\n        self.mj.opt.iterations = 48\n        self.mj.opt.ls_iterations = 15"
                    "\n        self.mj.opt.tolerance = min(self.mj.opt.tolerance, 1e-10)"
                    + f"\n        apply_chassis_contact_torsion(self.mj, {config['field_mechanics'].get('chassis_torsional_friction_m')!r})")
            if config.get("hero_fold_profile"):
                solver = "        self.mj.opt.iterations = 48"
                source = full_env.replace(source, solver,
                    "        self.mj.opt.iterations = 12"
                    "\n        self.mj.jnt_solref[[self.mj.joint(self.model['joints'][k]['name']).id for k in (1,4)]] = [.004,1.]")
                source = full_env.replace(source, "        self.mj.opt.ls_iterations = 15",
                    "        self.mj.opt.ls_iterations = 6")
                source = full_env.replace(source,
                    "            self.data = mjw.put_data(self.mj, data, nworld=n, nconmax=80, njmax=260)",
                    "            self.data = mjw.put_data(self.mj, data, nworld=n, nconmax=96, njmax=384)")
        return original(name, source)

    full_env.generated = generate
    if config["post_ramp_history"]:
        install_env = full_env.install

        def with_board_history(*args, **kwargs):
            runner, port = install_env(*args, **kwargs)
            load_module = runner.load_module

            def load(name, path, source):
                if name == "seated_torque_task":
                    source = full_env.replace(source,
                        "effective = (env.drive/(env.cap*ramp[:, None])).clamp(-1.,1.)",
                        "effective = (env.drive/env.cap).clamp(-1.,1.)")
                return load_module(name, path, source)

            runner.load_module = load
            return runner, port

        full_env.install = with_board_history

