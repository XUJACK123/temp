"""Single six-request policy environment using the calibrated board-field plant."""

import json
import math
import os

import mujoco_warp as mjw
import torch
import warp as wp

import full_env
from coordination_target_control import VirtualLegTargets, requests_to_targets, target_range, targets_to_requests
from standing_metrics import upright
from standing_perturbations import StandingPerturbations, WheelStiction
from wheel_brake_closed_loop import install as install_plant


LEGS = (0, 1, 3, 4)
HIPS = (7, 10)
DEFAULT_MOTOR_CAPS_NM = (20., 20., 2., 20., 20., 2.)
STATE_FEATURES = 13
COURSES = {"A": (50, 50, 0, 0, 0), "B": (15, 15, 40, 30, 0),
           "C": (10, 10, 15, 15, 50), "long": (10, 10, 15, 15, 50)}
ENV_STATE = ("qpos", "qvel", "warmstart", "qfrc", "age", "phase", "pre_enable_wait",
             "last_velocity", "rollout_omega", "last_encoder_deflection", "drive",
             "spring_force_scale", "motor_effectiveness", "encoder_deflection_scale",
             "v2_gap", "v2_age", "v2_armed", "v2_amp", "v2_dp", "v2_dw", "v2_events")
OBS_STATE = ("xy", "velocity", "predicted", "qd", "last_q", "confidence",
             "residual", "degraded", "realign", "valid")


def setup(inputs, output, *, wheel_stiction=None, actor_encoder_velocity_age_ms=None, paired_gyro=False):
    """Reuse the diagnostic motor, contact and encoder implementation in training."""
    os.environ.update(V2_FAST="1", WHEELLEG_GENERATED_ROOT=str(output / "generated"))
    install_plant("board-field", output, frozen=inputs / "wheel_plant.json")
    generate = full_env.generated
    motor_caps = list(DEFAULT_MOTOR_CAPS_NM)
    motor_limits = inputs / "sim_motor_limits.json"
    has_motor_limits = motor_limits.is_file()
    if has_motor_limits:
        limit = json.loads(motor_limits.read_bytes())["hip_knee_limit_nm"]
        if type(limit) not in (int, float) or not math.isfinite(limit) or limit <= 0.:
            raise ValueError("Expected a positive finite hip and knee motor limit in N m")
        for channel in LEGS:
            motor_caps[channel] = float(limit)
        (output / "sim_motor_limits.json").write_text(json.dumps({"motor_caps_nm": motor_caps}, indent=2) + "\n")

    def source(name, code):
        if name in ("physx_task.py", "portable_wheelleg.py"):
            code = full_env.replace(code, "from fudan_policy import HISTORY_STEPS", "HISTORY_STEPS = 5")
        if name == "physx_task.py":
            if paired_gyro:
                code = full_env.replace(code,
                    "            omega = self.robot.data.root_ang_vel_b + torch.randn_like(self.rollout_omega) * self.gyro_noise",
                    "            noise = torch.randn_like(self.rollout_omega)\n"
                    "            gyro_sources = getattr(self, 'paired_gyro_sources', None)\n"
                    "            if gyro_sources is not None:\n"
                    "                noise = noise[gyro_sources]\n"
                    "            omega = self.robot.data.root_ang_vel_b + noise * self.gyro_noise")
            if has_motor_limits:
                code = full_env.replace(code, "        self.cap = self.tensor([20., 20., 2., 20., 20., 2.])",
                                        f"        self.cap = self.tensor({motor_caps!r})")
            code = full_env.replace(code, "        upper = self.cap",
                                    "        motor = self.board_requests\n"
                                    "        controller = getattr(self, 'coordination_target_controller', None)\n"
                                    "        if controller is not None:\n"
                                    "            motor = controller.request(q, qd, motor)\n"
                                    "        upper = self.cap")
            code = full_env.replace(code, "        membership = self.stage_ids == stage[None, :]",
                                    "        stage.fill_(2)\n        membership = self.stage_ids == stage[None, :]")
            code = full_env.replace(code, "        effort, invalid = self.plant.effort",
                                    "        if controller is not None and hasattr(controller, 'record_executed'):\n"
                                    "            controller.record_executed(true_q, applied)\n"
                                    "        effort, invalid = self.plant.effort")
        return generate(name, code)

    data = json.loads((inputs / "starts.json").read_bytes())
    data["motor_caps_nm"] = motor_caps
    data["hero_fold_profile"] = json.loads((inputs / "wheel_plant.json").read_bytes()).get("hero_fold_profile")
    clock_file = inputs / "actor_clock.json"
    if actor_encoder_velocity_age_ms is None and clock_file.is_file():
        clock_config = json.loads(clock_file.read_bytes())
        if clock_config.get("difference_interval_ms", 5) != 5:
            raise ValueError("H723 encoder velocity uses a 5 ms difference interval")
        actor_encoder_velocity_age_ms = clock_config["encoder_velocity_endpoint_age_ms"]
    if actor_encoder_velocity_age_ms is not None:
        if type(actor_encoder_velocity_age_ms) is not int or not 1 <= actor_encoder_velocity_age_ms <= 5:
            raise ValueError("Encoder velocity endpoint age must be an integer in [1, 5] ms")
        data["actor_encoder_velocity_age_ms"] = actor_encoder_velocity_age_ms
    clock_manifest = output / "run_actor_clock.json"
    if actor_encoder_velocity_age_ms is not None or clock_manifest.exists():
        clock_manifest.write_text(json.dumps({
            "encoder_velocity_endpoint_age_ms": actor_encoder_velocity_age_ms,
            "difference_interval_ms": 5
        }, indent=2) + "\n")
    if wheel_stiction is not None:
        data["wheel_stiction"] = wheel_stiction

    def start_bank(env):
        from observer import rotation

        pose = env.tensor(data["seat_poses"])
        z = env.floor_z - env._belly_floor_offset(rotation(pose[:, :4])[:, 2])
        return torch.cat((torch.zeros_like(pose[:, :2]), z[:, None], pose), dim=1)

    full_env.start_bank = start_bank
    full_env.generated = source
    _, port = full_env.install()
    return json.loads(full_env.BUNDLE.read_bytes()), port.WheelLegEnv, data


class FieldEnv:
    frame_features = 32
    use_field_rewards = True

    def policy_command(self, action):
        return action.clamp(-1., 1.)

    def __init__(self, factory, n, seed, stage, bank=None, *, kind=None, stress="light", legacy_guards=False,
                 hip_margin_cost=0., supported_rate_cost=0., early_stance_bonus=0.,
                 bridge_hip_brake_cost=0., transition_potential=0., seated_prefix=False, startup_focus=False,
                 perturb_bridge=False, wheel_stiction=True, bridge_coverage=False,
                 load_transfer_reward=0., course=None):
        from observer import angles, rotation, wrap
        bundle, factory, data = factory
        self.e = e = factory(bundle, "nominal", None, n, "seated", seed, "cuda:0", getup_progress=True)
        self.angles, self.rotation, self.wrap = angles, rotation, wrap
        self.actor_encoder_velocity_age_ms = data.get("actor_encoder_velocity_age_ms")
        if self.actor_encoder_velocity_age_ms is not None:
            e.wheel_plant.set_actor_encoder_clock(self.actor_encoder_velocity_age_ms)
        self.device, self.n, self.bank = e.device, n, bank
        self.rng = torch.Generator(device=e.device).manual_seed(seed + 81)
        e.board_requests = torch.zeros_like(e.drive)
        e.coordination_target_controller = None
        self.coordination_action_interface = "motor_requests"
        self.zero = torch.zeros_like(e.drive)
        self.ids = torch.arange(n, device=e.device)
        self.seat = self.ids % 3
        self.hip_range = e.tensor(data["hip_range"])
        right_knee, left_knee = (e.model["joints"][channel]["range"] for channel in (1, 4))
        self.knee_guard = e.tensor([[right_knee[0] - .02, right_knee[1] + .02],
                                    [left_knee[0] - .02, (left_knee[1] if data.get("hero_fold_profile") else 3.770) + .02]])
        self.coordination_target_reference, self.coordination_target_scale = target_range(
            e.rest, self.hip_range, self.knee_guard)
        self.static_pose = e.tensor(data["support_pose"])
        self.static_motor = e.tensor(data["support_motor"])
        self.static_motor[:, 2::3] = 0.
        self.stress = stress
        self.stress_group = torch.zeros_like(self.ids)
        self.perturb_bridge = perturb_bridge
        self.bridge_coverage = bridge_coverage
        self.legacy_guards = legacy_guards
        self.hip_margin_cost = hip_margin_cost
        self.supported_rate_cost = supported_rate_cost
        self.early_stance_bonus = early_stance_bonus
        self.bridge_hip_brake_cost = bridge_hip_brake_cost
        self.transition_potential = transition_potential
        self.load_transfer_reward = load_transfer_reward
        self.course = course
        self.startup_focus = startup_focus
        self.seated_prefix = seated_prefix or startup_focus
        if self.seated_prefix:
            self.seated_pose = e.banks[2][self.seat]
            self.seated_angles = self.angles(self.seated_pose[:, 3:7])[:, :2]
            self.flex_direction = (self.static_pose[0, [8, 11]] - self.seated_pose[:, [8, 11]]).sign()
        self.p = StandingPerturbations(e, n, "nominal", seed)
        self.stiction = None
        stiction_options = data.get("wheel_stiction", e.wheel_plant.stiction_options)
        if wheel_stiction and stiction_options is not None:
            self.stiction = WheelStiction(e, seed, stiction_options)
            e.wheel_plant.stiction = self.stiction
        self.default_gain = e.motor_effectiveness.clone()
        self.tyre_scale = torch.ones_like(e.spring_force_scale[:, 0])
        e.wheel_plant.traction_scale = self.tyre_scale
        self.delay_delta = torch.zeros_like(self.tyre_scale)
        self.knee_gain = torch.ones_like(self.tyre_scale)
        self.history = torch.zeros(n, 5, self.frame_features, device=e.device)
        self.anchor = torch.zeros(n, 3, device=e.device)
        self.kind = torch.zeros_like(self.ids)
        self.kind[:] = self.start_kinds(stage, kind)
        self.flags = torch.zeros(n, 4, device=e.device, dtype=torch.bool)
        self.duration = torch.zeros(n, 3, device=e.device, dtype=torch.long)
        self.longest = self.duration.clone()
        self.longest_stance_start = torch.full_like(self.ids, -1)
        self.elapsed = torch.zeros_like(self.ids)
        self.support_steps = torch.zeros_like(self.ids)
        self.fast_support_steps = torch.zeros_like(self.ids)
        self.lifted = torch.zeros_like(self.ids, dtype=torch.bool)
        self.was_loaded = self.lifted.clone()
        self.past_belly = self.lifted.clone()
        self.recontact = self.lifted.clone()
        self.failed = self.lifted.clone()
        self.done = self.lifted.clone()
        self.reason = torch.zeros_like(self.ids)
        self.first = torch.full((n, 5), -1, dtype=torch.long, device=e.device)
        self.peak = torch.zeros_like(self.tyre_scale)
        self.saturation = self.peak.clone()
        if startup_focus:
            self.startup_frames = torch.zeros_like(self.ids)
            self.startup_episodes = torch.zeros_like(self.ids)
            self.startup_stops = torch.zeros_like(self.ids)
            self.startup_flex = self.peak.clone()
            self.startup_clearance = self.peak.clone()
            self.startup_initial_height = self.peak.clone()
        self.reset(self.ids)

    def start_kinds(self, stage, kind):
        if kind is not None:
            return kind
        course = self.course or COURSES[stage]
        if self.course is None and stage == "B" and self.bridge_coverage:
            course = (10, 10, 40, 40, 0)
        if self.course is None and stage == "B" and self.seated_prefix:
            course = (10, 10, 15, 15, 50) if self.startup_focus else (10, 10, 30, 25, 25)
        percentages = self.e.tensor(course).cumsum(0)
        order = torch.randperm(self.n, generator=self.rng, device=self.device)
        return ((order[:, None] + .5) * (100. / self.n) >= percentages).sum(1)

    def randomize(self, ids):
        e, p = self.e, self.p
        if self.stress in ("wheel_gain", "wheel_grip", "wheel_floor", "wheel_mixture"):
            u = 2. * torch.rand((len(ids), 8), generator=self.rng, device=self.device) - 1.
            if self.stress == "wheel_mixture":
                mode = torch.rand((len(ids),), generator=self.rng, device=self.device)
                single = ((u[:, 4] + 1.) * 2.).long().clamp_max(3) + 1
                group = torch.where(mode < .60, 0, torch.where(mode < .90, single, 5))
            else:
                group = torch.full_like(ids, {"wheel_gain": 1, "wheel_grip": 2, "wheel_floor": 3}[self.stress])
            self.stress_group[ids] = group
            combined = group == 5
            e.motor_effectiveness[ids] = self.default_gain[ids]
            e.motor_effectiveness[ids[:, None], [2, 5]] *= 1. + .10 * u[:, :2] * ((group == 1) | combined)[:, None]
            self.tyre_scale[ids] = 1. + .15 * u[:, 2] * (group == 2)
            p.floor_scale[ids] = 1. + .15 * u[:, 3] * (group == 3)
            p.apply(ids)
            return
        if self.stress == "wheel":
            wheel = [2, 5]
            u = 2. * torch.rand((len(ids), 3), generator=self.rng, device=self.device) - 1.
            e.motor_effectiveness[ids[:, None], wheel] = self.default_gain[ids[:, None], wheel] * (1. + .10 * u[:, :2])
            p.floor_scale[ids] = 1. + .15 * u[:, 2]
            self.tyre_scale[ids] = p.floor_scale[ids]
            p.apply(ids)
            return
        dimensions = 7 if self.perturb_bridge else 5
        u = 2 * torch.rand((len(ids), dimensions), generator=self.rng, device=self.device) - 1.
        level = {"nominal": 0., "light": .33, "combined": 1.}.get(self.stress, 1.)
        picked = {"spring": 0, "knee": 1, "friction": 2, "delay": 3}
        if self.stress in picked:
            mask = torch.zeros(dimensions, device=self.device)
            mask[picked[self.stress]] = 1.
            u *= mask
        u *= level
        if self.stress == "final":
            hard = ((ids // 3) % 5) == 0
            u[hard, 0] = 1.
            u[hard, 1] = -1.
        e.spring_force_scale[ids] = 1. + .10 * u[:, :1]
        self.knee_gain[ids] = 1. + torch.where(u[:, 1] >= 0., .03, .04) * u[:, 1]
        e.motor_effectiveness[ids] = self.default_gain[ids]
        e.motor_effectiveness[ids[:, None], [1, 4]] *= self.knee_gain[ids, None]
        if self.perturb_bridge:
            e.motor_effectiveness[ids[:, None], [2, 5]] *= 1. + .10 * u[:, 5:7]
        p.floor_scale[ids] = 1. + .15 * u[:, 2]
        self.tyre_scale[ids] = p.floor_scale[ids]
        p.knee_scale[ids] = 1. + .15 * u[:, 4]
        self.delay_delta[ids] = u[:, 3].round()
        p.delays[ids] = (e.motor_response.delay + self.delay_delta[ids, None].long()).clamp_min(0)
        p.side[ids] = e.motor_effectiveness[ids, 4]
        p.apply(ids)

    def reset(self, ids):
        e = self.e
        e._reset_idx(ids)
        controller = e.coordination_target_controller
        if controller is not None:
            controller.action[ids] = 0.
            controller.active[ids] = False
        wheel_plant = e.wheel_plant
        if wheel_plant.loaded_hip_damping is not None:
            wheel_plant.loaded_hip_damping[ids] = wheel_plant.nominal_hip_damping[ids]
        kind = self.kind[ids]
        full = ids[kind == 4]
        static = ids[kind < 2]
        if len(full):
            e.qpos[full] = e.banks[2][self.seat[full]]
            e.observer.last_q[full] = e.wheel_plant.board_view(e.qpos[full, 7:])
        self.randomize(ids)
        if self.stiction is not None:
            self.reset_stiction(ids)
        if len(static):
            pose = self.kind[static]
            e.qpos[static] = self.static_pose[pose]
            motor = self.static_motor[pose]
            e.motor_response.value[static] = motor
            e.motor_response.buffer[:, static] = motor
            e.drive[static] = motor
            e.phase[static] = 1
            e.pre_enable_wait[static] = 0
            e.observer.last_q[static] = e._reported_positions(e.qpos[:, 7:])[static]
        self.anchor[ids, :2] = e.observer.xy[ids]
        self.anchor[ids, 2] = self.angles(e.qpos[ids, 3:7])[:, 2]
        for field in (self.flags, self.duration, self.longest, self.elapsed, self.support_steps,
                      self.fast_support_steps, self.lifted, self.was_loaded, self.recontact,
                      self.failed, self.done, self.reason, self.peak, self.saturation):
            field[ids] = 0
        self.first[ids] = -1
        if self.actor_encoder_velocity_age_ms is not None:
            wheel_plant.actor_encoder_previous[ids] = e._reported_positions(e.qpos[:, 7:])[ids]
            wheel_plant.actor_encoder_velocity[ids] = e.observer.qd[ids]
        self.longest_stance_start[ids] = -1
        if self.startup_focus:
            self.startup_flex[ids] = 0.
            self.startup_clearance[ids] = 0.
        self.history[ids] = self.frame()[ids, None]
        for current in (2, 3):
            dest = ids[kind == current]
            if len(dest):
                pool = self.bank[current]
                weights = pool.get("sampling_weight")
                if weights is None:
                    chosen = torch.randint(len(pool["history"]), (len(dest),), generator=self.rng, device=self.device)
                else:
                    chosen = torch.multinomial(weights, len(dest), replacement=True, generator=self.rng)
                self.restore(dest, pool, chosen, forward=False)
                if self.stiction is not None and "wheel_stiction.scale" in pool:
                    self.reset_stiction(dest)
                if self.perturb_bridge:
                    self.randomize(dest)
                    if self.stiction is not None:
                        self.reset_stiction(dest)
        self.forward()
        self.past_belly[ids] = e._contact_values()[1][ids]

    def reset_stiction(self, ids):
        self.stiction.reset(ids)
        if self.stress == "wheel_mixture":
            group = self.stress_group[ids]
            enabled = ((group == 4) | (group == 5))[:, None]
            self.stiction.pending[ids] &= enabled
            self.stiction.scale[ids] = torch.where(enabled, self.stiction.scale[ids], 1.)

    def forward(self):
        with wp.ScopedStream(self.e.stream):
            mjw.forward(self.e.wmodel, self.e.data)
        self.e.contacts.update()

    def set_coordination_action_interface(self, mode, ids=None):
        """Select virtual targets for all worlds or a matched subset."""
        if mode not in ("motor_requests", "virtual_targets"):
            raise ValueError(f"Unknown coordination action interface {mode!r}")
        e = self.e
        if mode == "motor_requests" and (ids is None or e.coordination_target_controller is None):
            e.coordination_target_controller = None
            self.coordination_action_interface = mode
            return
        if e.coordination_target_controller is None:
            e.coordination_target_controller = VirtualLegTargets(
                e, self.coordination_target_reference, self.coordination_target_scale)
        controller = e.coordination_target_controller
        ids = self.ids if ids is None else ids
        controller.mask[ids] = mode == "virtual_targets"
        controller.active[ids] = False
        controller.action[ids] = 0.
        if not bool(controller.mask.any()):
            e.coordination_target_controller = None
        self.coordination_action_interface = ("motor_requests" if e.coordination_target_controller is None
                                             else "virtual_targets")

    def _coordination_target_inputs(self, positions, velocities):
        e = self.e
        q = e._reported_positions(e.qpos[:, 7:]) if positions is None else positions
        qd = e.observer.qd if velocities is None else velocities
        spring, _ = e.plant.spring(q, torch.zeros_like(q))
        return (q, qd, self.coordination_target_reference, e.plant.linkage(q), e.plant.sign, spring,
                self.coordination_target_scale)

    def coordination_targets_from_requests(self, requests_nm, *, positions=None, velocities=None):
        """Invert pre-limit nominal motor requests for fixed target screening."""
        return requests_to_targets(requests_nm, *self._coordination_target_inputs(positions, velocities))

    def coordination_requests_from_targets(self, action, *, positions=None, velocities=None):
        """Evaluate the target control law at a board-visible state."""
        return targets_to_requests(action, *self._coordination_target_inputs(positions, velocities))

    def tensors(self):
        e = self.e
        values = {f"sim.{k}": getattr(e, k) for k in ENV_STATE}
        values.update({f"observer.{k}": getattr(e.observer, k) for k in OBS_STATE})
        if self.actor_encoder_velocity_age_ms is not None:
            prefix = f"actor_encoder_{self.actor_encoder_velocity_age_ms}ms"
            values[f"{prefix}.previous"] = e.wheel_plant.actor_encoder_previous
            values[f"{prefix}.velocity"] = e.wheel_plant.actor_encoder_velocity
        if e.wheel_plant.loaded_hip_damping is not None:
            values["loaded_hip_damping"] = e.wheel_plant.loaded_hip_damping
        if self.stiction is not None:
            values.update(self.stiction.tensors())
        if e.coordination_target_controller is not None:
            controller = e.coordination_target_controller
            values.update({"coordination.target_action": controller.action, "coordination.target_active": controller.active})
        return dict(values, history=self.history, anchor=self.anchor, motor=e.motor_response.value,
                    sim_time=wp.to_torch(e.data.time), floor=self.p.floor_scale, knee_friction=self.p.knee_scale,
                    delay=self.p.delays, side=self.p.side, tyre=self.tyre_scale, knee_gain=self.knee_gain,
                    delay_delta=self.delay_delta, contact_friction=self.p.friction,
                    breakaway=e.wheel_plant.breakaway)

    def capture(self, ids):
        e = self.e
        values = {key: tensor[ids].clone() for key, tensor in self.tensors().items()}
        values["queue"] = torch.roll(e.motor_response.buffer[:, ids], -e.motor_response.cursor, dims=0).transpose(0, 1)
        return values

    def restore(self, ids, values, picks, forward=True):
        e = self.e
        targets = self.tensors()
        if ("coordination.target_action" in targets) != ("coordination.target_action" in values):
            raise ValueError("Snapshot uses a different coordination action interface")
        if ({key for key in targets if key.startswith("actor_encoder_")}
                != {key for key in values if key.startswith("actor_encoder_")}):
            raise ValueError("Snapshot uses a different actor encoder clock; recapture it in this configuration")
        for name, dst in targets.items():
            if name.startswith("wheel_stiction.") and name not in values:
                continue  # Legacy banks get fresh wheel perturbations at reset.
            dst[ids] = values[name][picks]
        e.motor_response.buffer[:, ids] = torch.roll(values["queue"][picks].transpose(0, 1),
                                                     e.motor_response.cursor, dims=0)
        self.p.apply(ids)
        if forward:
            self.forward()
            e.warmstart[ids] = values["sim.warmstart"][picks]

    def frame(self):
        e = self.e
        quat = e.robot.data.root_quat_w
        yaw = self.angles(quat)[:, 2]
        dx, dy = (self.anchor[:, :2] - e.observer.xy).unbind(1)
        sy, cy = yaw.sin(), yaw.cos()
        relative = self.anchor[:, 2] - yaw
        q = e._reported_positions(e.qpos[:, 7:])
        leg = (q - e.rest)[:, LEGS]
        leg[:, [0, 2]] = self.wrap(leg[:, [0, 2]])
        command = torch.zeros_like(e.rollout_omega)
        command[:, 2] = 5. * e.calibration["standing_clearance_m"]
        position = 5. * torch.stack((cy * dx + sy * dy, cy * dy - sy * dx), 1)
        age = (e.age - e.pre_enable_wait).clamp_min(0)
        reported_velocity = (e.observer.qd if self.actor_encoder_velocity_age_ms is None
                             else e.wheel_plant.actor_encoder_velocity)
        return torch.cat((e.rollout_omega * .25, -self.rotation(quat)[:, 2], command, leg,
                          reported_velocity * .05, (e.drive / e.cap).clamp(-1., 1.), position.clamp(-2., 2.),
                          relative.sin()[:, None], relative.cos()[:, None] - 1.,
                          2. * e.observer.velocity[:, :2], (age / 300.)[:, None].clamp_max(1.)), 1).clamp(-100., 100.)

    def observation(self):
        e = self.e
        wheels, belly, other = e._contact_values()
        state = torch.cat((wheels, e._clearance()[:, None], belly[:, None], other[:, None],
                           e.qvel[:, :3], e.spring_force_scale[:, :1], self.knee_gain[:, None],
                           self.tyre_scale[:, None], self.delay_delta[:, None], self.p.knee_scale[:, None]), 1)
        return self.history.flatten(1), state, e.robot.data.root_lin_vel_b

    def wheel_ground_gap(self):
        e = self.e
        plant = e.wheel_plant
        axis_z = plant.geom_mat[:, plant.wheels, 2, 2].abs().clamp_max(1.)
        depth = plant.radii * (1. - axis_z.square()).sqrt() + plant.widths * axis_z
        return plant.geom_pos[:, plant.wheels, 2] - depth - e.floor_z

    def landing_progress(self, wheel, belly, other, clearance):
        gap = self.wheel_ground_gap().amax(1).clamp_min(0.)
        proximity = (-gap / .019).exp()
        height = ((clearance - .003) / .077).clamp(0., 1.)
        shared_load = (wheel.amin(1) / .12).clamp(0., 1.)
        combined_load = (wheel.sum(1) / .55).clamp(0., 1.)
        return height * proximity * (.35 + .325 * (shared_load + combined_load)) * ~(belly | other)

    def load_transfer(self, wheels, other):
        e = self.e
        belly_load = e.contacts.data.net_forces_w[:, e.belly_contact, 2].clamp_min(0.) / e.weight
        proximity = (-self.wheel_ground_gap().amax(1).clamp_min(0.) / .018).exp()
        two_wheels = (wheels.amin(1) / .12).clamp(0., 1.) * (wheels.sum(1) / .55).clamp(0., 1.)
        return proximity * two_wheels * (1. - belly_load.clamp(0., 1.)) * ~other

    def step(self, action, horizon):
        e = self.e
        active = (e.phase != 0) & ~self.done
        if self.load_transfer_reward:
            old_wheels, _, old_other = e._contact_values()
            old_transfer = self.load_transfer(old_wheels, old_other)
            old_shaping = active & (self.kind >= 2) & (self.first[:, 1] < 0)
        if self.stiction is not None:
            self.stiction.advance(e.qvel[:, 8::3], e.drive[:, 2::3], active, self.elapsed, e.wheel_plant.static_speed)
        if self.startup_focus:
            seated = self.kind == 4
            self.startup_frames += active & seated & (self.elapsed < 20)
            self.startup_episodes += active & seated & (self.elapsed == 0)
        if self.transition_potential:
            previous_progress = self.landing_progress(*e._contact_values(), e._clearance())
        previous = e.drive / e.cap
        command = self.policy_command(action)
        e.board_requests.copy_(command * e.cap * active[:, None])
        controller = e.coordination_target_controller
        if controller is not None:
            controller.action.copy_(command)
            controller.active.copy_(active)
        e._pre_physics_step(self.zero)
        e._advance()
        e.age += 1
        self.elapsed += active.long()
        wheel, belly, other = e._contact_values()
        clearance = e._clearance()
        pitch_roll = self.angles(e.qpos[:, 3:7])[:, :2]
        angles = pitch_roll.abs().amax(1)
        out = ((e.qpos[:, HIPS] < self.hip_range[0]) | (e.qpos[:, HIPS] > self.hip_range[1])).any(1)
        knee = e._reported_positions(e.qpos[:, 7:])[:, [1, 4]]
        knee_bad = ((knee < self.knee_guard[:, 0]) | (knee > self.knee_guard[:, 1])).any(1)
        speed = (e.observer.qd.abs() > e.tensor([35.,35.,75.,35.,35.,75.])).any(1)
        if self.legacy_guards or getattr(self, "soft_joint_limits", False):
            out.zero_()
            knee_bad.zero_()
        if self.legacy_guards:
            speed.zero_()
        begun = (~self.done) & (e.phase == 0) & (e.age >= e.pre_enable_wait)
        invalid_start = begun & (~belly | (wheel.amin(1) < .005) | (e.qvel[:, 6:].abs().amax(1) > .2))
        nonfinite = ~torch.isfinite(e.qpos).all(1) | ~torch.isfinite(e.qvel).all(1)
        causes = (out, knee_bad | e.pressure_limited, angles >= .70, speed, other, ~e.observer.valid,
                  invalid_start, nonfinite)
        flags = sum(fail.long() << k for k, fail in enumerate(causes))
        ended = (active | begun) & (flags != 0)
        self.reason.copy_(torch.where(ended, flags, self.reason))
        active = active & ~ended
        self.anchor[begun, :2] = e.observer.xy[begun]
        self.anchor[begun, 2] = self.angles(e.robot.data.root_quat_w)[begun, 2]
        e.phase[begun] = 1
        e.phase[self.done | ended] = 0
        carrying = (wheel.amin(1) >= .12) & (wheel.sum(1) >= .55) & ~belly & ~other
        low = active & carrying & (clearance >= .015)
        high = active & carrying & (clearance >= .080)
        stand = active & upright(wheel, belly, other, clearance, e.height, pitch_roll, e.qvel[:, 3:6])
        rate = e.qvel[:, 3:5].abs().amax(1)
        self.support_steps += high
        self.fast_support_steps += high & (rate > .5)
        reached = torch.stack((low, high, stand), 1)
        self.duration.copy_(torch.where(reached, self.duration + 1, 0))
        self.longest_stance_start.copy_(torch.where(
            self.duration[:, 2] > self.longest[:, 2],
            self.elapsed - self.duration[:, 2] + 1, self.longest_stance_start))
        self.longest.copy_(torch.maximum(self.longest, self.duration))
        self.peak.copy_(torch.maximum(self.peak, torch.where(active & carrying, clearance, 0.)))
        lift = active & ~belly & (clearance >= .020)
        fell = active & self.was_loaded & belly & ~self.past_belly
        for i, event in enumerate((lift, low, high, fell, ended)):
            self.first[:, i] = torch.where(event & (self.first[:, i] < 0), self.elapsed, self.first[:, i])
        self.lifted |= lift
        self.recontact |= fell
        self.was_loaded |= low
        self.past_belly.copy_(belly)
        self.saturation += active * (e.drive.abs() >= .99 * e.cap).float().mean(1)
        if not self.use_field_rewards:
            return self.finish_step(torch.zeros_like(clearance), ended, horizon)
        reward = .010 * low + .015 * high + .010 * stand - .75 * fell - 1. * ended
        if self.load_transfer_reward:
            transfer = self.load_transfer(wheel, other)
            # Advance the potential toward a successful catch and clear it on failure.
            terminal = low | ended
            transfer = torch.where(terminal, low.float(), transfer)
            reward += self.load_transfer_reward * (.995 * transfer - old_transfer) * old_shaping
        if self.bridge_coverage:
            bridge = (self.kind == 2) | (self.kind == 3)
            reward += .007 * high * bridge + .35 * (self.duration[:, 1] >= 31) * ~self.flags[:, 0] * bridge
        if self.startup_focus:
            prefix_motion = seated & (self.elapsed > 0) & (self.elapsed <= 40) & (active | ended)
            growth = (e.qpos[:, [8, 11]] - self.seated_pose[:, [8, 11]]) * self.flex_direction
            self.startup_flex.copy_(torch.maximum(self.startup_flex, torch.where(prefix_motion, growth.amin(1), 0.)))
            self.startup_initial_height.copy_(torch.where(begun & seated, clearance, self.startup_initial_height))
            gain = clearance - self.startup_initial_height
            self.startup_clearance.copy_(torch.maximum(self.startup_clearance, torch.where(prefix_motion, gain, 0.)))
            self.startup_stops += ended & seated & (self.elapsed <= 40)
            right_rate = e.qvel[:, 6].clamp_min(0.)
            projected_margin = self.hip_range[1, 0] - e.qpos[:, 7] - .08 * right_rate
            risk = (1. - projected_margin / .16).clamp(0., 1.) * (right_rate / 2.).clamp_max(1.)
            reward -= .025 * risk.square() * (prefix_motion & active)
            reward += .018 * (gain / .020).clamp(0., 1.) * (seated & (self.elapsed > 20) & active) * ~belly
        if self.seated_prefix:
            prefix = (self.kind == 4) & (self.elapsed <= 20)
            knee_motion = (e.qpos[:, [8, 11]] - self.seated_pose[:, [8, 11]]) * self.flex_direction
            flex = (knee_motion / .04).clamp(0., 1.).amin(1)
            attitude = ((pitch_roll - self.seated_angles).abs().amax(1) / .08).square().clamp_max(1.)
            flex_weight = .020 if self.startup_focus else .008
            reward += (flex_weight * flex - .008 * attitude) * (prefix & active)
        if self.transition_potential:
            progress = self.landing_progress(wheel, belly, other, clearance)
            bridge = (self.kind >= 2) & (active | ended)
            if self.seated_prefix:
                bridge &= ~prefix
            reward += self.transition_potential * (.995 * progress * active - previous_progress) * bridge
        reward -= .002 * ((e.drive / e.cap - previous).square().mean(1)) * active
        if self.supported_rate_cost:
            # The cap keeps the combined low and high support reward positive.
            rate_penalty = torch.where(high, (rate / .5).square().clamp_max(1.5), 0.)
            reward -= self.supported_rate_cost * rate_penalty
        if self.early_stance_bonus:
            # A 3-second hold needs to start within the first 1.5 seconds of the A evaluation.
            early = high & (self.kind == 1) & (self.elapsed <= 150)
            angle_fit = 1. - (angles / .13962634).square().clamp_max(1.)
            height_fit = 1. - ((clearance - e.height) / .025).square().clamp_max(1.)
            reward += torch.where(early, .5 * self.early_stance_bonus * (angle_fit + height_fit), 0.)
        if self.bridge_hip_brake_cost:
            hip = e.qpos[:, HIPS]
            speed = e.qvel[:, [6, 9]]
            margin = torch.where(speed >= 0., self.hip_range[1] - hip, hip - self.hip_range[0])
            # Penalize approaching the boundary while allowing a hip already moving away to recover.
            projected = margin - .08 * speed.abs()
            risk = (1. - projected / .16).clamp(0., 1.) * (speed.abs() / 2.).clamp_max(1.)
            braking_window = clearance < .080
            if self.seated_prefix:
                recently_loaded = (self.first[:, 2] >= 0) & (self.elapsed - self.first[:, 2] <= 30)
                braking_window |= recently_loaded
            transition = active & ((self.kind == 2) | (self.kind == 3)) & braking_window
            reward -= self.bridge_hip_brake_cost * risk.square().amax(1) * transition
        if self.hip_margin_cost:
            hip = e.qpos[:, HIPS]
            margin = torch.minimum(hip - self.hip_range[0], self.hip_range[1] - hip)
            approach = (1. - margin / .18).clamp(0., 1.).square().amax(1)
            reward -= self.hip_margin_cost * approach * active
        milestones = ((self.duration[:, 1] >= 31, .25), (self.duration[:, 1] >= 101, .65),
                      (self.duration[:, 2] >= 301, 1.), (self.duration[:, 2] >= 1001, 2.))
        for index, (achieved, bonus) in enumerate(milestones):
            reward += bonus * (achieved & ~self.flags[:, index])
            self.flags[:, index] |= achieved
        return self.finish_step(reward, ended, horizon)

    def finish_step(self, reward, ended, horizon):
        e = self.e
        timeout = ~self.done & ~ended & (self.elapsed >= horizon)
        self.done |= ended | timeout
        e.phase[self.done] = 0
        self.history.copy_(torch.cat((self.history[:, 1:], self.frame()[:, None]), 1))
        return reward, ended, timeout
