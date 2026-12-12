"""Isaac Lab direct task for the wheel-leg Fudan PPO experiment."""
import math
import os
import torch

FORWARD_VELOCITY_GATE = os.environ.get("WHEELLEG_DISABLE_FORWARD_GATE") != "1"
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import (
    CollisionPropertiesCfg, CuboidCfg, PhysxCfg, RigidBodyMaterialCfg, SimulationCfg, UsdFileCfg,
)
from isaaclab.utils import configclass

HISTORY_STEPS = 5
from observer import QualifiedObserver, angles, rotation, wrap
from plant import MotorResponse, Plant

LEGS = [0, 1, 3, 4]
HIPS = [0, 3]
KNEES = [1, 4]
WHEELS = [2, 5]
STAGES = ("balance", "recovery", "seated")


@configclass
class WheelLegCfg(DirectRLEnvCfg):
    decimation = 20
    episode_length_s = 24.0
    action_space = 6
    observation_space = {"policy": 31, "history": 155, "critic": 38, "velocity_target": 3}
    state_space = 0
    sim: SimulationCfg = SimulationCfg(dt=.0005, render_interval=20, device="cuda:0")


def scene_cfg(model, usd_path, num_envs):
    defaults = {j["name"]: (sum(j["range"]) / 2 if j["range"] else 0.) for j in model["joints"]}

    @configclass
    class WheelLegSceneCfg(InteractiveSceneCfg):
        robot = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Robot", spawn=UsdFileCfg(usd_path=str(usd_path), activate_contact_sensors=True),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0., 0., .5), joint_pos=defaults),
            actuators={"effort": ImplicitActuatorCfg(
                joint_names_expr=[".*"], stiffness=0., damping=0.,
                effort_limit_sim=1000., velocity_limit_sim=2000.)},
        )
        floor = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Floor",
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0., 0., model["floor_z"] - .05)),
            spawn=CuboidCfg(size=(2.8, 2.8, .1), collision_props=CollisionPropertiesCfg(),
                            physics_material=RigidBodyMaterialCfg(static_friction=model["floor_friction"],
                                                                  dynamic_friction=model["floor_friction"])),
        )
        contacts = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", update_period=0.,
                                    track_air_time=False, debug_vis=False)

    return WheelLegSceneCfg(num_envs=num_envs, env_spacing=3., replicate_physics=True)


class WheelLegEnv(DirectRLEnv):
    def __init__(self, bundle, geometry, usd_path, num_envs, stage, seed, device, *, getup_progress=False, seated_specialist=False):
        self.model = model = apply_wheel_geometry(bundle["models"][geometry], {'mode': 'board-field', 'board_axes': True, 'post_ramp_history': True, 'calibrated_drive': True, 'measured_tyre': True, 'bench_sha256': '2c621cc3225cc7b497af491540e32bbb271c6bac785d9e0ec593d12cadd113ce', 'low_current_source': '2cbf26f923af3dcb382184301b373ca90aa9317c46f686fe94be191d6cc1a276', 'reverse_curve': True, 'low_gain_nm_per_a': [0.07726948366520241, 0.08176899284118622], 'reverse_gain_ratio': [2.0498020705725475, 2.4230400026792536], 'locked_inertia_kg_m2': [0.0023354262271351157, 0.002335426227142949], 'forward': [-1.0, -1.0], 'board_encoder_ratio': [0.9355751633343828, 0.8989540695843828], 'measured_tyre_mm': [117, 25], 'peak_friction': 0.75, 'traction': [0.1, 0.25], 'static_friction_nm': [0.05006670157408379, 0.05559732545476163], 'static_transition_rad_s': 0.12, 'field_mechanics': {'com': [-0.04352369661645868, 0.0248956573921839, -0.038475832607688804], 'knee_contact': {'friction': 0.0, 'normal_arm_m': 0.02907168313731367, 'normal_damping_ns_m': 7099.2242924926395, 'normal_stiffness_n_m': 828242.8341241414, 'signed_threshold_rad': [-2.667416147761869, -2.6], 'source': 'shared_knee_stop_full_h723_replay', 'tangent_arm_m': 0.024000000000168845}, 'knee_peaks_nm': [0.0, 0.0], 'knee_centres_rad': [2.6569795896265833, 2.555795935572291], 'knee_width_rad': 0.04363323129985824, 'knee_contact_relief': {'peaks_nm': [16.0, 0.0], 'centres_rad': [2.6569795896265833, 2.555795935572291], 'width_rad': 0.04363323129985824, 'soft_cap_nm': 10.0, 'soft_onset_nm': 12.0, 'softening_bend_rad': [2.596, 2.618]}, 'mirrored_knee_flexion_rad': 3.77, 'chassis_support_roll_trim_deg': -1.25, 'chassis_support_pitch_trim_deg': -0.38, 'chassis_torsional_friction_m': 0.03}, 'wheel_joint': [{'name': 'r_wheel_Joint', 'armature': 0.002, 'friction_loss': 0.0164297360817508, 'damping': 0.0001}, {'name': 'l_wheel_Joint', 'armature': 0.002, 'friction_loss': 0.018338288963417826, 'damping': 0.0001}], 'contact_update_ms': 2, 'right_knee_loaded_response': {'knee_gate_nm': [2.0, 8.0], 'hip_viscous_nm_s': 0.0, 'right_forward_gain_scale': 2.0, 'hip_positive_speed_full_rad_s': 0.5}, 'reverse_speed_taper_rad_s': [14.0, 24.0], 'left_knee_compressed_spring': [2.81, 3.03, 0.8, 3.25, 3.4], 'right_knee_compressed_spring': [2.81, 3.03, 0.8, 3.25, 3.4], 'imu_position_body_m': [-0.29, 0.0, -0.1], 'h723_support_impact_gain_scale': 0.0, 'right_hip_drive_delay_steps': 0, 'hero_fold_profile': {'knee_bound_rad': 3.95, 'spring_free_pin_m': 0.24540657317855852, 'lateral_com_scale': 0.0, 'cushion': [[3.4, 0.18, 4.0], [3.7, 0.16, 28.0]], 'hero_delay_steps': [0, 0, 0, 0, 0, 0], 'hero_time_constants_s': [0.019440000000000002, 0.014400000000000001, 0.019440000000000002, 0.00768, 0.0, 0.0], 'hero_driver_gain': [0.9285913696491458, 0.9842029301242267, 0.930787177764345, 0.99395574946206, 1.1092723999680385, 1.111780848454147], 'wheel_cap_nm': 2.0, 'hip_guard_rad': [[2.0476879119873046, -3.774514933220394], [3.779881668169753, -2.0755740642547607]], 'motor_speed_slope': [0.4, 0.2, 0.4, 0.2, 0.0, 0.0], 'motor_speed_onset': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}})
        self.calibration = c = bundle["calibration"]
        if (model["physics_dt_s"], model["pd_dt_s"], c["policy_dt_s"]) != (.0005, .002, .01):
            raise ValueError("The body and motor cadences have changed")
        cfg = WheelLegCfg(scene=scene_cfg(model, usd_path, num_envs), seed=seed,
                          sim=SimulationCfg(dt=.0005, render_interval=20, device=device, physx=PhysxCfg(
                              enable_external_forces_every_iteration=True)))
        super().__init__(cfg)
        self.robot, self.contacts = self.scene["robot"], self.scene["contacts"]
        self.ids = [self.robot.joint_names.index(j["name"]) for j in model["joints"]]
        self.wheel_contacts = [self.contacts.body_names.index(name) for name in ("right_wheel", "left_wheel")]
        self.belly_contact = self.contacts.body_names.index(model["bodies"][0]["name"])
        self.other_contacts = [i for i in range(len(self.contacts.body_names))
                               if i != self.belly_contact and i not in self.wheel_contacts]
        init_sensor(self,bundle)
        self.plant = Plant(model, c, self.device)
        self.motor_response = MotorResponse(field_motor_response(bundle["motor_response"], {'right_hip_drive_delay_steps': 0}), num_envs, model["pd_dt_s"], self.device)
        self.wheel_plant = WheelPlant(self, {'mode': 'board-field', 'board_axes': True, 'post_ramp_history': True, 'calibrated_drive': True, 'measured_tyre': True, 'bench_sha256': '2c621cc3225cc7b497af491540e32bbb271c6bac785d9e0ec593d12cadd113ce', 'low_current_source': '2cbf26f923af3dcb382184301b373ca90aa9317c46f686fe94be191d6cc1a276', 'reverse_curve': True, 'low_gain_nm_per_a': [0.07726948366520241, 0.08176899284118622], 'reverse_gain_ratio': [2.0498020705725475, 2.4230400026792536], 'locked_inertia_kg_m2': [0.0023354262271351157, 0.002335426227142949], 'forward': [-1.0, -1.0], 'board_encoder_ratio': [0.9355751633343828, 0.8989540695843828], 'measured_tyre_mm': [117, 25], 'peak_friction': 0.75, 'traction': [0.1, 0.25], 'static_friction_nm': [0.05006670157408379, 0.05559732545476163], 'static_transition_rad_s': 0.12, 'field_mechanics': {'com': [-0.04352369661645868, 0.0248956573921839, -0.038475832607688804], 'knee_contact': {'friction': 0.0, 'normal_arm_m': 0.02907168313731367, 'normal_damping_ns_m': 7099.2242924926395, 'normal_stiffness_n_m': 828242.8341241414, 'signed_threshold_rad': [-2.667416147761869, -2.6], 'source': 'shared_knee_stop_full_h723_replay', 'tangent_arm_m': 0.024000000000168845}, 'knee_peaks_nm': [0.0, 0.0], 'knee_centres_rad': [2.6569795896265833, 2.555795935572291], 'knee_width_rad': 0.04363323129985824, 'knee_contact_relief': {'peaks_nm': [16.0, 0.0], 'centres_rad': [2.6569795896265833, 2.555795935572291], 'width_rad': 0.04363323129985824, 'soft_cap_nm': 10.0, 'soft_onset_nm': 12.0, 'softening_bend_rad': [2.596, 2.618]}, 'mirrored_knee_flexion_rad': 3.77, 'chassis_support_roll_trim_deg': -1.25, 'chassis_support_pitch_trim_deg': -0.38, 'chassis_torsional_friction_m': 0.03}, 'wheel_joint': [{'name': 'r_wheel_Joint', 'armature': 0.002, 'friction_loss': 0.0164297360817508, 'damping': 0.0001}, {'name': 'l_wheel_Joint', 'armature': 0.002, 'friction_loss': 0.018338288963417826, 'damping': 0.0001}], 'contact_update_ms': 2, 'right_knee_loaded_response': {'knee_gate_nm': [2.0, 8.0], 'hip_viscous_nm_s': 0.0, 'right_forward_gain_scale': 2.0, 'hip_positive_speed_full_rad_s': 0.5}, 'reverse_speed_taper_rad_s': [14.0, 24.0], 'left_knee_compressed_spring': [2.81, 3.03, 0.8, 3.25, 3.4], 'right_knee_compressed_spring': [2.81, 3.03, 0.8, 3.25, 3.4], 'imu_position_body_m': [-0.29, 0.0, -0.1], 'h723_support_impact_gain_scale': 0.0, 'right_hip_drive_delay_steps': 0, 'hero_fold_profile': {'knee_bound_rad': 3.95, 'spring_free_pin_m': 0.24540657317855852, 'lateral_com_scale': 0.0, 'cushion': [[3.4, 0.18, 4.0], [3.7, 0.16, 28.0]], 'hero_delay_steps': [0, 0, 0, 0, 0, 0], 'hero_time_constants_s': [0.019440000000000002, 0.014400000000000001, 0.019440000000000002, 0.00768, 0.0, 0.0], 'hero_driver_gain': [0.9285913696491458, 0.9842029301242267, 0.930787177764345, 0.99395574946206, 1.1092723999680385, 1.111780848454147], 'wheel_cap_nm': 2.0, 'hip_guard_rad': [[2.0476879119873046, -3.774514933220394], [3.779881668169753, -2.0755740642547607]], 'motor_speed_slope': [0.4, 0.2, 0.4, 0.2, 0.0, 0.0], 'motor_speed_onset': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}})
        self.ramp_s = bundle["startup_ramp_s"]
        if not math.isfinite(self.ramp_s) or self.ramp_s <= 0.:
            raise ValueError("Expected a positive board startup ramp duration")
        self.observer = QualifiedObserver(num_envs, self.device, c["wheel_radius_m"])
        import os as _gate_os
        self.forward_velocity_gate = _gate_os.environ.get("WHEELLEG_DISABLE_FORWARD_GATE") != "1"
        self.rest = self.tensor(c["standing_default_rad"])
        self.rated, self.free, self.effort, self.knee_limits = (
            self.tensor(model["controller"][key]) for key in ("rated", "free", "joint_effort", "target_knees"))
        self.cap = self.tensor([44.0, 44.0, 2.0, 44.0, 44.0, 2.0])
        self.kp = self.tensor([40., 60., 0., 40., 60., 0.])
        self.kd = self.tensor([2., 2., c["wheel_kd"], 2., 2., c["wheel_kd"]])
        self.bound = self.tensor([1., 1., 2., 1., 1., 2.])
        self.weight = c["mass_kg"] * 9.81
        self.height = model["standing_clearance_m"]
        self.floor_z = model["floor_z"]
        self.stage = STAGES.index(stage)
        self.getup_progress = getup_progress
        self.seated_specialist = seated_specialist
        # Preserve the original mapping for small residuals near the standing posture.
        self.extra_action_range = self.tensor([.60, .35, 0., .60, .35, 0.])
        # Static CAD-model equilibrium within the original motor-side limits.
        self.standing_pd_offset = self.tensor([-.1913, -.19881, 0., .18936, .19862, 0.])
        self.standing_motor = self.tensor([2.30, -9.95, 0., 2.37, -9.95, 0.])
        self.banks = [self.tensor(bundle["banks"][geometry][k]) for k in STAGES]
        self.banks[2] = start_bank(self)
        self.random = torch.Generator(device=self.device).manual_seed(seed)
        self.actions = torch.zeros(num_envs, 6, device=self.device)
        self.previous_action = torch.zeros_like(self.actions)
        self.history = torch.zeros(num_envs, HISTORY_STEPS, 31, device=self.device)
        self.fresh = torch.ones(num_envs, dtype=torch.bool, device=self.device)
        self.phase = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.age = torch.zeros_like(self.phase)
        self.stable = torch.zeros_like(self.phase)
        self.balance_ticks = torch.zeros_like(self.phase)
        self.handoff_ticks = torch.zeros_like(self.phase)
        self.slide_origin = torch.zeros(num_envs, 2, device=self.device)
        self.observer_origin, self.heading = torch.zeros_like(self.slide_origin), torch.zeros(num_envs, device=self.device)
        self.last_velocity = torch.zeros(num_envs, 3, device=self.device)
        self.last_clearance = torch.zeros_like(self.heading)
        self.pressure_limited = torch.zeros_like(self.fresh)
        self.last_success = torch.zeros_like(self.fresh)
        self.last_ready = torch.zeros_like(self.fresh)
        self.lifted_from_seat = torch.zeros_like(self.fresh)
        self.supported_from_seat = torch.zeros_like(self.fresh)
        self.seated_milestones = torch.zeros(3, dtype=torch.long, device=self.device)
        self.seated_peak_clearance = torch.zeros((), device=self.device)
        self.last_dual = torch.zeros_like(self.fresh)
        self.support_ticks = torch.zeros_like(self.phase)
        self.peak_ticks = torch.zeros((len(STAGES), 2), dtype=torch.int64, device=self.device)
        self.counts = torch.zeros(6, dtype=torch.int64, device=self.device)
        self.episode_stage = torch.zeros((len(STAGES), num_envs), dtype=torch.bool, device=self.device)
        self.episode_counts = torch.zeros((len(STAGES), 4), dtype=torch.int64, device=self.device)
        self.stage_ids = torch.arange(len(STAGES), device=self.device)[:, None]
        self.gyro_noise = self.tensor(c.get("gyro_std_rad_s", [0., 0., 0.]))
        self.rollout_omega = torch.zeros_like(self.last_velocity)
        self.drive = torch.zeros_like(self.actions)
        self.last_encoder_deflection = torch.zeros_like(self.actions)
        uncertainty = model.get("rollout_randomization", {})
        self.uncertainty = {}
        for parameter in ("spring_force", "motor_effectiveness", "encoder_deflection"):
            low, high = uncertainty.get(parameter, (1., 1.))
            if not (math.isfinite(low) and math.isfinite(high) and 0. < low <= high):
                raise ValueError(f"Invalid physics randomization range for {parameter}")
            self.uncertainty[parameter] = (low, high)
        self.spring_force_scale = torch.ones_like(self.actions[:, :1])
        self.motor_effectiveness = torch.ones_like(self.actions)
        self.encoder_deflection_scale = torch.ones_like(self.actions)
        self.pre_enable_wait = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.terrain_z = self.scene.env_origins[:, 2] + self.floor_z

        belly = model["bodies"][0]
        points = []
        for geom in belly["geoms"]:
            if geom["kind"] == "mesh":
                rot = rotation(self.tensor([geom["quat"]]))[0]
                points.append(self.tensor(geom["vertices"]) @ rot.T + self.tensor(geom["pos"]))
            elif geom["kind"] == "box":
                corners = self.tensor([[a, b, d] for a in (-1., 1.) for b in (-1., 1.) for d in (-1., 1.)])
                rot = rotation(self.tensor([geom["quat"]]))[0]
                points.append((corners * self.tensor(geom["size"])) @ rot.T + self.tensor(geom["pos"]))
        if not points and self._sphere_centres is not None:
            points.append(self._sphere_centres)
        if not points:
            raise ValueError("A calibrated belly collider is required")
        self.belly_points = torch.cat(points, dim=0)

    def tensor(self, values):
        return torch.as_tensor(values, dtype=torch.float32, device=self.device)

    def _leg_offsets(self, q):
        delta = q - self.rest
        return torch.stack((wrap(delta[:, 0]), delta[:, 1], wrap(delta[:, 3]), delta[:, 4]), dim=1)

    def _clearance(self):
        up = rotation(self.qpos[:,3:7])[:, 2]
        return self.robot.data.root_pos_w[:, 2] + (up @ self.belly_points.T).amin(-1) - self.terrain_z

    def _pre_physics_step(self, actions):
        self.previous_action.copy_(self.actions)
        self.actions.copy_(actions.clamp(-self.bound, self.bound))
        self.goal = self.rest + .5 * self.actions
        if self.getup_progress:
            actions = self.actions
            beyond = ((actions.abs() - .6) / .4).clamp(0., 1.)
            self.goal += self.extra_action_range * actions.sign() * beyond
        self.goal[:, KNEES] = self.goal[:, KNEES].clamp(self.knee_limits[:, 0], self.knee_limits[:, 1])
        self.pressure_limited.zero_()

    def _reported_positions(self, q):
        if self.plant.encoder_deflection is None:
            return self.wheel_plant.board_view(q)
        motor = self.motor_response.value * self.motor_effectiveness * self.encoder_deflection_scale
        return self.wheel_plant.board_view(self.plant.encoder_positions(q, motor))

    def _apply_action(self):
        index = (self._sim_step_counter - 1) % 20
        self.wheel_plant.sample_estimator_feedback(index)
        if index % 4 == 0:
            update_sensor(self)
        phase = getattr(getattr(self, 'wheel_plant', None), 'estimator_phase_steps', 0)
        if index % 10 == phase:
            q = self.robot.data.joint_pos[:, self.ids]
            qd = self.robot.data.joint_vel[:, self.ids]
            measured = self._reported_positions(q)
            qd = self.wheel_plant.board_view(qd)
            if self.wheel_plant.delayed_feedback is not None:
                q, qd, measured = self.wheel_plant.delayed_feedback
            if self.plant.encoder_deflection is not None:
                deflection = measured - self.wheel_plant.board_view(q)
                qd = qd + (deflection - self.last_encoder_deflection) / .005
                self.last_encoder_deflection.copy_(deflection)
            quat = self.robot.data.root_quat_w
            v = self.wheel_plant.imu_velocity_world(self.robot.data.root_lin_vel_w)
            noise = torch.randn_like(self.rollout_omega)
            gyro_sources = getattr(self, 'paired_gyro_sources', None)
            if gyro_sources is not None:
                noise = noise[gyro_sources]
            omega = self.robot.data.root_ang_vel_b + noise * self.gyro_noise
            self.rollout_omega.copy_(omega)
            acc = (v - self.last_velocity) / .005
            self.last_velocity.copy_(v)
            self.observer.update(measured, qd, quat, omega, acc)
        if index % 4:
            return
        true_q = self.robot.data.joint_pos[:, self.ids]
        q, qd = self._reported_positions(true_q), self.observer.qd
        error = self.goal - q
        error[:, HIPS] = wrap(error[:, HIPS])
        velocity = torch.zeros_like(self.goal)
        velocity[:, WHEELS] = 20. * self.actions[:, WHEELS]
        requested = (self.kp * error + self.kd * (velocity - qd)).clamp(-self.effort, self.effort)
        ratio = self.plant.linkage(q)
        side = self.plant.sign
        motor, speed = requested.clone(), qd.clone()
        motor[:, HIPS] = side * (requested[:, HIPS] - ratio * requested[:, KNEES])
        motor[:, KNEES] = side * ratio * requested[:, KNEES]
        speed[:, HIPS] = side * qd[:, HIPS]
        speed[:, KNEES] = side * (qd[:, HIPS] + qd[:, KNEES] / ratio)
        motor = self.board_requests
        controller = getattr(self, 'coordination_target_controller', None)
        if controller is not None:
            motor = controller.request(q, qd, motor)
        upper = self.cap * ((self.free - speed) / (self.free - self.rated)).clamp(0., 1.)
        lower = -self.cap * ((self.free + speed) / (self.free - self.rated)).clamp(0., 1.)
        elapsed = (self.age - self.pre_enable_wait).float() * self.step_dt + index * self.physics_dt
        ramp = (elapsed / self.ramp_s).clamp(0., 1.)
        if self.getup_progress:
            ramp = torch.where(self.pre_enable_wait > 0, ramp, 1.)
        self.drive.copy_(motor * ramp[:, None] * (self.phase > 0)[:, None])
        applied = self.wheel_plant.update(self.drive) * self.motor_effectiveness
        if controller is not None and hasattr(controller, 'record_executed'):
            controller.record_executed(true_q, applied)
        effort, invalid = self.plant.effort(true_q, self.robot.data.joint_vel[:, self.ids], applied,
                                            spring_scale=self.spring_force_scale)
        self.pressure_limited.logical_or_(invalid)
        effort = self.wheel_plant.field_effort(effort, true_q, applied)
        self.robot.set_joint_effort_target(effort, joint_ids=self.ids)

    def _contact_values(self):
        forces = self.contacts.data.net_forces_w
        wheels = forces[:, self.wheel_contacts, 2].clamp_min(0.) / self.weight
        belly = forces[:, self.belly_contact].norm(dim=-1) > 2.
        forbidden = forces[:, self.other_contacts].norm(dim=-1).amax(-1) > 2.
        return wheels, belly, forbidden

    def _get_dones(self):
        self.age.add_(1)
        wheels, belly, other = self._contact_values()
        roll_pitch = angles(self.qpos[:,3:7])[:, :2].abs().amax(-1)
        distance = (self.robot.data.root_pos_w[:, :2] - self.slide_origin).norm(dim=-1)
        clearance = self._clearance()
        dual = (wheels >= .02).all(-1)
        self.last_dual.copy_(dual)
        begin = (self.phase == 0) & (self.age >= self.pre_enable_wait)
        self.phase.copy_(torch.where(begin, 1, self.phase))
        self.observer_origin.copy_(torch.where(begin[:, None], self.observer.xy, self.observer_origin))
        ready = ((roll_pitch <= math.radians(8.)) & dual & ~belly
                 & ((clearance - self.height).abs() <= .02)
                 & (self.qvel[:,3:6].abs().amax(-1) <= .5)
                 & (self.observer.velocity[:, 0].abs() <= .08 if self.forward_velocity_gate
                    else torch.ones_like(self.observer.valid))
                 & (self._leg_offsets(self.robot.data.joint_pos[:, self.ids]).abs().amax(-1) <= .15)
                 & (self.observer.confidence >= .5))
        self.last_ready.copy_(ready)
        self.stable.copy_(torch.where((self.phase == 1) & ready, self.stable + 1, 0))
        if self.getup_progress:
            supported = (self.phase > 0) & dual & ~belly & (clearance > .02)
            self.support_ticks.copy_(torch.where(supported, self.support_ticks + 1, 0))
            ticks = torch.stack((self.support_ticks, self.stable), dim=-1)
            self.peak_ticks.copy_(torch.maximum(self.peak_ticks,
                torch.where(self.episode_stage[:, :, None], ticks, 0).amax(dim=1)))
        transfer = (self.phase == 1) & (self.stable >= 100)
        self.phase.copy_(torch.where(transfer, 2, self.phase))
        self.slide_origin.copy_(torch.where(transfer[:, None], self.robot.data.root_pos_w[:, :2], self.slide_origin))
        self.handoff_ticks += (self.phase == 2).long()
        self.phase.copy_(torch.where((self.phase == 2) & (self.handoff_ticks >= 30), 3, self.phase))
        self.balance_ticks += (self.phase == 3).long()
        full_hold = (self.phase == 3) & ready & (self.balance_ticks >= 1000)
        self.last_success.copy_(transfer if self.seated_specialist else full_hold)
        limit = torch.where(self.phase >= 2, .30, .60)
        start_invalid = begin & (self.pre_enable_wait > 0) & (
            (~belly) | (wheels < .005).any(-1) | (self.robot.data.joint_vel.abs().amax(-1) > .2))
        failure = ((roll_pitch > math.radians(40.)) | self.pressure_limited | other | (distance > limit)
                   | (~self.observer.valid) | start_invalid | ((self.phase >= 2) & ~ready)
                   | ((self.phase == 1) & (self.age - self.pre_enable_wait > 1200)))
        if self.getup_progress:
            # A dropped balance/recovery start should provide another fresh attempt quickly.
            failure |= (self.pre_enable_wait == 0) & (self.age > 30) & belly
        self.last_success.logical_and_(~failure)
        done = failure | self.last_success
        timeout = (self.episode_length_buf >= self.max_episode_length - 1) & ~done
        outcomes = torch.stack((self.last_success, failure, timeout), dim=-1)
        self.episode_counts[:, 1:] += (self.episode_stage[:, :, None] & outcomes).sum(1)
        self.counts += torch.stack((done.sum(), (self.last_success & full_hold).sum(), transfer.sum(), start_invalid.sum(),
                                   ((self.phase > 0) & dual & ~belly).sum(), self.pressure_limited.sum()))
        if self.seated_specialist:
            seated = self.episode_stage[2] & (self.age > self.pre_enable_wait) & ~failure
            lift = seated & ~belly & (clearance >= .02)
            support = seated & (self.support_ticks >= 5)
            knee_cap = (self.drive[:, KNEES].abs() >= 19.9).any(-1)
            self.seated_milestones += torch.stack(((lift & ~self.lifted_from_seat).sum(),
                (support & ~self.supported_from_seat).sum(), (seated & knee_cap).sum()))
            self.lifted_from_seat.logical_or_(lift)
            self.supported_from_seat.logical_or_(support)
            peak = torch.where(seated, clearance, 0.).amax()
            self.seated_peak_clearance.copy_(torch.maximum(self.seated_peak_clearance, peak))
        return done, timeout

    def _get_rewards(self):
        z = self._clearance()
        lift = (z.clamp(0., self.height) - self.last_clearance.clamp(0., self.height)) * 12.
        self.last_clearance.copy_(z)
        rp = angles(self.qpos[:,3:7])[:, :2]
        upright = torch.exp(-rp.square().sum(-1) / math.radians(15.)**2)
        park = torch.exp(-(self.observer.velocity[:, 0] / .15).square())
        posture = torch.exp(-self._leg_offsets(self.robot.data.joint_pos[:, self.ids]).square().sum(-1) / .2**2)
        jerk = (self.actions - self.previous_action).square().sum(-1)
        shaping = .01 * (upright + park + posture + self.last_dual.float() - 1.) + lift - .002 * jerk
        if self.getup_progress:
            wheels, belly, _ = self._contact_values()
            supported = ((wheels.amin(-1) - .02) / .28).clamp(0., 1.) * ~belly
            above_floor = (z / .055).clamp(0., 1.)
            height_track = torch.exp(-((z - self.height) / .045).square())
            angular = self.qvel[:,3:6]
            calm = torch.exp(-angular.square().sum(-1) / .8**2)
            balance_reward = .016 * upright + .010 * park + .012 * posture + .016 * height_track + .010 * calm
            shaping = above_floor * supported * balance_reward + lift - .002 * jerk - .016 * belly
            # Guide the seated entry toward freeing the wheels and then tucking the knees.
            # Staying on the belly always incurs a net contact cost.
            relieved = (1. - wheels.sum(-1) / .30).clamp(0., 1.)
            q = self.robot.data.joint_pos[:, self.ids]
            tucked = ((self.banks[2][0, [8, 11]] - q[:, KNEES]) * self.plant.sign / .55)
            tucked = tucked.clamp(0., 1.).amin(-1)
            shaping += (self.pre_enable_wait > 0) * belly * (.004 * relieved + .007 * tucked)
            if self.seated_specialist:
                relative = self._leg_offsets(q).reshape(-1, 2, 2)
                mismatch = (relative[:, 0] + relative[:, 1]).square().sum(-1).clamp_max(1.)
                # The geometry is mirrored. Motor response remains independently randomized.
                shaping -= (self.pre_enable_wait > 0) * .02 * mismatch
                forward_progress = (z / self.height).clamp(0., 1.)
                shaping += .025 * forward_progress * supported
        return torch.where(self.phase > 0, shaping + .02 * self.last_ready, 0.) + (
            3. * self.last_success - 2. * (self.reset_terminated & ~self.last_success))

    def _get_observations(self):
        q = self._reported_positions(self.robot.data.joint_pos[:, self.ids])
        quat = self.robot.data.root_quat_w
        rot = rotation(quat)
        yaw = angles(quat)[:, 2]
        r = self.observer_origin - self.observer.xy
        norm = r.norm(dim=-1).clamp_min(.4)
        r = .4 * r / norm[:, None]
        realign = (self.observer.confidence < .25) | self.observer.realign
        self.observer_origin.copy_(torch.where(realign[:, None], self.observer.xy, self.observer.xy + r))
        self.heading.copy_(torch.where(realign, yaw, self.heading))
        self.observer.realign.zero_()
        r = self.observer_origin - self.observer.xy
        x, y = r.unbind(-1)
        c, s = yaw.cos(), yaw.sin()
        angle = self.heading - yaw
        reference = torch.stack(((5. * (c*x + s*y)).clamp(-2, 2), (5. * (c*y - s*x)).clamp(-2, 2),
                                 angle.sin(), angle.cos() - 1., * (2. * self.observer.velocity[:, :2]).unbind(-1)), dim=1)
        command = torch.zeros_like(rot[:, 2])
        command[:, 2] = 5. * self.calibration["standing_clearance_m"]
        live = torch.cat((self.rollout_omega * .25, -rot[:, 2], command, self._leg_offsets(q),
                          self.observer.qd * .05, self.actions, reference), dim=1).clamp(-100., 100.)
        history = torch.cat((self.history[:, 1:], live[:, None]), dim=1)
        self.history = torch.where(self.fresh[:, None, None], live[:, None], history).contiguous()
        self.fresh.zero_()
        velocity = self.robot.data.root_lin_vel_b.clone()
        wheels, belly, _ = self._contact_values()
        critic = torch.cat((live, velocity, wheels, belly[:, None].float(), self._clearance()[:, None]), dim=1)
        return {"policy": live, "history": self.history.flatten(1), "critic": critic, "velocity_target": velocity}

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        reset_sensor(self,env_ids)
        count = len(env_ids)
        stage = torch.full((count,), self.stage, dtype=torch.long, device=self.device)
        if self.stage:
            draw = torch.rand(count, generator=self.random, device=self.device)
            if self.seated_specialist:
                stage = torch.where(draw < .25, 1, 2)
            elif self.getup_progress:
                # Keep an anchor batch of balance and recovery when progressing to the floor.
                stage = torch.where(draw < .30, 0, stage)
                if self.stage == 2:
                    stage = torch.where((draw >= .30) & (draw < .55), 1, stage)
            else:
                stage = torch.where(draw < .25, self.stage - 1, stage)
        stage.fill_(2)
        membership = self.stage_ids == stage[None, :]
        self.episode_stage[:, env_ids] = membership
        self.episode_counts[:, 0] += membership.sum(1)
        states = torch.zeros((count, 13), device=self.device)
        for i, bank in enumerate(self.banks):
            draw = torch.randint(len(bank), (count,), generator=self.random, device=self.device)
            states.copy_(torch.where((stage == i)[:, None], bank[draw], states))
        root = torch.zeros((count, 13), device=self.device)
        root[:, :7] = states[:, :7]
        root[:, :3] += self.scene.env_origins[env_ids]
        qd = torch.zeros((count, 6), device=self.device)
        shock = .5 * (2*torch.rand((count, 2), generator=self.random, device=self.device) - 1.)
        qd[:, WHEELS] = torch.where((stage == 1)[:, None], shock, 0.)
        self.robot.write_root_state_to_sim(root, env_ids=env_ids)
        self.robot.write_joint_state_to_sim(states[:, 7:], qd, joint_ids=self.ids, env_ids=env_ids)
        self.robot.set_joint_effort_target(qd * 0., joint_ids=self.ids, env_ids=env_ids)
        self.motor_response.reset(env_ids)
        self.wheel_plant.hero_port().driver.reset(env_ids)
        if self.getup_progress:
            # These resets represent an already enabled controller; the seated ramp remains intact.
            preload = (stage != 2)[:, None] * self.standing_motor
            self.motor_response.buffer[:, env_ids] = preload
            self.motor_response.value[env_ids] = preload
        self.last_encoder_deflection[env_ids] = 0.
        for parameter, value in (("spring_force", self.spring_force_scale),
                                 ("motor_effectiveness", self.motor_effectiveness),
                                 ("encoder_deflection", self.encoder_deflection_scale)):
            low, high = self.uncertainty[parameter]
            if low != high:
                draw = torch.rand((count, value.shape[1]), device=self.device, generator=self.random)
                if parameter == "motor_effectiveness":
                    draw[:, WHEELS] = (1. - low) / (high - low)
                value[env_ids] = low + (high - low) * draw
            else:
                value[env_ids] = low
                if parameter == "motor_effectiveness":
                    value[env_ids[:, None], WHEELS] = 1.
        self.contacts.reset(env_ids)
        self.observer.last_q[env_ids] = self.wheel_plant.board_view(states[:, 7:])
        for value in (self.observer.xy, self.observer.velocity, self.observer.predicted, self.observer.residual,
                      self.observer.degraded, self.observer_origin, self.last_velocity, self.rollout_omega,
                      self.actions, self.previous_action, self.age, self.stable, self.balance_ticks,
                      self.handoff_ticks, self.support_ticks):
            value[env_ids] = 0.
        self.observer.qd[env_ids] = self.wheel_plant.board_view(qd)
        self.observer.confidence[env_ids] = 1.
        self.observer.valid[env_ids] = True
        self.observer.realign[env_ids] = False
        self.heading[env_ids] = angles(root[:, 3:7])[:, 2]
        self.slide_origin[env_ids] = root[:, :2]
        self.phase[env_ids] = (stage != 2).long()
        self.pre_enable_wait[env_ids] = torch.where(stage == 2, 102, 0)
        # First simulated step starts at the projected floor height for this reset.
        up = rotation(root[:, 3:7])[:, 2]
        self.last_clearance[env_ids] = root[:, 2] + (up @ self.belly_points.T).amin(-1) - self.terrain_z[env_ids]
        self.lifted_from_seat[env_ids] = False
        self.supported_from_seat[env_ids] = False
        self.fresh[env_ids] = True
