"""Training adapter for the measured-seat task with normalized motor torque actions."""
from __future__ import annotations
from textwrap import dedent
import inspect
from types import SimpleNamespace

import torch
from tensordict import TensorDict
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel

from fit_torque_actor import TorqueActor
from fudan_policy import training_config
from observer import angles, rotation
from physx_task import WheelLegEnv
from seated_teacher import VerifiedRiseTeacher


class TorquePolicyMLP(MLPModel):
    """Keep the supervised actor structure while PPO learns its weights."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mlp = TorqueActor(self.obs_dim)


class SeatedTorqueTask:
    def __init__(self, env, bundle, standing_path, seed, reference_height, reference_delay, teacher_choice=None):
        self.env = env
        self.device = env.device
        self.num_envs = env.num_envs
        self.num_actions = 6
        self.reference_height = reference_height
        self.reference_delay = reference_delay
        self.teacher = VerifiedRiseTeacher(env, bundle, teacher_choice) if teacher_choice is not None else None
        self.blend_time = float(teacher_choice.get('blend', .16)) if teacher_choice else .16
        dev = self.device
        n = self.num_envs
        self.previous_torque = torch.zeros(n, 6, device=dev)
        self.history = torch.zeros(n, 5, 32, device=dev)
        self.fresh = torch.ones(n, dtype=torch.bool, device=dev)
        self.parked = torch.zeros_like(self.fresh)
        self.park_time = torch.zeros(n, device=dev)
        self.motor_residual = torch.zeros_like(self.previous_torque)
        self.approach_dwell = torch.zeros(n, dtype=torch.long, device=dev)
        self.maximum_support = torch.zeros_like(self.approach_dwell)
        self.live_support = torch.zeros_like(self.approach_dwell)
        self.ever_handoff = torch.zeros_like(self.fresh)
        self.ever_pass = torch.zeros_like(self.fresh)
        self.cohort_done = torch.zeros_like(self.fresh)
        env.torque_command = torch.zeros_like(self.previous_torque)
        env.torque_residual = self.motor_residual
        env.torque_weight = torch.ones((n, 1), device=dev)
        env.banks[0] = env.banks[2]
        original_reset = env._reset_idx
        original_dones = env._get_dones
        self.hooks_reset = original_reset
        self.hooks_dones = original_dones
        env._reset_idx = self._reset_idx
        env._get_dones = self._get_dones
        self.features = self._load_geometry(bundle["models"]["nominal"])
        definition = dedent(inspect.getsource(WheelLegEnv._apply_action))
        anchor = "    upper = self.cap"
        assert definition.count(anchor) == 1
        definition = definition.replace(anchor, "    motor = torch.lerp(motor, self.torque_command, self.torque_weight) + self.torque_residual" + chr(10) + anchor)
        globals_ = dict(WheelLegEnv._apply_action.__globals__)
        exec(compile(definition, "<seated_driver>", "exec"), globals_)
        env._apply_action = globals_["_apply_action"].__get__(env, WheelLegEnv)
        env.random.manual_seed(seed)
        raw, _ = env.reset(seed=seed)
        cfg = training_config(True, seed)
        cfg["multi_gpu"] = None
        obj = PPO.construct_algorithm(self._standard_observation(raw),
                                      SimpleNamespace(num_envs=n, num_actions=6), cfg, dev)
        obj.load(torch.load(standing_path, map_location=dev, weights_only=True),
                 {"actor": True, "critic": True}, strict=True)
        self.standing_actor = obj.actor.eval()
        self.observation = self._observations(raw)

    def _load_geometry(self, model):
        devices = self.device
        vals = []
        for item in model["bodies"][1:]:
            q = torch.tensor([item["quat"]], device=devices, dtype=torch.float32)
            vals.append((torch.tensor(item["pos"], device=devices, dtype=torch.float32), rotation(q)[0]))
        assert len(vals) == 6
        return vals

    def _reset_idx(self, ids):
        self.hooks_reset(ids)
        env = self.env
        env.episode_counts[0, 0] -= len(ids)
        env.episode_counts[2, 0] += len(ids)
        env.episode_stage[:, ids] = False
        env.episode_stage[2, ids] = True
        env.phase[ids] = 0
        env.pre_enable_wait[ids] = 102
        env.motor_response.reset(ids)
        self.history[ids] = 0.
        self.previous_torque[ids] = 0.
        self.approach_dwell[ids] = 0
        self.live_support[ids] = 0
        self.fresh[ids] = True
        self.parked[ids] = False
        self.park_time[ids] = 0.

    def _get_dones(self):
        env = self.env
        done, timeout = self.hooks_dones()
        alive = ~self.cohort_done
        frac, belly, other = env._contact_values()
        supported = alive & ~belly & (frac.amin(-1) >= .15) & (env._clearance() >= .02) & ~other & ~env.pressure_limited
        self.live_support.copy_(torch.where(supported, self.live_support+1, 0))
        self.maximum_support.copy_(torch.maximum(self.maximum_support, self.live_support))
        self.ever_handoff.logical_or_(alive & (env.phase >= 2))
        self.ever_pass.logical_or_(alive & env.last_success)
        self.cohort_done.logical_or_(done | timeout)
        return done, timeout

    def _standard_observation(self, raw):
        return TensorDict(raw, batch_size=[self.num_envs], device=self.device)

    def _observations(self, raw):
        raw = dict(raw)
        current = raw["policy"].clone()
        current[:, 19:25] = self.previous_torque
        clock = ((self.env.age-self.env.pre_enable_wait).float()*self.env.step_dt/3.).clamp(0., 1.)
        frame = torch.cat((current, clock[:, None]), dim=1)
        self.history[:, :-1] = self.history[:, 1:].clone()
        self.history[:, -1] = frame
        self.history.copy_(torch.where(self.fresh[:, None, None], frame[:, None], self.history))
        self.fresh.zero_()
        raw["torque_history"] = self.history.flatten(1).clone()
        return self._standard_observation(raw)

    def _estimate_clearance(self):
        env = self.env
        dev = self.device
        y = env.robot.data
        q = env._reported_positions(y.joint_pos[:, env.ids])
        co, si = q.cos(), q.sin()
        zero, one = torch.zeros_like(co), torch.ones_like(co)
        t = torch.stack((co, -si, zero, si, co, zero, zero, zero, one), dim=-1).reshape(self.num_envs, 6, 3, 3)
        up = rotation(y.root_quat_w)[:, 2]
        wheels = []
        for first in (0, 3):
            mat = torch.eye(3, device=dev).expand(self.num_envs, 3, 3)
            v = torch.zeros((self.num_envs, 3), device=dev)
            for i in range(first, first+3):
                length, pose = self.features[i]
                v = v + mat @ length
                mat = mat @ pose @ t[:, i]
            wheels.append((v * up).sum(dim=-1))
        r0, r1 = wheels
        floor = torch.minimum(r0, r1)
        clearance = env.calibration["wheel_radius_m"] + (up @ env.belly_points.T).amin(dim=-1) - floor
        return clearance, (r0-r1).abs()

    def step(self, action):
        env = self.env
        use_standing = env.phase >= 2
        drive = torch.where((env.phase==1)[:, None], action.clamp(-1., 1.), 0.)
        self._park_reference()
        if self.teacher is None:
            env.torque_command.copy_(drive*env.cap)
            env.torque_weight[:, 0].copy_((~use_standing).float())
            standard = torch.where(self.parked[:, None] | use_standing[:, None], self.standing_actor(self.observation), 0.)
        else:
            elapsed = ((env.age-env.pre_enable_wait).float()*env.step_dt).clamp_min(0.)
            blend = torch.where(self.parked, ((elapsed-self.park_time)/self.blend_time).clamp(0.,1.), 0.)
            blend = torch.where(use_standing, 1., blend)
            env.torque_command.copy_(self.teacher.command(elapsed))
            env.torque_weight[:, 0].copy_(1.-blend)
            self.motor_residual.copy_(.22*drive*env.cap)
            standard = self.standing_actor(self.observation)*blend[:,None]
        raw, rewards, done, truncated, extras = env.step(standard)
        ramp = (((env.age-env.pre_enable_wait-1).float()*env.step_dt+.008)/env.ramp_s).clamp(.005,1.)
        effective = (env.drive/(env.cap*ramp[:, None])).clamp(-1.,1.)
        self.previous_torque.copy_(torch.where(done[:, None] | truncated[:, None],0.,effective))
        self.observation = self._observations(raw)
        return self.observation, rewards, done, truncated, extras

    def _park_reference(self):
        env = self.env
        d = env.robot.data
        attitude = angles(d.root_quat_w)
        q = env._reported_positions(d.joint_pos[:, env.ids])
        posture = env._leg_offsets(q).abs().amax(-1)
        elapsed = (env.age-env.pre_enable_wait).float()*env.step_dt
        pre = (elapsed>.64)&(env.phase==1)&~self.parked
        if self.teacher is None:
            z, spread = self._estimate_clearance()
            available = (spread<.035) & env.observer.valid
            omega=env.rollout_omega
        else:
            z=env._clearance()
            wheels,belly,_=env._contact_values()
            available=(wheels>=.04).all(-1)&~belly
            omega=d.root_ang_vel_b
            posture=env._leg_offsets(d.joint_pos[:,env.ids]).abs().amax(-1)
        near = (z>=self.reference_height)&available&(attitude[:,:2].abs().amax(-1)<.43633)&(posture<.47)
        near &= (omega.abs().amax(-1)<2.4)&(env.observer.velocity[:,0].abs()<.58)
        self.approach_dwell.copy_(torch.where(pre&near,self.approach_dwell+1,0))
        reanchor = pre & (self.approach_dwell >= 1+round(self.reference_delay/env.step_dt))
        env.observer_origin.copy_(torch.where(reanchor[:, None],env.observer.xy,env.observer_origin))
        env.heading.copy_(torch.where(reanchor,attitude[:,2],env.heading))
        self.park_time.copy_(torch.where(reanchor,elapsed,self.park_time))
        self.parked.logical_or_(reanchor)
