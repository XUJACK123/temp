"""Run the archived wheel-leg control and scoring contract on local MuJoCo Warp."""
from __future__ import annotations
from wheel_brake_closed_loop import WheelPlant, apply_chassis_contact_torsion, apply_wheel_geometry, field_motor_response

import ast
from pathlib import Path
from types import SimpleNamespace
import math
import sys
from native_model import build_model, numbers

import mujoco
import mujoco_warp as mjw
import torch
import warp as wp


from full_env import init_sensor, update_sensor, reset_sensor, observed_quat, observed_omega, start_bank, wheel_current_command, wheel_tyre_model
HERE = Path('/mnt/d/robomaster_material/electric_contol/zhongzhuang/server_training_20261124/environment_contact_replay_20261124/contact_gpu/local_handoff_20261121')
INPUTS = HERE / "inputs"
SOURCE = Path('/mnt/c/Users/xuyue/OneDrive/文件/ChatGPT/zhongzhuang/hero_joint_training_1210/supermimic_1210/whole_seated_prefix_audit_cuda/standing_campaign/recovery12/confirmRobustEvalFocus2_2_worker02/runtime/generated/physx_task.py')
sys.path.insert(0, str(INPUTS / "isaaclab"))
HISTORY_STEPS = 5
from observer import QualifiedObserver, angles, rotation, wrap
from plant import MotorResponse, Plant

LEGS = [0, 1, 3, 4]
HIPS = [0, 3]
KNEES = [1, 4]
WHEELS = [2, 5]
STAGES = ("balance", "recovery", "seated")


class Robot:
    def __init__(self, sim):
        self.sim = sim
        mj = sim.mj
        self.body_names = [mj.body(i).name for i in range(mj.nbody)]
        self.joint_names = [mj.joint(i).name for i in range(1, mj.njnt)]
        names = [j["name"] for j in sim.model["joints"]]
        if names != self.joint_names or (mj.nq, mj.nv) != (13,12):
            raise ValueError(f"Unexpected joint layout: {self.joint_names}")
        self.data = self

    @property
    def joint_pos(self):
        return self.sim.qpos[:,7:]

    @property
    def joint_vel(self):
        return self.sim.qvel[:,6:]

    @property
    def root_pos_w(self):
        return self.sim.qpos[:,:3]

    @property
    def root_quat_w(self):
        return observed_quat(self.sim)

    @property
    def root_lin_vel_w(self):
        return self.sim.qvel[:,:3]

    @property
    def root_lin_vel_b(self):
        return (rotation(self.root_quat_w).transpose(1,2) @ self.root_lin_vel_w[:,:,None]).squeeze(-1)

    @property
    def root_ang_vel_b(self):
        return observed_omega(self.sim)

    @property
    def body_pos_w(self):
        return self.sim.xpos

    @property
    def body_com_pos_w(self):
        return self.sim.xipos

    def write_root_state_to_sim(self, root, env_ids):
        self.sim.qpos[env_ids,:7] = root[:,:7]
        self.sim.qvel[env_ids,:6] = root[:,7:]

    def write_joint_state_to_sim(self, q, qd, joint_ids, env_ids):
        if list(joint_ids) != list(range(6)):
            raise ValueError("Expected six ordered joint states")
        self.sim.qpos[env_ids,7:] = q
        self.sim.qvel[env_ids,6:] = qd

    def set_joint_effort_target(self, effort, joint_ids, env_ids=None):
        if env_ids is None:
            self.sim.qfrc[:,6:].copy_(effort)
        else:
            self.sim.qfrc[env_ids,6:] = effort


class Contacts:
    def __init__(self, sim):
        self.sim = sim
        self.body_names = sim.robot.body_names
        self.net_forces_w = torch.zeros(sim.num_envs, sim.mj.nbody, 3, device=sim.device)
        self.data = self
        data = sim.data
        self.geoms = wp.to_torch(data.contact.geom)
        self.frames = wp.to_torch(data.contact.frame)
        self.worlds = wp.to_torch(data.contact.worldid)
        self.address = wp.to_torch(data.contact.efc_address)[:,0]
        self.force = wp.to_torch(data.efc.force)
        self.total = wp.to_torch(data.nacon)
        self.slots = torch.arange(len(self.geoms), device=sim.device)
        self.geom_body = torch.as_tensor(sim.mj.geom_bodyid, device=sim.device, dtype=torch.long)
        self.floor = sim.mj.geom("floor").id

    def reset(self, ids):
        self.net_forces_w[ids] = 0.

    def update(self):
        world = self.worlds.long().clamp(0, self.sim.num_envs-1)
        addr = self.address.long()
        a, b = self.geoms.unbind(-1)
        first = a==self.floor
        valid = (self.slots<self.total[0]) & (addr>=0) & (first | (b==self.floor))
        body_geom = torch.where(first,b,a).long().clamp(0,len(self.geom_body)-1)
        body = self.geom_body[body_geom]
        magnitudes = self.force[world,addr.clamp(0,self.force.shape[1]-1)].clamp_min(0.)
        vectors = self.frames[:,0] * (magnitudes * torch.where(first,1.,-1.))[:,None]
        vectors = torch.where(valid[:,None],vectors,0.)
        self.net_forces_w.zero_()
        ids=world*self.sim.mj.nbody+body
        self.net_forces_w.view(-1,3).index_add_(0,ids,vectors)


class WarpBackend:
    def _create_backend(self, n, device):
        if device != "cuda:0":
            raise ValueError("Use the WSL CUDA device")
        self.num_envs, self.device = n, device
        self.physics_dt, self.step_dt = .0005, .01
        self.max_episode_length = 2400
        self.episode_length_buf = torch.zeros(n, device=device, dtype=torch.int64)
        self.reset_terminated = torch.zeros(n, device=device, dtype=torch.bool)
        self.scene = SimpleNamespace(env_origins=torch.zeros((n,3),device=device))
        spheres = [g for g in self.model["bodies"][0]["geoms"] if g["kind"]=="sphere"]
        self._sphere_centres = torch.tensor([g["pos"] for g in spheres],device=device) if spheres else None
        self._sphere_radii = torch.tensor([g["size"][0] for g in spheres],device=device) if spheres else None
        from warp_contact_contract import put_contact_compatible_model
        self.mj = build_model(self.model)
        self.mj.opt.iterations = 12
        self.mj.jnt_solref[[self.mj.joint(self.model['joints'][k]['name']).id for k in (1,4)]] = [.004,1.]
        self.mj.opt.ls_iterations = 6
        self.mj.opt.tolerance = min(self.mj.opt.tolerance, 1e-10)
        apply_chassis_contact_torsion(self.mj, 0.03)
        data = mujoco.MjData(self.mj)
        mujoco.mj_forward(self.mj,data)
        wp.init()
        self.stream = wp.stream_from_torch(torch.cuda.current_stream())
        with wp.ScopedStream(self.stream):
            self.wmodel = put_contact_compatible_model(self.mj)
            self.data = mjw.put_data(self.mj, data, nworld=n, nconmax=96, njmax=384)
        self.qpos = wp.to_torch(self.data.qpos)
        self.qvel = wp.to_torch(self.data.qvel)
        self.xpos = wp.to_torch(self.data.xpos)
        self.xipos = wp.to_torch(self.data.xipos)
        self.qfrc = wp.to_torch(self.data.qfrc_applied)
        self.warmstart = wp.to_torch(self.data.qacc_warmstart)
        self.robot = Robot(self)
        self.contacts = Contacts(self)
        self._graph = None

    def _belly_floor_offset(self, up):
        boxes = (up @ self.belly_points.T).amin(-1)
        if self._sphere_centres is None:
            return boxes
        balls = (up @ self._sphere_centres.T - self._sphere_radii).amin(-1)
        return torch.minimum(boxes, balls)

    def _reset_idx(self, ids):
        self.episode_length_buf[ids] = 0
        self.warmstart[ids] = 0.
        self.qfrc[ids] = 0.

    def reset(self, seed=None):
        if seed is not None:
            torch.manual_seed(seed)
            self.random.manual_seed(seed)
        ids=torch.arange(self.num_envs,device=self.device)
        self._reset_idx(ids)
        with wp.ScopedStream(self.stream):
            mjw.forward(self.wmodel,self.data)
        self.contacts.update()
        return self._get_observations(), {}

    def _advance(self):
        with wp.ScopedStream(self.stream):
            for index in range(20):
                self._sim_step_counter=index+1
                self._apply_action()
                mjw.step(self.wmodel,self.data)
        self.contacts.update()

    def step(self, action):
        self._pre_physics_step(action)
        # Capture only the physics kernels. The Python-indexed actuator delay
        # advances in eager mode because its cursor is part of the contract.
        self._advance()
        self.episode_length_buf.add_(1)
        done, timeout = self._get_dones()
        self.reset_terminated.copy_(done)
        reward = self._get_rewards()
        ids=(done|timeout).nonzero(as_tuple=True)[0]
        if len(ids):
            self._reset_idx(ids)
            with wp.ScopedStream(self.stream):
                mjw.forward(self.wmodel,self.data)
            self.contacts.update()
        return self._get_observations(),reward,done,timeout,{}

    def close(self):
        wp.synchronize()


def sample_uncertainty(env, draw):
    profile = getattr(env, "uncertainty_profile", "uniform")
    if profile == "uniform":
        return draw
    edges = torch.where(draw < .5, .4 * draw, .6 + .4 * draw)
    if profile == "edges":
        return edges
    sample_edges = torch.rand(draw.shape, generator=env.random, device=draw.device) < .5
    return torch.where(sample_edges, edges, draw)


def load_control_contract():
    """Keep the exact archived actuator, observer, reset and scoring code."""
    source = SOURCE.read_text(encoding="utf-8")
    anchor = "                draw = torch.rand((count, value.shape[1]), device=self.device, generator=self.random)"
    if source.count(anchor) != 1:
        raise ValueError("Unable to locate calibrated randomization")
    source = source.replace(anchor, anchor + "\n                draw = sample_uncertainty(self, draw)")
    point_expr = "(up @ self.belly_points.T).amin(-1)"
    if source.count(point_expr) != 2:
        raise ValueError("Unexpected reset or runtime clearance computation")
    source = source.replace(point_expr, "self._belly_floor_offset(up)")
    transition = 'transfer = (self.phase == 1) & (self.stable >= 100)'
    if source.count(transition) != 1:
        raise ValueError("Unexpected handoff dwell computation")
    source = source.replace(transition, transition +
                            '\n        if hasattr(self, "board_transfer_allowed"):\n'
                            '            transfer &= self.board_transfer_allowed')
    displacement_limit = 'limit = torch.where(self.phase >= 2, .30, .60)'
    if source.count(displacement_limit) != 1:
        raise ValueError("Unexpected displacement limit")
    # The board checks the old origin and old phase on the handoff tick,
    # then applies the tighter limit from the new origin starting next tick.
    source = source.replace(displacement_limit,
                            'limit = torch.where((self.phase >= 2) & ~transfer, .30, .60)')
    module = ast.parse(source, filename=str(SOURCE))
    original=next(x for x in module.body if isinstance(x,ast.ClassDef) and x.name=="WheelLegEnv")
    original.bases=[ast.Name(id="WarpBackend",ctx=ast.Load())]
    init=next(x for x in original.body if getattr(x,"name",None)=="__init__")
    index=next(i for i,x in enumerate(init.body)
               if isinstance(x,ast.Assign) and isinstance(x.targets[0],ast.Attribute)
               and x.targets[0].attr=="ids")
    init.body[3:index]=ast.parse("self._create_backend(num_envs, device)").body
    isolated=ast.fix_missing_locations(ast.Module(body=[original],type_ignores=[]))
    context=dict(globals())
    exec(compile(isolated,str(SOURCE),"exec"),context)
    return context["WheelLegEnv"]


WheelLegEnv = load_control_contract()
