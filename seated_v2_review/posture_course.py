"""V2 balance and pose-guided recovery on the same board observation and motor path."""
import inspect
import json
import math
from textwrap import dedent

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
from tensordict import TensorDict

from full_env import BUNDLE, HERE, ROOT, install, replace


LEGS = [0, 1, 3, 4]


def build_bundle():
    runner, port = install()
    runner.load_controller('board')
    return json.loads(BUNDLE.read_bytes()), port.WheelLegEnv


def equilibrium_starts(model, calibration, rows):
    from native_model import build_model
    from plant import Plant

    native=build_model(model)
    plant=Plant(model,calibration,'cpu')
    state=mujoco.MjData(native)
    seeds=[]
    zero=torch.zeros((1,6))
    for row in rows:
        ref=np.array(row['qpos'])
        torque=torch.tensor(row['motor_nm'],dtype=torch.float32).reshape(1,6)
        torque[:,[1,4]]*=row['gain']
        q=torch.tensor(ref[7:],dtype=torch.float32).reshape(1,6)
        static=plant.effort(q,zero,torque,spring_scale=row['spring'])[0][0].numpy()

        def acceleration(x):
            state.qpos[:]=ref
            state.qpos[2]+=x[0]
            tilt=np.array([np.cos(x[1]/2),np.sin(x[1]/2),0,0])
            mujoco.mju_mulQuat(state.qpos[3:7],tilt,ref[3:7])
            state.qfrc_applied[6:]=static
            mujoco.mj_forward(native,state)
            return state.qacc[[2,3]].copy()

        offset=np.zeros(2)
        for _ in range(20):
            current=acceleration(offset)
            if np.linalg.norm(current)<.001:
                break
            jac=np.stack([(acceleration(offset+eps)-acceleration(offset-eps))/.00002
                          for eps in np.eye(2)*.00001],1)
            offset+=np.linalg.lstsq(jac,-current,rcond=1e-7)[0].clip(-.0004,.0004)
        acceleration(offset)
        seeds.append(state.qpos.copy())
    return np.array(seeds)


class PostureEnv:
    num_actions=6

    def __init__(self,bundle,environment,num_envs,seed,mode,bank=None,strict=False):
        from firmware_readiness import FirmwareReadiness
        from observer import angles

        self.env=e=environment(bundle,'nominal',None,num_envs,'balance',seed,'cuda:0',getup_progress=True)
        self.mode=mode
        self.device=e.device
        self.num_envs=num_envs
        self.rng=torch.Generator(device=e.device).manual_seed(seed+17)
        self.strict=strict
        self.randomization=0.
        self.bank_fraction=1. if mode=='support' else 0.
        self.early_fraction=.40
        self.entry_fraction=0.
        self.fixed_support_rows=None
        self.fixed_balance_rows=None
        self.support_level_weights=None
        self.support_dwell_bonus=False
        self.velocity_focus=False
        self.pose_focus=False
        self.pose_bonus=.016
        self.reference=None
        self.bank=None
        self.load_bank(bank)
        self.anchor_file=HERE/'runs/handoff_course/trajectory_check/inner_equilibrium.json'
        rows=json.loads(self.anchor_file.read_bytes())
        self.seeds=e.tensor(equilibrium_starts(bundle['models']['nominal'],bundle['calibration'],rows))
        self.preload=e.tensor([row['motor_nm'] for row in rows])
        self.spring=e.tensor([row['spring'] for row in rows])
        self.gain=e.tensor([row['gain'] for row in rows])
        self.target=e.plant.encoder_positions(self.seeds[2:3,7:],self.preload[2:3]*e.tensor([1.,.96,1.,1.,.96,1.]))[0]
        self.attitude=angles(self.seeds[2:3,3:7])[0]
        self.start_pose=e.qpos[:,7:].clone()
        self.start_attitude=e.qpos.new_zeros((num_envs,3))
        self.guard=FirmwareReadiness(ROOT/'environment/ref_document/chassis_ref_new/field_firmware/20261123/history_getup_model.h',e.device)
        self.held=torch.zeros_like(e.age)
        self.longest=torch.zeros_like(self.held)
        self.on_bank=torch.zeros_like(e.age,dtype=torch.bool)
        self.bank_level=torch.full_like(e.age,-1)
        self.bank_seat=torch.full_like(e.age,-1)
        self.strict_step=torch.ones_like(self.on_bank)
        self.terminal=torch.zeros_like(self.on_bank)
        self.nsettled=torch.zeros((),device=e.device,dtype=torch.long)
        self.nfinished=torch.zeros_like(self.nsettled)
        self.guide=self.target.expand(num_envs,-1).clone()
        self.motor_input=torch.zeros_like(e.drive)
        self.last_action=torch.zeros_like(e.drive)
        self.initial_action=torch.zeros_like(e.drive)
        self.track_error=torch.zeros_like(self.held,dtype=torch.float32)
        self.track_ticks=torch.zeros_like(self.held)
        self.contact_ticks=torch.zeros_like(self.held)
        self.contact_best=torch.zeros_like(self.held)
        self.high_pose_error=torch.zeros_like(self.track_error)
        self.high_speed=torch.zeros_like(self.track_error)
        self.high_ticks=torch.zeros_like(self.held)

        action=environment._apply_action
        source=replace(dedent(inspect.getsource(action)), '    upper = self.cap',
                       '    motor = self.course_motor * self.cap\n    upper = self.cap')
        scope=dict(action.__globals__)
        exec(compile(source,'<posture_course_motor>','exec'),scope)
        e.course_motor=self.motor_input
        patched=scope['_apply_action'].__get__(e,environment)

        def control():
            patched()
            if self.strict and (e._sim_step_counter-1)%4==0:
                self.strict_step.logical_and_(self.board_ready())

        e._apply_action=control
        self.obs=None

    def load_bank(self, path):
        if self.bank is not None or path is None or not path.with_suffix('.json').is_file():
            return
        self.bank=torch.load(path,weights_only=True,map_location=self.device)
        if self.mode=='balance' and 'clock.ms' in self.bank:
            rows=torch.arange(len(self.bank['clock.ms']),device=self.device)
            if not len(rows):
                raise ValueError('The handoff state bank is empty')
            self.indices=[rows]*4
            return
        self.indices=[(self.bank['level']==level).nonzero(as_tuple=True)[0] for level in range(4)]
        if any(len(index)==0 for index in self.indices):
            raise ValueError('The state bank is missing a recovery phase')

    def board_ready(self):
        e=self.env
        fields=(e.robot.root_quat_w,e._reported_positions(e.qpos[:,7:]),e.rollout_omega,
                e.observer.velocity[:,:1],e.observer.confidence[:,None],e.observer.valid[:,None],
                torch.ones_like(e.phase[:,None]),torch.ones_like(e.phase[:,None]))
        return self.guard(torch.cat(fields,1))

    def enable_pose_path(self):
        from pose_reference import PoseReference

        self.reference=PoseReference(self.env,self.guard,self.target)
        self.pose_focus=True

    def reset(self):
        self._reset_idx(torch.arange(self.num_envs,device=self.device))
        self.obs=self._observe()
        return self.obs

    def _rand(self,*shape):
        return torch.rand(shape,device=self.device,generator=self.rng)*2.-1.

    def _reset_idx(self,ids):
        from observer import angles
        from handoff_curriculum import ENV_FIELDS, OBSERVER_FIELDS

        e=self.env
        count=len(ids)
        e._reset_idx(ids)
        choices=torch.randint(len(self.seeds),(count,),generator=self.rng,device=e.device)
        q=self.seeds[choices].clone()
        amp=self.randomization
        velocity=e.qvel[ids].clone().zero_()
        velocity[:,0]=(.005+.045*amp)*self._rand(count)
        velocity[:,3:5]=(.012+.15*amp)*self._rand(count,2)
        velocity[:,[6,7,9,10]]=(.018+.11*amp)*self._rand(count,4)
        q[:,7+np.array(LEGS)]+=(.001+.012*amp)*self._rand(count,4)
        pitch=(.001+.035*amp)*self._rand(count)
        cos,sin=(pitch*.5).cos(),(pitch*.5).sin()
        qw,qx,qy,qz=q[:,3:7].unbind(1)
        q[:,3:7]=torch.stack((cos*qw-sin*qy,cos*qx+sin*qz,cos*qy+sin*qw,cos*qz-sin*qx),1)
        u=self.preload[choices]+(.06+.35*amp)*self._rand(count,6)
        u[:,[2,5]]*=.16
        e.qpos[ids]=q
        e.qvel[ids]=velocity
        e.spring_force_scale[ids,0]=self.spring[choices]+.025*amp*self._rand(count)
        e.motor_effectiveness[ids[:,None],[1,4]]=self.gain[choices,None]+.025*amp*self._rand(count,2)
        e.motor_response.buffer[:,ids]=u
        e.motor_response.value[ids]=u
        e.drive[ids]=u
        effective=u*e.motor_effectiveness[ids]
        e.qfrc[ids,6:]=e.plant.effort(q[:,7:],velocity[:,6:],effective,spring_scale=e.spring_force_scale[ids])[0]
        measured=e.plant.encoder_positions(q[:,7:],effective*e.encoder_deflection_scale[ids])
        e.last_encoder_deflection[ids]=measured-q[:,7:]
        e.observer.last_q[ids]=measured
        e.observer.qd[ids]=velocity[:,6:]
        e.observer.velocity[ids]=velocity[:,:3]
        e.observer.predicted[ids]=velocity[:,:3]
        e.last_velocity[ids]=velocity[:,:3]
        e.heading[ids]=angles(q[:,3:7])[:,2]
        e.phase[ids]=3
        e.age[ids]=200
        e.pre_enable_wait[ids]=0
        e.actions[ids]=u/e.cap
        self.on_bank[ids]=False
        self.bank_level[ids]=-1
        self.bank_seat[ids]=-1

        if self.bank is not None and self.bank_fraction>0:
            fixed=self.fixed_balance_rows
            bank_ids=ids[fixed[ids]>=0] if fixed is not None else ids[self._rand(count)<2*self.bank_fraction-1]
            if len(bank_ids):
                if fixed is not None:
                    pick=fixed[bank_ids]
                    pool=None
                elif self.fixed_support_rows is not None:
                    pick=self.fixed_support_rows[bank_ids]
                    pool=None
                elif self.support_level_weights is not None:
                    levels=torch.multinomial(self.support_level_weights,len(bank_ids),replacement=True,
                                             generator=self.rng)
                    choices=torch.stack([rows[torch.randint(len(rows),(len(bank_ids),),
                                                generator=self.rng,device=e.device)] for rows in self.indices])
                    pick=choices.gather(0,levels[None]).squeeze(0)
                    pool=None
                elif self.mode=='balance':
                    pool=self.indices[3]
                elif self.mode=='support_late':
                    pool=torch.cat(self.indices[2:4])
                else:
                    late=self._rand(len(bank_ids))>2*self.early_fraction-1.
                    early_pool=torch.cat(self.indices[:2])
                    late_pool=torch.cat(self.indices[2:])
                    a=early_pool[torch.randint(len(early_pool),(len(bank_ids),),generator=self.rng,device=e.device)]
                    b=late_pool[torch.randint(len(late_pool),(len(bank_ids),),generator=self.rng,device=e.device)]
                    pick=torch.where(late,b,a)
                    if self.entry_fraction>0:
                        ready=self.indices[3]
                        c=ready[torch.randint(len(ready),(len(bank_ids),),generator=self.rng,device=e.device)]
                        pick=torch.where(self._rand(len(bank_ids))<2*self.entry_fraction-1.,c,pick)
                    pool=None
                if pool is not None:
                    pick=pool[torch.randint(len(pool),(len(bank_ids),),generator=self.rng,device=e.device)]
                for prefix,obj,names in (('env',e,ENV_FIELDS),('observer',e.observer,OBSERVER_FIELDS)):
                    for name in names:
                        getattr(obj,name)[bank_ids]=self.bank[f'{prefix}.{name}'][pick]
                e.motor_response.value[bank_ids]=self.bank['motor.value'][pick]
                buffer=self.bank['motor.buffer'][pick].transpose(0,1)
                e.motor_response.buffer[:,bank_ids]=torch.roll(buffer,e.motor_response.cursor,dims=0)
                for name in ('gap','armed','age','amp','dp','dw','events'):
                    key='aux.v2_'+name if 'clock.ms' in self.bank else 'h723.'+name
                    getattr(e,'v2_'+name)[bank_ids]=self.bank[key][pick]
                e.phase[bank_ids]=3
                if self.mode=='balance':
                    e.observer_origin[bank_ids]=e.observer.xy[bank_ids]
                    e.heading[bank_ids]=angles(e.qpos[bank_ids,3:7])[:,2]
                self.on_bank[bank_ids]=True
                if 'clock.ms' in self.bank:
                    self.bank_level[bank_ids]=3
                    self.bank_seat[bank_ids]=self.bank['seat'][pick]
                else:
                    self.bank_level[bank_ids]=self.bank['level'][pick]
        e.episode_length_buf[ids]=0
        e.slide_origin[ids]=e.qpos[ids,:2]
        self.start_pose[ids]=e._reported_positions(e.qpos[:,7:])[ids]
        self.start_attitude[ids]=angles(e.qpos[ids,3:7])
        if self.reference is not None:
            self.reference.reset(ids,e._reported_positions(e.qpos[:,7:]))
        self.motor_input[ids]=e.drive[ids]/e.cap
        self.initial_action[ids]=self.motor_input[ids]
        e.actions[ids]=self.motor_input[ids]
        self.last_action[ids]=self.motor_input[ids]
        self.held[ids]=0
        self.longest[ids]=0
        self.track_error[ids]=0
        self.track_ticks[ids]=0
        self.contact_ticks[ids]=0
        self.contact_best[ids]=0
        self.high_pose_error[ids]=0
        self.high_speed[ids]=0
        self.high_ticks[ids]=0
        self.terminal[ids]=False
        with wp.ScopedStream(e.stream):
            mjw.forward(e.wmodel,e.data)
        e.contacts.update()

    def _observe(self):
        from observer import wrap

        e=self.env
        time=(e.episode_length_buf*e.step_dt/.60).clamp(0,1)
        blend=time.square()*(3-2*time)
        if self.mode=='balance':
            blend=torch.ones_like(blend)
        guide=self.start_pose+wrap(self.target-self.start_pose)*blend[:,None]
        q=e._reported_positions(e.qpos[:,7:])
        if self.reference is not None:
            guide=self.reference.advance(q,self.start_pose,e.episode_length_buf)
        self.guide.copy_(guide)
        raw=e._get_observations()
        raw['pose_guide']=5.*wrap(guide[:,LEGS]-q[:,LEGS]).clamp(-1.,1.)
        return TensorDict(raw,batch_size=[self.num_envs],device=self.device)

    def step(self,action,reset=True):
        from observer import angles, rotation, wrap

        e=self.env
        self.strict_step.fill_(True)
        age=(e.episode_length_buf.float()/10.).clamp(0,1)
        mix=age.square()*(3-2*age)
        self.motor_input.copy_(torch.lerp(self.initial_action,action.clamp(-1,1),mix[:,None]))
        e._pre_physics_step(self.motor_input)
        e._advance()
        e.age.add_(1)
        e.episode_length_buf.add_(1)
        wheels,belly,other=e._contact_values()
        height=e._clearance()
        rp=angles(e.qpos[:,3:7])[:,:2]
        tilt=rp.abs().amax(1)
        leg=wrap(e._reported_positions(e.qpos[:,7:])[:,LEGS]-self.guide[:,LEGS])
        reference=rotation(e.qpos[:,3:7])[:,:,0]
        vx=(e.qvel[:,:3]*reference).sum(1)
        rate=e.qvel[:,3:6]
        distance=(e.qpos[:,:2]-e.slide_origin).norm(dim=-1)
        loaded=~belly&~other&(wheels.amin(1)>=.12)&(wheels.sum(1)>=.55)
        recovered=loaded&(height>=.150)&(vx.abs()<=.08)&self.strict_step&self.board_ready()
        hard=(tilt>math.radians(35.))|e.pressure_limited|other|(distance>.45)|(height<.018)|~e.observer.valid
        fall=hard|(belly&(e.episode_length_buf>7))
        self.terminal|=fall
        self.held.copy_(torch.where(recovered&~self.terminal,self.held+1,0))
        self.longest.copy_(torch.maximum(self.longest,self.held))
        high_contact=loaded&(height>=.150)&~self.terminal
        self.contact_ticks.copy_(torch.where(high_contact,self.contact_ticks+1,0))
        self.contact_best.copy_(torch.maximum(self.contact_best,self.contact_ticks))
        self.track_error.add_(torch.where(loaded&~self.terminal,leg.abs().mean(1),0.))
        self.track_ticks.add_(loaded&~self.terminal)
        final_error=wrap(e._reported_positions(e.qpos[:,7:])[:,LEGS]-self.target[LEGS]).abs().mean(1)
        self.high_pose_error.add_(torch.where(high_contact,final_error,0.))
        self.high_speed.add_(torch.where(high_contact,vx.abs(),0.))
        self.high_ticks.add_(high_contact)
        strength=(wheels.amin(1)/.25).clamp(0.,1.)*(~belly)
        pose=torch.exp(-leg.square().mean(1)/.12**2)
        pitch=torch.exp(-(rp-self.attitude[:2]).square().sum(1)/.15**2)
        height_score=torch.exp(-((height-.159)/.040).square())
        speed=torch.exp(-(vx/.16).square())
        angular=torch.exp(-rate.square().sum(1)/.75**2)
        smooth=(self.motor_input-self.last_action).square().sum(1)
        self.last_action.copy_(self.motor_input)
        reward=.036*strength*(.26*pose+.15*pitch+.24*speed+.12*angular+.13*height_score+.10*recovered)
        reward+=.005*(height/.15).clamp(0.,1.)-.006*smooth-.02*belly-1.5*fall
        if self.velocity_focus:
            reward-=.022*(vx.abs()/.20).tanh()+.010*(distance/.18).tanh()
            reward-=.006*(e.observer.velocity[:,0].abs()/.20).tanh()
        if self.pose_focus:
            reward+=self.pose_bonus*strength*pose+.012*strength*height_score
            reward-=.006*strength*(leg.abs().amax(1)/.28).clamp(0,1)
        if self.support_dwell_bonus:
            reward+=.024*(self.contact_ticks.float()/30).clamp_max(1.)
        timeout=(e.episode_length_buf>=1300)&~fall
        if reset:
            ended=fall|timeout
            self.nsettled.add_(((self.longest>=100)&ended).sum())
            self.nfinished.add_(ended.sum())
            ids=ended.nonzero(as_tuple=True)[0]
            if len(ids):
                self._reset_idx(ids)
        self.obs=self._observe()
        return self.obs,reward,fall,timeout
