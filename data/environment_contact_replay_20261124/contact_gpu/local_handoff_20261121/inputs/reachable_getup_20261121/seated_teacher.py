"""Replay the validated contact-transition teacher as a simulation curriculum."""
import json
from pathlib import Path
import torch
from observer import angles


class VerifiedRiseTeacher:
    def __init__(self, env, bundle, choice):
        self.env=env
        dev=env.device
        n=env.num_envs
        self.ix=torch.arange(n,device=dev)
        self.hips=[0,3]
        self.knees=[1,4]
        self.errors=env.tensor([40.,60.,0.,40.,60.,0.])
        bodies=bundle["models"]["nominal"]["bodies"]
        self.wheels=[env.robot.body_names.index(x) for x in ("right_wheel","left_wheel")]
        self.points=[env.robot.body_names.index(item["name"]) for item in bodies]
        weights=env.tensor([item["mass"] for item in bodies])
        self.masses=weights/weights.sum()
        reference=json.loads(Path(__file__).with_name("pulse_03.json").read_text())
        self.seed_action=env.tensor(reference["result"]["direct_after_mapping"]["elite"][0]["u"])
        self.u=env.tensor(choice["u"]).expand(n,-1)
        self.pre=self._settings(self.u)

    def _settings(self, u):
        env,n,vcap,stand=self.env,self.env.num_envs,self.env.cap[:3],self.env.rest
        seed_action=self.seed_action
        base=(seed_action + u[:,:16]*env.tensor([.11,.12,.21,.16,.16,.22,.27,.15,.25,.26,.30,.30,.35,.28,.33,.45])).clamp(-1.,1.)
        motor=base[:,:12].reshape(n,4,3)*vcap
        ends=(env.tensor([.23,.22,.30,.42])+base[:,12:]*env.tensor([.15,.15,.22,.28])).cumsum(-1)
        onset=.706 + .15*u[:,16]
        mix=.12+.08*u[:,17]
        hip1=3.20+.36*u[:,18]; knee1=-3.56+.29*u[:,19]
        hip2=stand[0]+.22*u[:,20]; knee2=stand[1]+.26*u[:,21]
        sustain=.36+.28*u[:,22]
        extend=.58+.42*u[:,23]
        q1=torch.stack((hip1,knee1,hip1*0,-hip1+.15*u[:,24],-knee1+.15*u[:,25],hip1*0),dim=-1)
        q2=torch.stack((hip2,knee2,hip2*0,-hip2+(stand[0]+stand[3])+.10*u[:,26],-knee2+(stand[1]+stand[4])+.10*u[:,27],hip2*0),dim=-1)
        settle=env.tensor([2.964,-3.485,0.,-2.964,3.485,0.])
        return motor,ends,onset,mix,q1,q2,sustain,extend,settle

    def command(self, t):
        u,pre=self.u,self.pre
        env,ix,can,point,masses,n=self.env,self.ix,self.wheels,self.points,self.masses,self.env.num_envs
        hips,knees=self.hips,self.knees
        errors=self.errors
        motor,ends,onset,mix,q1,q2,sustain,extend,settle=pre
        phase=(t[:, None]>=ends).sum(1).clamp_max(3)
        begin=torch.where(phase>0,ends[ix,(phase-1).clamp_min(0)],0.)
        f=((t-begin)/.055).clamp(0.,1.)
        torque_short=motor[ix,phase]
        before=torch.where((phase>0)[:,None],motor[ix,(phase-1).clamp_min(0)],torque_short)
        torque_short=torch.lerp(before,torque_short,f[:,None])
        pulse=torch.cat((torque_short,torque_short),dim=1)
        d=env.robot.data
        q=env._reported_positions(d.joint_pos[:,env.ids])
        qd=env.observer.qd
        ratio=env.plant.linkage(q)
        al=angles(d.root_quat_w)
        z=env._clearance()
        pitch=al[:,1]
        omega=d.root_ang_vel_b[:,1]
        com=(d.body_com_pos_w[:,point,:]*masses[None,:,None]).sum(dim=1)
        wheel=d.body_pos_w[:,can,:].mean(dim=1)
        lead=com[:,0]-wheel[:,0]
        velocity=d.root_lin_vel_w[:,0]
        time=(t-onset).clamp_min(0.)
        progress=((time-sustain)/extend).clamp(0.,1.)
        fraction=progress.square()*(3.-2.*progress)
        target=torch.lerp(q1,q2,fraction[:,None])
        enable=u[:,42]>.0
        reach_target=settle+(q1-settle)*(.5+.5*u[:,43,None])
        t_settle=.12+.10*u[:,44]
        progress2=((time-t_settle)/(.43+.36*u[:,45])).clamp(0.,1.)
        progress2=progress2.square()*(3.-2.*progress2)
        desired2=torch.lerp(reach_target.expand(n,6),q2,progress2[:,None])
        target=torch.where(enable[:,None],desired2,target)
        fraction=torch.where(enable,progress2,fraction)
        hip_gain=(35.+20.*u[:,28])[:,None]; knee_gain=(50.+24.*u[:,29])[:,None]
        tau=(target-q)*errors
        tau[:,hips]=((target-q)[:,hips]*hip_gain-(2.7+1.9*u[:,30,None])*qd[:,hips])
        tau[:,knees]=((target-q)[:,knees]*knee_gain-(2.6+1.9*u[:,31,None])*qd[:,knees])
        roll_gain=enable*(.8+.6*u[:,46])
        lateral=(al[:,0]+.12*d.root_ang_vel_b[:,0])[:,None]
        tau[:,knees]+=10.*roll_gain[:,None]*lateral
        stiffness=torch.cat((.8+.6*u[:,32,None],.8+.6*u[:,33,None]),dim=1)
        tau[:,hips]+=env.plant.sign*(1.6+3.*u[:,34,None])
        tau[:,knees]+=env.plant.sign*(-14.+9.*u[:,35,None])*stiffness*(1.-.22*enable[:,None]*fraction[:,None])
        output=tau.clone()
        output[:,hips]=env.plant.sign*(tau[:,hips]-ratio*tau[:,knees])
        output[:,knees]=env.plant.sign*ratio*tau[:,knees]
        pitch_ref=torch.lerp(-.31+.28*u[:,36],.07*u[:,37],fraction)
        desired=(2.+6.*u[:,38])*lead+(1.6+4.*u[:,39])*(pitch-pitch_ref)+(.12+.6*u[:,40])*omega-(.6+1.6*u[:,41])*velocity
        # Use the gravitational moment arm and estimated body velocity during catch.
        # A separate acceleration term for the pitch-reference change adds damping.
        dt_upright=(com[:,2]-wheel[:,2]).clamp_min(.11)
        lean=torch.atan2(lead,dt_upright)
        balance=((4.5+3.5*u[:,47])*lean+(.55+.52*u[:,48])*omega
                 -(2.2+2.0*u[:,49])*velocity + (.55*u[:,50]))
        blend=((t-onset-.10)/(.25+.20*u[:,51])).clamp(0.,1.)
        mix_w=enable*blend
        motor_w=torch.lerp(desired,balance,mix_w)
        yaw_feedback=(.07+.08*u[:,52])*d.root_ang_vel_b[:,2]*enable
        output[:,2]=motor_w-yaw_feedback
        output[:,5]=motor_w+yaw_feedback
        output[:,hips] += env.plant.sign* (2.*enable*(1.-fraction)*u[:,53])[:,None]
        w=((t-onset)/mix).clamp(0.,1.)
        cmd=torch.lerp(pulse,output,w[:,None])
        return cmd

