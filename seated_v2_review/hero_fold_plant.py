"""Optional Hero contraction physics shared by the board-field training runtime."""
import numpy as np
import torch

from coordination_target_control import joint_to_motor, motor_to_joint

HERO_UPPER, HERO_LOWER = .21, .25
FROM_HERO = (2, 0, 3, 1, 5, 4)


def resolve_model(model, profile):
    model["bodies"][0]["com"][1] *= profile["lateral_com_scale"]
    bound = profile["knee_bound_rad"]
    for channel, side in ((1,0),(4,1)):
        model["joints"][channel]["range"][side] = bound * (2 * side - 1)
        source = model["springs"][side]
        a = np.asarray(source["geometry"])
        q = source["q_min"] + source["q_step"] * np.arange(len(a))
        x = np.column_stack((np.ones_like(q),np.cos(q),np.sin(q)))
        delta,b,c = np.linalg.lstsq(x,a[:,0]**2,rcond=None)[0]
        if np.max(np.abs(np.sqrt(x @ np.array([delta,b,c]))-a[:,0])) > 1.e-6:
            raise ValueError("Unexpected spring anchor kinematics")
        corner = (bound+.06)*(2*side-1)
        nodes=np.linspace(min(q.min(),corner),max(q.max(),corner),len(q))
        length=np.sqrt(delta+b*np.cos(nodes)+c*np.sin(nodes))
        slope=(-b*np.sin(nodes)+c*np.cos(nodes))/(2*length)
        model["springs"][side]=dict(q_min=float(nodes[0]),q_step=float(nodes[1]-nodes[0]),
                                   geometry=np.column_stack((length,slope)).tolist())
    model["spring_overrides"]={"free_pin_distance_m":profile["spring_free_pin_m"]}
    return model


def source_axis_speed(qd, dlength, dpolar, hip_axis, source_derivative):
    """Invert the same virtual-work mapping used to convert shaft torque."""
    delta = dlength * qd[:, (1, 4)] / source_derivative
    polar = hip_axis * qd[:, (0, 3)] + dpolar * qd[:, (1, 4)]
    return torch.column_stack((-polar[:, 1] - delta[:, 1], -polar[:, 1] + delta[:, 1],
                               -polar[:, 0] - delta[:, 0], -polar[:, 0] + delta[:, 0],
                               qd[:, 5], qd[:, 2]))


def motoring_envelope(request, speed, slope, onset):
    limit=(44. - slope * (speed.abs()-onset).clamp_min(0.)).clamp(12.,44.)
    return torch.where(request*speed>0.,torch.clamp(request,-limit,limit),request)


class HeroDynamics:
    """Physical two-motor layout. Internally keep source and equivalent torques distinct."""
    def __init__(self, env, profile, config):
        from plant import MotorResponse

        self.env, self.profile = env, profile
        self.forward = env.tensor(config["forward"])
        self.cushion = env.tensor(profile["cushion"])
        self.caps=env.tensor([44.,44.,44.,44.,profile["wheel_cap_nm"],profile["wheel_cap_nm"]])
        self.gain=env.tensor(profile["hero_driver_gain"])
        self.speed_slope=env.tensor(profile["motor_speed_slope"]) if "motor_speed_slope" in profile else None
        self.speed_onset=env.tensor(profile["motor_speed_onset"]) if self.speed_slope is not None else None
        self.driver=MotorResponse(dict(delay_steps=profile["hero_delay_steps"],
            time_constant_s=profile["hero_time_constants_s"]),env.num_envs,.002,env.device)

        import mujoco
        m, d = env.mj, mujoco.MjData(env.mj)
        right = -.5*(profile["knee_bound_rad"]+2.507799128)
        d.qpos[7:]=[0.,right,0.,0.,-right,0.]
        mujoco.mj_kinematics(m,d)
        ids=np.array([m.joint(j["name"]).id for j in env.model["joints"]]).reshape(2,3)
        a=d.xanchor[ids][:,:,[0,2]]
        axis_h,axis_k=-np.sign(d.xaxis[ids,:][...,:2][:,:2,1]).T
        u,v=np.diff(a,axis=1).transpose(1,0,2)
        t=np.arctan2(u[:,0],-u[:,1])
        s=np.arctan2(v[:,0],-v[:,1])
        self.beta=env.tensor(np.arctan2(np.sin(s-t),np.cos(s-t)))
        self.k0=env.tensor(d.qpos[[8,11]])
        self.u=env.tensor(np.linalg.norm(u,axis=1))
        self.v=env.tensor(np.linalg.norm(v,axis=1))
        self.hs,self.ks=env.tensor(axis_h),env.tensor(axis_k)

    def terms(self,q):
        bend=self.beta+(q[:,[1,4]]-self.k0)*self.ks
        ll=self.u.square()+self.v.square()+2*self.u*self.v*bend.cos()
        length=ll.sqrt()
        dl=-self.u*self.v*bend.sin()/length*self.ks
        da=self.v*(self.v+self.u*bend.cos())/ll*self.ks
        c=(ll+HERO_UPPER**2-HERO_LOWER**2)/(2*HERO_UPPER*length)
        c=c.clamp(-.999,.999)
        s=(1.-c.square()).sqrt()
        dh=-HERO_UPPER*s-HERO_UPPER**2*s*c/(HERO_LOWER**2-(HERO_UPPER*s).square()).sqrt()
        return dl,da,dh

    def convert_in(self,request,q):
        dl,da,dh=self.terms(q)
        pairs=self.env.plant.linkage(q)
        virt=motor_to_joint(request,pairs,self.env.plant.sign)
        polar=virt[:,[0,3]]/self.hs
        divisor=torch.where(dl.abs()<.025,dl.sign()*.025,dl)
        axial=(virt[:,[1,4]]-polar*da)/divisor
        front=-.5*polar-.5*axial*dh
        back=-.5*polar+.5*axial*dh
        hero=torch.cat((torch.stack((front.flip(1),back.flip(1)),dim=2).flatten(1),
                        request[:,[5,2]]),dim=1)
        return hero.clamp(-self.caps,self.caps)

    def convert_out(self,shaft,q):
        dl,da,dh=self.terms(q)
        f,b=shaft[:,[2,0]],shaft[:,[3,1]]
        axial=(b-f)/dh
        polar=-(f+b)
        h=self.hs*polar
        k=dl*axial+da*polar
        wheels=-shaft[:,[5,4]]
        effort=torch.stack((h,k,wheels),dim=-1).flatten(1)
        return joint_to_motor(effort,self.env.plant.linkage(q),self.env.plant.sign)

    def update(self,request):
        q=self.env.qpos[:,7:]
        hero=self.convert_in(request,q)
        return self.apply_input(hero,q)

    def apply_input(self,hero,q):
        if self.speed_slope is not None:
            dl,da,dh=self.terms(q)
            rate=source_axis_speed(self.env.qvel[:,6:],dl,da,self.hs,dh)
            hero=motoring_envelope(hero,rate,self.speed_slope,self.speed_onset)
        actual=self.driver.update(hero)*self.gain
        equivalent=self.convert_out(actual,q)
        self.env.motor_response.value.copy_(equivalent)
        return equivalent

    def effort(self,force,q):
        bend=q[:,[1,4]].abs()
        rate=self.env.qvel[:,[7,10]]
        onset,width,maximum=self.cushion.T
        level=((bend[:,:,None]-onset)/width).clamp(0,1)
        slope=(maximum*level.square()*(3-2*level)).sum(2)
        force[:,[1,4]]-=slope*rate
        return force
