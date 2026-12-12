"""Simulation bridge for HERO low-leg BALANCE/EXTEND. Inputs use the H723 policy frame."""
from pathlib import Path
import math
import re
import torch

PI = math.pi
FRAMES = ((1,1,1),(1,-1,-1),(-1,1,-1),(-1,-1,1))
HERO_SIGNS = (-1,-1,-1,1,1,1)


def coefficients(config):
    text = Path(config).read_text(encoding="utf-8-sig").split("#elif (ROBOT_TYPE == ROBOT_TYPE_HERO)")[1]
    def read(name, count):
        body = text.split(name, 1)[1].split("};", 1)[0]
        rows = [re.findall(r"([-+\d.]+(?:[eE][-+]?\d+)?)f", s) for s in re.findall(r"\{([^{}]+)\}",body)]
        if len(rows) != count or any(len(row)!=6 for row in rows):
            raise ValueError(name)
        return [[float(x) for x in row] for row in rows]
    return read("K_Fit_Coefficients[40][6]",40),read("Offset_Fit_Coefficients[3][6]",3)


def offset_from_cad(spec):
    values = []
    for idx in (1,4):
        w,x,y,z = spec["bodies"][idx]["quat"]
        values.append(math.atan2(2*(w*y-x*z), 1-2*(y*y+z*z)))
    return values


def geometry(q, qd, ratio, cad):
    side = q.new_tensor([1,-1])
    h, k = q[:,[0,3]]*side, q[:,[1,4]]*side
    dh, dk = qd[:,[0,3]]*side, qd[:,[1,4]]*side
    beta = k+PI/2
    half = torch.atan2(beta.sin(),ratio+beta.cos())
    transmission = .5+ratio*half.cos()/(2*(1-(ratio*half.sin()).square()).clamp_min(1e-9).sqrt())
    arm = torch.stack((h[:,0],h[:,0]+2*half[:,0],h[:,1],h[:,1]+2*half[:,1]),1)
    ref = q.new_tensor([float.fromhex(s) for s in ("0x1.99fcd133b57acp+1","0x1.08e5465580df4p+1","0x1.9c47dcc878cb0p+1","0x1.0ec05ff44bdb8p+1")])
    enc = q.new_tensor([float.fromhex(s) for s in ("0x1.032e6fd4ff110p-1","0x1.c13f6c8242a61p-3","0x1.a13e2674f3d4ap+1","0x1.4622f7637cb13p+2")])
    hero_zero=q.new_tensor([3.16460252+.326551102675,2.19359255-.755553032325,.638136029-.755553032325,2.46894217+.326551102675])
    direct=(arm-ref+enc*q.new_tensor([-1,-1,1,1])-hero_zero).remainder(2*PI)
    back, front=direct[:,[1,2]],direct[:,[0,3]]
    front=torch.where(front>back,front-2*PI,front)
    d=(back-front)/2
    ac=.21*d.cos()+(.25**2-(.21*d.sin()).square()).clamp_min(1e-9).sqrt()
    dldb=-.5*.21*d.sin()*(1+.21*d.cos()/(.25**2-(.21*d.sin()).square()).sqrt())
    raw_angle=(back+front)/2-PI/2
    raw_rate=dh+.5*dk/transmission

    a = h+cad
    b = a+beta
    dx, down = .21*a.cos()+.25*b.cos(), .21*a.sin()+.25*b.sin()
    length=(dx.square()+down.square()).sqrt()
    angle=torch.atan2(-dx,down)
    dlk=.25*(-dx*b.sin()+down*b.cos())/length
    dak=.25*(dx*b.cos()+down*b.sin())/length.square()
    return ac,raw_angle,raw_rate,dldb,length,angle,dh+dak*dk,dlk,dak,transmission


class LowLeg:
    def __init__(self, q, config, cad, sign, literal, ratio=.84):
        gain,offset=coefficients(config)
        self.gain=q.new_tensor(gain).T
        self.offset=q.new_tensor(offset).T
        self.cad=q.new_tensor(cad)
        self.sign=sign
        self.literal=literal
        self.ratio=ratio
        self.target=None
        self.previous=torch.zeros_like(q[:,[0,3]])
        self.integral=torch.zeros_like(self.previous)
        self.roll_old=torch.zeros_like(q[:,0])
        self.roll_i=torch.zeros_like(self.roll_old)
        self.extended=torch.zeros_like(self.roll_old,dtype=torch.bool)

    def __call__(self,q,qd,rpy,omega, body_velocity):
        ac,ra,rd,dldb,length,angle,rate,dlk,dak,ratio=geometry(q,qd,self.ratio,self.cad)
        roll,pitch,yaw=(rpy*self.sign).unbind(1)
        wx,wy,wz=(omega*self.sign).unbind(1)
        literal=self.literal[:,None]
        ps=self.sign[:,1:2]
        length=torch.where(literal,ac,length)
        angle=torch.where(literal,ra,angle*ps)+pitch[:,None]
        angle=torch.atan2(angle.sin(),angle.cos())
        rate=torch.where(literal,rd,rate*ps)+wy[:,None]
        if self.target is None:
            self.target=length.clone()
        # One short balance cycle precedes extend; the reference slews at 0.4 m/s.
        target=torch.where(self.extended,.25,.15)[:,None]
        self.target=self.target+(target-self.target).clamp(-.0008,.0008)
        self.extended |= (pitch.abs()<.05)&(wy.abs()<.1)
        err=self.target-length
        self.integral=(self.integral+5*err).clamp(-150,150)
        radial=(2400*err+self.integral+36000*(err-self.previous)).clamp(-300,300)
        self.previous=err
        # Analytic reduction of HERO VMC.cpp AC/DC cross products for L5=0.
        radial=radial-450*.04863*length/(.21*.25)
        er=-roll
        self.roll_i=(self.roll_i+.1*er).clamp(-40,40)
        roll_effort=(6000*er+self.roll_i+50000*(er-self.roll_old)).clamp(-80,80)
        self.roll_old=er
        radial=radial+torch.stack((-roll_effort,roll_effort),1)
        R,L=length.unbind(1)
        basis=torch.stack((torch.ones_like(R),L,R,L*L,L*R,R*R),1)
        off=basis@self.offset
        z=torch.zeros_like(R)
        # In ENABLE/balance & extend the firmware reanchors position and yaw.
        # The H723 observer supplies forward velocity. HERO wheels count backwards
        # relative to the two current policy wheel coordinates.
        state=torch.stack((z,(-body_velocity).clamp(-.8,.8),z,wz.clamp(-2,2),
                           angle[:,1]-off[:,0],rate[:,1],angle[:,0]-off[:,1],rate[:,0],pitch-off[:,2],wy),1)
        u=((basis@self.gain).reshape(-1,4,10)@state.unsqueeze(2)).squeeze(2)
        u=u*(4.6498/u[:,2:].abs().amax(1,keepdim=True).clamp_min(4.6498))
        tq=u[:,:2]
        tb=((radial*dldb).clamp(-44,44)+.5*tq).clamp(-44,44)
        tf=((-radial*dldb).clamp(-44,44)+.5*tq).clamp(-44,44)
        # H723 physical order is DM4,DM3,w3,DM1,DM2,w2; archived joint
        # directions cancel the H723 joint signs, while both wheel signs invert.
        motor_k=ratio*(dlk*radial+dak*tq*ps)
        motor_h=tq*ps-motor_k
        h=torch.where(literal,torch.stack((tf[:,0],tb[:,1]),1),motor_h)
        k=torch.where(literal,torch.stack((tb[:,0],tf[:,1]),1),motor_k)
        return torch.stack((h[:,0],k[:,0],-u[:,2],h[:,1],k[:,1],-u[:,3]),1)
