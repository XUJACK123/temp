"""Compile recovered HERO VMC/LQR function bodies on host and check the batch formulas."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from hero_pair_control import coefficients


def function(source,signature):
    start=source.index(signature)
    brace=source.index("{",start)
    depth=0
    for end in range(brace,len(source)):
        if source[end]=="{":
            depth+=1
        elif source[end]=="}":
            depth-=1
            if depth==0:
                return source[start:end+1]
    raise ValueError(signature)


def check(root):
    cfg=root/"Robot/Config/balance_config.cpp"
    folder=root/"Robot/Modules/chassis/balance"
    vm=(folder/"VMC.cpp").read_text()
    lqr=(folder/"lqr.cpp").read_text()
    K,O=map(np.asarray,coefficients(cfg))
    head="""
#include <cmath>
#include <cstring>
#define PI 3.14159265358979f
#define PI_2 1.57079632679490f
#define arm_cos_f32 cosf
#define arm_sin_f32 sinf
using fp32=float;
struct VMC_Calculator {
 struct { struct { float joint_motorB_position,joint_motorF_position,joint_motorB_velocity,joint_motorF_velocity;
 float Leg_length,Leg_angle,d_Leg_angle,feedforward_torque; } Status{};
 struct { float L1=.21f,L2=.25f,L3=.25f,L4=.21f,L5=0.f,spring_force=450.f,spring_length=.04863f; } Cfg; } leg;
 float VMC_angle_solve_J(int); void Forward_kinematic_solution();
};
struct State {float Dis,d_Dis,Yaw,d_Yaw,L_angle,d_L_angle,R_angle,d_R_angle,Pitch,d_Pitch,L_length,R_length;};
struct LQRController {
 float distance_error_integral_=0; struct {State Status{},Set{};} chassis;
 struct { bool use_PP=true; float PP[40][6],PP_offset[3][6],K[4][10],offset[3]; } Cfg;
 void LQR_update(float*,float*);
};
"""
    wrappers="""
extern "C" void calc(float *a,float *out){
 VMC_Calculator v;v.leg.Status.joint_motorB_position=a[0];v.leg.Status.joint_motorF_position=a[1];
 v.Forward_kinematic_solution();out[0]=v.leg.Status.Leg_length;out[1]=v.leg.Status.feedforward_torque;
 for(int i=0;i<4;++i)out[2+i]=v.VMC_angle_solve_J(i+1);
}
extern "C" void feedback(float *p,float* o,float* in,float* out){
 LQRController l; memcpy(l.Cfg.PP,p,240*sizeof(float));memcpy(l.Cfg.PP_offset,o,18*sizeof(float));
 memcpy(&l.chassis.Status,in,12*sizeof(float));float m[4],v[4];l.LQR_update(m,v);for(int i=0;i<4;++i)out[i]=m[i]+v[i];
}
"""
    watch=lqr[lqr.index("float watch_"):lqr.index("void LQRController::reset_distance_integral")]
    source=head+watch+function(vm,"float VMC_Calculator::VMC_angle_solve_J(int ind)")+function(vm,"void VMC_Calculator::Forward_kinematic_solution()")+function(lqr,"void LQRController::LQR_update(")+wrappers
    errs=[]
    rng=np.random.default_rng(391183)
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/"source.so"
        subprocess.run(["g++","-std=c++17","-O2","-shared","-fPIC","-x","c++","-","-o",str(lib)],input=source,text=True,check=True)
        dll=ctypes.CDLL(str(lib))
        pointer=np.ctypeslib.ndpointer(dtype=np.float32,flags="C_CONTIGUOUS")
        dll.calc.argtypes=[pointer]*2;dll.feedback.argtypes=[pointer]*4
        for i in range(128):
            front=rng.uniform(0,2*np.pi);diff=rng.uniform(.2,5.7)
            a=np.float32([(front+diff)%(2*np.pi),front]); out=np.zeros(6,np.float32)
            dll.calc(a,out)
            d=diff/2
            L=.21*np.cos(d)+np.sqrt(.25**2-(.21*np.sin(d))**2)
            jb=-.21*np.sin(d)/2*(1+.21*np.cos(d)/np.sqrt(.25**2-(.21*np.sin(d))**2))
            ref=np.array([L,-450*.04863*L/(.21*.25),jb,.5,-jb,.5])
            x=rng.uniform(-.45,.45,10); left,right=rng.uniform(.15,.43,2)
            basis=np.array([1,left,right,left**2,left*right,right**2])
            u=np.zeros(4,np.float32); dll.feedback(K.astype('f'),O.astype('f'),np.float32([*x,left,right]),u)
            x[[4,6,8]]-=O@basis
            errs.append([*abs(ref-out),max(abs((K@basis).reshape(4,10)@x-u))])
    error=np.max(errs,axis=0)
    if np.any(error>np.array([1.e-5,.005,1.e-5,1.e-4,1.e-5,1.e-4,.001])):
        raise ValueError(f"HERO kernel mismatch {error}")
    files=[cfg,folder/"VMC.cpp",folder/"lqr.cpp",folder/"Balance.cpp",folder/"Leg.cpp",folder/"motor.hpp",root/"Robot/App/imu_utility.c"]
    return dict(samples=len(errs),max_error_length_ff_j1_j2_j3_j4_lqr=error.tolist(),
                source_sha256={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("out",type=Path)
    args=p.parse_args();result=check(args.source);args.out.write_text(json.dumps(result,indent=2));print(result)
