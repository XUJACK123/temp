"""Simulation lifetime boundary for a training generation."""
from contextlib import contextmanager
from recovery12_substep import substep
from robust12_trials import prepare
from robust12_eval import describe
from .spec import SPEC
import torch

class Simulation:
    def __init__(self,factory,reference,config,teacher,env_type,arm):
        self.factory=factory
        self.reference=reference
        self.config=config
        self.teacher=teacher
        self.env_type=env_type
        self.arm=arm

    @contextmanager
    def open(self,out,seed,n,m,params,fit):
        torch.manual_seed(seed)
        env=self.env_type(self.factory,n*m,seed,self.reference)
        try:
            self.teacher.configure(env,self.config)
            nominal=describe(env)
            setup,bias,last=prepare(out,env,self.arm,seed,n,m,params,fit=fit)
            yield Episode(env,bias,last,setup,nominal)
        finally:
            env.e.close()

class Episode:
    def __init__(self,env,bias,last,setup,nominal):
        self.nominal=nominal
        self.env=env
        self.bias=bias
        self.previous_driver_input=last
        self.setup=setup
    def physics(self):
        return substep(self.env,SPEC.damping_ms)
    def advance(self,action):
        self.env.step(action,SPEC.steps+1)
        self.env.history[:,-1,:3]+=self.bias
