"""Bounded early feedback using the same board history as the parent policy."""
import torch
from torch import nn


class FoldCorrection(nn.Module):
    def __init__(self, mean, scale):
        super().__init__()
        self.register_buffer("mean",mean.detach().clone())
        self.register_buffer("scale",scale.detach().clone().clamp_min(.01))
        self.actor=nn.Sequential(nn.Linear(mean.numel(),64),nn.Tanh(),nn.Linear(64,6))
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)

    def location(self, history):
        features=((history-self.mean)/self.scale).clamp(-8,8)
        return self.actor(features)

    @staticmethod
    def amplitude(tick):
        return .1*max(0.,min(1.,(tick-7)/5.,(70-tick)/5.))

    def forward(self,history,tick):
        return self.amplitude(tick)*torch.tanh(self.location(history))


class StandingCorrection(FoldCorrection):
    def __init__(self, mean, scale, seated, entry):
        super().__init__(mean,scale)
        self.register_buffer("seated",seated.clone())
        self.register_buffer("entry",entry.clone())

    def amplitude_for(self,h):
        # Progress along the measured sitting-to-standing encoder displacement.
        direction=self.entry-self.seated
        alpha=((h[:,-23:-19]-self.seated)*direction).sum(1)/direction.square().sum().clamp_min(.0001)
        return (.10*((alpha-.96)/.04).clamp(0,1))[:,None]

    def forward(self,h,tick):
        return self.amplitude_for(h)*self.location(h).tanh()


class LatchedStandingCorrection(FoldCorrection):
    """Enter near an observed board pose and maintain feedback after entry."""
    columns=(0,1,3,4,5,9,10,11,12,13,14,15,16,17,18)

    def __init__(self,mean,scale,centers,entry_scale,radius):
        super().__init__(mean,scale)
        self.register_buffer("centers",centers.clone())
        self.register_buffer("entry_scale",entry_scale.clone())
        self.register_buffer("radius",radius.clone())

    def matches(self,h):
        x=h[:,-32:][:,self.columns]/self.entry_scale
        return torch.cdist(x,self.centers/self.entry_scale).amin(1)<=self.radius

    def gate(self,h,tick):
        if tick==0:
            self.consecutive=torch.zeros(len(h),dtype=torch.long,device=h.device)
            self.age=torch.zeros_like(self.consecutive)
        self.consecutive=torch.where(self.matches(h),self.consecutive+1,0)
        self.age=torch.where((self.consecutive>=3)|(self.age>0),self.age+1,0)
        return (.1*((self.age.float()-10)/5).clamp(0,1))[:,None]

    def forward(self,h,tick):
        return self.gate(h,tick)*self.location(h).tanh()


class SelectiveFoldCorrection(FoldCorrection):
    """Latch a board-only correction after the 390 ms observation."""
    columns=(0,1,3,4,5,9,10,11,12,13,14,15,16,17,18)

    def __init__(self,mean,scale,good,bad,board_scale):
        super().__init__(mean,scale)
        self.register_buffer("good",good.clone())
        self.register_buffer("bad",bad.clone())
        self.register_buffer("board_scale",board_scale.clone())

    def gate(self,h,tick):
        if tick<39:
            return torch.zeros_like(h[:,:1])
        if tick==39:
            x=h.reshape(len(h),5,32)[:,:,self.columns].mean(1)
            a=((x-self.good)/self.board_scale).square().mean(1)
            b=((x-self.bad)/self.board_scale).square().mean(1)
            self.apply_on_episode=(a>b)[:,None].to(h.dtype)
        return self.apply_on_episode*self.amplitude(tick)*min(1.,(tick-39)/5.)

    def forward(self,h,tick):
        return self.gate(h,tick)*self.location(h).tanh()
