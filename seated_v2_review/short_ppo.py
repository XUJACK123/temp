"""Short reward-driven updates to a distilled get-up actor after its launch phase."""
import json
import torch
from torch import nn

class Head(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(38,48),nn.Tanh(),nn.Linear(48,6))
        nn.init.zeros_(self[-1].weight)
        nn.init.zeros_(self[-1].bias)


class Runner:
    def __init__(self,env,args,actor,arms,use_parent,period=10,sigma=.48,authority=.28):
        self.head=Head().to(env.device)
        self.head.load_state_dict(torch.load(args.rl_head,weights_only=True,map_location=env.device))
        self.actor=actor
        self.training=args.policy_exploration
        self.arms=arms
        self.parent=None
        self.use_parent=use_parent
        if args.parent_head:
            self.parent=Head().to(env.device)
            self.parent.load_state_dict(torch.load(args.parent_head,weights_only=True,map_location=env.device))
        self.rng=torch.Generator(device=env.device).manual_seed(args.seed+8611)
        self.held=env.qpos.new_zeros((env.num_envs,6))
        self.records=[]
        self.period=period
        self.sigma=sigma
        self.authority=authority

    def act(self,action,history,active,age,explore=None,change_window=None):
        # Hold each sampled correction for 100 ms, allowing real motor delay to elapse.
        clock=(age>=40)&(age%self.period==0)&active&(self.arms>0)
        x=torch.cat([((history[:,-32:]-self.actor.center[-32:])/self.actor.scale[-32:]).clamp(-4,4),action],1)
        mean=self.head(x)
        if self.parent is not None:
            use_parent = (self.use_parent>.5) if change_window is None else ~change_window
            mean=torch.where(use_parent[:,None],self.parent(x),mean)
        z=mean
        if self.training:
            z=mean+self.sigma*torch.randn(mean.shape,device=mean.device,generator=self.rng)
            if explore is not None:
                z=torch.where(explore[:,None],z,mean)
            ids=(clock if explore is None else clock & explore).nonzero().flatten()
            if len(ids):
                logp=-.5*((z[ids]-mean[ids])/self.sigma).square().sum(1)
                self.records.append(tuple(v.detach().cpu() for v in (ids,x[ids],z[ids],logp,age[ids])))
        self.held.copy_(torch.where(clock[:,None],z.tanh(),self.held))
        return (action+self.authority*self.held*self.arms[:,None]*(age>=40)[:,None]).clamp(-1,1)

    def export(self,path):
        torch.save(dict(zip(("world","x","z","logp","age"),[torch.cat(s) for s in zip(*self.records)])),path)


def update(folder,cases,source,dest,rise_first=False,near_stand=False,handoff_mode=None,
           sigma=.48,minibatch=384,fused=False,lr=.0008,support_hold=False):
    import numpy as np
    load=lambda name:json.loads((folder/name).read_bytes())
    tr=load("trajectory_scores.json")
    br=load("firmware_closed_loop.json")["records"]
    peak=np.asarray(tr["peak"])
    v=load("v2.json")
    # World returns use only outcomes observed after motor enable. Center among
    # rollouts with exactly the same physical perturbations to reduce variance.
    eligible=np.asarray(tr["first_clear"])>=0
    rew=(.3*eligible+.3*np.asarray(v["partial"])+np.minimum(peak[:,0]/30,2)
         +.6*(np.asarray(tr["first_300"])>=0)+.3*np.clip(np.asarray(br["best_ready_ms"])/200,0,1)
         +2*(np.asarray(br["handoff_ms"])>=0)+4*(np.asarray(br["qualified_ms"])>=0))
    if rise_first:
        rise=load("getup_first.json")
        length=np.asarray(rise["longest_ticks"])
        reached=np.asarray(rise["first_completed_ticks"])>=0
        height=np.clip(np.asarray(rise["peak_supported_height_m"])/.15,0,1)
        # Reward progress well before any full balance gate becomes true.
        rew=(.20*eligible+.25*np.asarray(v["partial"])+.45*np.minimum(peak[:,0]/30,1)
             +.8*height+ .6*np.minimum(length[:,0]/20,1)+1.25*np.minimum(length[:,1]/30,1)
             +1.4*reached[:,1]+.85*np.minimum(length[:,2]/50,1)+.7*reached[:,2])
        if near_stand:
            rew+=1.5*np.minimum(length[:,2]/50,1)+1.3*reached[:,2]+.65*reached[:,3]
        if handoff_mode:
            data=load("handoff_reward.json")
            coverage=np.minimum(np.asarray(data["ticks"])/40,1)
            hip,vx,rate,est_error,true_v,synced=np.asarray(data["mean"]).T
            rew+=coverage*2.0*np.exp(-hip/.22)
            if handoff_mode=="joint_brake":
                rew+=coverage*(1.25*np.exp(-vx/.16)+.8*np.exp(-rate/.55)+1.25*synced)
                rew+=1.5*np.minimum(np.asarray(br["best_ready_ms"])/300,1)
            if handoff_mode=="capture":
                dwell=np.asarray(br["best_ready_ms"])
                rew+=coverage*(2.0*np.exp(-true_v/.16)+.7*np.exp(-vx/.17)+.75*np.exp(-rate/.5)+.8*synced)
                rew+=2.0*np.minimum(dwell/100,1)+3.5*np.minimum(dwell/1000,1)
                rew+=3*(np.asarray(br["handoff_ms"])>=0)
    if support_hold:
        hold=load("support_hold.json")
        rew=(2.5*np.minimum(np.asarray(hold["best_ticks"])/100,2)
             +1.0*np.minimum(np.asarray(hold["loaded_ticks"])/100,2)
             +2.0*np.minimum(np.asarray(hold["quality"])/100,2))
    ret=torch.tensor(rew,dtype=torch.float32,device="cuda").reshape(-1,cases)
    adv=(ret-ret.mean(0)).flatten()
    buffer=torch.load(folder/"ppo_buffer.pt",weights_only=True,map_location="cuda")
    x,z,lp,world=[buffer[k] for k in ("x","z","logp","world")]
    a=adv[world]
    a=a/a.std().clamp_min(.05)
    net=Head().cuda();net.load_state_dict(torch.load(source,weights_only=True))
    opt=torch.optim.Adam(net.parameters(),lr=lr,fused=fused)
    for epoch in range(6):
        for idx in torch.randperm(len(x),device=x.device).split(minibatch):
            new=-.5*((z[idx]-net(x[idx]))/sigma).square().sum(1)
            ratio=torch.exp((new-lp[idx]).clamp(-5,5))
            objective=torch.minimum(ratio*a[idx],ratio.clamp(.82,1.18)*a[idx])
            loss=-objective.mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),.7);opt.step()
        with torch.no_grad():
            diff=(-.5*((z-net(x))/sigma).square().sum(1)-lp).clamp(-6,6)
            kl=float((diff.exp()-1-diff).mean())
        if kl>.023:break
    torch.save(net.state_dict(),dest)
    return dict(worlds=len(rew),decisions=len(x),epochs=epoch+1,kl=kl,mean_return=float(rew.mean()))
