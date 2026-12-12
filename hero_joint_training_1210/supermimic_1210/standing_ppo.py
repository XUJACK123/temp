"""Physical full-reset PPO for the early board-feedback branch."""
import json
import time
from unittest.mock import patch
import torch
from torch import nn
from torch.distributions import Normal
from train_fudan_recover import apply_seated_offsets
from train_hero_fold_1207 import geometry
from standing_feedback import FoldCorrection, StandingCorrection, SelectiveFoldCorrection, LatchedStandingCorrection


def arm_training(env,case,seed,offsets,arm):
    device=env.ids.device
    env.seat[:]=case%3
    env.reset(env.ids)
    def starts(env,world_seed,second_seed):
        g=torch.Generator(device=device).manual_seed(world_seed)
        original=(torch.rand((36,6),device=device,generator=g)[case]*2-1)*(.15*torch.pi/180)
        delta=original.expand(36,-1).clone()
        delta[18:]+=offsets[torch.randint(len(offsets),(18,),device=device)]
        apply_seated_offsets(env,env.ids,delta)
        return delta
    with patch("train_hero_fold_1207.vary_seated_starts",starts):
        arm(env,seed)


class Explorer(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model=model
        self.samples=[]

    def forward(self,h,tick):
        mean=self.model.location(h)
        dist=Normal(mean,.35)
        z=dist.sample()
        amplitude=self.model.amplitude_for(h) if hasattr(self.model,"amplitude_for") else self.model.amplitude(tick)
        if isinstance(self.model,(SelectiveFoldCorrection,LatchedStandingCorrection)):
            amplitude=self.model.gate(h,tick)
        mask=self.alive & (amplitude.reshape(-1)>0 if torch.is_tensor(amplitude) else amplitude>0)
        self.samples.append((tick,h.clone(),z,dist.log_prob(z).sum(1),mask))
        return amplitude*z.tanh()


def update(explorer,critic,optimizer,rewards,route,anchors):
    samples=explorer.samples
    t,h,z,old,enabled=zip(*samples)
    mask=torch.stack(enabled)&route
    h,z,old=[torch.stack(x)[mask] for x in (h,z,old)]
    # Undiscounted complete-episode returns credit early actions for later standing.
    returns=rewards.flip([0]).cumsum(0).flip([0])[list(t)][mask]
    if not len(returns):
        return 0
    old=old.flatten()
    returns=returns.flatten()
    model=explorer.model
    features=((h-model.mean)/model.scale).clamp(-8,8)
    with torch.no_grad():
        advantage=returns-critic(features).flatten()
        advantage=(advantage-advantage.mean())/advantage.std().clamp_min(1e-5)
    for _ in range(4):
        for ix in torch.randperm(len(h),device=h.device).split(512):
            dist=Normal(model.location(h[ix]),.35)
            ratio=(dist.log_prob(z[ix]).sum(1)-old[ix]).exp()
            gain=torch.minimum(ratio*advantage[ix],ratio.clamp(.8,1.2)*advantage[ix]).mean()
            loss=-gain+.5*nn.functional.smooth_l1_loss(critic(features[ix]).flatten(),returns[ix])
            if anchors is not None:
                keep=anchors[torch.randint(len(anchors),(len(ix),),device=h.device)]
                preservation=(.1*model.location(keep).tanh() if isinstance(model,LatchedStandingCorrection)
                              else model(keep,0))
                loss+=.1*preservation.square().mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(list(model.parameters())+list(critic.parameters()),.5)
            optimizer.step()
    return len(returns)


class StandingReward:
    def __init__(self,env,teacher):
        self.env,self.teacher=env,teacher
        self.peak=torch.zeros_like(env.e._clearance())
        self.seen=torch.zeros_like(env.done)
        self.lost=self.peak.clone()

    def __call__(self,live):
        env=self.env
        h,loads,_,_,angles,rates,_,_,_,_=self.teacher.frame_metrics(env)
        _,belly,other=env.e._contact_values()
        valid=live&(env.reason==0)
        carry=valid&(belly==0)&(other==0)&(loads.amin(1)>=.12)&(loads.sum(1)>=.55)&(
            env.wheel_ground_gap().amax(1)<=.008)
        tilt=angles.abs().amax(1)
        rate=rates.abs().amax(1)
        stand=carry&(h>=.08)&(env.duration[:,2]>0)&(tilt<=8*torch.pi/180)&(rate<=.5)
        high=torch.maximum(self.peak,torch.where(carry,h.clamp(0,.18),0.))
        self.seen|=carry
        self.lost=torch.where(valid&self.seen&~carry,self.lost+1,0.)
        upper,lower,*_=geometry(env)
        skew=((upper+lower)[:,0,0]-(upper+lower)[:,1,0]).abs()
        reward=.01*stand+.2*(high-self.peak)-valid*(.001*(tilt/.3).clamp(max=2)
               +.0005*(rate/2).clamp(max=2)+.003*(self.lost/8).clamp(max=1)+.001*(skew/.12).clamp(max=2))
        self.peak=high
        return reward


def train(out,actor,frozen,factory,ref,config,teacher,env_type,arm,seed,calibration,case=7,selective=False,latched=False):
    out.mkdir(exist_ok=False,parents=True)
    device=next(actor.parameters()).device
    torch.manual_seed(612011)
    offsets=torch.tensor([r["initial_roll_pitch_joints_rad"] for r in json.loads(calibration.read_text())
                          if r["split"]=="fit"],device=device)
    offsets-=offsets.mean(0,keepdim=True)
    parent=actor.second
    actor.requires_grad_(False)
    model=FoldCorrection(parent.observer.x_mean,parent.observer.x_std).to(device)
    if selective:
        source=out.parent.parent/"observer_7"/"confirmation"
        reviews=json.loads((source/"result.json").read_text())["independent"]
        features=[]
        for i in range(len(reviews)):
            board=torch.load(source/f"floor_{i+1}/commands.pt",weights_only=True)["history"][1,39].reshape(5,32)
            features.append(board[:,SelectiveFoldCorrection.columns].mean(0))
        x=torch.stack(features)
        success=torch.tensor([r[1]["stand_ms"]>=1000 for r in reviews])
        floors=torch.tensor([.025,.025,.005,.005,.005,.01,.01,.01,.01,.025,.025,.025,.025,.025,.025])
        model=SelectiveFoldCorrection(parent.observer.x_mean,parent.observer.x_std,
                                      x[success].mean(0),x[~success].mean(0),x.std(0).maximum(floors)).to(device)
    anchors=None
    if case==24:
        source=out.parent.parent/"observer_7"/"confirmation"
        audits=json.loads((out.parent/"entry_audit.json").read_text())
        seated,entry,keep=[],[],[]
        for row in audits:
            recordings=torch.load(source/row["reset"]/"commands.pt",weights_only=True)["history"]
            i=row["first_ms"]//10
            seated.append(recordings[0,0,-23:-19])
            entry.append(recordings[0,i,-23:-19])
            if int(row["reset"].split("_")[-1])>=4:
                keep.append(recordings[1,300:1100])
        model=StandingCorrection(parent.observer.x_mean,parent.observer.x_std,
                                 torch.stack(seated).mean(0),torch.stack(entry).mean(0)).to(device)
        anchors=torch.cat(keep).to(device)
        if latched:
            p=torch.load(out.parent/"latched_gate.pt",map_location=device,weights_only=True)
            model=LatchedStandingCorrection(parent.observer.x_mean,parent.observer.x_std,**p).to(device)
    explorer=Explorer(model)
    critic=nn.Sequential(nn.Linear(160,64),nn.Tanh(),nn.Linear(64,1)).to(device)
    optimizer=torch.optim.Adam([*model.parameters(),*critic.parameters()],lr=.0002)
    if case==7:
        parent.fold_correction=explorer
    else:
        actor.standing_correction=explorer
    started=time.monotonic()
    minute=5
    logs=[]
    updates=0
    def checkpoint_due(completed):
        nonlocal minute
        elapsed=time.monotonic()-started
        while minute<=15 and elapsed>=minute*60:
            target=out/f"minute_{minute:02d}.pt"
            tmp=target.with_suffix(".partial")
            torch.save(dict(parent="candidate_23.pt",physics=frozen["physics"],model=model.state_dict(),
                            update=completed,seconds=elapsed),tmp)
            tmp.replace(target)
            minute+=5
        return minute>15
    for iteration in range(1,10000):
        env=env_type(factory,36,seed,ref)
        try:
            with torch.no_grad():
                teacher.configure(env,config)
                arm_training(env,case,seed,offsets,arm)
                actor.reset_episode()
                explorer.samples.clear()
                score=StandingReward(env,teacher)
                rewards=[]
                for tick in range(1500):
                    if checkpoint_due(updates):
                        return
                    live=~env.done&(env.e.phase>0)
                    explorer.alive=live.clone()
                    action=actor.actor(env.history.flatten(1))[0].tanh()
                    env.step(action,1501)
                    rewards.append(score(live))
                    if tick>70 and bool(env.done.all()):
                        break
                route=actor.route==int(case==7)
                reward=torch.stack(rewards)
            if not route.any() or not explorer.samples:
                raise ValueError("No complete rollouts selected the intended feedback branch")
            frames=update(explorer,critic,optimizer,reward,route,anchors)
            updates+=int(frames>0)
            elapsed=time.monotonic()-started
            logs.append(dict(iteration=iteration,update=updates,active_frames=frames,seconds=elapsed,steps=len(rewards),selected=int(route.sum()),
                             return_mean=float(reward[:,route].sum(0).mean())))
            (out/"progress.json").write_text(json.dumps(logs,indent=2))
            if checkpoint_due(updates):
                return
        finally:
            env.e.close()
