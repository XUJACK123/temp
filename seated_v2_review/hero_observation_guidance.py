"""Observation and action targets from paired contact-preserving Warp rollouts."""

import torch
from torch import nn
import torch.nn.functional as F


class BoardCorrectionRegion(nn.Module):
    """Limit a learned correction to states close to verified board observations."""

    def __init__(self, centers, scale, radius):
        super().__init__()
        self.register_buffer("centers", centers, persistent=False)
        self.register_buffer("scale", scale, persistent=False)
        self.radius = radius

    @staticmethod
    def features(observed):
        frames = observed.reshape(-1, 5, 32)[:, ::2]
        motion = torch.cat((frames[..., :6], frames[..., 9:19]), dim=-1).flatten(1)
        return torch.cat((motion, observed[:, -1:] * 4.), dim=1)

    def forward(self, observed):
        nearest = torch.cdist(self.features(observed) / self.scale, self.centers).amin(dim=1)
        weight = (2. - nearest / self.radius).clamp(0., 1.)
        return (weight.square() * (3. - 2. * weight))[:, None]


class BoardSupportEstimator(nn.Module):
    """Predict carrying contact, underbody clearance and vertical speed."""

    def __init__(self):
        super().__init__()
        self.register_buffer("center",torch.zeros(160))
        self.register_buffer("scale",torch.ones(160))
        self.network = nn.Sequential(nn.Linear(160,96),nn.ELU(),nn.Linear(96,48),nn.ELU(),
                                     nn.Linear(48,4))

    def forward(self, observed):
        return self.network(((observed-self.center)/self.scale).clamp(-8.,8.))


class StandingSupportEstimator(nn.Module):
    """Recognize loaded standing from the recent board measurements."""

    def __init__(self):
        super().__init__()
        self.register_buffer("center",torch.zeros(120))
        self.register_buffer("scale",torch.ones(120))
        self.network = nn.Sequential(nn.Linear(120,64),nn.ELU(),nn.Linear(64,32),nn.ELU(),nn.Linear(32,1))

    @staticmethod
    def features(observed):
        frames=observed.reshape(-1,5,32)
        return torch.cat((frames[:,:,:6],frames[:,:,9:25],frames[:,:,29:31]),dim=2).flatten(1)

    def forward(self, observed):
        features=self.features(observed)
        return self.network(((features-self.center)/self.scale).clamp(-8.,8.))[:,0]


class ObservationGuidance:
    def __init__(self, archives, physics, anchor, *, lead_ms=90):
        lessons = {}
        anchor_batches = []
        for path in archives:
            data = torch.load(path, map_location="cpu", weights_only=True)
            if data["physics"] != physics:
                raise ValueError(f"{path} was collected with different physics")
            for row in data["labels"]:
                if row.get("handoff_ms") is None or row["metrics"]["high_ms"] < 120:
                    continue
                key = row["seed"],row["case"]
                current = lessons.get(key)
                if current is None or row["metrics"]["high_ms"] > current["metrics"]["high_ms"]:
                    lessons[key] = row
            if "anchors" in data:
                anchors = data["anchors"][data["anchor_valid"]]
                anchor_batches.append(anchors.float())
        if not lessons:
            raise ValueError("No verified through-floor handoff was available")
        tracks = []
        for row in lessons.values():
            observed = row["history"].cuda().float()
            action = row["actions"].cuda().float()
            if observed.shape != (len(action),160) or action.shape[1:] != (6,):
                raise ValueError("A label does not match the 160-by-six board interface")
            age = 3000.*observed[:,-1]
            with torch.no_grad():
                original = anchor.actor(observed)[0].tanh()
                changed = (action-original).abs().amax(1) > .015
                sequence = torch.nonzero(changed[:-2]&changed[1:-1]&changed[2:]).flatten()
            handoff = row["handoff_ms"]
            if len(sequence):
                # A searched ascent may already be correcting the student
                # before the later standing feedback is switched on.
                handoff = min(handoff,10*round(float(age[sequence[0]])/10))
            span=row.get("guide_span_ms",1650)
            if type(span) is not int or span<=0:
                raise ValueError("A verified guidance span must use a positive number of milliseconds")
            tracks.append((observed,action,age,handoff,span))
        self.earliest_ms = max(160, min(row[3] for row in tracks)-lead_ms)
        self.cases = list(lessons)
        self.first_corrections = [row[3] for row in tracks]
        self.corrections, self.prefixes = [], []
        for observed,action,age,handoff,span in tracks:
            useful = (age >= handoff) & (age < handoff+span)
            if not bool(useful.any()):
                raise ValueError("No recorded observations followed a verified handoff")
            self.corrections.append((observed[useful],action[useful],age[useful]-handoff))
            known_prefix = (age >= self.earliest_ms-90) & (age < handoff)
            if bool(known_prefix.any()):
                self.prefixes.append(observed[known_prefix])
        self.anchors = torch.cat(anchor_batches).cuda() if anchor_batches else None

    def loss(self, model, anchor, size=192):
        part = max(8,size//len(self.corrections))
        device = self.corrections[0][0].device
        histories, targets, ages = [], [], []
        for history, action, age in self.corrections:
            indices = torch.randint(len(history),(part,),device=device)
            histories.append(history[indices])
            targets.append(action[indices])
            ages.append(age[indices])
        observed, target, phase = map(torch.cat, (histories,targets,ages))
        predicted = model.actor(observed)[0].tanh()
        correction = (predicted-target).square().mean(1)
        weights = torch.where(phase<420,2.,1.)
        action_loss = (correction*weights).sum()/weights.sum()
        logits = model.load_gate(observed).squeeze(1)
        gate_loss = F.binary_cross_entropy_with_logits(logits,(phase/120.).clamp(.0,1.))

        prefix = []
        for rows in self.prefixes:
            indices = torch.randint(len(rows),(max(4,part//2),),device=device)
            prefix.append(rows[indices])
        if self.anchors is not None:
            indices = torch.randint(len(self.anchors),(size,),device=device)
            prefix.append(self.anchors[indices])
        if prefix:
            keep = torch.cat(prefix)
            with torch.no_grad():
                baseline = anchor.actor(keep)[0].tanh()
            preserved = model.actor(keep)[0].tanh()
            action_loss += 1.5*(preserved-baseline).square().mean()
            # The matched pre-entry frames have a definite negative label.
            if self.prefixes and model.load_gate[-1].weight.requires_grad:
                pre = torch.cat(prefix[:len(self.prefixes)])
                pre_logits = model.load_gate(pre).squeeze(1)
                gate_loss += F.softplus(pre_logits).mean()
        return action_loss,gate_loss

    @torch.no_grad()
    def correction_rmse(self, model):
        error = torch.cat([
            model.actor(history)[0].tanh()[age < 420] - target[age < 420]
            for history, target, age in self.corrections
        ])
        return float(error.square().mean().sqrt())

    def warm_start(self, model, anchor, steps=225, *, keep_gate=False, recovery=None):
        if keep_gate:
            model.load_gate.requires_grad_(False)
        parameters = (*model.load_gate.parameters(),*model.load_correction.parameters())
        parameters = tuple(p for p in parameters if p.requires_grad)
        before = self.correction_rmse(model)
        if recovery is not None:
            history, target, weight = recovery
            with torch.no_grad():
                recovery_before = float((model.actor(history)[0].tanh()-target).square().mean().sqrt())
        optimizer = torch.optim.Adam(parameters,lr=1.5e-4)
        for _ in range(steps):
            action,gate = self.loss(model,anchor)
            if recovery is not None:
                draw = torch.randint(len(history),(256,),device=history.device)
                predicted = model.actor(history[draw])[0].tanh()
                action = action+weight*(predicted-target[draw]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            (action+.12*gate).backward()
            torch.nn.utils.clip_grad_norm_(parameters,1.)
            optimizer.step()
        report = dict(updates=steps, action_loss=float(action.detach()), gate_loss=float(gate.detach()),
                      fixed_gate=keep_gate, early_action_rmse_before=before,
                      early_action_rmse_after=self.correction_rmse(model))
        if recovery is not None:
            with torch.no_grad():
                recovery_after = float((model.actor(history)[0].tanh()-target).square().mean().sqrt())
            report.update(recovery_action_rmse_before=recovery_before, recovery_action_rmse_after=recovery_after,
                          recovery_examples=len(history), recovery_weight=weight)
        return report
