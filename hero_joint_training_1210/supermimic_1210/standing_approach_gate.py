"""Detect the approach to upright from five consecutive onboard frames."""
import json
from pathlib import Path

import torch
from torch import nn

from standing_feedback import LatchedStandingCorrection


class ApproachGate(nn.Module):
    columns = LatchedStandingCorrection.columns

    def __init__(self, centers, scale, radius):
        super().__init__()
        self.register_buffer("centers", centers.clone())
        self.register_buffer("scale", scale.clone())
        self.register_buffer("radius", radius.clone())

    @classmethod
    def features(cls, history):
        return history.reshape(-1, 5, 32)[:, :, cls.columns].flatten(1)

    def matches(self, history):
        return torch.cdist(self.features(history)/self.scale, self.centers/self.scale).amin(1) <= self.radius

    def forward(self, history, tick):
        if tick == 0:
            self.consecutive = torch.zeros(len(history), dtype=torch.long, device=history.device)
            self.age = torch.zeros_like(self.consecutive)
        match = self.matches(history)
        self.consecutive = torch.where(match, self.consecutive+1, 0)
        self.age = torch.where((self.consecutive >= 3)|(self.age > 0), self.age+1, 0)
        elapsed = (self.age.float()-1).clamp_min(0)
        return torch.minimum(elapsed/5, (30-elapsed)/5).clamp(0,1)


def fit(training, minimum_radius):
    # Fixed feature units from the existing entry detector, repeated for five frames.
    scale = torch.tensor([.075,.075,.005,.005,.005,.01,.01,.01,.01,.10,.10,.10,.10,.10,.10]).repeat(5)
    positive = [ApproachGate.features(h[t-23:t-15]) for _,t,h in training]
    between = [torch.cdist(x/scale, torch.cat(positive[:i]+positive[i+1:])/scale).amin(1)
               for i,x in enumerate(positive)]
    centers = torch.cat(positive)
    early = torch.cat([ApproachGate.features(h[:t-30]) for _,t,h in training])
    early_distance = torch.cdist(early/scale, centers/scale).amin()
    if minimum_radius:
        # The wider radius was chosen on a separate 36-lane development replay.
        # It is rechecked on the nine archived trajectories and the official screen.
        radius = early_distance.new_tensor(minimum_radius)
    else:
        radius = torch.minimum(torch.cat(between).quantile(.90).clamp_min(.25), early_distance*.95)
    return ApproachGate(centers, scale, radius)


def fit_and_check(work, minimum_radius=0.):
    parent = work.parent / "observer_7"
    confirmation = parent / "confirmation"
    entry = json.loads((work/"entry_audit.json").read_text())
    traces = [(r["reset"], r["first_ms"]//10,
               torch.load(confirmation/r["reset"]/"commands.pt", map_location="cpu", weights_only=True)["history"][0])
              for r in entry]
    record = json.loads((parent/"policy/result.json").read_text())
    archived = next(r["independent"] for r in record["checks"] if r["checkpoint"]=="candidate_23.pt")
    traces.extend((f"floor_23_{i}", row[0]["stand_start_ms"]//10,
                   torch.load(parent/"policy"/f"floor_23_{i}"/"commands.pt", map_location="cpu",
                              weights_only=True)["history"][0]) for i,row in enumerate(archived,1))
    if len(traces)!=9 or len({row[0] for row in traces})!=9:
        raise ValueError("Need nine separate Case 24 training traces")
    rows = []
    for i,(name,entry_tick,h) in enumerate(traces):
        gate = fit(traces[:i]+traces[i+1:],minimum_radius)
        matches = gate.matches(h)
        candidates = (matches[2:] & matches[1:-1] & matches[:-2]).nonzero().flatten()
        first = (int(candidates[0])+2)*10 if len(candidates) else None
        entry_ms = entry_tick*10
        rows.append(dict(episode=name, entry_ms=entry_ms, trigger_ms=first,
                         in_window=first is not None and 100<=entry_ms-first<=300,
                         early_false_trigger=first is not None and first<700))
    passed = sum(r["in_window"] for r in rows)>=8 and not any(r["early_false_trigger"] for r in rows)
    folder = work/"case24_approach"
    folder.mkdir(exist_ok=True)
    model = fit(traces,minimum_radius)
    report = dict(passed=passed, rows=rows, lead_ms=[100,300], folding_guard_ms=700,
                  radius=float(model.radius), calibrated_on_pilot=bool(minimum_radius))
    (folder/"gate_report.json").write_text(json.dumps(report,indent=2))
    if not passed:
        raise ValueError(f"Approach detector did not pass: {report}")
    torch.save(model.state_dict(), folder/"gate.pt")
    print(json.dumps(report))


if __name__ == "__main__":
    import sys

    fit_and_check(Path(__file__).parent/"whole_seated_prefix_audit_cuda/standing_campaign",
                  float(sys.argv[1]) if len(sys.argv)>1 else 0.)
