"""Fit a torque-policy initialization from complete seated-rise demonstrations."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from torch import nn


class TorqueActor(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.network = nn.Sequential(nn.Linear(width, 256), nn.ELU(), nn.Linear(256, 128),
                                     nn.ELU(), nn.Linear(128, 64), nn.ELU(), nn.Linear(64, 6), nn.Tanh())

    def forward(self, history):
        return self.network(((history - self.center) / self.scale).clamp(-12., 12.))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", default=10791931, type=int)
    parser.add_argument("--epochs", default=60, type=int)
    args = parser.parse_args()
    dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    source = torch.load(args.dataset, map_location=dev, weights_only=True)
    x, y, take = [source[key] for key in ("inputs", "target", "take_id")]
    width = x.shape[1]
    assert width == source["actor_input_width"] == 160
    assert y.shape == (len(x), 6) and torch.isfinite(x).all() and torch.isfinite(y).all()
    episodes = take.unique()
    if episodes.numel() < 4:
        raise ValueError("At least four independently completed trajectories are required")
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    split = max(1, len(episodes)//5)
    validation = torch.isin(take, episodes[torch.randperm(len(episodes), device=dev, generator=gen)[:split]])
    train = (~validation).nonzero(as_tuple=True)[0]
    val = validation.nonzero(as_tuple=True)[0]
    net = TorqueActor(width).to(dev)
    net.center.copy_(x[train].mean(dim=0))
    net.scale.copy_(x[train].std(dim=0).clamp_min(.045))
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.002)
    phase = x[:, -1] * source["input_clock_scale_s"]
    phase_weight = torch.where((phase>.40)&(phase<1.55), 1.8, 1.).clamp_min(.5)
    last_error = float("inf")
    best = None
    for epoch in range(1, args.epochs+1):
        for idx in train[torch.randperm(len(train), device=dev, generator=gen)].split(512):
            prediction = net(x[idx])
            per_row = nn.functional.smooth_l1_loss(prediction, y[idx], reduction="none", beta=.07).mean(dim=1)
            loss = (phase_weight[idx]*per_row).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            optimizer.step()
        with torch.no_grad():
            errors = ((net(x[val]) - y[val]).square() * phase_weight[val, None]).mean()
        loss = float(errors)
        if loss < last_error:
            last_error = loss
            best = {name: value.detach().cpu().clone() for name,value in net.state_dict().items()}
        if epoch in (1, 5) or epoch%10==0:
            print("FIT", epoch, "val_weighted_mse", round(loss, 6), flush=True)
    assert best is not None
    net.load_state_dict(best)
    with torch.no_grad():
        motor_rmse = ((net(x[val])-y[val])*source["target_limit_nm"]).square().mean(dim=0).sqrt().tolist()
    report=dict(kind="supervised_seed", seed=args.seed, candidates=len(episodes), validation_trajectories=split,
        train_frames=int(len(train)), validation_frames=int(len(val)), selected_val_weighted_mse=last_error,
        validation_motor_rmse_nm=motor_rmse, actor_input_width=width, supersedes_baseline=False,
        dataset_sha256=hashlib.sha256(args.dataset.read_bytes()).hexdigest())
    save=args.output.with_suffix(".tmp")
    torch.save({"actor": best, "summary": report}, save)
    save.replace(args.output)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print("FIT_REPORT",json.dumps(report),flush=True)


if __name__ == "__main__":
    main()
