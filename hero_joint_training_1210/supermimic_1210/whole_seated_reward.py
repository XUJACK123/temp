"""Physical reward and replay audit for whole seated-rise fine tuning."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch


class WholeRiseReward:
    names = ("hold", "new_height", "attitude", "loss", "skew", "guard")

    def __init__(self, worlds, device):
        self.best = torch.zeros(worlds, device=device)
        self.transferred = torch.zeros(worlds, dtype=torch.bool, device=device)
        self.unloaded = torch.zeros_like(self.best)

    def reset(self, ids):
        self.best[ids] = 0
        self.transferred[ids] = False
        self.unloaded[ids] = 0

    def step(self, *, active, guard, height, contacts, gap, load, tilt, rate, upright, wheel_x):
        """Height and gap are metres, load is in body weights, and dt is 10 ms."""
        free = ~contacts.any(1)
        stable_load = (load.amin(1) >= .12) & (load.sum(1) >= .55) & (gap.amax(1) <= .008)
        supported = free & stable_load & active & ~guard
        moderate = (tilt.abs().amax(1) <= .26) & (rate.abs().amax(1) <= 1.5)
        top = torch.where(supported & moderate, height.clamp(0., .155), self.best)
        updated = torch.maximum(self.best, top)
        progress = .30 * (updated - self.best)
        self.best.copy_(updated)
        self.transferred |= supported & (height >= .015)
        hold = .01 * (supported & upright)

        loss = self.transferred & active & ~guard & ~supported
        self.unloaded.copy_(torch.where(loss, self.unloaded + 1, torch.zeros_like(self.unloaded)))
        duration = ((self.unloaded - 2.) / 10.).clamp(0., 1.)
        separation = ((gap.amax(1) - .002) / .016).clamp(0., 1.)
        contact_penalty = -.008 * loss * duration * (.35 + .65 * separation)

        tilt_error = ((tilt.abs().amax(1) - .10) / .55).clamp(0., 1.)
        rate_error = ((rate.abs().amax(1) - .45) / 3.).clamp(0., 1.)
        marked_lift = active & (self.transferred | (free & (height >= .015)))
        attitude = -.004 * marked_lift * (tilt_error.square() + rate_error.square()) / 2.
        load_share = load.amin(1) / load.sum(1).clamp_min(.01)
        asymmetry = ((wheel_x.diff(dim=1).squeeze(1).abs() - .055) / .08).clamp(0., 1.)
        imbalance = ((.30 - load_share) / .25).clamp(0., 1.)
        skew = -.002 * marked_lift * asymmetry * torch.maximum(imbalance, tilt_error)
        return torch.stack((hold, progress, attitude, contact_penalty, skew, -.25 * guard * active), dim=1)


def trace_returns(file, centers, cases):
    with np.load(file) as archive:
        samples = torch.from_numpy(archive["samples"][list(cases)].copy())
    if centers.shape[1] + 1 == samples.shape[1]:
        centers = torch.cat((centers, centers[:, -1:]), dim=1)
    if centers.shape[:2] != samples.shape[:2]:
        raise ValueError("Each scored sample must have a wheel-position observation")
    reward = WholeRiseReward(len(cases), "cpu")
    result = torch.zeros(len(cases), len(reward.names))
    for tick, columns in enumerate(samples.transpose(0, 1)):
        _, enabled, guard, height, belly, other, _, _, _, _, _, _, _, _, upright = columns.T
        result += reward.step(active=enabled > 0, guard=guard > 0, height=height * .001,
                              contacts=torch.stack((belly > 0, other > 0), 1), gap=columns[:, 6:8] * .001,
                              load=columns[:, 8:10], tilt=columns[:, 10:12], rate=columns[:, 12:14],
                              upright=upright > 0, wheel_x=centers[:, tick] * .001)
    return [dict(zip(reward.names, row.tolist(), strict=True), total=float(row.sum())) for row in result]


def diagnostic_scores():
    reward = WholeRiseReward(3, "cpu")
    totals = torch.zeros(3, len(reward.names))
    for tick in range(200):
        supported = torch.tensor((False, False, True))
        height = torch.tensor((.001, .15 if 40 <= tick < 70 else .001, .120))
        totals += reward.step(active=torch.ones(3, dtype=torch.bool), guard=torch.zeros_like(supported),
                              height=height, contacts=torch.stack((height < .002, torch.zeros_like(supported)), 1),
                              gap=torch.zeros(3, 2), load=.5 * supported[:, None].expand(-1, 2),
                              tilt=torch.zeros(3, 2), rate=torch.zeros(3, 2), upright=supported,
                              wheel_x=torch.zeros(3, 2))
    return dict(zip(("seated_tuck", "unsupported_peak", "continuous_hold"), totals.sum(1).tolist(), strict=True))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("audit", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    status = json.loads((args.audit / "audit.json").read_text())
    seed, cases = 515013, (24, 7)
    rows = {}
    for mode in ("teacher", "parent"):
        for index in range(1, len(status[mode]) + 1):
            tag = f"{mode}_{index}"
            folder = args.audit / tag
            commands = torch.load(folder / "commands.pt", map_location="cpu", weights_only=True)
            rows[tag] = trace_returns(folder / f"seed_{seed}.npz", commands["centers"], cases)
    checks = []
    for lane in range(len(cases)):
        standing = [rows[f"teacher_{i}"][lane]["total"] for i, values in enumerate(status["teacher"], 1)
                    if values[lane]["stand_ms"] >= 1000]
        failed = [rows[f"parent_{i}"][lane]["total"] for i in range(1, len(status["parent"]) + 1)]
        failed += [rows[f"teacher_{i}"][lane]["total"] for i, values in enumerate(status["teacher"], 1)
                   if values[lane]["stand_ms"] < 1000]
        checks.append(bool(standing and failed and min(standing) > max(failed)))
    examples = diagnostic_scores()
    synthetic_pass = examples["continuous_hold"] > max(examples["seated_tuck"], examples["unsupported_peak"])
    passed = all(checks) and synthetic_pass
    args.out.write_text(json.dumps(dict(cases=cases, scores=rows, passed=passed, paired=checks,
                                        diagnostic_scores=examples), indent=2) + "\n")
    if not passed:
        raise SystemExit("Successful and failed rollouts were incorrectly ranked")


if __name__ == "__main__":
    main()
