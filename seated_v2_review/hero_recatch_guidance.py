"""Use simulated two-wheel re-catch trajectories as supervised targets for the board policy."""

import json

import numpy as np
import torch
from torch.nn import functional as F


class RecatchGuidance:
    def __init__(self, directories, physics, feedback_path=None, *, seated_directories=(), actor=None):
        positives, anchors, starts = {}, {}, {}
        for directory in directories:
            report = json.loads((directory / "progress.json").read_text(encoding="utf-8"))
            if report["phase"] != "finished" or report["physics"] != physics[:12]:
                raise ValueError(f"Incomplete re-catch comparison or different physics in {directory}")
            for batch in report["batches"]:
                self.read_batch(directory, batch, physics, positives, anchors, starts)
        if len(positives) < 2 or len({key[0] for key in positives}) < 2:
            raise ValueError("Re-catch supervision requires confirmed trajectories from two separate seeds")

        examples = {key: [(h, a, w)] for key, (_, h, a, w) in positives.items()}
        self.feedback_sources = []
        if feedback_path is not None:
            feedback = torch.load(feedback_path, map_location="cpu", weights_only=True)
            if feedback["physics"] != physics:
                raise ValueError("Feedback targets use a different physical calibration")
            for row in feedback["verified"]:
                info = row["source"]
                key = (info["seed"], info["case"])
                if key not in examples or info["first_reached_by_student"] == 0:
                    continue
                examples[key].append((row["history"].float(), row["action"].float(), row["weight"]))
                self.feedback_sources.append(info)
            if len({row["seed"] for row in self.feedback_sources}) < 2:
                raise ValueError("Student-state feedback needs verified corrections from two independent sources")
        for directory in seated_directories:
            self.add_full_seated(directory, physics, actor, positives, examples, starts)
        self.sources = [value[0] for value in positives.values()]
        self.examples = [tuple(torch.cat(values).cuda() for values in zip(*rows, strict=True))
                         for rows in examples.values()]
        start_states = list(starts.values())
        bank = {key: torch.stack([state[0][key] for state in start_states]).cuda() for key in start_states[0][0]}
        bank["recatch_seat"] = torch.tensor([row["seat"]-1 for row in self.sources], device="cuda")
        ticks = torch.stack([state[1] for state in start_states]).cuda()
        self.preload = bank, ticks
        other_cases = [frames for key, frames in anchors.items() if key not in positives]
        self.anchor_history, self.anchor_action = [
            torch.cat(values).cuda() for values in zip(*other_cases, strict=True)
        ]
        targets = torch.cat([history for history, _, _ in self.examples])
        scale = self.anchor_history.std(0).clamp_min(.06)
        closest = torch.cdist(self.anchor_history / scale, targets / scale).amin(1) / targets.shape[1] ** .5
        # Keep unrelated seated decisions while allowing a meaningful correction near the demonstrations.
        self.anchor_weight = (closest / closest.quantile(.25).clamp_min(.05)).square().clamp(.08, 1.)

    @staticmethod
    @torch.no_grad()
    def reachable_teacher_frames(actor, history, action):
        heads = [actor.load_correction[-1]]
        if actor.standing_hold is not None:
            heads.append(actor.standing_hold[-1])
        if actor.recatch_approach is not None:
            heads.append(actor.recatch_approach[-1])
        original = [(head.weight.clone(), head.bias.clone()) for head in heads]
        limits = []
        try:
            for sign in (-1., 1.):
                for head in heads:
                    head.weight.zero_()
                    head.bias.fill_(sign * 8.)
                limits.append(actor.actor(history.cuda())[0].tanh().cpu())
        finally:
            for head, (weight, bias) in zip(heads, original, strict=True):
                head.weight.copy_(weight)
                head.bias.copy_(bias)
        lo, hi = torch.minimum(*limits), torch.maximum(*limits)
        return ((action - action.clamp(lo, hi)).abs().amax(1) <= .01)

    @classmethod
    def add_full_seated(cls, directory, physics, actor, positives, examples, starts):
        report = json.loads((directory / "progress.json").read_text(encoding="utf-8"))
        demos = torch.load(directory / "demonstrations.pt", map_location="cpu", weights_only=True)
        if report["phase"] != "finished" or demos["physics"] != physics:
            raise ValueError(f"Incomplete full seated verification or different physics in {directory}")
        added = False
        for row in sorted(demos["labels"], key=lambda label: label["metrics"]["high_ms"], reverse=True):
            key = (row["seed"], row["case"])
            proof = row["metrics"]
            if key in positives or proof["high_ms"] < 300 or any(x is not None for x in proof["wheel_off_ms"]):
                continue
            trial = next((r for r in report["results"] if r["seed"] == row["seed"] and row["case"] in r["cases"]), None)
            if trial is None:
                continue
            case_index = trial["cases"].index(row["case"])
            replay = next((run for run in trial["replays"] if run["cases"][case_index] == proof), None)
            if replay is None or not replay.get("transition_states"):
                continue
            path = directory / f"seed_{row['seed']}" / replay["name"] / "transition_bank.pt"
            bank = torch.load(path, map_location="cpu", weights_only=True)
            if bank["physics"] != physics:
                raise ValueError(f"Transition bank uses different physics in {path}")
            indices = torch.nonzero(bank["ids"] == row["case"], as_tuple=False).flatten()
            if not len(indices):
                continue
            target_tick = (proof["first_loss_ms"] or proof["first_low_ms"]) // 10 - 8
            pos = indices[(bank["tick"][indices] - target_tick).abs().argmin()]
            history, action = row["history"].float(), row["actions"].float()
            time_ms = 3000. * history[:, -1]
            enabled = time_ms >= row["handoff_ms"]
            history, action, time_ms = history[enabled], action[enabled], time_ms[enabled]
            reachable = cls.reachable_teacher_frames(actor, history, action)
            if int(reachable.sum()) < 32:
                continue
            history, action, time_ms = history[reachable], action[reachable], time_ms[reachable]
            weight = 1. + (time_ms - row["handoff_ms"] < 520.).float()
            info = dict(seed=row["seed"], case=row["case"], seat=proof["seat"], start_ms=int(bank["tick"][pos])*10,
                        high_ms=proof["high_ms"], frames=len(history), omitted_unreachable=int((~reachable).sum()),
                        source="verified_full_seated")
            positives[key] = info, history, action, weight
            examples[key] = [(history, action, weight)]
            starts[key] = ({k: v[pos] for k, v in bank["bank"].items()}, bank["tick"][pos])
            added = True
        if not added:
            raise ValueError(f"No supported and reachable full seated recovery in {directory}")

    @staticmethod
    def read_batch(directory, batch, physics, positives, anchors, starts):
        seed = batch["seed"]
        rows = batch["rows"]
        seed_path = directory / f"seed_{seed}"
        archive = torch.load(seed_path / "paired_samples.pt", map_location="cpu", weights_only=True)
        if archive["physics"] != physics:
            raise ValueError(f"Re-catch actions use different physics in {seed_path}")
        with np.load(seed_path / "paired" / f"seed_{seed}.npz") as trace:
            samples = trace["samples"]

        def read_lane(lane):
            history = archive["history"][lane].float()
            action = archive["action"][lane].float()
            frame = samples[lane, :len(action)]
            valid = (frame[:, 1] > 0) & (frame[:, 2] == 0)
            return history[valid], action[valid], torch.as_tensor(frame[valid, 0].copy())

        for i, row in enumerate(rows):
            base = row["branches"]
            key = (seed, row["case"])
            if key not in anchors:
                h, a, _ = read_lane(i)
                if len(h):
                    anchors[key] = h[::4], a[::4]
            teacher = base["gated_feedback"]
            original = max(base[name]["high_ms"] for name in ("original", "repeat"))
            if teacher["high_ms"] < max(300, original + 100) or any(x is not None for x in teacher["wheel_off_ms"]):
                continue
            if key in positives and positives[key][0]["high_ms"] >= teacher["high_ms"]:
                continue
            idx = list(base).index("gated_feedback") * len(rows) + i
            h, a, ms = read_lane(idx)
            if len(h) < 32:
                continue
            weight = 1. + (ms - row["start_ms"] < 520).float()
            info = dict(seed=seed, case=row["case"], seat=row["seat"], start_ms=row["start_ms"],
                        high_ms=teacher["high_ms"], frames=len(h))
            positives[key] = info, h, a, weight
            starts[key] = ({name: tensor[i] for name, tensor in archive["start"].items()},
                           archive["progress"]["elapsed"][i])

    def loss(self, net, *, draws=96):
        losses = []
        for history, actions, weights in self.examples:
            ids = torch.randint(len(history), (draws,), device=history.device)
            error = F.smooth_l1_loss(net.actor(history[ids])[0].tanh(), actions[ids],
                                     beta=.05, reduction="none").mean(1)
            losses.append((error * weights[ids]).mean())
        ids = torch.randint(len(self.anchor_history), (192,), device=self.anchor_history.device)
        action_error = (net.actor(self.anchor_history[ids])[0].tanh() - self.anchor_action[ids]).square().mean(1)
        return torch.stack(losses).mean() + 1.20 * (action_error * self.anchor_weight[ids]).mean()

    @torch.no_grad()
    def fit_report(self, actor):
        per_trajectory = [
            float((actor.actor(history)[0].tanh() - action).square().mean().sqrt())
            for history, action, _ in self.examples
        ]
        anchor_error = (actor.actor(self.anchor_history)[0].tanh() - self.anchor_action).abs()
        return dict(teacher_rmse_by_trajectory=per_trajectory,
                    anchor_rmse=float(anchor_error.square().mean().sqrt()),
                    anchor_action_delta_p95=float(anchor_error.amax(1).quantile(.95)))

    def warm_start(self, actor, steps=320):
        params = tuple(actor.load_correction.parameters())
        if actor.standing_hold is not None:
            params += tuple(actor.standing_hold.parameters())
        if actor.recatch_approach is not None:
            params += tuple(actor.recatch_approach.parameters())
        optimizer = torch.optim.Adam(params, lr=8.e-4)
        before = self.fit_report(actor)
        prefix = self.anchor_history[:96].clone()
        prefix[:, -1] = .170
        with torch.no_grad():
            launch = actor.actor(prefix)[0].clone()
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            loss = self.loss(actor)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.)
            optimizer.step()
        with torch.no_grad():
            if not torch.equal(launch, actor.actor(prefix)[0]):
                raise RuntimeError("Re-catch guidance changed the policy before the approach window")
        return dict(before=before, after=self.fit_report(actor), sources=self.sources,
                    feedback_sources=self.feedback_sources,
                    anchors=len(self.anchor_history), supervised_updates=steps)
