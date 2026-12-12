"""Acquire full rollouts with short, matched learner-to-teacher interventions."""

from collections import defaultdict
from itertools import product
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from train_pure_rl import save_json
from whole_seated_early_recovery import replay
from whole_seated_recurrent import RecurrentRise


def collect(factory, ref, config, parent, student, source, plan, demo, poses, env_class, arm,
            duplicate_lane, summarize, out):
    directory = out / "dagger"
    directory.mkdir(exist_ok=True)
    verification = json.loads((out / "impact_validation.json").read_text())
    report_path = directory / "collection.json"
    runs = json.loads(report_path.read_text())["runs"] if report_path.exists() else []
    finished = {(r["case"], r["reset"]) for r in runs}

    for case_record in verification["results"]:
        case = case_record["case"]
        candidate = next(entry["candidate"] for entry in case_record["attempts"] if entry["passed"])
        if case == 7:
            switch, base, gain = 7, ("closed", 0., 0., False, 1.35, 1., 98.), tuple(candidate["impact"])
            starts = (26, 45, 64, 76)
        else:
            switch = candidate["switch_ms"] // 10
            base, gain = tuple(candidate["settings"]), (0., 0., 0.)
            starts = (98, 120, 142, 162)
        horizon = 570
        pairs, settings, windows = [], [(None, 0., 0., False), base], [(0, 0), (0, 0)]
        decision_map = defaultdict(list)
        for start, duration in product(starts, (3, 6, 10)):
            cut = start + duration
            expert, control = len(settings), len(settings) + 1
            settings.extend((base, base))
            windows.extend(((start, cut), (start, horizon)))
            pairs.append(dict(start=start, cut=cut, expert=expert, control=control))
            decision_map[cut].append((expert, control))
        for reset in range(1, 4):
            if (case, reset) in finished:
                continue
            run_path = directory / f"case_{case}_reset_{reset}"
            rows = replay(factory, ref, config, parent, student, plan, demo, poses, env_class, arm, duplicate_lane,
                          summarize, run_path, plan["seed"], case, switch, settings, horizon,
                          impact=[(0., 0., 0.)] + [gain] * (len(settings) - 1), student_windows=windows,
                          prefix_actor=source, paired_decisions=decision_map)
            stored = torch.load(run_path / "corrections.pt", weights_only=True)
            decisions = {(row["expert"], row["control"]): row for row in stored["decisions"]}
            episodes = []
            for pair in pairs:
                expert, control = pair["expert"], pair["control"]
                query = decisions.get((expert, control), {})
                e_stand, c_stand = rows[expert]["stand_ms"], rows[control]["stand_ms"]
                start = rows[expert]["stand_start_ms"]
                accepted = (query.get("matched") and query.get("live") and query["action_delta"] >= .015
                            and e_stand >= 1000 and c_stand < 1000 and start >= pair["cut"] * 10)
                episodes.append(dict(pair, accepted=bool(accepted), query=query,
                                     corrected=rows[expert], student=rows[control]))
            runs.append(dict(case=case, reset=reset, folder=run_path.name, baseline=rows[:2], pairs=episodes))
            save_json(report_path, dict(phase="collecting", runs=runs))
            print(f"case {case}, reset {reset}: {sum(row['accepted'] for row in episodes)}/{len(episodes)} matched recoveries",
                  flush=True)
    save_json(report_path, dict(phase="finished", runs=runs))


class ObservedRise(RecurrentRise):
    """Predict support state from board data, then expose it to the action head."""

    def __init__(self, actor):
        super().__init__(actor)
        self.physical_head = nn.Linear(64, 6)
        self.physical_feedback = nn.Linear(6, 6, bias=False)
        nn.init.zeros_(self.physical_feedback.weight)

    def actor(self, history):
        encoded, self.hidden = self.memory(history[:, None, -32:], self.hidden)
        latent = encoded[:, 0]
        logits, velocity = self.backbone.actor(history)
        correction = self.residual(latent) + self.physical_feedback(self.physical_head(latent))
        return logits + correction, velocity

    def predict(self, history):
        latent, _ = self.memory(history[..., -32:])
        physics = self.physical_head(latent)
        logits, _ = self.backbone.actor(history.flatten(0, 1))
        action = (logits.reshape(*history.shape[:2], 6) + self.residual(latent) + self.physical_feedback(physics)).tanh()
        return action, physics


def physical_targets(samples):
    height = samples[:, 3].copy()
    speed = np.diff(height, prepend=height[:1]) / 10.
    return torch.from_numpy(np.column_stack((samples[:, 8:10], height / 155., speed,
                                             samples[:, 11] * 2., samples[:, 13] * .25)))


def training_records(teacher_out, demo, teacher_rows, directory, report, seed, cases):
    complete, corrected, off_policy = [], {case: [] for case in cases}, {case: [] for case in cases}
    with np.load(teacher_out / f"seed_{seed}.npz") as data:
        for slot, (case, row) in enumerate(zip(cases, teacher_rows, strict=True)):
            end = (row["stand_start_ms"] + 1000) // 10
            live = demo["live"][slot, :end].float()
            action_weight = live.clone()
            action_weight[:70] *= 2
            complete.append((demo["history"][slot, :end], demo["actions"][slot, :end],
                             action_weight, physical_targets(data["samples"][case, :end]), live))

    for run in report["runs"]:
        case = run["case"]
        folder = directory / run["folder"]
        data = torch.load(folder / "corrections.pt", weights_only=True)
        switch = data["sample_tick"]
        prefix_h, prefix_u = data["prefix_history"], data["prefix_actions"]
        with np.load(folder / f"seed_{seed}.npz") as archive:
            samples = archive["samples"]

        def episode(lane, limit, source, cut, preserve_action):
            after = min(limit - switch, data["history"].shape[1])
            history = torch.cat((prefix_h, data["history"][lane, :after]))
            action = torch.cat((prefix_u, data["actions"][lane, :after]))
            sequence = np.concatenate((samples[case, :switch], samples[source, switch:cut],
                                       samples[lane, cut:switch + after]))
            live = torch.from_numpy((sequence[:, 1] > 0) & (sequence[:, 2] == 0)).float()
            weight = torch.zeros_like(live)
            if preserve_action:
                weight[cut:] = live[cut:]
                weight[cut:cut + 20] *= 3.
            return history, action, weight, physical_targets(sequence), live

        for pair in run["pairs"]:
            expert, control, cut = pair["expert"], pair["control"], pair["cut"]
            if pair["accepted"]:
                limit = (pair["corrected"]["stand_start_ms"] + 1000) // 10
                corrected[case].append(episode(expert, limit, expert, cut, True))
            if pair["query"].get("live") and pair["student"]["stand_ms"] < 1000:
                last = int(samples[control, :, 0].max() // 10)
                limit = max(cut, min(cut + 110, last + 1))
                off_policy[case].append(episode(control, limit, expert, cut, False))
    if any(not corrected[case] for case in cases):
        raise ValueError("No outcome-verified corrective trajectories for one or both cases")
    return complete, corrected, off_policy


def train(student, bank, out, review, physics):
    complete, corrected, off_policy = bank
    cases = tuple(corrected)
    device = next(student.parameters()).device
    pool = list(complete)
    draw_groups = []
    for mapping in (corrected, off_policy):
        for case in cases:
            rows = mapping[case]
            if rows:
                draw_groups.append(torch.arange(len(pool), len(pool) + len(rows), device=device))
                pool.extend(rows)
    history, action, target_weight, physical, physical_weight = (pad_sequence(column, batch_first=True).to(device)
                                                                  for column in zip(*pool, strict=True))
    anchors = torch.arange(len(complete), device=device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=3e-5, weight_decay=0.)
    rng = torch.Generator(device=device).manual_seed(421803)
    records, updates, seconds = [], 0, 0.
    for budget in (120, 300):
        student.train()
        started = time.monotonic()
        while seconds + time.monotonic() - started < budget:
            drawn = [ids[torch.randint(len(ids), (1,), generator=rng, device=device)] for ids in draw_groups]
            sample = torch.cat((anchors, *drawn))
            predicted_act, predicted_phys = student.predict(history[sample])
            aweight, pweight = target_weight[sample], physical_weight[sample]
            mse = ((predicted_act - action[sample]).square().mean(2) * aweight).sum() / aweight.sum().clamp_min(1.)
            error = F.smooth_l1_loss(predicted_phys, physical[sample], reduction="none").mean(2)
            estimator = (error * pweight).sum() / pweight.sum().clamp_min(1.)
            optimizer.zero_grad(set_to_none=True)
            (mse + .05 * estimator).backward()
            nn.utils.clip_grad_norm_(student.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            if updates % 20 == 0 and device.type == "cuda":
                torch.cuda.synchronize(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds += time.monotonic() - started
        student.eval()
        tag = f"dagger_{budget // 60:02d}"
        torch.save(dict(model=student.state_dict(), architecture="gru64_board_observer", physics=physics,
                        net_seconds=seconds, updates=updates), out / f"{tag}.pt")
        record = dict(checkpoint=tag, net_seconds=seconds, updates=updates, mse=float(mse.detach()),
                      estimator_loss=float(estimator.detach()), reviews=[])
        records.append(record)
        for repeat in range(1, 4):
            result = review(student, out / tag / f"reset_{repeat}")
            record["reviews"].append(result)
            save_json(out / "dagger_fit.json", dict(phase="evaluating", records=records))
            print(f"{tag} reset {repeat}: {[row['stand_ms'] for row in result]}", flush=True)
        record["passed"] = all(sum(rows[i]["stand_ms"] >= 1000 for rows in record["reviews"]) >= 2 for i in (0, 1))
        if record["passed"]:
            record["development"] = review(student, out / tag / "development", development=True)
        save_json(out / "dagger_fit.json", dict(phase="training", records=records))
    save_json(out / "dagger_fit.json", dict(phase="finished", records=records))


@torch.inference_mode()
def review_observer(student, folder, seed, cases):
    device = next(student.parameters()).device
    traces = torch.load(folder / "commands.pt", weights_only=True)
    _, estimates = student.predict(traces["history"].to(device))
    with np.load(folder / f"seed_{seed}.npz") as archive:
        rows = []
        for lane, case in enumerate(cases):
            n = estimates.shape[1]
            raw = archive["samples"][case, :n]
            active = torch.from_numpy((raw[:, 1] > 0) & (raw[:, 2] == 0))
            age = torch.from_numpy(raw[:, 0].copy())
            truth = physical_targets(raw)
            prediction = estimates[lane].cpu()
            local = (age >= (980 if case == 24 else 260)) & (age <= (1750 if case == 24 else 850))
            scale = prediction.new_tensor((1., 1., 155., 1., .5, 4.))
            error = (prediction - truth).abs() * scale
            moving = active & (truth[:, 2] >= 15. / 155.)
            actual_unload = truth[:, :2].amin(1) < .12
            predicted_unload = prediction[:, :2].amin(1) < .12
            flags = dict(true_positive=int((moving & actual_unload & predicted_unload).sum()),
                         false_negative=int((moving & actual_unload & ~predicted_unload).sum()),
                         false_positive=int((moving & ~actual_unload & predicted_unload).sum()))
            rows.append(dict(case=case, live_frames=int(active.sum()), target_window_frames=int((active & local).sum()),
                             all_mae=error[active].mean(0).tolist() if active.any() else None,
                             target_window_mae=error[active & local].mean(0).tolist() if (active & local).any() else None,
                             load_loss=flags))
    return rows
