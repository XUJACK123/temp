"""Sequence imitation with learned memory from the board observations."""

import time

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence


class RecurrentRise(nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.backbone = actor
        self.memory = nn.GRU(32, 64, batch_first=True)
        self.residual = nn.Linear(64, 6)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)
        self.hidden = None

    def reset_episode(self):
        self.hidden = None

    def actor(self, history):
        encoded, self.hidden = self.memory(history[:, None, -32:], self.hidden)
        logits, velocity = self.backbone.actor(history)
        return logits + self.residual(encoded[:, 0]), velocity

    def sequence(self, history):
        latent, _ = self.memory(history[..., -32:])
        logits, _ = self.backbone.actor(history.flatten(0, 1))
        return (logits.reshape(*history.shape[:2], 6) + self.residual(latent)).tanh()


def rollout_examples(demo, teacher_rows, validation, directory, cases):
    complete, corrected = [], []
    for slot, (case, row) in enumerate(zip(cases, teacher_rows, strict=True)):
        last = (row["stand_start_ms"] + 1000) // 10
        live = demo["live"][slot, :last]
        complete.append((demo["history"][slot, :last], demo["actions"][slot, :last], live.float()))
        filtered = next(r for r in validation["results"] if r["case"] == case)
        candidate = next(r for r in filtered["attempts"] if r["passed"])
        sequences = []
        for trial in candidate["repeats"]:
            expert = trial["expert"]
            if expert["stand_ms"] < 1000 or expert["stand_ms"] <= trial["baseline"]["stand_ms"]:
                continue
            archive = torch.load(directory / trial["path"] / "corrections.pt", weights_only=True)
            start = archive["sample_tick"]
            end = (expert["stand_start_ms"] + 1000) // 10 - start
            valid = archive["live"][1, :end].float()
            # Preserve real subsequences and allow memory to warm up after the saved intervention point.
            valid[:15] = 0.
            sequences.append((archive["history"][1, :end], archive["actions"][1, :end], valid))
        if not sequences:
            raise ValueError(f"No verified correction sequence for case {case}")
        corrected.append(sequences)
    return complete, corrected


def padded_examples(groups, device):
    columns = [pad_sequence(values, batch_first=True).to(device) for values in zip(*groups, strict=True)]
    history, actions, valid = columns
    age_ms = history[..., -1] * 3000.
    phase_weight = torch.where((age_ms >= 700.) & (age_ms <= 1250.), 2., 1.)
    return history, actions, valid * phase_weight


def train_checkpoints(student, complete, corrected, output, review, save_json, physics):
    device = next(student.parameters()).device
    pool = complete + [episode for group in corrected for episode in group]
    history, actions, weight = padded_examples(pool, device)
    offset = len(complete)
    corrected_indices = []
    for episodes in corrected:
        corrected_indices.append(torch.arange(offset, offset + len(episodes), device=device))
        offset += len(episodes)
    seed_rows = torch.arange(len(complete), device=device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=7e-5, weight_decay=0.)
    rng = torch.Generator(device=device).manual_seed(421701)
    seconds, updates, records = 0., 0, []
    for budget in (120, 300):
        student.train()
        begin = time.monotonic()
        while seconds + time.monotonic() - begin < budget:
            picks = [ids[torch.randint(len(ids), (1,), generator=rng, device=device)] for ids in corrected_indices]
            sample = torch.cat((seed_rows, *picks))
            prediction = student.sequence(history[sample])
            error = (prediction - actions[sample]).square().mean(-1)
            valid = weight[sample]
            loss = ((error * valid).sum(1) / valid.sum(1).clamp_min(1.)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            if updates % 20 == 0 and device.type == "cuda":
                torch.cuda.synchronize(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds += time.monotonic() - begin
        student.eval()
        tag = f"recurrent_{budget // 60:02d}"
        torch.save(dict(model=student.state_dict(), architecture="gru64_board_frame", physics=physics, updates=updates,
                        net_seconds=seconds), output / f"{tag}.pt")
        record = dict(checkpoint=tag, net_seconds=seconds, updates=updates, mse=float(loss.detach()), reviews=[])
        records.append(record)
        save_json(output / "recurrent_fit.json", dict(phase="evaluating", records=records))
        for repeat in range(1, 4):
            result = review(student, output / tag / f"repeat_{repeat}")
            record["reviews"].append(result)
            save_json(output / "recurrent_fit.json", dict(phase="evaluating", records=records))
            print(f"{tag} reset {repeat}: {[row['stand_ms'] for row in result]}", flush=True)
        record["passed"] = all(sum(r[i]["stand_ms"] >= 1000 for r in record["reviews"]) >= 2 for i in (0, 1))
        if record["passed"]:
            record["development"] = review(student, output / tag / "development", development=True)
        save_json(output / "recurrent_fit.json", dict(phase="training", records=records))
    save_json(output / "recurrent_fit.json", dict(phase="finished", records=records))
