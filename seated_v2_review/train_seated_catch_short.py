"""Compare guarded contact-window PPO, with and without successful action labels."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import torch
from torch import nn

from probe_seated_contact_mpc import restore
from search_seated_catch_hold import seated_env
from train_board_field import FieldEnv, closed_loop, collect, counts, gpu, new_policy, run_eval, save_checkpoint, setup
from train_pure_rl import save_json, update


BRANCHES = ("ppo_only", "action_imitation_ppo")
EVAL_SEEDS = (308611, 308619)


class CatchResidual(nn.Module):
    def __init__(self, anchor, history, contacts):
        super().__init__()
        self.base = deepcopy(anchor)
        for part in (self.base.encoder, self.base.speed_head, self.base.action_head):
            part.requires_grad_(False)
        features = torch.cat((history.float(), contacts.float()))
        last = features[:, -32:]
        episodes = contacts[:, -1].float() * 3.
        self.register_buffer("window", torch.stack((episodes.min() - .04, episodes.max() + .44)))
        self.register_buffer("pose_lower", last[:, 9:13].amin(0) - .14)
        self.register_buffer("pose_upper", last[:, 9:13].amax(0) + .14)
        self.delta = nn.Sequential(nn.Linear(160, 96), nn.ELU(), nn.Linear(96, 48), nn.ELU(), nn.Linear(48, 6))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def gate(self, h):
        age = h[:, -1] * 3.
        q = h[:, -23:-19]
        inside = ((q >= self.pose_lower) & (q <= self.pose_upper)).all(1)
        # Gravity projection separates the actual catch posture from the upright anchors.
        tilt = h[:, -29:-27].norm(dim=1)
        return (inside & (age >= self.window[0]) & (age <= self.window[1])) * ((tilt - .20) / .06).clamp(0., 1.)

    def actor(self, history, state=None):
        with torch.no_grad():
            mean, velocity = self.base.actor(history)
        return mean + 2.4 * self.delta(history).tanh() * self.gate(history)[:, None], velocity

    def value(self, history, state):
        return self.base.value(history, state)

    def std(self):
        return self.base.std()

    @property
    def log_std(self):
        return self.base.log_std


class ContactWindow(FieldEnv):
    def reset(self, ids):
        super().reset(ids)
        self.was_loaded[ids] = True

    def step(self, action, horizon):
        previous = self.longest[:, 0].clone()
        reward, ended, timeout = super().step(action, horizon)
        low = self.duration[:, 0] > 0
        rate = self.e.qvel[:, 3:5].abs().amax(1)
        falling = (-self.e.qvel[:, 2] / .35).clamp(0., 2.)
        reward += low * (.036 - .008 * (rate / 2.).clamp(0., 2.) - .008 * falling)
        reward += .20 * ((previous < 10) & (self.longest[:, 0] >= 10))
        reward += 1.00 * ((previous < 30) & (self.longest[:, 0] >= 30))
        return reward, ended, timeout


@torch.no_grad()
def compare_snapshot(factory, root, seed, anchor, candidate):
    n = len(root[0]["history"])
    torch.manual_seed(seed + 184)
    env = seated_env(factory, 2 * n, seed)
    starts = env.ids % n
    target = env.ids >= n
    intact = torch.ones(2 * n, dtype=torch.bool, device="cuda")
    held = torch.zeros_like(env.elapsed)
    gate_max = torch.zeros_like(held)
    try:
        restore(env, env.ids, root, starts)
        for _ in range(50):
            h = env.history.flatten(1).half().float()
            a = torch.where(target[:, None], candidate.actor(h)[0], anchor.actor(h)[0]).tanh()
            gate_max += candidate.gate(h) > 0.
            env.step(a, 225)
            intact &= (env.duration[:, 0] > 0) & ~env.done
            held += intact
        before, after = (held.view(2, n) * 10).cpu().tolist()
        return dict(seed=seed, n=n, before100=sum(x >= 100 for x in before), after100=sum(x >= 100 for x in after),
                    before300=sum(x >= 300 for x in before), after300=sum(x >= 300 for x in after),
                    longest_ms=max(after), candidate_engaged=int((gate_max[n:] > 0).sum()),
                    baseline_ms=before, candidate_ms=after)
    finally:
        env.e.close()


def imitation(model, history, targets):
    optimizer = torch.optim.AdamW(model.delta.parameters(), lr=2e-4, fused=True)
    active = model.gate(history.float()) > .1
    history, targets = history[active], targets[active]
    if len(history) < 32:
        raise ValueError(f"Only {len(history)} usable action labels in the restricted window")
    for _ in range(120):
        ids = torch.randint(len(history), (min(512, len(history)),), device="cuda")
        p = model.actor(history[ids].float())[0].tanh()
        loss = (p - targets[ids].float()).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return len(history), float(loss.detach())


def run(args):
    progress = json.loads((args.refined / "search.json").read_bytes())
    if progress["state"] != "complete" or any(progress["groups"][str(seed)]["repeated_100"] < 3 for seed in EVAL_SEEDS):
        raise ValueError("The contact correction should repeat in both short-test groups")
    args.out.mkdir(parents=True, exist_ok=False)
    plant_hash = hashlib.sha256((args.inputs / "wheel_plant.json").read_bytes()).hexdigest()
    source = torch.load(args.parent, weights_only=True, map_location="cuda")
    correction = torch.load(args.refined / "training_corrections.pt", weights_only=True, map_location="cuda")
    if source["plant_sha256"] != plant_hash or correction["plant_sha256"] != plant_hash:
        raise ValueError("Training snapshots and parent must match the frozen plant")
    if correction["seed"] in EVAL_SEEDS or not len(correction["history"]):
        raise ValueError("Expected action examples from disjoint source rollouts")
    factory = setup(args.inputs, args.out)
    anchor = new_policy().eval()
    anchor.load_state_dict(source["model"])
    root = correction["train_root"]
    held = [torch.load(args.held / f"hold_candidates_{seed}.pt", weights_only=True, map_location="cuda")["captured"]
            for seed in EVAL_SEEDS]
    state = dict(stage="verify_anchor", state="running", worlds=args.worlds, branch=None, branch_minutes=args.minutes,
                 total_branches=len(BRANCHES), gate_300_before_training=all(
                     progress["groups"][str(seed)]["repeated_300"] >= 3 for seed in EVAL_SEEDS))

    def status(**data):
        state.update(data, updated_unix=time.time())
        save_json(args.out / "status.json", state)
        print(json.dumps(state), flush=True)

    status()
    template = CatchResidual(anchor, correction["history"], root["history"].flatten(1)).cuda()
    gate = template.gate(root["history"].flatten(1))
    if int((gate > .2).sum()) < 24:
        raise RuntimeError(f"Restricted observation gate only covers {int((gate > .2).sum())} training starts")
    standing_gate = torch.zeros(48, device="cuda")
    base = closed_loop(anchor)

    def check_stance(history, env):
        standing_gate.copy_(torch.maximum(standing_gate, template.gate(history.half().float())))
        return base(history, env)

    baseline_stance = run_eval(factory, check_stance, 281211, [0, 1] * 24, 1200,
                               wheel_stiction=False, done_check_every=8)
    retained = counts(baseline_stance)["stand10"]
    gated = int((standing_gate > 0).sum())
    if retained < 44 or gated:
        raise RuntimeError(f"Standing comparison reproduced {retained}/48, residual engaged in {gated}/48")
    status(baseline_stance=retained, standing_gate_engaged=gated, recovery_gate_engaged=int((gate > .2).sum()))
    scorebook = {}
    for branch in BRANCHES:
        model = deepcopy(template)
        status(stage="initialize_branch", branch=branch, update=0, last_evaluation=None)
        if branch != BRANCHES[0]:
            torch.manual_seed(309611)
            n, imitation_loss = imitation(model, correction["history"], correction["action"])
            status(teacher_labels=n, imitation_loss=imitation_loss)
        optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=4e-5, fused=True)
        torch.manual_seed(309621)
        worlds = args.worlds

        def env_for(current_worlds):
            return ContactWindow(factory, current_worlds, 309623, "B", {3: root},
                                 course=(0, 0, 0, 100, 0), stress="light", wheel_stiction=False)

        env = env_for(worlds)
        directory = args.out / branch
        directory.mkdir()
        started = time.time()
        deadline = started + args.minutes * 60
        index = hot = 0
        best = None
        branch_rows = []
        scorebook[branch] = branch_rows
        status(stage="short_ppo", branch_started_unix=started, deadline_unix=deadline, worlds=worlds)
        try:
            while time.time() < deadline:
                began = time.monotonic()
                batch = collect(env, model, 64, 50)
                active = int(batch[7].sum())
                loss = update(model, optimizer, batch, min(16384, max(2048, worlds // 4)), 4e-5)
                del batch
                torch.cuda.synchronize()
                index += 1
                packed = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), update=index,
                              branch=branch, plant_sha256=plant_hash, kind="catch_window_residual_v1",
                              parent=source["run"]["updates"], actor_input=160)
                save_checkpoint(directory / "latest.pt", packed)
                info = gpu()
                status(stage="short_ppo", update=index, gpu=info, loss=loss,
                       effective_steps_s=active / (time.monotonic() - began))
                hot = hot + 1 if info.get("temperature_c", 0) >= 85 else 0
                if hot >= 3 and worlds > args.thermal_fallback:
                    env.e.close()
                    del env
                    torch.cuda.empty_cache()
                    worlds = args.thermal_fallback
                    env = env_for(worlds)
                    hot = 0
                    status(worlds=worlds)
                if index % 4 != 0 and time.time() < deadline:
                    continue
                status(stage="freeze_evaluation")
                rows = [compare_snapshot(factory, snap, seed, anchor, model)
                        for snap, seed in zip(held, EVAL_SEEDS, strict=True)]
                score = (sum(x["after300"] for x in rows), sum(x["after100"] for x in rows))
                if best is None or score > best:
                    best = score
                    save_checkpoint(directory / "best.pt", packed)
                branch_rows.append(dict(update=index, score=score, rows=rows))
                save_json(args.out / "evaluation.json", scorebook)
                status(last_evaluation=rows)
        finally:
            env.e.close()
        torch.cuda.empty_cache()
    result = {}
    for branch in BRANCHES:
        saved = torch.load(args.out / branch / "best.pt", weights_only=True, map_location="cuda")
        model = deepcopy(template)
        model.load_state_dict(saved["model"])
        status(stage="standing_check", branch=branch, deadline_unix=None, update=saved["update"])
        stance = run_eval(factory, closed_loop(model), 281211, [0, 1] * 24, 1200,
                         wheel_stiction=False, done_check_every=8)
        retained = sum(a >= 10000 and b >= 10000 for a, b in zip(baseline_stance["upright_ms"], stance["upright_ms"], strict=True))
        result[branch] = dict(update=saved["update"], retained_stance=retained,
                              held=[compare_snapshot(factory, snap, seed, anchor, model)
                                    for snap, seed in zip(held, EVAL_SEEDS, strict=True)])
        save_json(args.out / "final.json", result)
    status(stage="complete", state="complete", deadline_unix=None, final=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "parent", "held", "refined", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--worlds", type=int, default=73728)
    parser.add_argument("--thermal-fallback", type=int, default=36864)
    parser.add_argument("--minutes", type=float, default=6.)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(parser.parse_args())
