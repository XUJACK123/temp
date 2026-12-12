"""Test coherent early corrections on naturally reached, at-risk Case 7 states."""
import json

import numpy as np
import torch

from standing_baseline import metrics
from standing_ppo import arm_training
from standing_selection import attach


@torch.inference_mode()
def screen(out, actor, factory, ref, config, teacher, env_type, arm, seed):
    folder = out / "fold_direction_screen"
    folder.mkdir(exist_ok=True)
    device = next(actor.parameters()).device
    attach(actor, out / "selective_fold/minute_15.pt", config["physics"])
    head = actor.second.fold_correction
    # Hip, knee and wheel signs follow the paired-action convention in collect_feedback_pulses.
    basis = torch.tensor([[1,0,0,-1,0,0], [0,1,0,0,-1,0], [0,0,1,0,0,1]], device=device)
    directions = torch.cat((basis[:1]*0, basis, -basis)).float()
    results = []
    for repeat in range(3):
        batch = folder / f"batch_{repeat}"
        batch.mkdir(exist_ok=True)
        path = batch / "rows.json"
        if path.exists():
            results.extend(json.loads(path.read_text()))
            continue
        rng = torch.Generator(device=device).manual_seed(621301+repeat)
        group = torch.zeros(36, device=device, dtype=torch.long)
        eligible = torch.zeros_like(group, dtype=torch.bool)

        def correct(h, tick):
            amplitude = head.gate(h, tick)
            if tick == 39:
                eligible.copy_(head.apply_on_episode[:,0].bool() & ~env.done & (actor.route == 1))
                lanes = eligible.nonzero().flatten()
                lanes = lanes[torch.randperm(len(lanes), generator=rng, device=device)]
                order = torch.cat((group.new_zeros(1), 1 + torch.randperm(len(directions)-1, generator=rng, device=device)))
                group[lanes] = order[torch.arange(len(lanes),device=device) % len(order)]
            return .4 * amplitude * directions[group]

        env = env_type(factory, 36, seed, ref)
        try:
            teacher.configure(env, config)
            arm_training(env, 7, seed, torch.zeros(1,6,device=device), arm)
            actor.reset_episode()
            head.forward = correct
            trace = teacher.SupportTrace(batch)
            trace.begin(env)
            poses = []
            board_frames, actions = [], []
            initial_qpos = env.e.qpos.clone()
            initial_qvel = env.e.qvel.clone()
            for tick in range(1501):
                trace.sample(env, (env.e.phase>0) & ~env.done)
                poses.append(env.e.qpos.clone())
                if tick == 1500 or bool(env.done.all()):
                    break
                history = env.history.flatten(1)
                action = actor.actor(history)[0].tanh()
                if tick <= 110:
                    board_frames.append(history[:,-32:].clone())
                    actions.append(action.clone())
                env.step(action, 1501)
            trace.finish(seed)
            qpos = torch.stack(poses, dim=1).cpu().numpy()
            xy = qpos[:,:,:2]
            np.savez_compressed(batch/"board_and_action.npz", qpos=qpos, initial_qpos=initial_qpos.cpu().numpy(),
                                initial_qvel=initial_qvel.cpu().numpy(), board=torch.stack(board_frames,1).cpu().numpy(),
                                applied_action=torch.stack(actions,1).cpu().numpy(), direction=group.cpu().numpy(),
                                eligible=eligible.cpu().numpy())
            with np.load(batch / f"seed_{seed}.npz") as f:
                rows = [dict(repeat=repeat, lane=i, eligible=bool(eligible[i]), direction=int(group[i]),
                             **metrics(f["samples"][i],xy[i])) for i in range(36)]
            temp = path.with_suffix(".partial")
            temp.write_text(json.dumps(rows,indent=2))
            temp.replace(path)
            results.extend(rows)
        finally:
            env.e.close()
            if "forward" in vars(head):
                del head.forward

    report = {}
    for i, vector in enumerate(directions.tolist()):
        cases = [r for r in results if r["eligible"] and r["direction"] == i]
        report[i] = dict(unit_vector=vector, eligible=len(cases), entered=sum(r["first_ms"] is not None for r in cases),
                         s1=sum(r["bounded_ms"]>=1000 for r in cases), s10=sum(r["bounded_ms"]>=10000 for r in cases),
                         s1_by_batch=[sum(r["repeat"]==j and r["bounded_ms"]>=1000 for r in cases) for j in range(3)])
    (folder / "screen.json").write_text(json.dumps(report,indent=2))
