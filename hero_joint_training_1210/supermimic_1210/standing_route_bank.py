"""Collect repeated physical trajectories for both board routing alternatives."""
import hashlib
import json
from collections import Counter
from unittest.mock import patch

import numpy as np
import torch

from standing_baseline import metrics
from standing_case24_screen import save_json
from standing_selection import attach
from train_fudan_recover import apply_seated_offsets


def matched_starts(env, arm, seed, replicates=4, pose_count=36):
    if not 0<pose_count<=36 or env.n!=pose_count*replicates:
        raise ValueError("Expected each selected pose to repeat once per controlled branch")
    case = env.ids//replicates
    env.seat.copy_(case%3)
    env.reset(env.ids)

    def offsets(target, _seed, _second_seed):
        generator = torch.Generator(device=env.ids.device).manual_seed(seed)
        angles = (torch.rand((36,6),device=env.ids.device,generator=generator)*2-1)*(.15*torch.pi/180)
        apply_seated_offsets(target,target.ids,angles[case])
        return angles[case]

    with patch("train_hero_fold_1207.vary_seated_starts",offsets):
        arm(env,seed)
    drive = env.e.wheel_plant.hero_port().driver
    fields = dict(qpos=env.e.qpos,qvel=env.e.qvel,history=env.history.flatten(1),
                  drive=drive.value,drive_queue=drive.buffer.transpose(0,1).flatten(1),control=env.parameter)
    for name,values in fields.items():
        lanes = values.reshape(pose_count,replicates,-1)
        if not torch.equal(lanes,lanes[:,:1].expand_as(lanes)):
            raise ValueError(f"Unmatched complete reset in {name}")
    return {name:value.cpu().numpy().copy() for name,value in fields.items()}


@torch.inference_mode()
def collect(out,actor,factory,ref,config,teacher,env_type,arm,known_seed):
    del known_seed
    root = out.parent
    previous = json.loads((root/"case7_recheck/local_route_candidate/report.json").read_text())
    checkpoint = root/"selective_fold/minute_15.pt"
    selected = json.loads((root/"combined_gate.json").read_text())
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if previous["chosen"] or previous["physics"]!=config["physics"] or digest!=selected["selected"]["7"]["sha256"]:
        raise ValueError("The expanded routing bank requires the failed review and the same frozen controller")
    seed = 561229
    torch.manual_seed(seed)
    attach(actor,checkpoint,config["physics"])
    env = env_type(factory,144,seed,ref)
    try:
        teacher.configure(env,config)
        start = matched_starts(env,arm,seed)
        actor.reset_episode()
        native = torch.cdist(actor.pose(env.history.flatten(1)),actor.prototypes).argmin(1)
        actor.route = (((env.ids%4+env.ids//4)%4)>=2).long()
        trace = teacher.SupportTrace(out)
        trace.begin(env)
        board, commands, poses, live = [], [], [], []
        for tick in range(1501):
            active = (env.e.phase>0)&~env.done
            trace.sample(env,active)
            poses.append(env.e.qpos.clone())
            if tick==1500 or bool(env.done.all()):
                break
            history = env.history.flatten(1)
            action = actor.actor(history)[0].tanh()
            board.append(history[:,-32:].clone())
            commands.append(action.clone())
            live.append(active.clone())
            env.step(action,1501)
        trace.finish(seed)
        qpos = torch.stack(poses,dim=1).cpu().numpy()
        np.savez_compressed(out/"board_episodes.npz",board=torch.stack(board,dim=1).cpu().numpy(),
                            action=torch.stack(commands,dim=1).cpu().numpy(),live=torch.stack(live,dim=1).cpu().numpy(),
                            qpos=qpos,**{f"initial_{name}":value for name,value in start.items()})
        with np.load(out/f"seed_{seed}.npz") as physical:
            support = physical["samples"]
        rows = [dict(case=i//4,seat=int(env.seat[i]),lane=i,route=int(actor.route[i]),native_route=int(native[i]),
                     **metrics(support[i],qpos[i,:,:2])) for i in range(env.n)]
        save_json(out/"rows.json",rows)
    finally:
        env.e.close()
    labels = []
    for pose in range(36):
        groups = [[row for row in rows if row["case"]==pose and row["route"]==route] for route in range(2)]
        if [len(g) for g in groups]!=[2,2]:
            raise ValueError(f"Missing branch replication in pose {pose}")
        held = [sum(row["bounded_ms"]>=1000 for row in g) for g in groups]
        winner = 0 if held==[2,0] else 1 if held==[0,2] else None
        labels.append(dict(case=pose,seat=groups[0][0]["seat"],held_1s=held,verified_route=winner,
                           by_branch_stages=[dict(Counter(row["stage"] for row in g)) for g in groups]))
    save_json(out/"bank_report.json",dict(physics=config["physics"],case7_sha256=digest,seed=seed,
                                         poses=labels,unambiguous=sum(r["verified_route"] is not None for r in labels),
                                         both_routes_failed=sum(r["held_1s"]==[0,0] for r in labels)))
