"""Frozen-checkpoint physical counterfactuals and strict-standing exit diagnostics."""
import json
import numpy as np
import torch


@torch.inference_mode()
def handoff(out, policy, factory, ref, config, teacher, env_type, arm, duplicate, summarize, seed):
    results = []
    for rep in range(6):
        env = env_type(factory,36,seed,ref)
        try:
            teacher.configure(env,config)
            arm(env,seed)
            policy.reset_episode()
            trace = teacher.SupportTrace(out/f"handoff_{rep+1}")
            trace.begin(env)
            active = torch.zeros_like(env.done)
            capture = teacher.CaptureBalance(env,*policy.second.poses,[(1.2,11.,65.,-12.)]*36,active)
            start = torch.zeros_like(env.elapsed)
            data = []
            settings = policy.second.settings[:1].expand(36,-1).clone()
            settings[4,0] = 83
            settings[5,0] = 87
            settings[6,2] = 1.35
            policy.second.settings = settings
            for tick in range(1500):
                if tick == 70:
                    for source,dest in ((24,env.ids[:3]),(7,env.ids[3:7])):
                        src = env.ids[source:source+1]
                        duplicate(env,src,dest)
                        policy.first.copy_episode_lanes(src,dest)
                        policy.route[dest] = policy.route[src].clone()
                        policy.second.previous[dest] = policy.second.previous[src].clone()
                live = (env.e.phase>0)&~env.done
                trace.sample(env,live)
                h = env.history.flatten(1)
                action = policy.actor(h)[0].tanh()
                if tick >= 220:
                    enter = ((env.ids==1)&(tick==224)) | ((env.ids==2)&(tick==254))
                    if bool(enter.any()):
                        capture.arm_lanes(enter,teacher.balance_state(env),env.e._clearance())
                        start[enter]=tick
                    action = capture.step(action,tick-start)
                    data.append((h[:3].clone(),action[:3].clone(),live[:3].clone()))
                env.step(action,1501)
                if tick>254 and bool(env.done[:7].all()):
                    break
            trace.sample(env,(env.e.phase>0)&~env.done)
            trace.finish(seed)
            torch.save([torch.stack(items).cpu() for items in zip(*data)],out/f"labels_{rep+1}.pt")
            with np.load(out/f"handoff_{rep+1}/seed_{seed}.npz") as f:
                results.append([summarize(s,np.zeros((len(s),2)),24 if i<3 else 7)
                                for i,s in enumerate(f["samples"][:7])])
            (out/"handoff.json").write_text(json.dumps(results,indent=2))
        finally:
            env.e.close()


def exits(directory, seed):
    rows = []
    reviews = json.loads((directory/"confirmation/result.json").read_text())["independent"]
    for i, review in enumerate(reviews, 1):
        with np.load(directory/f"confirmation/floor_{i}/seed_{seed}.npz") as data:
            sample = data["samples"][24]
            r = review[0]
            end = r["stand_start_ms"] + r["stand_ms"]
            later = sample[sample[:, 0] > end]
            rows.append(dict(reset=i, last_strict_ms=end, next_sample=later[0].tolist() if len(later) else None))
    return rows


@torch.inference_mode()
def diagnose(out, directory, policy, factory, ref, config, teacher, env_type, arm, duplicate, summarize, seed):
    result = dict(case24_exits=exits(directory, seed), paired=[])
    path = out/"diagnosis.json"
    path.write_text(json.dumps(result, indent=2))
    observer = policy.second.observer
    for rep in range(6):
        env = env_type(factory, 36, seed, ref)
        try:
            teacher.configure(env, config)
            arm(env, seed)
            policy.reset_episode()
            trace = teacher.SupportTrace(out/f"paired_{rep+1}")
            trace.begin(env)
            def inject(module, inputs, prediction):
                tick = policy.second.tick-1
                if not 78 <= tick <= 110:
                    return prediction
                height, loads, gaps, *_, off, support = teacher.frame_metrics(env)
                truth = torch.cat((teacher.balance_state(env),height[:,None],loads,gaps,off[:,None],support[:,None]),1)
                corrected = prediction.clone()
                for lane, cols in ((1,[4,5,6,8,9]),(2,list(range(21,28)))):
                    corrected[lane,cols] = truth[lane,cols]
                return corrected
            handle = observer.register_forward_hook(inject)
            try:
                for tick in range(1500):
                    if tick == 70:
                        dest = env.ids[:3]
                        src = env.ids[7:8]
                        duplicate(env,src,dest)
                        policy.first.copy_episode_lanes(src,dest)
                        policy.route[dest] = policy.route[src].clone()
                        policy.second.previous[dest] = policy.second.previous[src].clone()
                    trace.sample(env,(env.e.phase>0)&~env.done)
                    env.step(policy.actor(env.history.flatten(1))[0].tanh(),1501)
                    if tick>70 and bool(env.done[:3].all()):
                        break
                trace.sample(env,(env.e.phase>0)&~env.done)
                trace.finish(seed)
            finally:
                handle.remove()
            with np.load(out/f"paired_{rep+1}/seed_{seed}.npz") as data:
                result["paired"].append([summarize(s,np.zeros((len(s),2)),7) for s in data["samples"][:3]])
            path.write_text(json.dumps(result,indent=2))
        finally:
            env.e.close()
