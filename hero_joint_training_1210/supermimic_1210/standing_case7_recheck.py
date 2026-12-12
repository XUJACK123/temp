"""Independent complete-reset review of the selected Case 7 correction."""
import json
import hashlib
from collections import Counter

import numpy as np
import torch
from torch import nn

from standing_baseline import evaluate_parent
from standing_selection import attach, performance


def recheck(out, actor, factory, ref, config, teacher, env_type, arm, seed):
    checkpoint = out.parent / "selective_fold/minute_15.pt"
    selection = json.loads((out.parent / "combined_gate.json").read_text())
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != selection["selected"]["7"]["sha256"]:
        raise ValueError("Case 7 checkpoint no longer matches the selected weights")
    development_seed = 561219
    report = {"development_seed": development_seed, "known_seed": seed, "physics": config["physics"],
              "case7_sha256": digest, "checks": {}}
    for name in ("parent", "selective_fold"):
        if name == "selective_fold":
            attach(actor, checkpoint, config["physics"])
        folder = out / name
        evaluate_parent(folder, actor, factory, ref, config, teacher, env_type, arm, seed,
                        development_seed=development_seed)
        rows = json.loads((folder / "baseline.json").read_text())
        by_seat = [[row for row in rows if row["reset"] == 0 and row["seat"] == seat] for seat in range(3)]
        if [len(group) for group in by_seat] != [12, 12, 12]:
            raise ValueError("Incorrect development posture counts")
        report["checks"][name] = {"known_case7": performance(rows, 7),
            "development": [{f"s{duration}": sum(r["bounded_ms"] >= 1000 * duration for r in group)
                             for duration in (1, 3, 10)} for group in by_seat]}

    for name in ["development", *(f"known_{n:02d}" for n in range(1, 13))]:
        with np.load(out / "parent" / name / "position.npz") as parent, \
             np.load(out / "selective_fold" / name / "position.npz") as candidate:
            if not np.array_equal(parent["initial_qpos"], candidate["initial_qpos"]):
                raise ValueError(f"Unmatched initial states in {name}")
    a = report["checks"]["parent"]["known_case7"]
    b = report["checks"]["selective_fold"]["known_case7"]
    report["case7_passed"] = b["s1"] >= 8 and b["s10"] >= a["s10"]
    report["development_passed"] = all(x["s1"] for x in report["checks"]["selective_fold"]["development"])
    target = out / "report.json"
    temporary = target.with_suffix(".partial")
    temporary.write_text(json.dumps(report, indent=2))
    temporary.replace(target)


class ConfirmedPoseOverrides(nn.Module):
    """Use the early board pose to select a verified local routing alternative."""
    def __init__(self, centers, scale, radii):
        super().__init__()
        self.register_buffer("centers",centers)
        self.register_buffer("scale",scale)
        self.register_buffer("radii",radii)

    def forward(self, pose, route):
        distance = torch.cdist(pose/self.scale,self.centers/self.scale)
        return torch.where((distance<=self.radii).any(1),0,route)


@torch.inference_mode()
def recheck_routes(out, actor, factory, ref, config, teacher, env_type, arm, seed):
    diagnosis = out/"route_diagnosis"
    report = json.loads((diagnosis/"report.json").read_text())
    lanes = sorted({i for row in report.values() for i in row["forced_routes"]["0"]["repeat_success_lanes"]})
    originals = json.loads((out/"selective_fold/development/rows.json").read_text())
    world = originals[0]["seed"]
    # The alternative must have demonstrated the success twice. Drop states
    # where the original route also succeeded in either of its diagnostic runs.
    original_success = set()
    for repeat in (1,2):
        rows = json.loads((diagnosis/f"route_1_{repeat}/development/rows.json").read_text())
        original_success.update(r["lane"] for r in rows if r["bounded_ms"]>=1000)
    lanes = [i for i in lanes if i not in original_success]
    folder = out/"local_route_candidate"
    folder.mkdir(exist_ok=True)
    target = folder/"report.json"
    result = dict(source_development_seed=world, source_lanes=lanes, physics=config["physics"])
    if not lanes:
        result["chosen"] = False
        target.write_text(json.dumps(result,indent=2))
        return

    env = env_type(factory,36,world,ref)
    try:
        teacher.configure(env,config)
        arm(env,world)
        with np.load(out/"selective_fold/development/position.npz") as saved:
            if not np.array_equal(saved["initial_qpos"],env.e.qpos.cpu().numpy()):
                raise ValueError("Cannot reconstruct the labeled onboard poses")
        board = actor.pose(env.history.flatten(1))
        seat = env.seat
        pooled = torch.cat([board[seat==i]-board[seat==i].mean(0) for i in range(3)])
        scale = pooled.std(0).clamp_min(.00035)
        centers = board[lanes]
        others = board[~torch.isin(env.ids,env.ids.new_tensor(lanes))]
        radii = .80*torch.cdist(centers/scale,others/scale).amin(1).clamp(max=3.)
        candidate = ConfirmedPoseOverrides(centers,scale,radii)
        expected = torch.cdist(board,actor.prototypes).argmin(1)
        routed = candidate(board,expected)
        if (routed!=expected).nonzero().flatten().tolist()!=lanes:
            raise ValueError("Local route fit changed more than the physically labeled starts")
    finally:
        env.e.close()

    checkpoint = out.parent/"selective_fold/minute_15.pt"
    attach(actor,checkpoint,config["physics"])
    env = env_type(factory,36,seed,ref)
    try:
        teacher.configure(env,config)
        arm(env,seed)
        board = actor.pose(env.history.flatten(1))
        a = torch.cdist(board,actor.prototypes).argmin(1)
        b = candidate(board,a)
        if not torch.equal(a[[7,24]],b[[7,24]]):
            raise ValueError("Local routing changed an established Case 7 or Case 24 start")
    finally:
        env.e.close()

    torch.save(dict(physics=config["physics"],model=candidate.state_dict(),source_lanes=lanes),folder/"router.pt")
    fresh = 561223
    result["fresh_seed"] = fresh
    held_rows = {}
    for name in ("selective","with_override"):
        if name=="with_override":
            actor.route_override = candidate
        path = folder/name
        evaluate_parent(path,actor,factory,ref,config,teacher,env_type,arm,seed,runs=(0,),development_seed=fresh)
        rows = json.loads((path/"baseline.json").read_text())
        held_rows[name] = {r["lane"]:r for r in rows}
        result[name] = {f"s{t}":[sum(r["seat"]==seat and r["bounded_ms"]>=1000*t for r in rows)
                                for seat in range(3)] for t in (1,3,10)}
    with np.load(folder/"selective/development/position.npz") as a, \
         np.load(folder/"with_override/development/position.npz") as b:
        if not np.array_equal(a["initial_qpos"],b["initial_qpos"]):
            raise ValueError("Route candidate fresh development states differ")
    a,b = result["selective"],result["with_override"]
    preserved = all(new>=old for duration in ("s1","s10")
                    for new,old in zip(b[duration],a[duration],strict=True))
    p,c = held_rows["selective"],held_rows["with_override"]
    switched = [i for i in p if p[i]["route"]!=c[i]["route"]]
    result["switched_lanes"] = switched
    result["switched_s1_gain"] = sum(c[i]["bounded_ms"]>=1000 for i in switched)-sum(
        p[i]["bounded_ms"]>=1000 for i in switched)
    result["chosen"] = preserved and sum(b["s1"])>sum(a["s1"]) and result["switched_s1_gain"]>0
    target.write_text(json.dumps(result,indent=2))


def diagnose_routes(out, actor, factory, ref, config, teacher, env_type, arm, seed):
    development = out/"selective_fold/development"
    normal = {row["lane"]:row for row in json.loads((development/"rows.json").read_text())}
    if Counter(row["seat"] for row in normal.values())!={0:12,1:12,2:12}:
        raise ValueError("Incomplete fresh development batch")
    failures = [i for i in range(3) if not any(r["seat"]==i and r["bounded_ms"]>=1000 for r in normal.values())]
    if not failures:
        return
    checkpoint = out.parent/"selective_fold/minute_15.pt"
    selected = json.loads((out.parent/"combined_gate.json").read_text())
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=selected["selected"]["7"]["sha256"]:
        raise ValueError("The frozen Case 7 branch changed during route diagnosis")
    attach(actor,checkpoint,config["physics"])
    folder = out/"route_diagnosis"
    seeds = {r["seed"] for r in normal.values()}
    if len(seeds)!=1:
        raise ValueError("Development trace has unmatched seeds")
    world = seeds.pop()
    observed = {}
    for route in (0,1):
        observed[route] = []
        for repeat in (1,2):
            result = folder/f"route_{route}_{repeat}"
            evaluate_parent(result,actor,factory,ref,config,teacher,env_type,arm,seed,runs=(0,),
                            development_seed=world,diagnostic_route=route,diagnostic_seats=failures)
            with np.load(development/"position.npz") as reference, \
                 np.load(result/"development/position.npz") as rerouted:
                if not np.array_equal(reference["initial_qpos"],rerouted["initial_qpos"]):
                    raise ValueError(f"Reroute trial changed the {route} initial poses")
            rows = json.loads((result/"baseline.json").read_text())
            observed[route].append({r["lane"]:r for r in rows if r["seat"] in failures})
    report = {}
    for seat in failures:
        repeats = {}
        for route, (first, second) in observed.items():
            lanes = [i for i,r in first.items() if r["seat"]==seat]
            repeats[route] = {
                "repeat_success_lanes":[i for i in lanes if min(first[i]["bounded_ms"],second[i]["bounded_ms"])>=1000
                                        and normal[i]["route"]!=route],
                "stages":dict(Counter(r[i]["stage"] for r in (first,second) for i in lanes)),
            }
        report[seat] = {"forced_routes":repeats, "route_rescue":any(x["repeat_success_lanes"] for x in repeats.values())}
    target = folder/"report.json"
    temporary = target.with_suffix(".partial")
    temporary.write_text(json.dumps(report,indent=2))
    temporary.replace(target)
