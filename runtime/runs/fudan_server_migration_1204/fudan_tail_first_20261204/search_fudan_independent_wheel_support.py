"""Search bounded PD target sequences from dynamically verified support snapshots."""
import argparse
import json
from pathlib import Path

import torch

import coordination_target_control as pd
from fudan_recover import HORIZON, SIDE_ORDER
from train_fudan_tail_first_v9 import CONFIG, TailEnv, height_points, save_json, setup, status


KNOTS = 5
KNOT_STEPS = 15
HORIZON_STEPS = 98


def starts(probe,support_level=.75):
    cases = json.loads((probe / "cases.json").read_text())
    bank = torch.load(probe / "physical_snapshots.pt", map_location="cpu", weights_only=True)
    result = []
    for tick in (19, 39):
        captures = bank[tick]
        picks = {}
        for index, case_number in enumerate(captures["case"].tolist()):
            case = cases[case_number]
            if case["label"] == f"support_{support_level:.2f}" and case["ramp_steps"] == 0:
                score = abs(case["height_mm"]) + (case["balance"] != 0)
                if case["seat"] not in picks or score < picks[case["seat"]][0]:
                    picks[case["seat"]] = (score, index)
        if len(picks) != 3:
            raise RuntimeError(f"At tick {tick} only {len(picks)} seated templates retained verified support")
        ids = [picks[seat][1] for seat in (1, 2, 3)]
        result.append({k:v[ids] for k,v in captures["state"].items()})
    return result


def reached_starts(folder, fallback, out):
    banks = []
    origins = []
    for path in sorted(folder.glob("successful_snapshots_*.pt")):
        captures = torch.load(path, map_location="cpu", weights_only=True)
        shortlist = {}
        for tick, batch in captures.items():
            for row, world in enumerate(batch["ids"].tolist()):
                score = float(batch["support"][row]) + .003 * float(batch["nose_mm"][row])
                seat = world % 3
                if seat not in shortlist or score > shortlist[seat][0]:
                    shortlist[seat] = score, tick, row
        if len(shortlist) < 2:
            continue
        picks = []
        rows = []
        base = fallback[len(banks)]
        for seat in range(3):
            if seat in shortlist:
                _, tick, row = shortlist[seat]
                picks.append((captures[tick]["states"], row))
                rows.append(dict(source=str(path), tick=tick, trial=int(captures[tick]["ids"][row])))
            else:
                picks.append((base, seat))
                rows.append(dict(source="verified_support_baseline", seat=seat))
        banks.append({key:torch.stack([tensor[key][i] for tensor,i in picks]) for key in picks[0][0]})
        origins.append(rows)
    if len(banks)<2:
        raise RuntimeError("Two independent, near-lift snapshot sets are needed")
    save_json(out/"initial_state_origins.json",origins)
    return banks


def wheel_lead(env):
    p = env.e.wheel_plant
    forward = p.xmat[:, p.base, :2, 0]
    forward = forward / forward.norm(dim=1, keepdim=True).clamp_min(1e-6)
    axle = p.geom_pos[:, p.wheels, :2].mean(1)
    return ((env.axle_com - axle) * forward).sum(1).abs()


@torch.no_grad()
def evaluate(factory, snapshot, recipes, *, seed, retain_snapshot=False, support_level=.75):
    width = len(snapshot["history"])
    env = TailEnv(factory, len(recipes) * width, seed, CONFIG["ordered"], False)
    e = env.e
    c = e.coordination_target_controller
    src = {key:value.to(env.device) for key,value in snapshot.items()}
    env.restore(env.ids, src, env.ids % width)
    reference = c.action.clone()
    target_sequences = recipes.to(env.device).repeat_interleave(width, 0)
    initial = wheel_lead(env)
    front0 = height_points(e)[:, 1]
    smallest = initial.clone()
    peak_mm = torch.zeros_like(initial)
    carry_ticks = torch.zeros_like(initial, dtype=torch.long)
    best_carry = torch.zeros_like(carry_ticks)
    lift_ticks = torch.zeros_like(carry_ticks)
    best_lift = torch.zeros_like(carry_ticks)
    valid_ticks = torch.zeros_like(carry_ticks)
    initial_wheel, _, _ = e._contact_values()
    current_support = torch.minimum(initial_wheel.sum(1), 1. - env.belly_force()).clamp(0., 1.)
    best_support = current_support.clone()
    best_nose = torch.zeros_like(initial)
    highest_root = torch.zeros_like(initial)
    initial_root = e.qpos[:, 2].clone()
    legs, wheels = list(pd.LEGS), list(pd.WHEELS)
    plant = e.wheel_plant
    wheel_joints = [plant.joints[i] for i in wheels]
    signs = (plant.axes[:, wheel_joints] * plant.xmat[:, plant.base, :, 1][:, None]).sum(2).sign()
    saved = {}
    for tick in range(HORIZON_STEPS):
        upper = min(KNOTS - 1, tick // KNOT_STEPS)
        lower = upper - 1
        begin = target_sequences[:, lower] if lower >= 0 else torch.zeros_like(target_sequences[:, 0])
        phase = min(1., (tick - upper * KNOT_STEPS) / KNOT_STEPS)
        u = begin.lerp(target_sequences[:, upper], phase)
        command = reference.clone()
        command[:, legs] += u[:, :4] / c.scale[legs]
        command[:, wheels] += signs * u[:, 4:] / c.scale[wheels]
        env.step(command.clamp(c.minimum, c.maximum)[:, SIDE_ORDER], HORIZON)
        wheel, belly, other = e._contact_values()
        active = ~env.done & ~other
        support = active & (wheel.amin(1) >= .12) & (env.wheel_ground_gap().amax(1) <= .003)
        belly_force = env.belly_force()
        shared = support & (wheel.sum(1) >= .5) & (belly_force <= .5)
        carried = shared & ~belly & (wheel.sum(1) >= .55)
        height = e._clearance()
        lead = wheel_lead(env)
        loaded = torch.minimum(wheel.sum(1), 1. - belly_force).clamp(0., 1.)
        current_support.lerp_(torch.where(support, loaded, 0.), .25)
        meaningful = support & (current_support >= .40) if support_level == .43 else shared
        best_support.copy_(torch.where(meaningful, best_support.maximum(current_support), best_support))
        nose_gain = 1000. * (height_points(e)[:, 1] - front0)
        best_nose.copy_(torch.where(meaningful, best_nose.maximum(nose_gain), best_nose))
        rise = 1000. * (e.qpos[:, 2] - initial_root)
        highest_root.copy_(torch.where(meaningful, highest_root.maximum(rise), highest_root))
        valid_ticks += active
        smallest.copy_(torch.where(meaningful, smallest.minimum(lead), smallest))
        peak_mm.copy_(peak_mm.maximum(torch.where(carried, height * 1000., 0.)))
        carry_ticks.copy_(torch.where(shared, carry_ticks + 1, 0))
        best_carry.copy_(best_carry.maximum(carry_ticks))
        lift_ticks.copy_(torch.where(carried & (height >= .003), lift_ticks + 1, 0))
        best_lift.copy_(best_lift.maximum(lift_ticks))
        if retain_snapshot and (tick % 2 == 1):
            projected_margin = torch.minimum(e.qpos[:,[7,10]] - env.hip_range[0],
                                             env.hip_range[1] - e.qpos[:,[7,10]]).amin(1)
            next_level = {.43:.46,.50:.535,.75:.82}[support_level]
            near_lift = meaningful & (current_support >= next_level) & (projected_margin >= .005)
            selected = ((lift_ticks >= 5) | near_lift).nonzero().flatten()
            if len(selected):
                saved[tick] = dict(ids=selected.cpu(), states={k:v.cpu() for k,v in env.capture(selected).items()},
                                   support=current_support[selected].cpu(), nose_mm=nose_gain[selected].cpu())
    columns = torch.column_stack(((initial-smallest)*1000., peak_mm, 10*best_lift, 10*best_carry,
                                  valid_ticks, env.reason,100.*best_support,best_nose,
                                  highest_root)).reshape(len(recipes), width, 9).cpu()
    env.e.close()
    return columns, saved


def rank(rows,support_level=.75):
    approach, height, lift, duration, valid, stop, support, nose, root = rows.unbind(2)
    score = 3. * (lift >= 50) + .025 * lift + height.clamp_max(40) * .05
    score += .006 * approach.clamp_max(150) + .00035 * duration + .002 * valid - .6 * (stop > 0)
    score += .035 * (support - 100*support_level).clamp_min(0) + .009 * nose.clamp_max(55) + .024 * root.clamp_max(55)
    return score.mean(1) + score.min(1).values * .2


def describe(recipes, rows):
    values = []
    for recipe, outcomes in zip(recipes, rows, strict=True):
        values.append(dict(recipe=recipe.tolist(), cases=[dict(zip(("axle_toward_com_mm", "peak_loaded_mm",
                       "lift_ms", "transfer_ms", "live_ticks", "stop_reason", "peak_support_percent",
                       "peak_nose_mm","peak_root_rise_mm"), r.tolist(), strict=True))
                       for r in outcomes]))
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("inputs", "support-probe", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--arms", type=int, default=768)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--warm", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--continue-from", type=Path)
    parser.add_argument("--support-level", type=float, choices=(.43,.50,.75), default=.75)
    parser.add_argument("--initial-bank", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    rng=torch.Generator().manual_seed(656071)
    if args.initial_bank:
        bank=[torch.load(args.initial_bank/f"complete_seated_bank_{i}.pt",map_location="cpu",weights_only=True)
              for i in range(2)]
    else:
        bank=starts(args.support_probe,args.support_level)
    if args.continue_from is not None:
        bank=reached_starts(args.continue_from,bank,args.out)
    space=torch.tensor([.85,.78,.85,.78,27.,27.])
    elite=torch.zeros((1,KNOTS,6)) if args.warm is None else torch.tensor(
        [r["recipe"] for r in json.loads(args.warm.read_text())])
    if elite.shape[-1]==5:
        elite=torch.cat((elite,elite[...,4:5]),dim=-1)
    with torch.cuda.stream(torch.cuda.Stream()):
        factory=setup(args.inputs,args.out)
        iterations = range(args.rounds) if args.replay is None else ()
        for round_no in iterations:
            sample = torch.randn((args.arms,KNOTS,6),generator=rng)
            sample[:,:,5] = .58*sample[:,:,4] + .815*sample[:,:,5]
            sample = .56*sample + .44*sample[:, :1]
            baselines=elite[torch.randint(len(elite),(args.arms,),generator=rng)]
            scale=max(.13,.65*.81**round_no)
            batch=(baselines+sample*space*scale).clamp(-space,space)
            batch=torch.cat((torch.zeros_like(elite[:1]),elite,batch))
            status(args.out,"searching_loaded_lift",iteration=round_no+1,arms=len(batch))
            scores,_=evaluate(factory,bank[round_no%2],batch,seed=656101+round_no,
                              support_level=args.support_level)
            picks=rank(scores,args.support_level).topk(20).indices
            elite=batch[picks]
            save_json(args.out/f"iteration_{round_no+1:02d}.json",describe(elite,scores[picks]))
        status(args.out,"paired_support_review")
        if args.replay is not None:
            elite=torch.tensor([r["recipe"] for r in json.loads(args.replay.read_text())])
        final=torch.cat((torch.zeros_like(elite[:1]),elite if args.replay is not None else elite[:8]))
        validation=[]
        for i,snapshot in enumerate(bank):
            r,retained=evaluate(factory,snapshot,final,seed=656199+i,retain_snapshot=True,
                                support_level=args.support_level)
            validation.append(describe(final,r))
            if retained:
                torch.save(retained,args.out/f"successful_snapshots_{i}.pt")
        save_json(args.out/"paired_review.json",validation)
    status(args.out,"loaded_lift_search_done")


if __name__=="__main__":
    main()
