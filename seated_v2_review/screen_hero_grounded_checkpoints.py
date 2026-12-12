"""Compare saved Hero actors from the same complete seated starts."""

import argparse
from pathlib import Path

import numpy as np
import torch

from train_hero_fold_1207 import arm, digest, ref_data, setup
from train_hero_grounded_cycle import GroundedRise, REVIEW_SEEDS, grounded_review_row, load_grounded_policy, review
from train_pure_rl import save_json


class SupportTrace:
    fields = ("elapsed_ms", "enabled", "guard", "belly_height_mm", "belly_contact",
              "other_contact", "wheel0_gap_mm", "wheel1_gap_mm", "wheel0_load_bw",
              "wheel1_load_bw", "roll_rad", "pitch_rad", "roll_rate", "pitch_rate",
              "upright")

    def __init__(self, directory):
        self.directory = directory
        directory.mkdir()

    def begin(self, env):
        self.seats = env.seat.cpu().numpy()
        self.samples = []

    def sample(self, env, enabled):
        e = env.e
        wheels, belly, other = e._contact_values()
        gap = env.wheel_ground_gap() * 1000
        angles = env.angles(e.qpos[:, 3:7])[:, :2]
        self.samples.append(torch.stack((
            env.elapsed * 10, enabled, env.reason, e._clearance() * 1000, belly, other,
            *gap.unbind(1), *wheels.unbind(1), *angles.unbind(1), *e.qvel[:, 3:5].unbind(1),
            env.duration[:, 2] > 0,
        ), dim=1))

    def finish(self, seed):
        samples = torch.stack(self.samples, dim=1).cpu().numpy()
        np.savez_compressed(self.directory / f"seed_{seed}.npz", samples=samples,
                            fields=self.fields, seats=self.seats)
        cases = [support_case(seat, trace) for seat, trace in zip(self.seats, samples)]
        return dict(first_enable_liftoff=sum(any(t is not None for t in row["wheel_off_ms"]) for row in cases),
                    max_low_ms=max(row["low_ms"] for row in cases),
                    max_high_ms=max(row["high_ms"] for row in cases),
                    max_stand_ms=max(row["stand_ms"] for row in cases),
                    high={str(ms): sum(row["high_ms"] >= ms for row in cases)
                          for ms in (80, 120, 200, 300, 500, 1000)},
                    low={str(ms): sum(row["low_ms"] >= ms for row in cases) for ms in (100, 200)},
                    upright={str(ms): sum(row["stand_ms"] >= ms for row in cases) for ms in (3000, 10000)},
                    cases=cases)


def first_time(time, matches):
    indices = np.flatnonzero(matches)
    return int(time[indices[0]]) if indices.size else None


def longest_ms(time, matches):
    boundaries = np.flatnonzero(np.diff(np.r_[False, matches, False]))
    starts, stops = boundaries[::2], boundaries[1::2]
    return int((time[stops - 1] - time[starts]).max(initial=0))


def support_case(seat, trace):
    time, enabled, guard, height, belly, other, gap0, gap1, load0, load1, _, _, _, _, upright = trace.T
    active = enabled > 0
    off0 = active & (gap0 > 8) & (load0 < .06)
    off1 = active & (gap1 > 8) & (load1 < .06)
    before_off = ~np.maximum.accumulate(off0 | off1)
    carrying = (active & (gap0 <= 8) & (gap1 <= 8) & (load0 >= .12) & (load1 >= .12)
                & (load0 + load1 >= .55) & (belly == 0) & (other == 0))
    low = carrying & (height >= 15)
    high = carrying & (height >= 80)
    eligible = before_off & (guard == 0)
    supported = first_time(time, low & (guard == 0))
    high_time = first_time(time, high & (guard == 0))
    stopped = first_time(time, guard != 0)
    return dict(seat=int(seat) + 1, wheel_off_ms=[first_time(time, off0), first_time(time, off1)],
                first_low_ms=supported, first_high_ms=high_time,
                first_loss_ms=None if supported is None else first_time(time, active & ~carrying & (time > supported)),
                first_high_loss_ms=None if high_time is None else first_time(time, active & ~high & (time > high_time)),
                guard_ms=stopped, guard_bits=int(guard.max()),
                low_ms=longest_ms(time, low & eligible),
                high_ms=longest_ms(time, high & eligible),
                stand_ms=longest_ms(time, carrying & (upright > 0) & eligible))


def interpolate_checkpoints(out, paths, physical):
    start,end=(torch.load(path,map_location="cpu",weights_only=True) for path in paths)
    if start["physics"]!=physical or end["physics"]!=physical:
        raise ValueError("Both source checkpoints must use the frozen physics")
    if start["model"].keys()!=end["model"].keys():
        raise ValueError("The source actors must have the same model structure")
    if start["startup_ramp_ms"]!=end["startup_ramp_ms"] or not torch.equal(
            torch.as_tensor(start["control_parameters"]),torch.as_tensor(end["control_parameters"])):
        raise ValueError("The source actors must use the same low-level controls")
    checkpoints=[]
    for weight in (.25,.50,.75):
        model={key:value.lerp(end["model"][key],weight) if value.is_floating_point() else value.clone()
               for key,value in start["model"].items()}
        config={key:value for key,value in end.items() if key not in ("model","optimizer","grounded_optimizer")}
        config.update(model=model,interpolated=dict(start=str(paths[0]),end=str(paths[1]),weight=weight))
        target=out/f"blend_{int(weight*100):02}.pt"
        torch.save(config,target)
        checkpoints.append(target)
    return checkpoints


@torch.inference_mode()
def review_paired(factory, reference, actors, configs, seed, ticks, trace, *, filter_actions=None):
    """Restore the same seated states for every policy, then step a single world batch."""
    count = 36
    torch.manual_seed(seed)
    first = configs[0]
    controls = torch.as_tensor(first["control_parameters"])
    if any(c["startup_ramp_ms"] != first["startup_ramp_ms"] or
           not torch.equal(torch.as_tensor(c["control_parameters"]),controls) for c in configs[1:]):
        raise ValueError("Paired policies require the same motor control and startup ramp")
    origin = GroundedRise(factory,count,seed,reference)
    try:
        origin.parameter[:]=controls
        origin.apply_control()
        origin.e.ramp_s=first["startup_ramp_ms"]*.001
        origin.e.gyro_noise=0.
        arm(origin,seed)
        initial=origin.capture(origin.ids)
        state={name:getattr(origin,name).clone() for name in
               ("seat","kind","elapsed","done","reason","duration","longest","past_belly")}
    finally:
        origin.e.close()
    env=GroundedRise(factory,count*len(actors),seed,reference)
    try:
        env.parameter[:]=controls
        env.apply_control()
        env.e.ramp_s=first["startup_ramp_ms"]*.001
        env.e.gyro_noise=0.
        picks=env.ids.remainder(count)
        env.restore(env.ids,initial,picks)
        for name, value in state.items():
            getattr(env,name).copy_(value[picks])
        env.init_geometry()
        if not torch.equal(env.history,initial["history"][picks]):
            raise ValueError("The paired start does not reproduce the saved observations")
        if trace is not None:
            trace.begin(env)
            trace.sample(env,(env.e.phase>0)&~env.done)
        for step in range(ticks):
            before=(env.e.phase>0)&~env.done
            history=env.history.flatten(1)
            actions=torch.cat([actor.actor(part)[0].tanh()
                               for actor,part in zip(actors,history.split(count),strict=True)])
            if filter_actions is not None:
                actions = filter_actions(env, history, actions)
            env.step(actions,ticks)
            if trace is not None:
                trace.sample(env,before)
            if step%25==24 and bool(env.done.all()):
                break
        rows=[grounded_review_row(env,seed,c["updates"],slice(i*count,(i+1)*count))
              for i,c in enumerate(configs)]
        if trace is not None:
            trace.finish(seed)
        return rows
    finally:
        env.e.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", default=[])
    parser.add_argument("--interpolate", type=Path, nargs=2, metavar=("START","END"),
                        help="Review weights at 25, 50 and 75 percent between two checkpoints")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--ticks", type=int, default=240)
    parser.add_argument("--trace-support", action="store_true", help="Capture both wheel gaps and loads from enable")
    parser.add_argument("--paired-batch", action="store_true",
                        help="Compare on identical restored starts in one batch without additional gyro noise")
    args = parser.parse_args()
    if not args.checkpoint and not args.interpolate:
        parser.error("Supply at least one checkpoint or an interpolation pair")
    args.out.mkdir(parents=True, exist_ok=False)
    plant = args.root / "motor_envelope_1208" / "candidate_frozen"
    physical = digest(plant / "wheel_plant.json")
    factory = setup(plant, args.out)
    reference = ref_data(args.root / "calibration", "held")
    seeds = args.seed or REVIEW_SEEDS
    results = []
    paths=args.checkpoint+interpolate_checkpoints(args.out,args.interpolate,physical) if args.interpolate else args.checkpoint
    if args.paired_batch:
        configs=[torch.load(path,map_location="cuda",weights_only=True) for path in paths]
        if any(config["physics"] != physical for config in configs):
            raise ValueError("A checkpoint used different frozen physics")
        actors=[load_grounded_policy(config).eval() for config in configs]
        results=[dict(checkpoint=str(path),update=config["updates"],rows=[])
                 for path,config in zip(paths,configs,strict=True)]
        report=dict(phase="evaluating",ticks=args.ticks,paired_batch=True,gyro_noise=0.,results=results)
        trace=SupportTrace(args.out/"paired_support") if args.trace_support else None
        for seed in seeds:
            rows=review_paired(factory,reference,actors,configs,seed,args.ticks,trace)
            for row,result in zip(rows,results,strict=True):
                result["rows"].append(row)
            save_json(args.out/"progress.json",report)
        save_json(args.out/"progress.json",dict(report,phase="finished"))
        return
    for index, path in enumerate(paths):
        config = torch.load(path, map_location="cuda", weights_only=True)
        if config["physics"] != physical:
            raise ValueError(f"{path} has different frozen physics")
        actor=load_grounded_policy(config).eval()
        rows = []
        result = dict(checkpoint=str(path), update=config["updates"], rows=rows)
        if "interpolated" in config:
            result["interpolated"]=config["interpolated"]
        results.append(result)
        trace = SupportTrace(args.out / f"support_{index}_{config['updates']}") if args.trace_support else None
        for seed in seeds:
            row = review(factory, reference, actor, config, args.ticks, config["updates"], (seed,), trace=trace)[0]
            rows.append(row)
            save_json(args.out / "progress.json", dict(phase="evaluating", ticks=args.ticks, results=results))
            print(config["updates"], seed, {key: value for key, value in row.items() if key != "from_enable"}, flush=True)
    save_json(args.out / "progress.json", dict(phase="finished", ticks=args.ticks, results=results))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
