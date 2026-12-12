"""Compare loaded corrections in paired full seated Warp rollouts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hero_dual_wheel_reward import SETTLING_WEIGHTS, audit_settling
from hero_capture_balance_1208 import CaptureBalance
from hero_standing_feedback_1208 import state as balance_state
from probe_hero_grounded_handoff import LEG_AXES, axle_target_jacobian, configure, ground_summary, load_balance
from probe_hero_recovery_feedback import BOARD_GROUPS, observed_balance_state
from screen_hero_grounded_checkpoints import SupportTrace
from search_hero_grounded_beam import frame_metrics
from train_hero_fold_1207 import arm, digest, ref_data, setup
from train_hero_grounded_cycle import GroundedRise, load_grounded_policy
from train_pure_rl import save_json


CASES = 36
RECIPES = (
    ("original", 10000., 0., 16., 0., 0.),
    ("repeat", 10000., 0., 16., 0., 0.),
    ("wheel_15", 15., 1.35, 10., 90., -12.),
    ("wheel_24", 24., 1.35, 16., 90., -12.),
    ("wheel_32", 32., 1.35, 16., 90., -12.),
    ("all_15", 15., 1.15, 10., 90., -12.),
    ("all_24", 24., 1.35, 16., 90., -12.),
    ("all_32", 32., 1.35, 16., 90., -12.),
    ("all_24_fast", 24., 1.35, 6., 90., -12.),
    ("all_40", 40., 1.35, 16., 90., -12.),
    ("preload_9", 9., 1.20, 10., 80., -10.),
    ("preload_13", 13., 1.35, 12., 90., -12.),
    ("preload_17", 17., 1.35, 12., 90., -12.),
)
PITCH_DAMPING = {"damp_wheel_positive": .24, "damp_wheel_negative": -.24,
                 "damp_all_positive": .24, "damp_all_negative": -.24}
EVENT_PITCH_DAMPING = {"event_pitch_positive": .24, "event_pitch_negative": -.24,
                       "event_coupled_positive": .24, "event_coupled_negative": -.24}
LIFT_DAMPING = {"lift_brake_mild": .42, "lift_brake_medium": .70, "lift_brake_strong": .95}
RECIPES += tuple((name,24. if name.startswith("damp_all") else 10000.,1.35,12.,90.,-12.)
                 for name in PITCH_DAMPING)
RECIPES += tuple((name,10000.,0.,16.,0.,0.) for name in LIFT_DAMPING)
RECIPES += tuple((name,10000.,0.,16.,0.,0.) for name in EVENT_PITCH_DAMPING)
RECIPES += (
    ("controlled_rise_45",45.,1.05,14.,65.,-8.),
    ("controlled_rise_60_entry0",60.,1.20,16.,65.,0.),
    ("controlled_rise_60",60.,1.20,16.,65.,-12.),
    ("controlled_rise_60_high_gain",60.,1.20,16.,65.,-12.),
    ("controlled_rise_60_load_hold",60.,1.20,16.,65.,-12.),
    ("controlled_rise_60_load_track",60.,1.20,16.,65.,-12.),
    ("controlled_rise_72",72.,1.35,11.,50.,-12.),
)
BOARD_CAPTURE = {
    "board_rise_42": (42., "board_zero_vertical"),
    "board_rise_60": (60., "board_zero_vertical"),
    "board_rise_calibrated_42": (42., "board_calibrated_vertical"),
    "board_rise_42_blend_legs": (42., "board_zero_vertical"),
    "board_rise_42_predict_load": (42., "board_zero_vertical"),
}
RECIPES += tuple((name, threshold, 1.20, 11., 65., -12.)
                 for name, (threshold, _) in BOARD_CAPTURE.items())
PROGRESS_FIELDS = ("elapsed", "done", "reason", "duration", "longest", "past_belly",
                   "initialized", "initial_belly", "initial_weak", "filtered_belly",
                   "filtered_weak", "transfer_peak", "lift_peak", "air_spent", "was_air",
                   "started_rise", "rose_above_floor", "grounded_ticks",
                   "grounded_longest", "grounded_supported_peak")


def accepted_rows(rows, rewards, entry):
    winners = []
    for i, row in enumerate(rows[2*CASES:], start=2*CASES):
        start = int(entry[i])
        if start < 0:
            continue
        case = i % CASES
        baselines = (case, case+CASES)
        window = slice(start, start+45)
        score = float(rewards[i, window].sum())
        old_score = max(float(rewards[k, window].sum()) for k in baselines)
        row.update(first_correction_ms=start*10, reward_window=score, original_reward=old_score)
        old_high = max(rows[k]["high_ms"] for k in baselines)
        old_stop = min(rows[k]["guard_ms"] or 10*rewards.shape[1] for k in baselines)
        if (row["high_ms"] >= max(120, old_high+40) and score > old_score
                and (row["guard_ms"] is None or row["guard_ms"] >= old_stop)):
            winners.append(i)
    return winners


def record_tick(env, target, original, live, ever_off, ticks, trace, buffers):
    history, targets, base_targets, scores, measures, usable = buffers
    history.append(env.history.flatten(1).half())
    targets.append(target.half())
    base_targets.append(original.half())
    usable.append(live & ~ever_off)
    reward, _, _ = env.step(target, ticks+1)
    scores.append(reward)
    height, load, _, _, _, rates, *_ = frame_metrics(env)
    drive = env.e.wheel_plant.hero_port().driver.value
    measures.append(torch.cat((1000*height[:, None], load.amin(1, keepdim=True),
                               rates[:, 1:2], drive), 1))
    trace.sample(env,live)


def limit_lift(env, action, gain, height, speed, available):
    """Reduce commanded leg extension without damping the other joint motion."""
    q = env.e._reported_positions(env.e.qpos[:, 7:])[:, LEG_AXES]
    angle_target = env.inner.reference[..., LEG_AXES]
    normalized_position = (q-angle_target)/env.inner.scale[..., LEG_AXES]
    relative_request = (action[:, LEG_AXES]-normalized_position).reshape(env.n,2,2)
    vertical = axle_target_jacobian(env)[...,2]
    extension = -(relative_request*vertical).sum(2).clamp_max(0.)
    weight = gain*available*((height-.020)/.045).clamp(0.,1.)*((speed-.32)/.62).clamp(0.,1.)
    correction = (weight[:,None]*extension)/(vertical.square().sum(2)+.012**2)
    change = (vertical*correction[:,:,None]).flatten(1).clamp(-.35,.35)
    action[:, LEG_AXES] = (action[:, LEG_AXES]+change).clamp(-1.,1.)
    return change.abs().amax(1)>1.e-4


def correct_event_action(env, action, pitch_gain, coordinated, blend, load, rate, speed, height):
    """Use wheel speed to settle pitch, with optional independent leg support."""
    wheel = pitch_gain*blend*torch.tanh(rate/2.5)
    action[:, (2,5)] = (action[:, (2,5)]+wheel[:,None]).clamp(-1.,1.)
    vertical = axle_target_jacobian(env)[...,2]
    low_load = ((.22-load)/.14).clamp(0.,1.)
    left_right = ((load.flip(1)-load)/.14).clamp(0.,1.)
    deficit = low_load*left_right
    downward = .0075*(coordinated*blend)[:,None]*deficit
    change = -downward[:,:,None]*vertical/(vertical.square().sum(2,keepdim=True)+.015**2)
    action[:, LEG_AXES] = (action[:, LEG_AXES]+change.flatten(1).clamp(-.14,.14)).clamp(-1.,1.)
    slowed = limit_lift(env,action,.35*coordinated*blend,height,speed,blend>0.)
    return (wheel.abs()>1.e-4)|(change.abs().flatten(1).amax(1)>1.e-4)|slowed


@torch.inference_mode()
def probe(factory, ref, config, actor, poses, seed, ticks, out, recipes, fork=0,
          selected_cases=None, settling=None, record_recovery_bank=False, board=None):
    torch.manual_seed(seed)
    reward_options=dict(reward_dual_wheel=settling is not None,dual_wheel_settling=settling)
    source = GroundedRise(factory, CASES, seed, ref, **reward_options)
    trace = SupportTrace(out)
    prefix = tuple([] for _ in range(6))
    try:
        configure(source, config)
        arm(source, seed)
        trace.begin(source)
        trace.sample(source,(source.e.phase > 0) & ~source.done)
        early_off = torch.zeros_like(source.done)
        for _ in range(fork):
            live = (source.e.phase > 0) & ~source.done
            early_off |= frame_metrics(source)[-2] & live
            original = actor.actor(source.history.flatten(1))[0].tanh()
            record_tick(source,original,original,live,early_off,ticks,trace,prefix)
        initial = source.capture(source.ids)
        initial_history = source.history.clone()
        progress = {name: getattr(source,name).clone() for name in PROGRESS_FIELDS}
        seats = source.seat.clone()
    finally:
        source.e.close()

    env = GroundedRise(factory, len(recipes)*CASES, seed, ref, **reward_options)
    try:
        configure(env, config)
        picks = env.ids % CASES
        env.restore(env.ids, initial, picks)
        if not torch.equal(env.history, initial_history[picks]):
            raise ValueError("The paired branches started from different board histories")
        env.seat.copy_(seats[picks])
        for name, values in progress.items():
            getattr(env,name).copy_(values[picks])
        env.init_geometry()
        control = env.e.tensor([r[2:] for r in recipes]).repeat_interleave(CASES, 0)
        high_gain = env.e.tensor([.30 if r[0]=="controlled_rise_60_high_gain" else 0.
                                  for r in recipes]).repeat_interleave(CASES)
        adjust_high_gain = any(r[0]=="controlled_rise_60_high_gain" for r in recipes)
        load_hold=env.e.tensor([r[0] in ("controlled_rise_60_load_hold","controlled_rise_60_load_track")
                                for r in recipes]).repeat_interleave(CASES).bool()
        load_track=env.e.tensor([r[0]=="controlled_rise_60_load_track"
                                 for r in recipes]).repeat_interleave(CASES).bool()
        track_support=bool(load_track.any())
        threshold = env.e.tensor([r[1] for r in recipes]).repeat_interleave(CASES)*.001
        if board:
            board_modes = [BOARD_CAPTURE.get(r[0], (0., "truth"))[1] for r in recipes]
            board_masks = {key: torch.tensor([key in BOARD_GROUPS[name] for name in board_modes],
                                             device=env.device).repeat_interleave(CASES)
                           for key in dict.fromkeys(k for keys in BOARD_GROUPS.values() for k in keys)}
            leg_scale = env.e.tensor(board["leg_pos"]["scale"])
            leg_bias = env.e.tensor(board["leg_pos"]["bias"])
            early_board = torch.tensor([r[0] in BOARD_CAPTURE and r[1] < 50 for r in recipes],
                                       device=env.device).repeat_interleave(CASES)
            angle_limit = torch.where(early_board,.48,.30)
            speed_limit = torch.where(early_board,4.8,3.5)
        else:
            angle_limit, speed_limit = .30, 3.5
        wheels_only = torch.tensor([r[0].startswith("wheel") for r in recipes],
                                   device=env.device).repeat_interleave(CASES)
        active_axes = ~wheels_only[:, None] | env.e.tensor([0, 0, 1, 0, 0, 1]).bool()
        preload = torch.tensor([r[0].startswith("preload") for r in recipes],
                               device=env.device).repeat_interleave(CASES)
        damping = env.e.tensor([PITCH_DAMPING.get(r[0],0.) for r in recipes]).repeat_interleave(CASES)
        event_damping = env.e.tensor([EVENT_PITCH_DAMPING.get(r[0],0.) for r in recipes]).repeat_interleave(CASES)
        event_coordinated = env.e.tensor([r[0].startswith("event_coupled") for r in recipes]).repeat_interleave(CASES)
        use_event = any(r[0] in EVENT_PITCH_DAMPING for r in recipes)
        eligible_cases = torch.ones_like(env.done)
        if selected_cases is not None:
            eligible_cases = torch.isin(picks,picks.new_tensor(selected_cases))
        use_lift_brake = any(r[0] in LIFT_DAMPING for r in recipes)
        lift_damping = env.e.tensor([LIFT_DAMPING.get(r[0],0.) for r in recipes]).repeat_interleave(CASES)
        caught = torch.zeros_like(env.done)
        reached = torch.full_like(env.elapsed, -1)
        feedback_start = reached.clone()
        controller = CaptureBalance(env, *poses, control, caught)
        ever_off = early_off[picks]
        trace.samples = [row[picks] for row in trace.samples]
        trace.seats = env.seat.cpu().numpy()
        buffers = tuple([row[picks] for row in values] for values in prefix)
        recovery_states = []
        use_leg_blend = any(r[0] in ("board_rise_42_blend_legs","board_rise_42_predict_load") for r in recipes)
        if use_leg_blend:
            leg_blend = torch.tensor([r[0] in ("board_rise_42_blend_legs","board_rise_42_predict_load")
                                      for r in recipes],device=env.device).repeat_interleave(CASES)
            load_prediction = torch.tensor([r[0]=="board_rise_42_predict_load" for r in recipes],
                                             device=env.device).repeat_interleave(CASES)
            previous_load = env.e._contact_values()[0].clone()
        for tick in range(fork,ticks):
            live = (env.e.phase > 0) & ~env.done
            observed = env.history.flatten(1)
            original = actor.actor(observed)[0].tanh()
            height, load, gap, _, angle, velocity, dz, belly_load, off, supported = frame_metrics(env)
            forbidden = env.e._contact_values()[2]
            preparing = (preload & ~forbidden & (gap.amax(1) <= .008) & (load.amin(1) >= .08)
                         & (load.sum(1) >= .45) & (belly_load <= .24))
            ever_off |= off & live
            ready = (live & ~ever_off & ~caught & (supported | preparing) & (height >= threshold)
                     & (angle.abs().amax(1) < angle_limit) & (velocity.abs().amax(1) <= speed_limit)
                     & (dz.abs() < .75))
            measured = balance_state(env)
            if board:
                measured = observed_balance_state(env,actor,observed,measured,board_masks,leg_scale,leg_bias)
            controller.arm_lanes(ready, measured, height)
            feedback_start[ready] = env.elapsed[ready]
            reached[ready & (reached<0)] = env.elapsed[ready & (reached<0)]
            scale=1.+high_gain*((height-.115)/.030).clamp(0.,1.) if adjust_high_gain else None
            share=torch.minimum(((load.amin(1)-.10)/.20).clamp(0.,1.),
                                ((load.sum(1)-.45)/.45).clamp(0.,1.))
            pace=torch.where(load_hold,.15+.85*share,1.)
            modified = controller.step(original, torch.where(caught, env.elapsed-feedback_start, 0),
                                       wheel_feedback_scale=scale,progress_scale=pace,measurement=measured)
            target = torch.where(active_axes, modified, original)
            if use_leg_blend:
                holding = caught & leg_blend & live & ~ever_off
                leg_fade = ((height-.045)/.035).clamp(0.,1.)
                share = torch.where(holding,leg_fade,1.)
                target[:,LEG_AXES] = original[:,LEG_AXES].lerp(target[:,LEG_AXES], share[:,None])
                near = holding & load_prediction & ~forbidden & (gap.amax(1)<.006)
                near &= (load.sum(1)>.45) & (height>.032) & (height<.090)
                projected = load + 2.*(load-previous_load)
                weak = ((.23-projected)/.18).clamp(0.,1.)*((load.flip(1)-.18)/.18).clamp(0.,1.)
                vertical = axle_target_jacobian(env)[...,2]
                extension = -.005 * near[:,None,None] * weak[:,:,None] * vertical
                extension /= vertical.square().sum(2,keepdim=True)+.020**2
                target[:,LEG_AXES] = (target[:,LEG_AXES]+extension.flatten(1).clamp(-.10,.10)).clamp(-1.,1.)
                previous_load.copy_(load)
            if track_support:
                near = live & caught & load_track & ~ever_off & ~forbidden
                near &= (height>=.045)&(gap.amax(1)<=.006)&(load.sum(1)>=.48)
                weak=((.25-load)/.19).clamp(0.,1.)*((load.flip(1)-.25)/.20).clamp(0.,1.)
                vertical=axle_target_jacobian(env)[...,2]
                extension=-.005*near[:,None,None]*weak[:,:,None]*vertical
                extension/=vertical.square().sum(2,keepdim=True)+.02**2
                target[:,LEG_AXES]=(target[:,LEG_AXES]+extension.flatten(1).clamp(-.10,.10)).clamp(-1.,1.)
            # Test earlier braking only while the axle is still carrying
            # weight. The fade keeps the last part of the approach smooth.
            time = ((env.elapsed-77)/4.).clamp(0.,1.)*((100-env.elapsed)/5.).clamp(0.,1.)
            braking = live & ~ever_off & supported & (height>=.015) & (angle[:,1].abs()<.44)
            correction = damping*time*braking*torch.tanh(velocity[:,1]/2.5)
            entering = (correction.abs()>1.e-4) & (reached<0)
            reached[entering] = env.elapsed[entering]
            target[:, (2,5)] = (target[:, (2,5)]+correction[:, None]).clamp(-1.,1.)
            if use_lift_brake:
                applied = limit_lift(env,target,lift_damping,height,dz,live & ~ever_off & supported)
                starting = applied & (reached<0)
                reached[starting] = env.elapsed[starting]
            if use_event:
                elapsed = env.elapsed-fork
                fade = ((elapsed+1)/3.).clamp(0.,1.)*((32-elapsed)/8.).clamp(0.,1.)
                available = (eligible_cases & live & ~ever_off & ~forbidden & (height>=.012)
                             & (load.amin(1)>=.055) & (load.sum(1)>=.36) & (gap.amax(1)<=.006))
                applied = correct_event_action(env,target,event_damping,event_coordinated,
                                               fade*available,load,velocity[:,1],dz,height)
                initial = applied & (reached<0)
                reached[initial] = env.elapsed[initial]
            if record_recovery_bank and tick%8==0:
                record = live & supported & ~ever_off & caught & (height>=.04)
                ids=env.ids[record]
                if len(ids):
                    recovery_states.append(dict(bank={k:v.cpu() for k,v in env.capture(ids).items()},
                                                tick=env.elapsed[ids].cpu(),action=target[ids].cpu(),
                                                height=height[ids].cpu(),seat=env.seat[ids].cpu(),
                                                lane=ids.cpu()))
            record_tick(env,target,original,live,ever_off,ticks,trace,buffers)
            if tick%30==29 and bool(env.done.all()):
                break

        report = trace.finish(seed)
        with np.load(out/f"seed_{seed}.npz") as archive:
            samples = archive["samples"]
        rows = report["cases"]
        history, targets, base_targets, scores, measures, usable = buffers
        rewards = torch.stack(scores, 1).cpu().numpy()
        detail = torch.stack(measures, 1).cpu().numpy()
        entries = reached.cpu().numpy()
        accepted = accepted_rows(rows, rewards, entries)
        hist, actions, base = (torch.stack(x, 1).cpu() for x in (history, targets, base_targets))
        live = torch.stack(usable, 1).cpu()
        labels = []
        for i in accepted:
            take = live[i]
            labels.append(dict(seed=seed, case=i % CASES, profile=recipes[i//CASES][0],
                               handoff_ms=int(entries[i])*10, metrics=rows[i],
                               history=hist[i, take], actions=actions[i, take],
                               original_actions=base[i, take]))
        torch.save(dict(physics=config["physics"], labels=labels, anchors=hist[:CASES],
                        anchor_valid=live[:CASES]), out/"demonstrations.pt")
        if recovery_states:
            stop=torch.zeros(len(rows),dtype=torch.long)
            for i in accepted:
                row=rows[i]
                if row["high_ms"]<300:
                    continue
                upright=(samples[i,:,14]>0)&(samples[i,:,1]>0)&(samples[i,:,2]==0)
                if upright.any():
                    stop[i]=max(0,int(samples[i,upright,0].max())//10-7)
                elif row["first_high_loss_ms"] is not None:
                    stop[i]=max(0,row["first_high_loss_ms"]//10-5)
            selected=[]
            for batch in recovery_states:
                take=batch["tick"]<stop[batch["lane"]]
                if take.any():
                    row={name:batch[name][take] for name in ("tick","action","height","seat","lane")}
                    selected.append(dict(row,bank={k:v[take] for k,v in batch["bank"].items()}))
            if selected:
                fields={key:torch.cat([r[key] for r in selected]) for key in ("tick","action","height","seat","lane")}
                bank={key:torch.cat([r["bank"][key] for r in selected]) for key in selected[0]["bank"]}
                height_band=torch.bucketize(fields["height"],fields["height"].new_tensor([.060,.090,.120]))
                torch.save(dict(physics=config["physics"],bank=bank,height_band=height_band,
                                supervised=torch.ones_like(fields["tick"],dtype=torch.bool),**fields),
                           out/"recovery_bank.pt")
        np.savez_compressed(out/"reward_and_drive.npz", reward=rewards, detail=detail, entry=entries)
        return [ground_summary(rows[i*CASES:(i+1)*CASES], samples[i*CASES:(i+1)*CASES], seed, r[0])
                for i,r in enumerate(recipes)], len(accepted)
    finally:
        env.e.close()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--seed", action="append", type=int, required=True)
    cli.add_argument("--ticks", type=int, default=420)
    cli.add_argument("--fork", type=int, default=0, help="Restore the same full state at this 10 ms decision")
    cli.add_argument("--profile", action="append", choices=[r[0] for r in RECIPES[2:]])
    cli.add_argument("--settling",choices=SETTLING_WEIGHTS,
                     help="Score a correction with the same supported rising reward used in training")
    cli.add_argument("--record-recovery-bank",action="store_true",
                     help="Save supported intermediate states from verified long corrections")
    cli.add_argument("--case", type=int, action="append", help="Only intervene in the given zero-based event cases")
    cli.add_argument("--board-calibration", type=Path)
    args = cli.parse_args()
    if not 0 <= args.fork < args.ticks:
        cli.error("The fork must precede the end of the episode")
    if args.case is not None and any(not 0 <= case < CASES for case in args.case):
        cli.error("The case must be in 0 through 35")
    if any(profile in BOARD_CAPTURE for profile in (args.profile or ())) and not args.board_calibration:
        cli.error("Board feedback profiles need the fitted observation calibration")
    board = json.loads(args.board_calibration.read_text()) if args.board_calibration else None
    config = torch.load(args.checkpoint, map_location="cuda", weights_only=True)
    plant = args.root/"motor_envelope_1208"/"candidate_frozen"
    if digest(plant/"wheel_plant.json") != config["physics"]:
        raise ValueError("Checkpoint and paired rollout require the same frozen plant")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.settling:
        save_json(args.out/"reward_audit.json",audit_settling(args.settling))
    actor = load_grounded_policy(config).eval()
    factory = setup(plant, args.out)
    ref = ref_data(args.root/"calibration", "held")
    poses = load_balance(args.root, plant)
    recipes = [r for i,r in enumerate(RECIPES) if i < 2 or
               (not r[0].startswith(("preload","damp_","lift_brake","event_","controlled_rise_","board_rise_")) if args.profile is None
                else r[0] in args.profile)]
    results, counts = [], {}
    for seed in args.seed:
        rows, count = probe(factory, ref, config, actor, poses, seed, args.ticks,
                            args.out/f"seed_{seed}", recipes, fork=args.fork, selected_cases=args.case,
                            settling=args.settling,record_recovery_bank=args.record_recovery_bank,board=board)
        results.extend(rows)
        counts[seed] = count
        report = dict(phase="evaluating", physics=config["physics"][:12], results=results,
                      accepted=counts, ticks=args.ticks, fork_ms=args.fork*10, selected_cases=args.case,
                      settling=args.settling)
        save_json(args.out/"progress.json", report)
        for row in rows:
            print(seed, row["name"], row["strict_low100"], row["strict_high120"],
                  row["strict_high_max"], row["max_stand"], flush=True)
    save_json(args.out/"progress.json", dict(report, phase="finished"))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
