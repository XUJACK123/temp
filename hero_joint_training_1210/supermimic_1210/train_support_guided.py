"""Find repeatable loaded corrections, then train the residual with PPO and action examples."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

import torch

from hero_grounded_wm import model_state
from probe_hero_grounded_handoff import configure
from train_hero_fold_1207 import digest, ref_data, setup
from train_hero_grounded_cycle import GroundedRise, load_grounded_policy
from train_pure_rl import save_json
from train_support_campaign import load_residual, make_curriculum
from train_support_pitch import MIX, PitchEnv, audit_reward
from train_support_reward_ab import AUTHORITY, BLEND_TICKS, blend_support, still_live
from train_support_sync import train, training_arguments
from train_support_unload import HOLD_REDUCTION, LOSS_MAX, SYNC_EARLY, SYNC_TAIL, TREND_MAX
from warp_support_reward import dual_support


TICKS = 32
BRANCHES = 48
PIECES = 4
REVIEW_SEEDS = (510101, 510103, 510107, 510109)
PREFIT_SEEDS = (511101, 511103, 511107, 511109)
GUIDE_WEIGHT = .16
KEEP_WEIGHT = .04


def simulate(factory, ref, config, original, residual, starts, plans, seed, record=False):
    worlds, branches, _, _ = plans.shape
    env = GroundedRise(factory, worlds*branches, seed, ref)
    try:
        configure(env, config)
        env.e.gyro_noise = 0.
        take = env.ids // branches
        bank = {key: torch.stack([row["state"][key] for row in starts]) for key in starts[0]["state"]}
        env.restore(env.ids, bank, take)
        for key in starts[0]["progress"]:
            getattr(env, key).copy_(torch.stack([row["progress"][key] for row in starts])[take])
        env.seat[:] = env.ids.new_tensor([row["event"]["seat"]-1 for row in starts])[take]
        env.init_geometry()
        blend = torch.stack([row["blend"] for row in starts])[take]
        streak = torch.stack([row["streak"] for row in starts])[take]
        plans = plans.flatten(0, 1)
        samples, histories, actions = [], [], []
        for tick in range(TICKS):
            live = still_live(env)
            if tick:
                streak, blend = blend_support(model_state(env), live, streak, blend)
            h = env.history.flatten(1)
            offset = plans[:, tick//(TICKS//PIECES)]
            base = original.actor(h)[0].tanh()
            correction = (AUTHORITY*residual.actor(h)[0].tanh()+offset).clamp(-AUTHORITY, AUTHORITY)
            command = (base + (blend.float()/BLEND_TICKS)[:, None]*correction).clamp(-1., 1.)
            if record:
                histories.append(h.clone())
                actions.append((correction/AUTHORITY).clone())
            env.step(command, 1500)
            s = model_state(env)
            samples.append(torch.column_stack((s[:, :10], s[:, 12:15], still_live(env), env.reason)))
        trace = torch.stack(samples, dim=1).reshape(worlds, branches, TICKS, -1)
        if not record:
            return trace, None, None
        return (trace, torch.stack(histories, dim=1).reshape(worlds, branches, TICKS, -1),
                torch.stack(actions, dim=1).reshape(worlds, branches, TICKS, -1))
    finally:
        env.e.close()


def metrics(trace):
    live = trace[..., 13] > 0
    left_ground = ((trace[..., :2] < .06) & (trace[..., 4:6] > .08)).any(-1)
    loaded = live & ~left_ground.cummax(-1).values & dual_support(trace)
    height = 100.*trace[..., 3]
    angle = trace[..., 9].abs()
    rate = 10.*trace[..., 12].abs()
    high = loaded & (height >= 80.)
    controlled = high & (angle <= .175) & (rate <= 2.)
    best = torch.zeros_like(height[..., 0])
    run = torch.zeros_like(best)
    for mask in high.unbind(-1):
        run = (run+1.)*mask
        best = torch.maximum(run, best)
    peak = (height*loaded).amax(-1)
    longest = (best-1.).clamp_min(0.)*10.
    samples = high.sum(-1)
    good = controlled.sum(-1)
    carry_ticks = (loaded & (height>=35.)).sum(-1)
    mean_pitch = (torch.where(high, (angle+.03*rate), 0.).sum(-1) / samples.clamp_min(1)).rad2deg()
    rank = longest + 6.*samples + 12.*good + .55*peak.clamp_max(160.) + 2.*carry_ticks - .20*mean_pitch
    return longest, peak, good, carry_ticks, rank


def first_plans(starts, device):
    generator = torch.Generator(device=device).manual_seed(510001)
    plans = torch.randn((len(starts), BRANCHES, PIECES, 6), generator=generator, device=device)*.079
    plans *= plans.new_tensor([1., 1., .7, 1., 1., .7])
    hip = plans.new_tensor([1., 0., 0., -1., 0., 0.])
    knee = plans.new_tensor([0., 1., 0., 0., -1., 0.])
    wheel = plans.new_tensor([0., 0., 1., 0., 0., -1.])
    plans[:, :2] = 0.
    plans[:, 2:8] = 0.
    plans[:, 2, 0] = -.12*knee
    plans[:, 3, :2] = -.12*knee
    plans[:, 4, 0] = -.12*(hip+knee)
    plans[:, 5, :2] = -.12*(hip+knee)
    plans[:, 6, 0] = -.12*knee + .09*wheel
    plans[:, 7, 0] = -.12*knee - .09*wheel
    plans[:, 8:24, 0] -= .075*knee
    return plans.clamp(-.18, .18), generator


def pick(plans, candidates):
    index = candidates[..., None, None].expand(-1, -1, PIECES, 6)
    return plans.gather(1, index)


@torch.inference_mode()
def mine(args):
    config = torch.load(args.checkpoint, map_location="cuda", weights_only=True)
    source = torch.load(args.starts, map_location="cuda", weights_only=True)
    plant = args.root / "motor_envelope_1208/candidate_frozen"
    physics = digest(plant / "wheel_plant.json")
    if config["physics"] != physics or source["physics"] != physics:
        raise ValueError("The teacher snapshots must share the active plant")
    args.out.mkdir(parents=True, exist_ok=True)
    factory = setup(plant, args.out)
    ref = ref_data(args.root / "calibration", "held")
    original = load_grounded_policy(config).eval()
    residual, _ = load_residual(args.residual, physics)
    candidates = [row for row in source["starts"] if row["event"]["phase"] == args.phase]
    records, labels, keep = [], [], []
    for start_at in range(0, len(candidates), 7):
        starts = candidates[start_at:start_at+7]
        plans, random = first_plans(starts, residual.log_std.device)
        train_env = (factory, ref, config, original, residual, starts)
        for iteration in range(3):
            trace, _, _ = simulate(*train_env, plans, 510010+start_at+iteration)
            rank = metrics(trace)[-1]
            best = pick(plans, rank[:, 2:].topk(6, dim=1).indices+2)
            if iteration < 2:
                next_options = best.repeat(1, 7, 1, 1)
                perturb = torch.randn(next_options.shape, generator=random, device=plans.device)
                next_options = (next_options + (.065 if iteration == 0 else .043)*perturb).clamp(-.18, .18)
                plans = torch.cat((plans[:, :2], best, next_options), dim=1)[:, :BRANCHES]
        tapes = torch.cat((plans[:, :2], best[:, :4].repeat_interleave(2, dim=1)), dim=1)
        trace, history, action = simulate(*train_env, tapes, 510070+start_at, record=True)
        high, peak, controlled, carry_ticks, _ = (row.cpu() for row in metrics(trace))
        for j, start in enumerate(starts):
            baseline = int(high[j, :2].max())
            reference_controlled = int(controlled[j, :2].max())
            references = [[int(high[j, lane]), round(float(peak[j, lane]), 1), int(controlled[j, lane]),
                           int(carry_ticks[j, lane])] for lane in range(2)]
            reference_height = float(peak[j, :2].max())
            reference_carry = int(carry_ticks[j, :2].max())
            usable = []
            for lane in (2, 4, 6, 8):
                duration = int(high[j, lane:lane+2].min())
                calm = int(controlled[j, lane:lane+2].min())
                height = float(peak[j, lane:lane+2].min())
                carry = int(carry_ticks[j, lane:lane+2].min())
                reaches_high = duration >= max(60, baseline+20) or (duration >= max(50, baseline) and calm >= max(3, reference_controlled+2))
                earlier_lift = (args.phase == "low" and height >= max(70., reference_height+10.) and
                                carry >= max(8, reference_carry) and duration >= max(20, baseline))
                if reaches_high or earlier_lift:
                    usable.append((duration, calm, height, carry, lane))
            chosen = max(usable, default=None)
            records.append(dict(event=start["event"], baseline=references,
                                candidates=[[int(high[j, k]), round(float(peak[j, k]), 1), int(controlled[j, k]),
                                             int(carry_ticks[j, k])] for k in range(2, 10)],
                                chosen=dict(high_ms=chosen[0], controlled_ticks=chosen[1], peak_mm=chosen[2],
                                            loading_ticks=chosen[3], lane=chosen[4]) if chosen else None))
            if chosen is not None:
                lane = chosen[4]
                # Use actions from the supported portions of each repeated branch.
                for branch in (lane, lane+1):
                    active = trace[j, branch, :, 13] > 0
                    meaningful = (tapes[j, branch].abs().amax(-1)>1.e-4).repeat_interleave(TICKS//PIECES)
                    meaningful &= active & dual_support(trace[j, branch])
                    labels.append((history[j, branch][meaningful].cpu(), action[j, branch][meaningful].cpu()))
            elif bool((trace[j, 0, :, 13]>0).any()):
                active = (trace[j, 0, :, 13]>0) & dual_support(trace[j, 0])
                keep.append((history[j, 0][active].cpu(), action[j, 0][active].cpu()))
        print("guide probe", start_at+len(starts), "of", len(candidates),
              "verified", sum(row["chosen"] is not None for row in records), flush=True)
    selected = [row for row in records if row["chosen"] is not None]
    aggregate = dict(phase=args.phase, window_ms=TICKS*10, candidates=len(candidates), verified=len(selected),
                     seats=dict(Counter(row["event"]["seat"] for row in selected)),
                     label_frames=sum(len(item[0]) for item in labels), records=records)
    save_json(args.out / "guide_audit.json", aggregate)
    if aggregate["label_frames"]:
        guide_h, guide_a = (torch.cat(tensors) for tensors in zip(*labels, strict=True))
        keep_h, keep_a = ((torch.cat(tensors) for tensors in zip(*keep, strict=True)) if keep else (guide_h[:0], guide_a[:0]))
        torch.save(dict(physics=physics, residual_sha=digest(args.residual), history=guide_h, action=guide_a,
                        keep_history=keep_h, keep_action=keep_a),
                   args.out / "lessons.pt")
    print("guide audit", {k: v for k, v in aggregate.items() if k != "records"}, flush=True)


def lesson_loss(lesson, weight=GUIDE_WEIGHT, keep_weight=KEEP_WEIGHT):
    def sample(actor, h, a):
        ids = torch.randint(len(h), (128,), device=h.device)
        return (actor.actor(h[ids])[0].tanh()-a[ids]).square().mean()

    def supervision(actor):
        loss = weight*sample(actor, lesson["history"], lesson["action"])
        if len(lesson["keep_history"]):
            loss += keep_weight*sample(actor, lesson["keep_history"], lesson["keep_action"])
        return loss
    return supervision


def prefit_residual(actor, lesson):
    """Fit contact corrections first and retain the best fit within the old-action envelope."""
    objective = lesson_loss(lesson, 1., .75)
    optimizer = torch.optim.Adam(actor.head.parameters(), lr=3.e-4)

    @torch.no_grad()
    def errors():
        def rmse(prefix):
            history, action = lesson[prefix+"history"], lesson[prefix+"action"]
            if not len(history):
                return 0.
            return float((actor.actor(history)[0].tanh()-action).square().mean().sqrt())
        return rmse(""), rmse("keep_")

    start = errors()
    best = start
    selected = 0
    weights = deepcopy(actor.head.state_dict())
    trace = []
    for step in range(1, 1025):
        loss = objective(actor)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.head.parameters(), 1.)
        optimizer.step()
        if step % 64 == 0:
            current = errors()
            trace.append(dict(step=step, guide_rmse=current[0], anchor_rmse=current[1]))
            if current[1] <= .12 and current[0] < best[0]:
                weights = deepcopy(actor.head.state_dict())
                best, selected = current, step
    actor.head.load_state_dict(weights)
    return dict(guide_rmse_before=start[0], guide_rmse_after=best[0], anchor_rmse_after=best[1],
                selected_supervised_updates=selected, considered_supervised_updates=1024, trace=trace)


def main():
    cli = training_arguments()
    cli.add_argument("--prior-run", type=Path, required=True)
    cli.add_argument("--guide", type=Path)
    cli.add_argument("--mine", action="store_true")
    cli.add_argument("--phase", choices=("low", "pre_loss"), default="pre_loss")
    cli.add_argument("--prefit", action="store_true")
    args = cli.parse_args()
    if args.mine:
        mine(args)
        return
    guide = json.loads((args.guide / "guide_audit.json").read_text(encoding="utf-8"))
    lesson = torch.load(args.guide / "lessons.pt", weights_only=True, map_location="cuda")
    config = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if lesson["physics"] != config["physics"] or lesson["residual_sha"] != digest(args.residual):
        raise ValueError("The action lessons must match the simulation and source residual")
    audit = audit_reward(args.prior_run)
    audit["demonstrations"] = {key: value for key, value in guide.items() if key != "records"}
    guide_weight, keep_weight = (.45, .18) if args.prefit else (GUIDE_WEIGHT, KEEP_WEIGHT)
    initializer = (lambda actor: prefit_residual(actor, lesson)) if args.prefit else None
    train(args, env_type=PitchEnv, audit_reward=lambda: audit, label="guided_prefit" if args.prefit else "guided",
          seeds=PREFIT_SEEDS if args.prefit else REVIEW_SEEDS, initializer=initializer,
          curriculum_builder=lambda starts: make_curriculum(starts, mix=True, late_weight=(2, 3)),
          reward_settings=dict(mix=MIX, guide_weight=guide_weight, preserve_action_weight=keep_weight,
                               supervised_prefit=args.prefit,
                               pitch_forecast_ms=30, pitch_penalty_cap=.003, pitch_hold_reduction=.75,
                               sync_max=SYNC_EARLY+SYNC_TAIL, sync_full_mm=170., trend_cap=TREND_MAX,
                               extra_loss_cap=LOSS_MAX, max_hold_reduction=HOLD_REDUCTION,
                               residual_start_sha=digest(args.residual)), supervision=lesson_loss(lesson, guide_weight, keep_weight))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
