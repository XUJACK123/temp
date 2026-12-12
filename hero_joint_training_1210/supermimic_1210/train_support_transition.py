"""Tune the full approaching policy while preserving the two verified control endpoints."""

from copy import deepcopy
from functools import partial
import math
from pathlib import Path

import torch

from hero_grounded_wm import model_state
from train_hero_fold_1207 import digest
from train_hero_grounded_cycle import GroundedRise, load_grounded_policy
from train_support_campaign import WORLDS, load_residual
from train_support_capture import MIX, CaptureReward, capture_curriculum
from train_support_handoff import HandoffEnv, StandingHandoff, audit_handoff
from train_support_reward_ab import AUTHORITY, BLEND_TICKS, Residual, blend_support, still_live
from train_support_sync import train, training_arguments


REVIEW_SEEDS = (514101, 514103, 514107, 514109)
DIVERSE_REVIEW_SEEDS = (515101, 515103, 515107, 515109)
ROOM = (.36, .38, .61, .36, .38, .72)
STD = .065
PPO_LR = 3.e-5
PREFIT_WEIGHTS = {"low_demo":.75, "extended_demo":.65, "anchor":.8, "learner_recovery":.75, "preparation":1.0}
PPO_WEIGHTS = {"low_demo":.32, "extended_demo":.30, "anchor":.32, "learner_recovery":.40, "preparation":.50}


def projection(proposed, base, state, early=0.):
    height = state[..., 3:4]*.10
    extension = ((height-.025)/.055).clamp(0., 1.)
    extension = extension + (1.-extension)*early
    radius = AUTHORITY + (proposed.new_tensor(ROOM)-AUTHORITY)*extension
    return (proposed-base).clamp(-radius, radius)


def preparation_scale(state, live, start_ms):
    if start_ms is None:
        return state[:, :1].new_zeros((len(state),1))
    age = state[:, -1]*1000.
    rise = ((age-start_ms)/30.).clamp(0.,1.)
    exit_time = ((1020.-age)/60.).clamp(0.,1.)
    height = ((.100-state[:, 3]*.10)/.040).clamp(0.,1.)
    tilt = ((.62-state[:,8:10].abs().amax(-1))/.18).clamp(0.,1.)
    return (live*rise*exit_time*height*tilt)[:,None]


def transition_command(proposal, base, physical, blend, scale, preparation):
    fraction = torch.maximum(blend[:,None]/BLEND_TICKS, preparation)
    correction = projection(proposal, base, physical, preparation)
    return (base+fraction*scale*correction).clamp(-1.,1.)


def late_load_cost(state, previous_height, valid):
    height = state[:,3]*.10
    load = state[:,:2]
    total = load.sum(dim=1)
    weak = load.amin(dim=1)
    share = weak/total.clamp_min(.01)
    speed = (height-previous_height)*100.
    ramp = ((height-.080)/.028).clamp(0.,1.)
    margin = ((.32-share)/.17).clamp(0.,1.)
    overspeed = ((speed-.18)/.45).clamp(0.,1.)
    supported = ((weak>=.12) & (total>=.55) & (state[:,4:6].amax(1)<=.08) &
                 (state[:,6:8].amax(1)<.5))
    return valid*supported*ramp*(.0035*margin.square()+.003*margin*overspeed.square())


class LateLoadReward(CaptureReward):
    def __init__(self, env, impulse):
        super().__init__(env, impulse)
        self.previous_height = self.bridge_best.clone()
        self.height_ready = torch.zeros_like(self.previous_height,dtype=torch.bool)
        self.balance_cost_total = self.bridge_best.new_zeros(())
        self.balance_cost_ticks = self.height_ready.new_zeros((),dtype=torch.long)

    def reset(self, ids):
        super().reset(ids)
        self.height_ready[ids] = False

    def step(self, state, active, stopped):
        parts, terminal = super().step(state,active,stopped)
        cost = late_load_cost(state,self.previous_height,active & ~stopped & self.height_ready)
        self.previous_height.copy_(state[:,3]*.10)
        self.height_ready.fill_(True)
        self.balance_cost_total.add_(cost.sum())
        self.balance_cost_ticks.add_((cost>0.).sum())
        return parts, terminal-cost


class TransitionPolicy(torch.nn.Module):
    def __init__(self, body, residual):
        super().__init__()
        self.body, self.residual = body.requires_grad_(True), residual.requires_grad_(True)
        self.body.log_std.requires_grad_(False)
        self.residual.log_std.requires_grad_(False)
        self.log_std = torch.nn.Parameter(residual.log_std.new_full((6,), math.log(STD)), requires_grad=False)

    def actor(self, history, state=None):
        nominal, prediction = self.body.actor(history)
        extra = self.residual.actor(history)[0].tanh()
        action = (nominal.tanh() + AUTHORITY*extra).clamp(-.999999, .999999)
        return action.atanh(), prediction

    def value(self, history, state):
        return self.residual.value(history, state)

    def std(self):
        return self.log_std.exp()


class TransitionEnv(HandoffEnv):
    def __init__(self, factory, ref, curriculum, original, *, early_start_ms=None, late_load_balance=False, worlds=None):
        self.early_start_ms = early_start_ms
        if late_load_balance:
            self.reward_type = LateLoadReward
        super().__init__(factory,ref,curriculum,original,worlds=worlds)

    def reward_metrics(self):
        metrics = super().reward_metrics()
        if isinstance(self.reward,LateLoadReward):
            metrics.update(late_load_balance_ticks=int(self.reward.balance_cost_ticks),
                           mean_late_load_balance_cost=float(self.reward.balance_cost_total)/self.reward.samples)
        return metrics

    def update_gate(self, history):
        eligible = super().update_gate(history)
        if self.early_start_ms is None:
            return eligible
        early = preparation_scale(model_state(self), still_live(self), self.early_start_ms)
        return torch.maximum(eligible, (early[:,0]>.05).to(eligible.dtype))

    def step(self, proposal, horizon):
        physical = model_state(self)
        base = self.original.actor(self.history.flatten(1))[0].tanh()
        live = still_live(self)
        preparation = preparation_scale(physical, live, self.early_start_ms)
        command = transition_command(proposal, base, physical, self.blend, self.current_scale, preparation)
        deadline = torch.where(self.standing_start(), self.episode_target, horizon)
        active = ((self.blend>0) | (preparation[:,0]>.05)) & live
        _, ended, timeout = GroundedRise.step(self, command, deadline)
        parts, terminal = self.reward.step(model_state(self), active, ended)
        return parts.sum(-1)+terminal, ended, timeout


class EagerTransitionEnv(TransitionEnv):
    def __init__(self, factory, ref, curriculum, original, *, early_start_ms=None, late_load_balance=False, worlds=None):
        super().__init__(factory,ref,curriculum,original,early_start_ms=early_start_ms,
                         late_load_balance=late_load_balance,worlds=worlds)
        self.e.capture_contact_impulses = False


class TransitionGate:
    def __init__(self, original, *, early_start_ms=None):
        self.original = original
        self.handoff = None
        self.early_start_ms = early_start_ms

    def __call__(self, env, history, actions):
        ids = env.ids[72:]
        if self.handoff is None:
            self.handoff = StandingHandoff(ids)
            self.streak = torch.zeros_like(ids)
            self.blend = torch.zeros_like(ids)
        physical = model_state(env)[ids]
        live = still_live(env)[ids]
        self.streak, self.blend = blend_support(physical, live, self.streak, self.blend)
        scale = self.handoff.scale(physical, self.blend>0)
        base = self.original.actor(history[ids])[0].tanh()
        # The first candidate group is the saved policy using its original action timing.
        preparation = preparation_scale(physical, live & (ids>=108), self.early_start_ms)
        actions[ids] = transition_command(actions[ids], base, physical, self.blend, scale, preparation)
        return actions


def checkpoint_loader(path, config):
    stored = torch.load(path, weights_only=True, map_location="cuda")
    if stored["physics"] != config["physics"]:
        raise ValueError("Transition checkpoints require the current frozen plant")
    policy_is_full = "body.log_std" in stored["model"]
    parent = load_grounded_policy(config).eval()
    if not policy_is_full:
        residual, _ = load_residual(path, config["physics"])
        return TransitionPolicy(parent, residual)
    model = TransitionPolicy(parent, Residual().cuda().eval())
    model.load_state_dict(stored["model"], strict=True)
    return model


@torch.no_grad()
def examples(args, policy):
    config = torch.load(args.checkpoint, weights_only=True, map_location="cuda")
    physics = config["physics"]
    original = load_grounded_policy(config).eval()
    local = torch.load(args.guide / "lessons.pt", weights_only=True, map_location="cuda")
    longer = torch.load(args.long_demo, weights_only=True, map_location="cuda")
    if local["physics"] != physics or longer["physics"] != physics:
        raise ValueError("Action examples must match this MuJoCo model")
    history = local["history"]
    local_action = (original.actor(history)[0].tanh()+AUTHORITY*local["action"]).clamp(-1., 1.)
    standing_h, standing_u = [], []
    seen = set()
    for row in longer["labels"]:
        m = row["metrics"]
        if m["feedback"] not in ("extended_055", "extended_078") or m["policy_stand_ms"] < 1000:
            continue
        h, u = row["history"].float(), row["actions"].float()
        age = h[:, -1]*3000.
        valid = (age>=780.) & (age<m["handoff_ms"])
        standing_h.append(h[valid])
        standing_u.append(u[valid])
        seen.add((row["seed"], row["case"]))
    new_cases, prepare_h, prepare_u = {}, [], []
    if args.closed_loop_demo:
        archive = torch.load(args.closed_loop_demo, weights_only=True, map_location="cuda")
        if archive["physics"] != physics:
            raise ValueError("The new seated feedback replays use different physics")
        for row in archive["labels"]:
            m = row["metrics"]
            mother = row["seed"], row["case"]
            if m["high_ms"] < 120 or m["first_low_ms"] is None:
                continue
            quality = m["stand_ms"], m["high_ms"], m["low_ms"]
            if mother not in new_cases or quality > new_cases[mother][0]:
                new_cases[mother] = quality, row
        for mother, (_, row) in sorted(new_cases.items()):
            m = row["metrics"]
            h, u = row["history"].float(), row["actions"].float()
            time_ms = h[:,-1]*3000.
            begin = max(row["handoff_ms"], m["first_low_ms"]+20)
            earliest_high = m["first_high_ms"] or begin+300.
            end = min(2820., earliest_high+850.)
            usable = (time_ms>=begin) & (time_ms<=end)
            if args.prepare_early_ms is not None and m["stand_ms"]>=1000:
                preparation = (time_ms>=max(args.prepare_early_ms+10,row["handoff_ms"])-.01) & (time_ms<=960.)
                if bool(preparation.any()):
                    prepare_h.append(h[preparation])
                    prepare_u.append(u[preparation])
            if bool(usable.any()):
                standing_h.append(h[usable])
                standing_u.append(u[usable])
                seen.add(mother)
    demonstration = torch.cat(standing_h), torch.cat(standing_u)

    snapshot = torch.load(args.starts, weights_only=True, map_location="cuda")
    stable = [row["state"]["history"].flatten() for row in snapshot["starts"] if row["event"]["phase"] == "standing"]
    anchor_h = torch.cat((torch.stack(stable), local["keep_history"], history[:64]))
    anchor_u = policy.actor(anchor_h)[0].tanh()
    d = demonstration[1]-original.actor(demonstration[0])[0].tanh()
    ceiling = d.new_tensor(ROOM)
    audit = dict(early_frames=len(history), extended_demo_frames=len(d), distinct_extended_initial_states=len(seen),
                 new_closed_loop_cases=[dict(seed=key[0], case=key[1], stand_ms=quality[0], high_ms=quality[1])
                                        for key, (quality, _) in new_cases.items() if key in seen],
                 anchor_frames=len(anchor_h), unreachable_at_fixed_018=int((d.abs().amax(-1)>.18).sum()),
                 within_ceiling=int((d.abs()<=ceiling).all(dim=-1).sum()),
                 per_axis_p90_delta=torch.quantile(d.abs(), .90, dim=0).tolist())
    data = dict(low_demo=(history, local_action), extended_demo=demonstration, anchor=(anchor_h, anchor_u))
    if args.recovery_demo:
        archive = torch.load(args.recovery_demo, weights_only=True, map_location="cuda")
        if archive["physics"] != physics:
            raise ValueError("Learner recovery replays use different physics")
        recovery_h, recovery_u, replays = [], [], []
        for row in archive["labels"]:
            metrics = row["metrics"]
            if metrics["high_ms"] < 150:
                continue
            h, u = row["history"].float(), row["actions"].float()
            if h.shape != (len(u), history.shape[1]) or u.shape != (len(h), 6):
                raise ValueError("Learner recovery observations or actions have an invalid shape")
            age = h[:, -1]*3000. - row["handoff_ms"]
            early = age <= 450.
            entry = age <= 1250.
            recovery_h.extend((h[entry], h[early]))
            recovery_u.extend((u[entry], u[early]))
            replays.append(dict(seed=row["seed"], case=row["case"], high_ms=metrics["high_ms"],
                                stand_ms=metrics["stand_ms"], frames=int(entry.sum())))
        if not replays or not any(r["frames"] for r in replays):
            raise ValueError("Learner recovery replays have no qualifying action examples")
        data["learner_recovery"] = torch.cat(recovery_h), torch.cat(recovery_u)
        audit["learner_recovery_replays"] = replays
    if args.prepare_early_ms is not None:
        if not prepare_h:
            raise ValueError("Early preparation requires verified first-phase examples with a one-second standing tail")
        data["preparation"] = torch.cat(prepare_h), torch.cat(prepare_u)
        audit["preparation_examples"] = dict(trajectories=len(prepare_h), frames=len(data["preparation"][0]),
                                             opens_ms=args.prepare_early_ms)
    return data, audit


def supervision_for(data, weights):
    def supervision(actor):
        losses = []
        for name, (history, action) in data.items():
            ids = torch.randint(len(history), (96,), device=history.device)
            losses.append(weights[name]*(actor.actor(history[ids])[0].tanh()-action[ids]).square().mean())
        return sum(losses)
    return supervision


def prefit(actor, data):
    fit = supervision_for(data, PREFIT_WEIGHTS)
    optimizer = torch.optim.Adam((par for par in actor.parameters() if par.requires_grad), lr=8.e-5)

    @torch.no_grad()
    def measure():
        return {name:float((actor.actor(h)[0].tanh()-u).square().mean().sqrt()) for name,(h,u) in data.items()}

    start = measure()
    result = start
    def score(errors):
        return sum(PREFIT_WEIGHTS[name]*value for name, value in errors.items() if name != "anchor")

    best = score(start)
    selected = 0
    picked = deepcopy(actor.state_dict())
    for step in range(1, 513):
        error = fit(actor)
        optimizer.zero_grad(set_to_none=True)
        error.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.)
        optimizer.step()
        if step%32==0:
            current = measure()
            current_score = score(current)
            if current["anchor"] <= .105 and current_score < best:
                best, result, selected = current_score, current, step
                picked = deepcopy(actor.state_dict())
    actor.load_state_dict(picked, strict=True)
    return dict(before=start, after=result, accepted_step=selected)


def add_verified_starts(args, physics):
    source = torch.load(args.starts, weights_only=True, map_location="cpu")
    if source["physics"] != physics:
        raise ValueError("The original curriculum uses different physics")
    starts = source["starts"]
    keys = starts[0]["state"].keys()
    before = len(starts)
    supported_mothers = set()
    capture_bins = set()
    for file in sorted(args.teacher_bank_root.glob("seed_*/closed_*/transition_bank.pt")):
        row = torch.load(file, weights_only=True, map_location="cpu")
        if row["physics"] != physics:
            raise ValueError(f"Teacher start data uses different physics: {file}")
        seed = int(file.parent.parent.name.removeprefix("seed_"))
        for case in row["ids"].unique().tolist():
            for lo, hi in ((.035, .055), (.055, .075), (.075, .097)):
                key = seed, case, lo
                if key in capture_bins:
                    continue
                ids = torch.nonzero((row["ids"]==case) & (row["height"]>=lo) & (row["height"]<hi)).flatten()
                if not len(ids):
                    continue
                i = int(ids[(row["height"][ids]-(lo+hi)/2).abs().argmin()])
                starts.append(dict(event=dict(phase="pre_loss", seat=int(row["seat"][i])+1,
                                              seed=seed, case=case, height_mm=float(row["height"][i])*1000.),
                                   state={name: row["bank"][name][i] for name in keys},
                                   progress=dict(elapsed=row["tick"][i].long()),
                                   blend=torch.tensor(3), streak=torch.tensor(3)))
                capture_bins.add(key)
                supported_mothers.add((seed, case))
    target = args.out.with_name(args.out.name+"_starts.pt")
    torch.save(dict(physics=physics, starts=starts), target)
    args.starts = target
    return dict(states=len(starts)-before, cases=len(supported_mothers))


def audit_preparation(audit, start_ms):
    state = torch.zeros(7, 39)
    state[:, 3] = .35
    state[:, -1] = torch.tensor([start_ms-10,start_ms+10,start_ms+35,1050,900,900,900])*.001
    state[4,3] = 1.6
    state[5,9] = .65
    live = torch.tensor([True,True,True,True,True,True,False])
    scale = preparation_scale(state,live,start_ms)
    base = torch.zeros((len(state),6))
    actions = transition_command(torch.ones_like(base),base,state,torch.zeros(len(state)),torch.ones_like(scale),scale)
    checks = dict(preparation_keeps_prefix=float(scale[0,0])==0.,
                  preparation_enters_smoothly=0.<float(scale[1,0])<float(scale[2,0]) and float(scale[2,0])>.99,
                  preparation_excludes_late_high_tilted_and_inactive=bool((actions[[3,4,5,6]]==0.).all()),
                  preparation_stays_within_command_room=bool((actions.abs()<=actions.new_tensor(ROOM)+1.e-6).all()))
    audit["checks"].update(checks)
    audit["preparation_cases"] = scale.flatten().tolist()
    audit["passed"] &= all(checks.values())


def audit_late_load(audit):
    state = torch.zeros(8,39)
    state[:,3] = 1.30
    state[:2,:2] = torch.tensor([.51,.49])
    state[2:,:2] = torch.tensor([.98,.30])
    state[4,:2] = state[4,:2].flip(0)
    state[5,3] = .40
    state[6,1] = .04
    previous = torch.tensor([.129,.121,.129,.121,.121,.034,.121,.121])
    valid = torch.ones(len(state),dtype=torch.bool)
    valid[-1] = False
    cost = late_load_cost(state,previous,valid)
    checks = dict(late_balance_ignores_balanced_contact=bool((cost[:2]==0.).all()),
                  late_balance_penalizes_loading_bias_before_wheel_off=0.<float(cost[2])<float(cost[3]),
                  late_balance_is_symmetric=float(cost[3])==float(cost[4]),
                  late_balance_excludes_low_lost_and_inactive=bool((cost[5:]==0.).all()),
                  late_balance_stays_bounded=float(cost.max())<=.0065)
    audit["checks"].update(checks)
    audit["late_load_balance_cases"] = cost.tolist()
    audit["passed"] &= all(checks.values())


def main():
    cli = training_arguments()
    for name in ("previous", "guide", "long-demo"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--closed-loop-demo", type=Path)
    cli.add_argument("--recovery-demo", type=Path)
    cli.add_argument("--review-seed", action="append", type=int)
    cli.add_argument("--prepare-early-ms", type=int)
    cli.add_argument("--late-load-balance", action="store_true")
    cli.add_argument("--teacher-bank-root", type=Path)
    cli.add_argument("--reuse-prefit", type=Path)
    cli.add_argument("--skip-prefit", action="store_true")
    cli.add_argument("--worlds", type=int, default=WORLDS)
    cli.add_argument("--max-lr", type=float, default=PPO_LR)
    cli.add_argument("--training-only", action="store_true", help="Skip paired review for a one-update runtime check")
    cli.add_argument("--eager-contact", action="store_true")
    args = cli.parse_args()
    if args.skip_prefit and args.reuse_prefit:
        cli.error("Skip prefit or load a saved prefit checkpoint")
    if args.worlds <= 0:
        cli.error("Parallel world count must be positive")
    if not math.isfinite(args.max_lr) or args.max_lr <= 0:
        cli.error("Maximum learning rate must be positive and finite")
    if args.training_only and args.seconds != 1:
        cli.error("A runtime-only check uses a one-second rollout budget")
    config = torch.load(args.checkpoint, weights_only=True, map_location="cuda")
    audit = audit_handoff(args.previous)
    if args.prepare_early_ms is not None:
        if not 600<=args.prepare_early_ms<=820 or not args.closed_loop_demo:
            cli.error("Early preparation requires a matching seated demonstration and an onset between 600 and 820 ms")
        audit_preparation(audit, args.prepare_early_ms)
    if args.late_load_balance:
        audit_late_load(audit)
    if args.teacher_bank_root:
        audit["additional_transition_starts"] = add_verified_starts(args, config["physics"])
    prior = checkpoint_loader(args.residual, config)
    data, audit["action_examples"] = examples(args, prior)
    print("transition examples", audit["action_examples"], flush=True)
    review_seeds = args.review_seed or (DIVERSE_REVIEW_SEEDS if args.closed_loop_demo else REVIEW_SEEDS)
    env_type = EagerTransitionEnv if args.eager_contact else TransitionEnv
    train(args, env_type=partial(env_type,early_start_ms=args.prepare_early_ms,
                                late_load_balance=args.late_load_balance,worlds=args.worlds),
          evaluation_gate=partial(TransitionGate, early_start_ms=args.prepare_early_ms), audit_reward=lambda: audit,
          label="transition_unfrozen", seeds=review_seeds,
          curriculum_builder=capture_curriculum,
          supervision=supervision_for(data, PPO_WEIGHTS),
          initializer=None if args.skip_prefit else lambda actor: prefit(actor,data),
          reuse_prefit=args.reuse_prefit, rolling=args.eager_contact,training_only=args.training_only,
          policy_loader=checkpoint_loader, exploration_std=STD, normalized_command_noise=True,
          max_lr=args.max_lr, min_lr=min(2.e-6,args.max_lr),
          reward_settings=dict(mix=MIX, approach_room=ROOM, action_authority=AUTHORITY, worlds=args.worlds,
                               noise_normalized_command=STD, handoff_confirmation_ticks=3,
                               eager_contact=args.eager_contact,
                               preparation_start_ms=args.prepare_early_ms,
                               late_load_balance=args.late_load_balance,
                               skipped_prefit=args.skip_prefit,
                               maximum_learning_rate=args.max_lr,
                               optimization_scope=("transition policy with early preparation; fixed startup and stable-standing reference"
                                                   if args.prepare_early_ms is not None else
                                                   "transition policy; fixed seated and stable-standing reference"),
                               residual_start_sha=digest(args.residual)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
