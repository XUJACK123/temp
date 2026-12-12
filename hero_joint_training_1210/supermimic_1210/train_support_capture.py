"""Bridge supported ascent to standing using restored physical states and capture credit."""

import math
from pathlib import Path

import torch

from hero_grounded_wm import model_state
from train_hero_fold_1207 import digest
from train_support_campaign import stack_curriculum
from train_support_guided import lesson_loss
from train_support_pitch import PitchEnv, PitchReward, audit_reward
from train_support_sync import train, training_arguments
from train_support_unload import HOLD_REDUCTION, LOSS_MAX, SYNC_EARLY, SYNC_TAIL, TREND_MAX, unit


MIX = [.50, .15, .15, .20]
REVIEW_SEEDS = (512101, 512103, 512107, 512109)
STANDING_MIN_M = .118
CAPTURE_WINDOW = 360
TRANSFER_HOLD_SCALE = .60
BRIDGE_CAP = .001
SETTLE_CAP = .003


def capture_quality(state, standing, valid):
    height = state[..., 3]*.10
    gap = state[..., 4:6].amax(-1)*.10
    weak = unit((state[..., :2].amin(-1)-.08)/.10)
    combined = unit((state[..., :2].sum(-1)-.45)/.20)
    grounded = torch.minimum(weak, combined)*unit((.010-gap)/.006)*valid
    rate = state[..., 13:15].abs().amax(-1)*10.
    tilt = state[..., 8:10].abs().amax(-1)
    rise_speed = state[..., 12].abs()

    bridge = (grounded * unit((height-.075)/max(.03, standing-.088))
              * unit((standing+.065-height)/.040) * unit((math.radians(27.)-tilt)/math.radians(17.))
              * unit((5.-rate)/4.) * unit((.9-rise_speed)/.58))
    settled = (grounded * unit((.045-(height-standing).abs())/.020)
               * unit((math.radians(15.)-tilt)/math.radians(7.)) * unit((1.50-rate)/1.)
               * unit((.32-rise_speed)/.22))
    return bridge, settled


class CaptureReward(PitchReward):
    def __init__(self, env, impulse):
        super().__init__(env, impulse)
        self.target = float(env.e.height)
        self.bridge_best = env.e.qpos.new_zeros(env.n)
        self.settle_run = self.bridge_best.clone()
        self.settle_best = self.bridge_best.clone()
        self.capture_totals = env.e.qpos.new_zeros(2)
        self.capture_frames = env.ids.new_zeros(2)

    def reset(self, ids):
        super().reset(ids)
        self.bridge_best[ids] = 0.
        self.settle_run[ids] = 0.
        self.settle_best[ids] = 0.

    def shape_hold(self, state, valid, parts, hold_weight):
        return TRANSFER_HOLD_SCALE * super().shape_hold(state, valid, parts, hold_weight)

    def extra_support_credit(self, state, valid):
        bridge, settle = capture_quality(state, self.target, valid)
        high = torch.maximum(self.bridge_best, bridge)
        # Incremental progress and one continuous best streak prevent cycling for repeated bonus.
        approach_credit = BRIDGE_CAP * unit(8.*(high-self.bridge_best))
        self.bridge_best.copy_(high)
        self.settle_run.copy_(torch.where(settle>.12, (self.settle_run+settle).clamp_max(100.), 0.))
        record = torch.maximum(self.settle_best, self.settle_run)
        settled_credit = SETTLE_CAP * (record-self.settle_best)
        self.settle_best.copy_(record)
        total = torch.stack((approach_credit, settled_credit), dim=-1)
        self.capture_totals.add_(total.sum(0))
        self.capture_frames.add_((total>0.).sum(0))
        return approach_credit + settled_credit


class CaptureEnv(PitchEnv):
    reward_type = CaptureReward

    def standing_start(self):
        return self.from_preload & self.preload[0]["campaign_is_standing"][self.preload_index]

    def reset(self, ids):
        super().reset(ids)
        if self.streak is not None:
            stand_ids = ids[self.standing_start()[ids]]
            self.episode_target[stand_ids] = self.elapsed[stand_ids] + CAPTURE_WINDOW

    def step(self, action, horizon):
        deadline = torch.where(self.standing_start(), self.episode_target, horizon)
        return super().step(action, deadline)

    def sampled_phase(self):
        return torch.where(self.standing_start(), 3, super().sampled_phase())

    def reward_metrics(self):
        bridge, settled = (self.reward.capture_totals/self.reward.samples).tolist()
        bridge_frames, settle_frames = self.reward.capture_frames.tolist()
        return dict(**super().reward_metrics(), mean_bridge_credit=bridge, mean_settled_credit=settled,
                    bridge_frames=bridge_frames, settled_frames=settle_frames)


def restored_bank(args, physics):
    transition = torch.load(args.starts, map_location="cpu", weights_only=True)
    standing = torch.load(args.standing_bank, map_location="cpu", weights_only=True)
    if transition["physics"] != physics or standing["physics"] != physics:
        raise ValueError("Both matched-state sources must share the frozen Hero model")
    labels = transition["starts"]
    keys = labels[0]["state"].keys()
    choose = torch.nonzero((standing["height"] >= STANDING_MIN_M) & (standing["height"] <= .160) &
                           (standing["bank"]["sim.phase"] > 0)).flatten()
    if not len(choose):
        raise ValueError("No active standing snapshots in the requested height band")
    # Cover the entire height range with a compact set rather than oversampling one rollout.
    order = choose[standing["height"][choose].argsort()]
    subset = order[torch.linspace(0, len(order)-1, min(len(order), 60)).round().long()]
    for i in subset.tolist():
        raw_seat = int(standing["seat"][i])
        labels.append(dict(event=dict(phase="standing", seat=raw_seat+1 if raw_seat>=0 else 1,
                                      source_index=i, height_mm=float(standing["height"][i])*1000),
                           state={k: standing["bank"][k][i] for k in keys},
                           progress=dict(elapsed=standing["tick"][i].long()),
                           blend=torch.tensor(4), streak=torch.tensor(3)))
    filename = args.out.with_name(args.out.name + "_starts.pt")
    torch.save(dict(physics=physics, starts=labels), filename)
    return filename, dict(available=len(choose), retained=len(subset),
                          height_mm=[float(standing["height"][subset].amin())*1000,
                                     float(standing["height"][subset].amax())*1000])


def capture_curriculum(starts):
    pools = [[row for row in starts if row["event"]["phase"] == phase] for phase in ("low", "pre_loss", "standing")]
    weights = (3, 3, 4)
    groups = max((len(pool)+weight-1)//weight for pool, weight in zip(pools, weights, strict=True))
    rows = [pool[(group*weight+i)%len(pool)] for group in range(groups)
            for pool, weight in zip(pools, weights, strict=True) for i in range(weight)]
    bank, times = stack_curriculum(rows)
    bank["campaign_is_standing"] = torch.tensor([row["event"]["phase"] == "standing" for row in rows], device=times.device)
    return bank, times


def audit_capture(previous):
    audit = audit_reward(previous)
    examples = torch.zeros((6, 15))
    examples[:, :2] = .50
    examples[:, 3] = torch.tensor([.95, 1.55, 1.55, 1.55, 1.55, 1.55])
    examples[2, 14] = .7
    examples[3, 0] = .01
    examples[4, 6] = 1.
    examples[5, 12] = .85
    valid = examples[:, 6:8].amax(-1) < .5
    bridge, settled = capture_quality(examples, .156, valid)
    checks = dict(target_still_outscores_transit=bridge[1]>bridge[0] and settled[1]>.9 and settled[0]==0.,
                  unstable_and_unsupported_states_not_credited=bool((settled[2:]==0.).all()),
                  positive_per_tick_cap=TRANSFER_HOLD_SCALE*.010 + BRIDGE_CAP + SETTLE_CAP <= .010+1e-8)
    audit["capture_cases"] = dict(zip(("transit_95mm", "settled_155mm", "pitching", "single_wheel", "belly_contact", "rapid_rise"),
                                      zip(bridge.tolist(), settled.tolist(), strict=True), strict=True))
    audit["checks"].update({key: bool(value) for key, value in checks.items()})
    audit["passed"] = all(audit["checks"].values())
    return audit


def main():
    parser = training_arguments()
    parser.add_argument("--standing-bank", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--guide", type=Path, required=True)
    args = parser.parse_args()
    config = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    lesson = torch.load(args.guide / "lessons.pt", map_location="cuda", weights_only=True)
    if lesson["physics"] != config["physics"]:
        raise ValueError("The existing correction lessons use different physics")
    audit = audit_capture(args.previous)
    args.starts, audit["standing_snapshots"] = restored_bank(args, config["physics"])
    train(args, env_type=CaptureEnv, audit_reward=lambda: audit, label="standing_capture", seeds=REVIEW_SEEDS,
          curriculum_builder=capture_curriculum, supervision=lesson_loss(lesson, .45, .18),
          reward_settings=dict(mix=MIX, standing_window_steps=CAPTURE_WINDOW, capture_bonus_max=SETTLE_CAP,
                               transfer_hold_scale=TRANSFER_HOLD_SCALE, bridge_bonus_max=BRIDGE_CAP,
                               sync_max=SYNC_EARLY+SYNC_TAIL, sync_full_mm=170., trend_cap=TREND_MAX,
                               extra_loss_cap=LOSS_MAX, max_hold_reduction=HOLD_REDUCTION,
                               residual_start_sha=digest(args.residual)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
