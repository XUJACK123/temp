"""Preserve the standing controller as the chassis enters its measured capture region."""

import math
from pathlib import Path

import torch

from hero_grounded_wm import model_state
from train_hero_fold_1207 import digest
from train_support_capture import (BRIDGE_CAP, CAPTURE_WINDOW, MIX, SETTLE_CAP, TRANSFER_HOLD_SCALE,
                                   CaptureEnv, audit_capture, capture_curriculum, restored_bank)
from train_support_guided import lesson_loss
from train_support_reward_ab import EvaluationGate
from train_support_sync import train, training_arguments
from train_support_unload import HOLD_REDUCTION, LOSS_MAX, SYNC_EARLY, SYNC_TAIL, TREND_MAX, unit


REVIEW_SEEDS = (513101, 513103, 513107, 513109)
MIN_STANDING_SCALE = .25
CONFIRM_TICKS = 3


def handoff_readiness(state):
    height = state[..., 3]*.10
    weak = state[..., :2].amin(-1)
    load = state[..., :2].sum(-1)
    rates = state[..., 13:15].abs().amax(-1)*10.
    tilt = state[..., 8:10].abs().amax(-1)
    gap = state[..., 4:6].amax(-1)*.10
    clear = state[..., 6:8].amax(-1)<.5
    height_gate = unit((height-.110)/.028) * unit((.208-height)/.030)
    support_gate = torch.minimum(unit((weak-.08)/.10), unit((load-.45)/.25))
    pose_gate = unit((math.radians(17.)-tilt)/math.radians(9.)) * unit((2.3-rates)/1.5)
    standing_head = unit((state[..., -1]- .95)/.10)
    return height_gate * support_gate * pose_gate * unit((.010-gap)/.006) * clear * standing_head


def handoff_scale(state):
    return (1.-(1.-MIN_STANDING_SCALE)*handoff_readiness(state))[...,None]


class StandingHandoff:
    def __init__(self, ids):
        self.confirmation = torch.zeros_like(ids)
        self.latched = torch.zeros_like(ids, dtype=torch.bool)

    def reset(self, ids):
        self.confirmation[ids] = 0
        self.latched[ids] = False

    def scale(self, state, live):
        readiness = handoff_readiness(state)
        self.confirmation.copy_(torch.where(live & (readiness>=.90), self.confirmation+1, 0))
        remains_recoverable = ((state[:, 3]>=1.20) & (state[:, :2].amin(-1)>=.055) & (state[:, :2].sum(-1)>=.42) &
                               (state[:, 4:6].amax(-1)<=.10) & (state[:, 6:8].amax(-1)<.5) &
                               (state[:, 8:10].abs().amax(-1)<=.25) & (state[:, 13:15].abs().amax(-1)<=.27) & live)
        self.latched.copy_((self.latched & remains_recoverable) | (self.confirmation>=CONFIRM_TICKS))
        gradual = 1.-(1.-MIN_STANDING_SCALE)*readiness
        return torch.where(self.latched, 0., gradual)[:,None]


class HandoffEnv(CaptureEnv):
    def __init__(self, factory, ref, curriculum, original, *, worlds=None):
        self.handoff = None
        super().__init__(factory,ref,curriculum,original,worlds=worlds)
        self.handoff = StandingHandoff(self.ids)
        self.current_scale = self.e.drive.new_ones((self.n, 1))
        self.handoff_frames = self.ids.new_zeros(())

    def reset(self, ids):
        super().reset(ids)
        if self.handoff is not None:
            self.handoff.reset(ids)
            self.current_scale[ids] = 1.

    def update_gate(self, history):
        eligible = super().update_gate(history)
        self.current_scale.copy_(self.handoff.scale(model_state(self), eligible > 0))
        self.handoff_frames.add_(self.handoff.latched.sum())
        return eligible * (self.current_scale[:, 0] > .05)

    def correction_scale(self):
        return self.current_scale

    def reward_metrics(self):
        return dict(**super().reward_metrics(), handed_off_frames=int(self.handoff_frames))


class HandoffGate(EvaluationGate):
    def __init__(self, original):
        super().__init__(original)
        self.handoff = None

    def correction_scale(self, env, ids):
        if self.handoff is None:
            self.handoff = StandingHandoff(ids)
        scales = self.handoff.scale(model_state(env)[ids], self.blend > 0)
        scales[:36] = 1.  # Starting checkpoint keeps its original action mapping.
        return scales


def audit_handoff(previous):
    audit = audit_capture(previous)
    cases = torch.zeros((6, 39))
    cases[:, :2] = .50
    cases[:, -1] = 1.40
    cases[:, 3] = torch.tensor([.080, .155, .155, .155, .155, .115])*10.
    cases[2, 14] = .50
    cases[3, 0] = .0
    cases[4, 6] = 1.
    scales = handoff_scale(cases).flatten()
    audit["handoff_cases"] = dict(zip(("transition", "standing", "fast_pitch", "one_wheel", "body_contact",
                                         "start_of_handoff"), scales.tolist(), strict=True))
    decision = StandingHandoff(torch.arange(len(cases)))
    live = torch.ones_like(decision.latched)
    for _ in range(CONFIRM_TICKS):
        confirmed = decision.scale(cases, live).flatten()
    cases[1, 0] = 0.
    released = decision.scale(cases, live).flatten()
    audit["checks"].update(keeps_full_transition_and_recovery=bool((scales[[0,2,3,4]] == 1.).all()),
                           yields_to_standing=abs(float(scales[1])-MIN_STANDING_SCALE)<1e-6,
                           hands_off_after_confirmation=float(confirmed[1]) == 0.,
                           releases_after_loss=float(released[1]) == 1.,
                           gradual_handoff=float(scales[1])<float(scales[-1])<1.)
    audit["passed"] = all(audit["checks"].values())
    return audit


def main():
    parser = training_arguments()
    parser.add_argument("--standing-bank", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--guide", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--prepared", type=Path)
    args = parser.parse_args()
    config = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    audit = audit_handoff(args.previous)
    if not audit["passed"]:
        raise ValueError(f"Standing handoff audit failed: {audit['checks']}")
    if args.prepared is None:
        args.starts, audit["standing_snapshots"] = restored_bank(args, config["physics"])
    else:
        args.starts = args.prepared
    if args.prepare:
        print(audit["handoff_cases"], audit.get("standing_snapshots"), args.starts, flush=True)
        return
    lesson = torch.load(args.guide / "lessons.pt", map_location="cuda", weights_only=True)
    if lesson["physics"] != config["physics"]:
        raise ValueError("The correction examples use different physics")
    train(args, env_type=HandoffEnv, audit_reward=lambda: audit, label="handoff", seeds=REVIEW_SEEDS,
          curriculum_builder=capture_curriculum, supervision=lesson_loss(lesson, .45, .18), evaluation_gate=HandoffGate,
          reward_settings=dict(mix=MIX, standing_window_steps=CAPTURE_WINDOW, capture_bonus_max=SETTLE_CAP,
                               transfer_hold_scale=TRANSFER_HOLD_SCALE, bridge_bonus_max=BRIDGE_CAP,
                               sync_max=SYNC_EARLY+SYNC_TAIL, sync_full_mm=170., trend_cap=TREND_MAX,
                               extra_loss_cap=LOSS_MAX, max_hold_reduction=HOLD_REDUCTION,
                               prehandoff_residual_min_scale=MIN_STANDING_SCALE, handoff_confirmation_ticks=CONFIRM_TICKS,
                               residual_start_sha=digest(args.residual)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
