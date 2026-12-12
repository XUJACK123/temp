"""Run a qualified tail-first checkpoint for two hours with periodic frozen reviews."""
import argparse
import gc
import json
from pathlib import Path
import time

import torch

from fudan_recover_explore import collect, update
from train_fudan_tail_first_v9 import (
    CONFIG, PARENT, PHYSICS, STARTS, TailEnv, audit_reward, digest, keeps, load_policy, prefix_bank,
    restore_prefix, review, save, save_json, setup, status,
)


REVIEW_SEEDS = (656501, 656503)
REVIEW_MINUTES = (30, 60, 90, 120)


class LongRunLiftBonus(TailEnv):
    def __init__(self, factory, worlds, seed, cfg, scale):
        super().__init__(factory,worlds,seed,cfg,True)
        self.lift_scale=scale

    def step(self, actions, horizon=None):
        reward,ended,timeout=super().step(actions,horizon)
        e=self.e
        wheel,belly,other=e._contact_values()
        loaded=(~self.done)&(e.phase>0)&~belly&~other&(wheel.amin(1)>=.12)&(wheel.sum(1)>=.55)
        lifted=loaded&(e._clearance()>=.003)&(self.sequence.times[:,1]>=0)
        return reward+self.lift_scale*lifted,ended,timeout


def qualification(path):
    result = json.loads(path.read_text())
    batches = result.get("batches", [])
    passed = result.get("qualified") and len({b["seed"] for b in batches}) == 2 and all(
        keeps(b) and b["rows"][1]["n"] == 72 and b["rows"][1]["transfer"] >= 6 and
        b["rows"][1]["lift"] >= 2 for b in batches)
    if not passed:
        raise ValueError("Long training requires two independent passing complete-seated batches")
    return result


def frozen_review(factory, parent, actor, out, minute, net, update_no, worlds):
    status(out, "evaluating", minute=minute, net_seconds=net, update=update_no, worlds=worlds)
    rows = review(factory, [parent, actor], REVIEW_SEEDS, 72, decisions_after_enable=1500)
    save_json(out / f"eval_{minute:03d}.json", dict(minute=minute, net_seconds=net, update=update_no,
                                                   batches=rows))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "checkpoint", "qualification", "parent", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--worlds", type=int, default=98304)
    parser.add_argument("--failure-policy", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(656481)
    qualified = qualification(args.qualification)
    cfg_key = qualified.get("profile", "sustain_real_transfer")
    cfg = CONFIG[cfg_key]
    prior_audit = args.qualification.parent / 'measured_stage_reward.json'
    lift_bonus = float(qualified.get('late_lift_bonus', .004 if prior_audit.is_file() else 0.))
    if tuple(map(digest, (args.parent, args.inputs / "wheel_plant.json", args.inputs / "starts.json"))) != (
            PARENT, PHYSICS, STARTS):
        raise ValueError("Physical model, seated templates or reference checkpoint changed")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if (checkpoint.get("physical"), checkpoint.get("parent")) != (PHYSICS, PARENT):
        raise ValueError("Qualified checkpoint does not match the frozen physics")
    save_json(args.out / "manifest.json", dict(checkpoint=str(args.checkpoint), sha256=digest(args.checkpoint),
              qualification=str(args.qualification), profile=cfg_key, worlds=args.worlds, net_budget_s=7200,
              review_minutes=REVIEW_MINUTES, review_seeds=REVIEW_SEEDS, physics=PHYSICS, late_lift_bonus=lift_bonus))
    net, updates = 0., 0
    try:
        with torch.cuda.stream(torch.cuda.Stream()):
            factory = setup(args.inputs, args.out)
            status(args.out, "reward_replay", net_seconds=net, update=updates, worlds=args.worlds)
            failure = args.failure_policy or args.parent.with_name("right_loss_follow.pt")
            passed = audit_reward(factory, args.out, cfg_key, args.parent, args.checkpoint,
                                  failure if failure.is_file() else None)
            if not passed:
                raise RuntimeError("Actual-trajectory reward audit rejected the long run")
            actor = load_policy(args.checkpoint)
            parent = load_policy(args.parent)
            optimizer = actor.optimizers()
            for own, previous in zip(optimizer, checkpoint["optimizers"], strict=True):
                own.load_state_dict(previous)
            del checkpoint
            seconds_per_step = .8
            next_autosave = 300.
            for minute in REVIEW_MINUTES:
                status(args.out, "preparing", minute=minute, net_seconds=net, update=updates, worlds=args.worlds)
                bank = prefix_bank(factory, actor, cfg)
                if lift_bonus:
                    env=LongRunLiftBonus(factory,args.worlds,656481+minute,cfg,lift_bonus)
                else:
                    env=TailEnv(factory,args.worlds,656481+minute,cfg,True)
                restore_prefix(env, bank)
                del bank
                target = 60. * minute
                while net < target:
                    torch.cuda.synchronize()
                    began = time.monotonic()
                    steps = max(6, min(48, round((target - net) / seconds_per_step)))
                    data, sigma, _ = collect(env, actor, steps)
                    frames = len(data[0])
                    if frames < 4:
                        raise RuntimeError("No active seated decisions in the PPO window")
                    metrics = update(actor, optimizer, data, sigma, lr_cap=cfg.lr, std_floor=cfg.std_floor)
                    del data, sigma
                    torch.cuda.synchronize()
                    duration = time.monotonic() - began
                    net += duration
                    updates += 1
                    seconds_per_step = .6 * seconds_per_step + .4 * duration / steps
                    if net >= next_autosave:
                        save(args.out, "latest.pt", actor, optimizer, updates, net)
                        next_autosave += 300.
                    status(args.out, "training", minute=minute, net_seconds=net, update=updates,
                           worlds=args.worlds, frames_per_s=frames / duration, std=metrics["std"],
                           events=env.event_totals.tolist(), eta=time.time() + max(0., 7200. - net))
                save(args.out, f"minute_{minute:03d}.pt", actor, optimizer, updates, net)
                env.e.close()
                del env
                gc.collect()
                torch.cuda.empty_cache()
                frozen_review(factory, parent, actor, args.out, minute, net, updates, args.worlds)
        status(args.out, "complete", minute=120, net_seconds=net, update=updates, worlds=args.worlds)
    except Exception as error:
        status(args.out, "failed", net_seconds=net, update=updates, error=str(error))
        raise


if __name__ == "__main__":
    main()
