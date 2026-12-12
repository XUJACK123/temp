"""Capture measured-environment support transitions from the unmodified frozen actor."""
import argparse
import json
from pathlib import Path
import sys

import torch
import run_local_torque as runner
from handoff_curriculum import capture

ROOT = Path.home() / "zhongzhuang-wsl-gpu/runs/transfer_long_20261123"
EXPERIMENT = ROOT / "hero_pairs_v1"
SEED = 2026112307


def inputs(actor):
    choice = json.loads((ROOT / "promotion.json").read_bytes())
    final = json.loads((ROOT / "long/controller.json").read_bytes())
    return choice["reference"], final["weights"] if actor == "final" else choice["initial"]


def launch(actor, n, out, seed=SEED, prefix=None):
    ref, weights = inputs(actor)
    sys.argv = [sys.argv[0], "--observation-mode", "board", "--environment", "field-rear-transfer",
                "--record-cases", "--exhaust-evaluation", "--num-envs", str(n), "--seed", str(seed),
                "--randomization-profile", "mixed", "--anchored", "--rise-reference", ref,
                "--initial", weights, "--out", str(out)]
    if prefix is not None:
        sys.argv.extend(["--prefix-eval-steps",str(prefix)])
    runner.main()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("actor", choices=["initial", "final"])
    parser.add_argument("--seed",type=int,default=SEED)
    parser.add_argument("--worlds",type=int,default=300)
    args = parser.parse_args()
    directory=EXPERIMENT if args.seed==SEED else EXPERIMENT/f"fresh_{args.seed}"
    expected=None
    if args.seed==SEED:
        archived = json.loads((ROOT / "heldout300_20261123" / args.actor / "cases.json").read_bytes())["cases"]
        expected = {i for i, count in enumerate(archived["supported_ticks"]) if count >= 30}
    orig = runner.load_controller
    output = directory / f"{args.actor}_support.pt"
    def loader(mode):
        folder = orig(mode)
        from seated_torque_task import SeatedTorqueTask
        step = SeatedTorqueTask.step
        seen = set()
        chunks = []
        tick = 0
        def record(self, action):
            nonlocal tick
            result = step(self, action)
            tick += 1
            ids = ((self.live_support == 30) & ~self.cohort_done & ~self.board_latched).nonzero().flatten()
            ids = ids[[i for i, world in enumerate(ids.tolist()) if world not in seen]]
            if len(ids):
                vals = capture(self, ids)
                # The original late-state curriculum does not use these last-step flags.
                for key in ("last_success", "pressure_limited", "reset_terminated", "goal"):
                    if hasattr(self.env, key):
                        vals["extra."+key] = getattr(self.env, key)[ids].clone()
                vals["case_id"] = ids.clone()
                vals["capture_tick"] = torch.full_like(ids, tick)
                chunks.append({k:v.cpu() for k,v in vals.items()})
                seen.update(ids.tolist())
            if tick == 500 or self.cohort_done.all():
                if not chunks:
                    raise RuntimeError("No supported cases found")
                bank = {k: torch.cat([c[k] for c in chunks]) for k in chunks[0]}
                torch.save(bank, output)
                print("SAVED", args.actor, len(seen), "source match", len(seen & expected) if expected is not None else None, flush=True)
            return result
        SeatedTorqueTask.step = record
        return folder
    runner.load_controller = loader
    launch(args.actor, args.worlds, directory / (args.actor+"_capture_run"),args.seed,prefix=500)


if __name__ == "__main__":
    main()
