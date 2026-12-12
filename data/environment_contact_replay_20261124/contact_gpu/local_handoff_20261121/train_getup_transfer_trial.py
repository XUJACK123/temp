"""Run a bounded weight-transfer PPO trial and compare frozen, full seated starts."""
import argparse
from pathlib import Path
from ablate_getup_contact import ACTOR, BASE, OUT, launch, save, read, statistics

def prefix(result, trace, cases):
    stats = statistics(trace)
    return {k: result[k] for k in ("supported_50ms", "handoffs", "completed_stand_10s", "finished", "checkpoint_sha256")} | {
        "lifted_in_prefix": stats["lifted"],
        "peak_dual_dwell_ms": 10 * max(cases["cases"]["supported_ticks"])}

def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("profile", type=Path)
    cli.add_argument("--folder", type=Path, default=OUT / "short_train")
    cli.add_argument("--updates", default=24, type=int)
    cli.add_argument("--train-only", action="store_true")
    cli.add_argument("--reuse-bank", type=Path)
    cli.add_argument("--after-only", action="store_true")
    cli.add_argument("--approach", action="store_true")
    cli.add_argument("--eval-worlds", type=int, default=96)
    cli.add_argument("--eval-seed", type=int, default=97615061)
    args = cli.parse_args()
    curriculum = "--approach-curriculum" if args.approach else "--transfer-curriculum"
    root = args.folder
    root.mkdir(parents=True, exist_ok=True)
    selection = read(args.profile)
    factors = selection.get("rollout_geometry_source", {}).get("transfer_ablation_factors", [])
    uses_rest = read(BASE) == selection
    report_path = root / "summary.json"
    report = read(report_path) if report_path.is_file() else {"profile": args.profile.name, "factors": factors}
    checkpoint = root / "ppo" / "policy.pt"
    if not checkpoint.is_file():
        bank = args.reuse_bank or root / "bank/contact_bank.pt"
        if not args.reuse_bank:
            capture = launch(root, "bank", args.profile, seed=22112690, n=128, telemetry=False,
                             extras=(curriculum, "--collect-contact-bank"))
            print("Captured", capture["bank_cases"], "pre-transfer states", flush=True)
        state = launch(root, "ppo", args.profile, seed=22112691, n=512, telemetry=False,
                       extras=(curriculum, "--contact-bank", str(bank),
                               "--updates", str(args.updates), "--ppo-learning-rate", "5e-5"))
        report["train"] = {k: state[k] for k in ("update", "samples", "episodes", "max_unassisted_ms",
                           "handoffs", "transition_restores", "transition_reset_probability", "bank_cases")}
        save(report_path, report)
        print("Short PPO complete", report["train"], flush=True)
    if args.train_only:
        return
    # This seed is separate from the ablation, bank, and training seeds.
    for name, model in (("pilot", args.profile), ("field_rest", BASE)):
        if name == "field_rest" and uses_rest:
            continue
        for label, actor in (("initial", ACTOR), ("after", checkpoint)):
            key = name + "_" + label
            if key in report or (args.after_only and label == "initial"):
                continue
            state = launch(root, key, model, actor=actor, seed=args.eval_seed, n=args.eval_worlds, ticks=None, telemetry=True,
                           extras=("--record-cases", "--exhaust-evaluation"))
            report[key] = prefix(state, root / (key + ".npz"), read(root / key / "cases.json"))
            save(report_path, report)
            print(key, report[key], flush=True)

if __name__ == "__main__":
    main()
