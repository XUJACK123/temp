"""Train Hero with analytic short-rollout SuperMimic updates after certification."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import torch

from anchored_prefit import record_anchors
from certify_transfer_wm import ContactDynamics, HORIZON, gate, minibatch, real_branches, validate
from collect_transfer_contacts import contact_context, contact_state, gather_starts
from compare_transfer_data import measure
from fit_transfer_contacts import TransferContactModel, TransferGuardModel, TransferMotorTickModel, with_guards
from probe_hero_handoff_gate import collect_starts
from supermimic_dynamics import Dynamics, Value, update_actor
from train_hero_fold_1207 import digest, ref_data, setup
from train_hero_grounded_cycle import load_grounded_policy
from train_joint_pilot import STANDING_HELD, assess
from train_pure_rl import save_json
from transfer_reward import TransferReward


def from_disk(folder, seed):
    item = torch.load(folder / f"seed_{seed}_branches.pt", map_location="cuda", weights_only=True)
    return item["tape"], item["count"], item["events"]


def initial_pool(records):
    key_names = ("state", "history", "state_context")
    result = []
    for data, _, _ in records:
        h = data["state"][..., 3]
        loads = data["state"][..., :2]
        eligible = (data["live"] & (h >= .12) & (h <= .95)
                    & (loads.amin(-1) >= .06) & (loads.sum(-1) >= .40))
        result.append({key: data[key][eligible].float() for key in key_names})
    pool = {key: torch.cat([items[key] for items in result]) for key in key_names}
    if not len(pool["state"]):
        raise ValueError("The training pool has no measured early support states")
    return pool


def sample_initial(pool, profile, rng, size=256):
    state = pool["state"]
    indices = torch.randint(len(state), (size,), device=state.device, generator=rng)
    sample = {name: tensor[indices, None] for name, tensor in pool.items()}
    sample["memory"] = profile.initial_memory(sample["state"])
    return sample


def preserve_history(factory, ref, config, original, standing):
    histories = [record_anchors(factory, ref, config, original, seed, 0, 550)[0]
                 for seed in (502231, 502233)]
    eligible = (standing["height"] >= .115) & (standing["tick"] >= 220)
    eligible[STANDING_HELD] = False
    stable = standing["bank"]["history"][eligible].flatten(1).float()
    return torch.cat(histories), stable


def read_trial(certificate_dir, source, held_folder, config):
    initial = torch.load(source, map_location="cuda", weights_only=True)
    provenance = initial["gate"]
    result = json.loads((certificate_dir / "result.json").read_text())
    if (result["phase"] != "finished" or provenance["architecture"] != "contact_and_guard"
            or not provenance["reward_audit_passed"] or initial["physics"] != config["physics"]
            or hashlib.sha256(source.read_bytes()).hexdigest() != result["initializer_sha256"]
            or result["old_fit_seeds"] != provenance["fit_seeds"]):
        raise ValueError("Matched trial requires the completed controlled comparison and its recorded initializer")
    selected = result["blind"]["control"]
    if [row["seed"] for row in selected] != result["blind_seeds"] or len(selected) != 2:
        raise ValueError("The trial report must identify the two independently collected monitor cohorts")
    paths = dict(provenance["data_paths"])
    paths.update({str(row["seed"]): str(held_folder) for row in selected})
    model_path = certificate_dir / "control.pt"
    model = torch.load(model_path, map_location="cuda", weights_only=True)
    metadata = dict(provenance, validation=selected, data_paths=paths)
    return dict(physics=initial["physics"], model=model, gate=metadata), hashlib.sha256(model_path.read_bytes()).hexdigest()


def compare_worlds(incumbent, candidate):
    """Fixed relative validation for an experimental run below the absolute release gate."""
    ranks_before = [row["accuracy"] for row in incumbent]
    ranks_after = [row["accuracy"] for row in candidate]
    reasons = []
    if any(after is None or before is None or after < before
           for before, after in zip(ranks_before, ranks_after, strict=True)):
        reasons.append("ranking_regressed_in_a_monitor_batch")
    elif ranks_after == ranks_before:
        reasons.append("ranking_unchanged")
    for key in ("wheel_load_mae_10ms", "wheel_load_mae", "wheel_gap_mae_mm"):
        if sum(row[key] for row in candidate) > sum(row[key] for row in incumbent):
            reasons.append(f"{key}_increased")
    def contact_f1(row):
        contact = row["wheel_off"]
        precision, recall = contact["precision"] or 0., contact["recall"] or 0.
        return 2. * precision * recall / max(precision + recall, 1.e-8)
    if sum(map(contact_f1, candidate)) < sum(map(contact_f1, incumbent)):
        reasons.append("wheel_off_f1_decreased")
    return not reasons, reasons


def refresh_model(factory, ref, config, actor, model, records, held, rng, folder, minute, *, relative=False):
    seed = 502280 + minute
    path = folder / f"refresh_{minute:02d}"
    if path.exists():
        path = folder / f"refresh_{minute:02d}_resumed"
    path.mkdir()
    if isinstance(model, TransferContactModel):
        archive = gather_starts(factory, ref, config, actor, seed, path / "seated", include_approach=relative)
        recent = real_branches(factory, ref, config, actor, archive, seed,
                               chosen=list(range(len(archive["sources"]))),
                               state_fn=contact_state, context_fn=contact_context, steps=22,
                               trace_guards=isinstance(model, TransferGuardModel))
        if isinstance(model, TransferGuardModel):
            recent = with_guards(recent)
    else:
        events, bank, progress, _ = collect_starts(factory, ref, config, actor, seed, path / "seated", 150,
                                                    weak_loss_only=True, weak_loss_leads=(80, 40))
        recent = real_branches(factory, ref, config, actor,
                               dict(sources=events, start=bank, progress=progress), seed)
    evaluate = measure if relative else validate
    incumbent = [evaluate(model, row) for row in held]
    candidate = deepcopy(model)
    optimizer = torch.optim.Adam(candidate.parameters(), lr=8.e-5)
    for step in range(96 if relative else 64):
        if relative:
            base = [records[(3*step + j) % len(records)] for j in range(3)]
            old_data = minibatch(base, 144, HORIZON, rng)
            new_data = minibatch([recent], 48, HORIZON, rng)
            batch = {name: torch.cat((value, new_data[name])) for name, value in old_data.items()}
        else:
            batch = minibatch([*records, recent], 192, HORIZON, rng)
        optimizer.zero_grad(set_to_none=True)
        loss = candidate.loss(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(candidate.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()
    scores = [evaluate(candidate, row) for row in held]
    accepted, reasons = compare_worlds(incumbent, scores) if relative else (gate(scores), [])
    if relative:
        torch.save(dict(model=candidate.state_dict(), seed=seed, minute=minute, passed=accepted), path / "candidate_wm.pt")
    if accepted:
        model.load_state_dict(candidate.state_dict())
        if relative:
            torch.save(recent, path / "accepted_replay.pt")
    return recent, dict(seed=seed, minute=minute, passed=accepted, incumbent=incumbent, candidate=scores,
                        reasons=reasons, candidate_absolute_gate=gate(scores), path=path.name)


def evaluate_saved_run(root, plant, config, standing, checkpoint, out, standing_bank, seated_trace_dir=None):
    status = json.loads((out / "progress.json").read_text())
    snapshots = status["snapshots"]
    expected = [f"minute_{minute:02d}.pt" for minute in range(5, 31, 5)]
    if (status["physics"] != config["physics"] or status["start_checkpoint"] != str(checkpoint)
            or [item["file"] for item in snapshots] != expected or status["net_seconds"] < status["target_seconds"]):
        raise ValueError("Saved run is incomplete or uses a different original policy")
    candidates = {}
    for item in snapshots:
        path = out / item["file"]
        saved = torch.load(path, map_location="cuda", weights_only=True)
        if saved["physics"] != config["physics"] or saved["updates"] - config["updates"] != item["steps"]:
            raise ValueError(f"Update count or physics differs for {path}")
        candidates[path.stem] = saved
    review = out / "final_review"
    if review.exists():
        index = 2
        while (out / f"final_review_{index}").exists():
            index += 1
        review = out / f"final_review_{index}"
    review.mkdir()
    status.update(phase="evaluating", review_directory=review.name, review_standing_bank=str(standing_bank),
                  seated_trace_directory=None if seated_trace_dir is None else seated_trace_dir.name)
    save_json(out / "progress.json", status)
    factory = setup(plant, review)
    ref = ref_data(root / "calibration", "held")
    scores = assess(factory, ref, config, candidates, standing, review, floor_seeds=(502251, 502257),
                    prefer_complete_stand=True, seated_trace_dir=seated_trace_dir)
    save_json(out / "result.json", dict(status, phase="finished", **scores))
    save_json(out / "progress.json", dict(status, phase="finished"))
    print("Completed saved-policy replay", scores["winner"], flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "checkpoint", "certification", "standing-bank", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--matched-trial-source", type=Path,
                     help="Explicitly start an experimental run from a completed matched-data control WM")
    cli.add_argument("--matched-trial-held", type=Path, help="Data for the experimental relative replacement checks")
    cli.add_argument("--imagination-batch", type=int, default=256)
    cli.add_argument("--resume-minute", type=int, choices=(5, 10, 15, 20, 25))
    cli.add_argument("--evaluate-only", action="store_true", help="Replay the six completed saved checkpoints")
    cli.add_argument("--reuse-seated-review", type=Path, help="Use both completed seated traces for the same run")
    args = cli.parse_args()
    if args.imagination_batch <= 0:
        cli.error("The imagined rollout batch must be positive")
    plant = args.root / "motor_envelope_1208" / "candidate_frozen"
    config = torch.load(args.checkpoint, map_location="cuda", weights_only=True)
    relative = args.matched_trial_source is not None
    if relative != (args.matched_trial_held is not None):
        cli.error("Supply both experimental trial inputs together")
    if relative:
        artifact, trial_hash = read_trial(args.certification, args.matched_trial_source, args.matched_trial_held, config)
    else:
        artifact = torch.load(args.certification / "hero_transfer_wm.pt", map_location="cuda", weights_only=True)
        trial_hash = None
    standing = torch.load(args.standing_bank, map_location="cuda", weights_only=True)
    certificate = artifact["gate"]
    if not relative and not (certificate["policy_training_allowed"] and gate(certificate["validation"])):
        raise ValueError("Policy training requires reward clearance and both independent WM batches above threshold")
    if len({digest(plant / "wheel_plant.json"), config["physics"], artifact["physics"], standing["physics"]}) != 1:
        raise ValueError("Certification, policy and standing bank must share the frozen physics")
    if certificate["actor_sha256"] != hashlib.sha256(args.checkpoint.read_bytes()).hexdigest():
        raise ValueError("Certification used a different starting policy")
    if certificate["reward_sha256"] != hashlib.sha256(Path(__file__).with_name("transfer_reward.py").read_bytes()).hexdigest():
        raise ValueError("Re-certify after editing the reward")
    if args.evaluate_only:
        if args.resume_minute is not None:
            cli.error("Evaluation-only and training restart are separate modes")
        evaluate_saved_run(args.root, plant, config, standing, args.checkpoint, args.out, args.standing_bank,
                           args.reuse_seated_review)
        return
    if args.resume_minute is None:
        args.out.mkdir(parents=True, exist_ok=False)
    factory = setup(plant, args.out)
    ref = ref_data(args.root / "calibration", "held")
    device = "cuda"
    rng = torch.Generator(device=device).manual_seed(502271)
    torch.manual_seed(502271)
    original = load_grounded_policy(config).eval().requires_grad_(False)
    actor = load_grounded_policy(config).eval().requires_grad_(True)
    data = Path(certificate.get("data_path", args.certification))
    paths = certificate.get("data_paths", {})

    def record(seed):
        return from_disk(Path(paths.get(str(seed), data)), seed)

    base_records = [record(seed) for seed in certificate["fit_seeds"]]
    held = [record(row["seed"]) for row in certificate["validation"]]
    state_d = base_records[0][0]["state"].shape[-1]
    context_d = base_records[0][0]["state_context"].shape[-1]
    architecture = certificate.get("architecture")
    if architecture in ("contact_and_guard", "two_rate_contact"):
        base_records = [with_guards(item) for item in base_records]
        dynamics = TransferMotorTickModel if architecture == "two_rate_contact" else TransferGuardModel
        model = dynamics(state_d, context_d, certificate["limits"]).to(device)
    else:
        if architecture == "motor_and_contact_state":
            dynamics = TransferContactModel
        else:
            dynamics = ContactDynamics if certificate.get("contact_calibrated") else Dynamics
        model = dynamics(state_d, context_d).to(device)
    model.load_state_dict(artifact["model"])
    profile = TransferReward()
    value = Value(state_d, context_d, memory_dim=profile.memory_dim).to(device)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=4.e-6)
    value_opt = torch.optim.Adam(value.parameters(), lr=8.e-5)
    candidates, steps, seconds, refreshes = {}, 0, 0., []
    start_minute = args.resume_minute or 0
    status = dict(phase="preparing", physics=config["physics"], start_checkpoint=str(args.checkpoint),
                  target_seconds=1800, net_seconds=0, steps=0, snapshots=[], refreshes=refreshes,
                  experimental_start=relative, initial_wm_sha256=trial_hash, initial_wm_evaluation=certificate["validation"],
                  wm_revision=0, imagination_batch=args.imagination_batch, batch_changes=[])
    pool_records = base_records
    if start_minute:
        status = json.loads((args.out / "progress.json").read_text())
        if (status["initial_wm_sha256"] != trial_hash or status["physics"] != config["physics"]
                or status["start_checkpoint"] != str(args.checkpoint)):
            raise ValueError("Resume configuration differs from the saved policy run")
        snapshots = status["snapshots"]
        if len(snapshots) != start_minute//5 or snapshots[-1]["file"] != f"minute_{start_minute:02d}.pt":
            raise ValueError("Resume at the most recent completed checkpoint")
        for item in snapshots:
            path = args.out / item["file"]
            candidates[path.stem] = torch.load(path, map_location="cpu", weights_only=True)
        restart = torch.load(args.out / f"minute_{start_minute:02d}_resume.pt", map_location="cuda", weights_only=True)
        actor.load_state_dict(candidates[f"minute_{start_minute:02d}"]["model"])
        actor_opt.load_state_dict(restart["actor_optimizer"])
        value.load_state_dict(restart["value"])
        value_opt.load_state_dict(restart["value_optimizer"])
        model.load_state_dict(restart["world"])
        rng.set_state(restart["rng"].cpu())
        steps, seconds, refreshes = restart["step"], snapshots[-1]["net_seconds"], status["refreshes"]
        latest_accepted = next((row for row in reversed(refreshes) if row["passed"]), None)
        if relative and latest_accepted is not None:
            active = torch.load(args.out / "active_wm.pt", map_location="cuda", weights_only=True)
            if active["revision"] == status["wm_revision"]:
                model.load_state_dict(active["model"])
                replay = args.out / latest_accepted["path"] / "accepted_replay.pt"
                if replay.exists():
                    pool_records = [*base_records, torch.load(replay, map_location="cuda", weights_only=True)]
        status.setdefault("batch_changes", []).append(dict(after_minute=start_minute, batch=args.imagination_batch))
        status.update(phase="preparing", steps=steps, net_seconds=seconds, imagination_batch=args.imagination_batch)
    elif relative:
        torch.save(dict(model=model.state_dict(), physics=config["physics"], certificate=certificate, revision=0),
                   args.out / "active_wm.pt")
    save_json(args.out / "progress.json", status)
    protected, stable = preserve_history(factory, ref, config, original, standing)
    pool = initial_pool(pool_records)

    def refresh(minute, current_pool):
        try:
            recent, result = refresh_model(factory, ref, config, actor, model, base_records, held, rng,
                                           args.out, minute, relative=relative)
        except ValueError as exc:
            result = dict(minute=minute, passed=False, reason=str(exc))
        else:
            if result["passed"]:
                current_pool = initial_pool([*base_records, recent])
                status["wm_revision"] += 1
                if relative:
                    active_path = args.out / "active_wm.pt"
                    pending = active_path.with_suffix(".pending")
                    torch.save(dict(model=model.state_dict(), physics=config["physics"], certificate=certificate,
                                    revision=status["wm_revision"], evaluation=result["candidate"]), pending)
                    pending.replace(active_path)
        refreshes.append(result)
        print("WM refresh", minute, result["passed"], result.get("reasons", result.get("reason")), flush=True)
        save_json(args.out / "progress.json", status)
        return current_pool

    if start_minute and not any(row["minute"] == start_minute for row in refreshes):
        pool = refresh(start_minute, pool)
    status["phase"] = "training"
    save_json(args.out / "progress.json", status)
    for minute in range(start_minute+5, 31, 5):
        start = time.monotonic()
        batch_seconds = 0.
        while batch_seconds < 300.:
            ix = torch.randint(len(protected), (128,), generator=rng, device=device)
            iy = torch.randint(len(stable), (128,), generator=rng, device=device)
            anchors = dict(history=torch.cat((protected[ix], stable[iy]))[:, None])
            initial = sample_initial(pool, profile, rng, args.imagination_batch)
            stats = update_actor(actor, original, model, value, actor_opt, value_opt, initial,
                                 anchors, HORIZON, None, None, reward_profile=profile,
                                 anchor_weight=2.5, fit_value=True)
            steps += 1
            batch_seconds = time.monotonic() - start
            if steps % 100 == 0:
                status.update(net_seconds=seconds+batch_seconds, steps=steps, latest=stats)
                save_json(args.out / "progress.json", status)
        seconds += batch_seconds
        name = f"minute_{minute:02d}"
        # Keep each snapshot independent of the in-memory actor modified by subsequent updates.
        checkpoint = dict(config, model={key: v.detach().cpu().clone() for key,v in actor.state_dict().items()},
                          updates=config["updates"]+steps, supermimic_seconds=seconds, wm_revision=status["wm_revision"])
        candidates[name] = checkpoint
        torch.save(checkpoint, args.out / f"{name}.pt")
        torch.save(dict(world=model.state_dict(), value=value.state_dict(), actor_optimizer=actor_opt.state_dict(),
                        value_optimizer=value_opt.state_dict(), step=steps, rng=rng.get_state()),
                   args.out / f"{name}_resume.pt")
        status["snapshots"].append(dict(file=f"{name}.pt", net_seconds=seconds, steps=steps,
                                        wm_revision=status["wm_revision"], imagination_batch=args.imagination_batch))
        status.update(net_seconds=seconds, steps=steps)
        save_json(args.out / "progress.json", status)
        print(name, seconds, steps, stats, flush=True)
        if minute < 30:
            pool = refresh(minute, pool)
    status["phase"] = "evaluating"
    save_json(args.out / "progress.json", status)
    scores = assess(factory, ref, config, candidates, standing, args.out, floor_seeds=(502251, 502257),
                    prefer_complete_stand=True)
    save_json(args.out / "result.json", dict(status, phase="finished", **scores))
    save_json(args.out / "progress.json", dict(status, phase="finished"))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
